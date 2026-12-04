#ifndef SENSORBASE_HPP
#define SENSORBASE_HPP

#include <vector>
#include <concepts>
#include <memory>
#include <optional>
#include <string>
#include <stdexcept>
#include <utility>

#include <Eigen/Core>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/estimator/types/StatefulModelBase.hpp>
#include <spacetime/estimator/types/States.hpp>
#include <spacetime/estimator/types/Measurement.hpp>
#include <spacetime/estimator/types/MeasurementQueue.hpp>
#include <spacetime/estimator/types/Model.hpp>

namespace Spacetime::Sensors
{
    /**
     * @brief A model whose measurements each constrain the state of a stateful model (e.g.
     *        a prior) at a single (time, arclength): getNewFactors wraps every due
     *        measurement's getFactor in that model's outer factor there (see
     *        StatefulModelBase::getOuterFactor). Its measurements are queued through its
     *        Types::MeasurementQueue.
     *
     * Each factor is weighted by R^-1, R being the covariance the sensor was built with, or
     * else (when it was built without one) the measurement's own Types::Measurement::covariance.
     */
    struct SensorBase : public Types::Model, public Types::MeasurementQueue // Expressed with T_ib frames
    {
    public:
        using pMeasurementType = Types::MeasurementQueue::pMeasurementType; ///< Shared pointer to a queued measurement.
        using pValuesType = std::shared_ptr<Types::NodeValues>;             ///< Shared pointer to type-erased node values.
        using pStatefulType = Types::pStatefulType;                  ///< Shared pointer to the measured stateful model.

        /**
         * @brief Construct a sensor measuring the state of `stateful`, which builds its outer
         *        factors (see StatefulModelBase::getOuterFactor). Any StatefulType's shared_ptr
         *        (e.g. std::shared_ptr<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>>) upcasts implicitly.
         * @param stateful The stateful model (e.g. a prior) whose state this sensor measures.
         * @param covariance The measurement covariance R of every measurement, which then
         *        overrides Types::Measurement::covariance; std::nullopt (the default) uses each
         *        measurement's own. Its size and layout are the sensor's (see the sensor).
         * @throws std::runtime_error for a null stateful model.
         * @throws std::invalid_argument for an empty or non-square covariance.
         */
        explicit SensorBase(Types::pStatefulType stateful, std::optional<Eigen::MatrixXd> covariance = std::nullopt)
            : mp_stateful(std::move(stateful)), m_covariance(std::move(covariance))
        {
            if (!mp_stateful)
                throw std::runtime_error("SensorBase requires a non-null stateful model.");
            if (m_covariance)
            {
                if (m_covariance->size() == 0 || m_covariance->rows() != m_covariance->cols())
                    throw std::invalid_argument("SensorBase: the covariance must be a non-empty square matrix.");
                m_noise_model = gtsam::noiseModel::Gaussian::Covariance(*m_covariance);
            }
        }

        virtual ~SensorBase() = default;

        /**
         * @brief The inner factor of `measurement`: on (a subset of) the node type's
         *        well-known "interpolated" keys (see Types::InterpolatedKeyMap, e.g.
         *        WNOA::InterpolatedKeys), with its own noise model (typically from
         *        measurement->covariance). This is the `inner_factor` that
         *        StatefulModelBase::getOuterFactor expects. nullptr drops the measurement.
         */
        virtual gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const = 0;

        /// The stateful model whose state this sensor measures (see SensorBase's constructor).
        const Types::pStatefulType &stateful() const { return mp_stateful; }

        /// The covariance R the sensor was built with, or std::nullopt if it uses each measurement's own.
        const std::optional<Eigen::MatrixXd> &covariance() const { return m_covariance; }

        /**
         * @brief The covariance that weights `measurement`: the sensor's R if it was built with
         *        one, else the measurement's own Types::Measurement::covariance.
         * @throws std::invalid_argument if neither is set.
         */
        const Eigen::MatrixXd &measurementCovariance(const pMeasurementType &measurement) const
        {
            if (m_covariance)
                return *m_covariance;
            if (measurement->covariance.size() == 0)
                throw std::invalid_argument("Measurement at (t=" + std::to_string(measurement->time) + ", s=" + std::to_string(measurement->arclength) +
                                            ") has no covariance, and its sensor was built without one.");
            return measurement->covariance;
        }

        /**
         * @brief The Gaussian noise model of measurementCovariance(measurement) (built once for
         *        the sensor's R), for a `dim`-dimensional error.
         * @throws std::invalid_argument if there is no covariance or it is not dim x dim.
         */
        gtsam::SharedNoiseModel noiseModel(const pMeasurementType &measurement, Eigen::Index dim) const
        {
            const Eigen::MatrixXd &covariance = measurementCovariance(measurement);
            if (covariance.rows() != dim || covariance.cols() != dim)
                throw std::invalid_argument("Measurement at (t=" + std::to_string(measurement->time) + ", s=" + std::to_string(measurement->arclength) +
                                            "): expected a " + std::to_string(dim) + "x" + std::to_string(dim) + " covariance, got " +
                                            std::to_string(covariance.rows()) + "x" + std::to_string(covariance.cols()) + ".");
            return m_covariance ? m_noise_model : gtsam::noiseModel::Gaussian::Covariance(covariance);
        }

        /**
         * @brief Phase 2: drains every queued measurement up to `current_time` and wraps
         *        each one's getFactor in the stateful model's outer factor at the
         *        measurement's (time, arclength). A measurement is dropped, with a warning,
         *        when getFactor or StatefulModelBase::getOuterFactor returns nullptr.
         */
        Factors getNewFactors(double current_time, gtsam::Values &new_values) override
        {
            (void)new_values;
            Factors factors;
            for (const pMeasurementType &measurement : drainUpTo(current_time))
            {
                // A null factor from either step means this measurement cannot be attached to the
                // graph (see StatefulModelBase::getOuterFactor -- e.g. the query lies before the
                // estimated state's earliest node, so no bordering node exists to anchor it).
                // Pushing it anyway would put a null shared_ptr into the NonlinearFactorGraph,
                // which segfaults on linearization; drop it with a warning instead.
                auto inner_factor = getFactor(measurement);
                if (!inner_factor)
                {
                    internal::warning() << "Dropping measurement at (t=" << measurement->time
                              << ", s=" << measurement->arclength << "): sensor produced no factor.";
                    continue;
                }

                auto factor = mp_stateful->getOuterFactor(measurement->time, measurement->arclength, inner_factor);
                if (!factor)
                {
                    internal::warning() << "Dropping measurement at (t=" << measurement->time
                              << ", s=" << measurement->arclength
                              << "): outside the estimated state's extent.";
                    continue;
                }

                factors.push_back(factor);
            }
            return factors;
        }

    protected:
        /// For constructors: throws std::invalid_argument unless the covariance R, if given, is dim x dim.
        void requireCovarianceSize(Eigen::Index dim, const char *sensor) const
        {
            if (m_covariance && (m_covariance->rows() != dim || m_covariance->cols() != dim))
                throw std::invalid_argument(std::string(sensor) + ": expected a " + std::to_string(dim) + "x" + std::to_string(dim) + " covariance.");
        }

    private:
        Types::pStatefulType mp_stateful;
        std::optional<Eigen::MatrixXd> m_covariance;
        gtsam::SharedNoiseModel m_noise_model; // of m_covariance, if set
    };

    /// Types derived from SensorBase. @tparam T The candidate sensor type.
    template <typename T>
    concept SensorType = std::derived_from<T, SensorBase>;
} // namespace Spacetime::Sensors

#endif // SENSORBASE_HPP
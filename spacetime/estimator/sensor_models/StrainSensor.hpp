#ifndef StrainSensor_HPP
#define StrainSensor_HPP

#include <Eigen/Dense>
#include <concepts>
#include <memory>
#include <utility>

#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h>

#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>

namespace Spacetime::Sensors
{
    /// Node values with a strain epsilon() and an interpolated Strain() key.
    template <typename ValuesT>
    concept StrainSensorValuesType = Types::ValuesType<ValuesT> && requires(ValuesT n) {
        typename ValuesT::TangentVector;
        typename ValuesT::InterpolatedKeys;
        { n.epsilon() } -> std::convertible_to<typename ValuesT::TangentVector>;
        { ValuesT::InterpolatedKeys::Strain() } -> std::convertible_to<gtsam::Key>;
    };

    /**
     * @brief Strain sensor, e.g. a fibre Bragg grating (FBG) shape sensor (the RSS paper's Sec. III-C, eqs. (7)-(9)):
     *        measures the body-centric generalized strain epsilon of T_ib at a given arclength
     *        and time. Measurement values are strains in GTSAM's [rotational, translational]
     *        layout (the loader reorders the data's [translational, rotational] rows), with
     *        covariances of the same size.
     * @tparam ValuesT The measured prior's node-values type (e.g. WNOA::NodeValues<gtsam::Pose3>),
     *         providing a strain epsilon() and an interpolated Strain() key.
     */
    template <StrainSensorValuesType ValuesT>
    class StrainSensor : public Sensors::SensorBase
    {
        using TangentVector = typename ValuesT::TangentVector;
        static constexpr int dim = TangentVector::RowsAtCompileTime;

    public:
        /**
         * @brief Measurement factor built by StrainSensor::getFactor: e = epsilon - epsilon_meas
         *        (eq. (9)), referencing only ValuesT::InterpolatedKeys::Strain() -- evaluated as
         *        the inner factor of a ContinuumRobots::InterpolationFactor. Masked components have
         *        their error and Jacobian rows zeroed.
         */
        class Factor : public gtsam::NoiseModelFactorN<TangentVector>
        {
        public:
            using Base = gtsam::NoiseModelFactorN<TangentVector>; ///< gtsam base class.

            /// `measured` is the strain in [rotational, translational] order; `mask` is dim x 1; a 0 entry ignores that component.
            Factor(const gtsam::SharedNoiseModel &noise_model, const TangentVector &measured, const Eigen::MatrixXi &mask)
                : Base(noise_model, ValuesT::InterpolatedKeys::Strain()), m_measured(measured), m_mask(mask) {}

            /// The masked error epsilon - epsilon_meas, with H its Jacobian in epsilon.
            gtsam::Vector evaluateError(const TangentVector &epsilon, gtsam::OptionalMatrixType H = nullptr) const override
            {
                TangentVector e = epsilon - m_measured;
                Eigen::Matrix<double, dim, dim> S = Eigen::Matrix<double, dim, dim>::Identity();
                for (unsigned int i = 0; i < dim; i++)
                    if (m_mask(i, 0) == 0)
                    {
                        e(i) = 0;
                        S.row(i).setZero();
                    }
                if (H)
                    *H = S;
                return e;
            }

        private:
            TangentVector m_measured;
            Eigen::MatrixXi m_mask;
        };

        /**
         * @brief A sensor measuring the state of `stateful`.
         * @param stateful The stateful model (e.g. a prior) whose state this sensor measures.
         * @param covariance R, the strain's size squared, weighting every measurement; std::nullopt uses each measurement's own covariance.
         * @throws std::invalid_argument for a covariance of another size.
         */
        explicit StrainSensor(Sensors::SensorBase::pStatefulType stateful, std::optional<Eigen::MatrixXd> covariance = std::nullopt)
            : Sensors::SensorBase(std::move(stateful), std::move(covariance))
        {
            requireCovarianceSize(TangentVector::RowsAtCompileTime, "StrainSensor");
        }

        ~StrainSensor() = default;

        /// The Factor for `measurement`, with a Gaussian noise model of its covariance (see SensorBase::noiseModel).
        gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
        {
            auto noise_model = noiseModel(measurement, TangentVector::RowsAtCompileTime);
            return std::make_shared<Factor>(noise_model, TangentVector(measurement->value), measurement->mask);
        }
    };
} // namespace Spacetime::Sensors
#endif // StrainSensor_HPP

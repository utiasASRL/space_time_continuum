#ifndef CONSTANT_BIAS_HPP
#define CONSTANT_BIAS_HPP

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>

#include <spacetime/estimator/bias_models/Bias.hpp>
#include <spacetime/estimator/PosteriorCovariance.hpp>
#include <spacetime/estimator/types/StatefulModelBase.hpp>
#include <spacetime/estimator/types/States.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>

namespace Spacetime::Biases
{
    /// The parameters of a ConstantBias. The covariance is dim x dim, in T's tangent space. @tparam T The bias type.
    template <typename T>
    struct ConstantBiasOptions
    {
        static constexpr int dim = gtsam::traits<T>::dimension; ///< Tangent dimension of T.
        using Matrix = Eigen::Matrix<double, dim, dim>;         ///< A dim x dim covariance.

        /// Prior mean of the bias, and its initial guess.
        T initial = gtsam::traits<T>::Identity();
        /// Prior covariance of the bias.
        Matrix initial_covariance = Matrix::Identity();
    };

    /**
     * @brief The state of a ConstantBias: a single bias node, made by the first estimate and
     *        shared by every time and arclength. Each later estimate restamps its key with the
     *        estimate's time (Types::KeyManager::restamp), so a fixed-lag smoother never
     *        marginalizes it.
     * @tparam T The bias type.
     */
    template <typename T>
    struct ConstantBiasState : public Types::State
    {
        using NodeType = BiasNode<T>; ///< The bias's node.

        /// The node at the first `time`, or the node restamped at a later one.
        void addStateAtTime(Types::KeyManager &km, double time) override
        {
            if (!node)
                node = std::make_shared<NodeType>(km, 0.0, time);
            else
                km.restamp(node->biasKey(), time);
        }

        /// The one node, whatever the query (nullptr before the first estimate).
        std::shared_ptr<Types::Node> getNearestNode(double arclength, double time) const override
        {
            (void)arclength, (void)time;
            return node;
        }

        std::shared_ptr<NodeType> node; ///< The bias's node; nullptr before the first estimate.
    };

    /**
     * @class ConstantBias
     * @brief A bias of type T that does not change: one variable for the whole run, with a
     *        prior, e.g. a sensor's extrinsic transform found by calibration. The first
     *        estimate adds it, and no later one adds another. It has no time or arclength, so
     *        it is never interpolated: its query takes only the values, and every
     *        getOuterFactor (on BiasKeys::Bias()) resolves to its one key.
     *
     * Unlike a BiasModel, it gets no random walk: a sensor that measures it at many times
     * measures the same variable, so the measurements add up. A sensor that uses it in its
     * own factor (e.g. the extrinsic of a pose sensor) puts key() in that factor.
     *
     * A calibration then fixes the value: after a run on calibration data, read query() and
     * use it as a constant, without the model.
     *
     * @tparam T The bias type: any gtsam manifold with gtsam::traits (e.g. gtsam::Point3, gtsam::Pose3).
     */
    template <typename T>
    class ConstantBias : public Types::StatefulModelBase<ConstantBiasState<T>>
    {
    public:
        using BiasType = T;                                     ///< The bias type.
        using NodeType = BiasNode<T>;                           ///< The bias's node.
        using ValuesType = BiasNodeValues<T>;                   ///< The node's values.
        using StateType = ConstantBiasState<T>;                 ///< The bias's state.
        using Options = ConstantBiasOptions<T>;                 ///< The model's parameters.
        static constexpr int dim = gtsam::traits<T>::dimension; ///< Tangent dimension of T.

        /// @param options See ConstantBiasOptions.
        explicit ConstantBias(const Options &options = Options())
            : Types::StatefulModelBase<StateType>(std::make_shared<StateType>()), m_options(options) {}

        /// The options the model was built with.
        const Options &options() const { return m_options; }

        /// Whether the variable exists yet (it is added by the first estimate).
        bool hasKey() const { return this->state()->node != nullptr; }

        /// The bias's key. @throws std::logic_error before the first estimate.
        gtsam::Key key() const
        {
            if (!hasKey())
                throw std::logic_error("ConstantBias::key: the bias has no key before the first estimate.");
            return this->state()->node->biasKey();
        }

        /// The first estimate adds the bias, initialized at ConstantBiasOptions::initial, with its prior. Later ones add nothing.
        Types::Model::Factors extendState(Types::KeyManager &km, double time, const gtsam::Values &current_values, gtsam::Values &new_values) override
        {
            (void)current_values;
            const bool first = !hasKey();
            this->state()->addStateAtTime(km, time);
            if (!first)
                return {};
            new_values.insert(key(), m_options.initial);
            return {std::make_shared<gtsam::PriorFactor<T>>(key(), m_options.initial,
                                                             gtsam::noiseModel::Gaussian::Covariance(m_options.initial_covariance))};
        }

        /// The bias in `values`; nullopt before the first estimate or if `values` lacks it.
        std::optional<T> query(const gtsam::Values &values) const
        {
            if (!hasKey() || !values.exists(key()))
                return std::nullopt;
            return values.at<T>(key());
        }

        /// The bias's posterior covariance (dim x dim) in `posterior` (e.g. EstimatorSnapshot::covariance); empty (0 x 0) if it lacks it.
        Eigen::MatrixXd covariance(const PosteriorCovariance &posterior) const
        {
            Eigen::MatrixXd out;
            if (!hasKey() || !posterior.joint({key()}, out))
                out.resize(0, 0);
            return out;
        }

        /**
         * @brief The bias, whatever `time` and `arclength` (see StatefulBase::query): its node
         *        values, with a zero conditional covariance.
         */
        std::shared_ptr<Types::NodeValues> query(
            double time,
            double arclength,
            const gtsam::Values &values,
            Eigen::MatrixXd *conditionalCovariance = nullptr,
            const PosteriorCovariance *posterior = nullptr,
            Eigen::MatrixXd *posteriorCovariance = nullptr) const override
        {
            (void)time, (void)arclength;
            const std::optional<T> bias = query(values);
            if (!bias)
                return nullptr;
            if (conditionalCovariance)
                *conditionalCovariance = Eigen::MatrixXd::Zero(dim, dim);
            if (posteriorCovariance)
            {
                if (posterior)
                    *posteriorCovariance = covariance(*posterior);
                else
                    posteriorCovariance->resize(0, 0);
            }
            return std::make_shared<ValuesType>(*bias);
        }

        /// The bias on its own, once it exists.
        std::vector<gtsam::KeyVector> covarianceKeyGroups(const gtsam::Values &values) const override
        {
            if (!hasKey() || !values.exists(key()))
                return {};
            return {{key()}};
        }

    private:
        Options m_options;
    };
} // namespace Spacetime::Biases

#endif // CONSTANT_BIAS_HPP

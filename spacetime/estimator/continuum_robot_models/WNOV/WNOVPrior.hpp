#ifndef WNOVPRIOR_HPP
#define WNOVPRIOR_HPP

#include <memory>
#include <tuple>
#include <optional>
#include <vector>

#include <gtsam/base/Lie.h>
#include <gtsam/base/Testable.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>

#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/continuum_robot_models/GridPriorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/StraightStrain.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV/WNOVState.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV/Interpolator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV/Covariances.hpp>

namespace Spacetime::ContinuumRobots::WNOV
{
    /**
     * @brief Parameters of the WNOV prior: its boundary values, covariances and factor
     *        options. Loaded from the config's "prior" and "prior.wnov" sections by
     *        Utilities::ConfigLoader::loadWNOVPriorOptions. The covariances default to
     *        identity (no tuned values exist yet).
     * @tparam Pose The pose Lie group (e.g. gtsam::Pose3).
     */
    template <typename Pose = gtsam::Pose3>
    struct PriorOptions
    {
        static constexpr int dim = gtsam::traits<Pose>::dimension;           ///< Pose tangent dimension.
        using MatrixN = Eigen::Matrix<double, dim, dim>;                     ///< Covariance / PSD block (Q0..Q2).
        using TangentVector = typename gtsam::traits<Pose>::TangentVector;  ///< Strain type, [rot, trans].

        /// Base pose (T_ib) the unary factor holds each row's base node to (the first row's
        /// only with remove_unary).
        Pose T0 = Pose();
        /// Nominal strain, in GTSAM [rotational, translational] order (default: straight,
        /// see ContinuumRobots::straightStrain). The prior warns if it does not have the body x axis
        /// as its tangent axis (see ContinuumRobots::warnIfTangentNotX).
        TangentVector epsilon0 = straightStrain<Pose>();
        MatrixN Q0 = MatrixN::Identity(); ///< Unary factor covariance, in GTSAM [rotational, translational] order.
        MatrixN Q1 = MatrixN::Identity(); ///< Arclength random-walk PSD (covariance per unit arclength).
        MatrixN Q2 = MatrixN::Identity(); ///< Time random-walk PSD (covariance per unit time).
        /// Per-arclength values of Q1 and Q2 replacing the nominal ones above (see
        /// CovarianceOverrides); none by default. Its keys must be node arclengths.
        CovarianceOverrides<Pose> overrides = CovarianceOverrides<Pose>();

        /// Use each measurement's own noise model for its interpolation factor, without
        /// adding the interpolation's conditional covariance (see InterpolationFactor).
        bool fixed_noise_model = false;
        /// Let each interpolation factor's error() reuse the augmented noise model of its
        /// latest linearization instead of rebuilding it (see InterpolationFactor).
        bool cache_noise_model = true;
        /// Add the unary factor to the first row's base node only, not to every row's.
        bool remove_unary = false;
    };

    /**
     * @class Prior
     * @brief White-noise-on-velocity prior: the pose is a random walk (Wiener process) in
     *        both arclength and time, so the estimate between nodes is piecewise linear.
     *
     * Every node row gets, from gtsam's own factors:
     *  - a unary gtsam::PriorFactor<Pose> on its base node, at T0 with covariance Q0 (on the
     *    first row only with PriorOptions::remove_unary);
     *  - a gtsam::BetweenFactor<Pose> between arclength neighbours, measuring the nominal
     *    strain Exp(ds * epsilon0) with covariance ds * Q1 -- e = ln(Exp(ds * epsilon0)^-1
     *    T_1^-1 T_2), about a constant-strain shape of strain epsilon0;
     *  - a gtsam::BetweenFactor<Pose> to the previous row's node at the same arclength,
     *    measuring the identity with covariance dt * Q2 -- e = ln(T_1^-1 T_2).
     * Scaling the covariances by the node spacing is what makes the prior a Wiener
     * process, so that GP interpolation between nodes is exactly geodesic interpolation
     * (see WNOV::Interpolator).
     *
     * Q1 and Q2 may vary along the robot (see CovarianceOverrides, set as PriorOptions::overrides):
     * the space factor between nodes n and n+1 uses segment n's Q1, the time factors at
     * node n use node n's Q2, and measurement interpolation in the cell [s_n, s_{n+1}]
     * uses both of these.
     *
     * @tparam NodeT The node type (see WNOV::NodeType): WNOV::Node<Pose> (the default, for
     *         gtsam::Pose3), or a node derived from it with more variables.
     */
    template <NodeType NodeT = Node<gtsam::Pose3>>
    class Prior : public GridPriorBase<NodeT, Interpolator<NodeT>>
    {
    public:
        using Pose = PoseOf<NodeT>; ///< The pose Lie group (e.g. gtsam::Pose3).
        using NodeType = NodeT;
        using ValuesType = typename NodeType::ValuesType;
        using StateType = ContinuumRobots::ContinuumRobotState<NodeType>;
        using InterpolatorType = Interpolator<NodeT>;
        using Base = GridPriorBase<NodeType, InterpolatorType>;
        using TangentVector = typename gtsam::traits<Pose>::TangentVector;

        GTSAM_CONCEPT_ASSERT(gtsam::IsTestable<Pose>);
        GTSAM_CONCEPT_ASSERT(gtsam::IsLieGroup<Pose>);

        static constexpr int dim = gtsam::traits<Pose>::dimension; ///< Pose tangent dimension.
        using MatrixN = Eigen::Matrix<double, dim, dim>;            ///< Covariance / PSD block (Q0..Q2).

        using Options = PriorOptions<Pose>;                         ///< The prior's parameters.

        /**
         * @brief A prior over a robot of `length` [m] with `nodes` evenly spaced nodes; the
         *        prior builds and owns that grid state (see state()).
         * @param options See PriorOptions.
         * @throws std::invalid_argument if `nodes` < 2 or `length` <= 0, or for an override
         *         key that is not a node arclength (see ContinuumRobots::CovarianceProfile).
         */
        Prior(double length, unsigned int nodes, const Options &options = Options())
            : Prior(std::make_shared<StateType>(length, nodes), options) {}

        /**
         * @brief A prior over a robot with nodes at the given ascending `arclengths` [m] (the
         *        last one is its length); the prior builds and owns that grid state.
         * @param options See PriorOptions.
         * @throws std::invalid_argument if `arclengths` is empty or not strictly ascending,
         *         or for an override key that is not a node arclength.
         */
        explicit Prior(std::vector<double> arclengths, const Options &options = Options())
            : Prior(std::make_shared<StateType>(std::move(arclengths)), options) {}

        /// The options this prior was built with.
        const Options &options() const { return m_options; }

        /// Q1 and Q2 resolved over the state's segments and nodes (see CovarianceOverrides).
        const CovarianceProfiles<Pose> &covarianceProfiles() const { return *m_Q; }

        /**
         * @brief Append a node row at `time` (see GridPriorBase::beginRow) and return its prior
         *        factors. Each node's initial pose is the geodesic midpoint of its
         *        previous-row pose and its spatial (or unary) zero-error prediction.
         * @return No factors if `time` is not after the last row.
         */
        std::vector<std::shared_ptr<gtsam::NonlinearFactor>> extendState(Types::KeyManager &km, double time, const gtsam::Values &current_values, gtsam::Values &new_values) override
        {
            std::vector<std::shared_ptr<gtsam::NonlinearFactor>> new_factors;
            if (!this->beginRow(km, time))
                return new_factors;
            auto state = this->state();

            const unsigned int row_start = state->estimation_nodes.size() - state->spatial_dim;
            for (unsigned int i = row_start; i < state->estimation_nodes.size(); i++)
            {
                const std::shared_ptr<NodeType> &current_node = state->estimation_nodes.at(i);
                const unsigned int n = i - row_start; // spatial index

                // Time factor to the previous row, whose pose is the zero-error prediction.
                std::optional<Pose> temporal_reference;
                const auto previous_temporal_node = state->getPreviousTemporalNode(current_node);
                if (previous_temporal_node)
                {
                    const double dt = current_node->time - previous_temporal_node->time;
                    new_factors.push_back(std::make_shared<gtsam::BetweenFactor<Pose>>(
                        previous_temporal_node->poseKey(), current_node->poseKey(), Pose(),
                        gtsam::noiseModel::Gaussian::Covariance(dt * m_Q->Q2.at(n))));
                    temporal_reference = current_values.at<Pose>(previous_temporal_node->poseKey());
                }

                // Unary factor on the base node (the first row's only, with remove_unary),
                // spatial factor on every other node, each with its zero-error prediction.
                Pose reference;
                if (i == row_start)
                {
                    if (!m_options.remove_unary || !previous_temporal_node)
                        new_factors.push_back(std::make_shared<gtsam::PriorFactor<Pose>>(
                            current_node->poseKey(), m_options.T0, gtsam::noiseModel::Gaussian::Covariance(m_options.Q0)));
                    reference = m_options.T0;
                }
                else
                {
                    const std::shared_ptr<NodeType> &previous_spatial_node = state->estimation_nodes.at(i - 1);
                    const double ds = current_node->arclength - previous_spatial_node->arclength;
                    const Pose nominal_strain = gtsam::traits<Pose>::Expmap(ds * m_options.epsilon0);
                    new_factors.push_back(std::make_shared<gtsam::BetweenFactor<Pose>>(
                        previous_spatial_node->poseKey(), current_node->poseKey(), nominal_strain,
                        gtsam::noiseModel::Gaussian::Covariance(ds * m_Q->Q1.at(n - 1))));
                    reference = new_values.at<Pose>(previous_spatial_node->poseKey()) * nominal_strain;
                }

                const Pose initial = temporal_reference ? gtsam::interpolate<Pose>(*temporal_reference, reference, 0.5) : reference;
                current_node->setValues(new_values, ValuesType(initial));
                current_node->initializeVariables(new_values, current_values);
            }

            return new_factors;
        }

    private:
        Prior(std::shared_ptr<StateType> state, const Options &options)
            : Prior(state, std::make_shared<const CovarianceProfiles<Pose>>(options.Q1, options.Q2, stateArclengths(state), options.overrides),
                    options) {}

        Prior(std::shared_ptr<StateType> state, std::shared_ptr<const CovarianceProfiles<Pose>> profiles, const Options &options)
            : Base(std::move(state), InterpolatorType(profiles, options.epsilon0), options.fixed_noise_model, options.cache_noise_model, "WNOV::Prior"),
              m_Q(std::move(profiles)), m_options(options)
        {
            warnIfTangentNotX<Pose>(options.epsilon0, "WNOV::Prior");
        }

        std::shared_ptr<const CovarianceProfiles<Pose>> m_Q; // Q1 and Q2, shared with the interpolator
        Options m_options;
    };
} // namespace Spacetime::ContinuumRobots::WNOV

#endif // WNOVPRIOR_HPP

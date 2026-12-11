#ifndef WNOAQUASISTATICPRIOR_HPP
#define WNOAQUASISTATICPRIOR_HPP

#include <memory>
#include <tuple>
#include <vector>

#include <gtsam/base/Lie.h>
#include <gtsam/base/Testable.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/NoiseModelFactorN.h> // before WnoaFactor.h, which uses it without including it
#include <gtsam/nonlinear/WnoaFactor.h>

#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/continuum_robot_models/GridPriorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/StraightStrain.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/WNOAPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/WNOAQuasiStaticState.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/Interpolator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/Covariances.hpp>

namespace Spacetime::ContinuumRobots::WNOAQuasiStatic
{
    /**
     * @brief Parameters of the quasi-static prior: its boundary values, covariances and
     *        factor options. Loaded from the config's "prior" and "prior.wnoa" sections by
     *        Utilities::ConfigLoader::loadWNOAQuasiStaticPriorOptions. The covariances
     *        default to the WNOA prior's tuned ones (see internal::wnoaTunedCovariances):
     *        Q0's [pose, strain] block, and Q2.
     * @tparam Pose The pose Lie group (e.g. gtsam::Pose3).
     */
    template <typename Pose = gtsam::Pose3>
    struct PriorOptions
    {
        static constexpr int dim = gtsam::traits<Pose>::dimension;  ///< Pose tangent dimension.
        using MatrixN = Eigen::Matrix<double, dim, dim>;            ///< PSD block (Q2).
        using Matrix2N = Eigen::Matrix<double, 2 * dim, 2 * dim>;   ///< [pose, strain] block (Q0).

        /// Reference base-node values for the unary factors (pose T_ib; strain in GTSAM
        /// [rotational, translational] order), also the strain of the initial guess. The
        /// prior warns if its strain does not have the body x axis as its tangent axis (see
        /// ContinuumRobots::warnIfTangentNotX).
        NodeValues<Pose> base_start_point = NodeValues<Pose>();
        /// Unary factor covariance over [pose, strain]; only its two diagonal blocks are used.
        Matrix2N Q0 = std::get<0>(internal::wnoaTunedCovariances<Pose>()).template topLeftCorner<2 * dim, 2 * dim>();
        /// Arclength-axis (pose, strain) WNOA process PSD.
        MatrixN Q2 = std::get<2>(internal::wnoaTunedCovariances<Pose>());
        /// Per-segment values of Q2 replacing the nominal one above (see CovarianceOverrides);
        /// none by default. Its keys must be node arclengths.
        CovarianceOverrides<Pose> overrides = CovarianceOverrides<Pose>();

        /// Use each measurement's own noise model for its interpolation factor, without
        /// adding the interpolation's conditional covariance (see InterpolationFactor).
        bool fixed_noise_model = false;
        /// Let each interpolation factor's error() reuse the augmented noise model of its
        /// latest linearization instead of rebuilding it (see InterpolationFactor).
        bool cache_noise_model = true;
    };

    /**
     * @class Prior
     * @brief Quasi-static prior: the arclength dimension of the WNOA prior alone, i.e. the
     *        quasi-static GP prior of Lilge et al. (2022) that the spatio-temporal WNOA
     *        prior reduces to with K = 1 and no velocity.
     *
     * Every node row is an independent shape estimate, with gtsam's own factors (the same
     * ones as WNOA::Prior's FactorType::Experimental):
     *  - unary gtsam::PriorFactor<Pose> and gtsam::PriorFactor<TangentVector> on its base
     *    node's pose and strain, from the pose and strain blocks of Q0;
     *  - a gtsam::WnoaMotionFactor on (pose, strain) between arclength neighbours, with PSD Q2.
     * No factor connects two rows. Rows are meant to be placed at measurement times (see
     * EstimatorOptions::quasi_static); a query between two rows takes the nearer one (see
     * WNOAQuasiStatic::Interpolator).
     *
     * @tparam NodeT The node type (see WNOAQuasiStatic::NodeType): WNOAQuasiStatic::Node<Pose> (the default, for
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
        using MatrixN = Eigen::Matrix<double, dim, dim>;            ///< PSD block (Q2).
        using Matrix2N = Eigen::Matrix<double, 2 * dim, 2 * dim>;   ///< [pose, strain] block (Q0).

        using Options = PriorOptions<Pose>;                         ///< The prior's parameters.

        /**
         * @brief A prior over a robot of `length` [m] with `nodes` evenly spaced nodes; the
         *        prior builds and owns that grid state (see state()).
         * @param options See PriorOptions (default: the tuned covariances).
         * @throws std::invalid_argument if `nodes` < 2 or `length` <= 0, or for an override
         *         key that is not a node arclength (see ContinuumRobots::CovarianceProfile).
         */
        Prior(double length, unsigned int nodes, const Options &options = Options())
            : Prior(std::make_shared<StateType>(length, nodes), options) {}

        /**
         * @brief A prior over a robot with nodes at the given ascending `arclengths` [m] (the
         *        last one is its length); the prior builds and owns that grid state.
         * @param options See PriorOptions (default: the tuned covariances).
         * @throws std::invalid_argument if `arclengths` is empty or not strictly ascending,
         *         or for an override key that is not a node arclength.
         */
        explicit Prior(std::vector<double> arclengths, const Options &options = Options())
            : Prior(std::make_shared<StateType>(std::move(arclengths)), options) {}

        /// The options this prior was built with.
        const Options &options() const { return m_options; }

        /// Q2 resolved over the state's segments (see CovarianceOverrides).
        const CovarianceProfiles<Pose> &covarianceProfiles() const { return *m_Q; }

        /**
         * @brief Append a node row at `time` (see GridPriorBase::beginRow) and return its prior
         *        factors. The row is initialized as the zero-error shape: constant strain
         *        from the reference base node.
         * @return No factors if `time` is not after the last row.
         */
        std::vector<std::shared_ptr<gtsam::NonlinearFactor>> extendState(Types::KeyManager &km, double time, const gtsam::Values &current_values, gtsam::Values &new_values) override
        {
            (void)current_values; // rows are independent
            std::vector<std::shared_ptr<gtsam::NonlinearFactor>> new_factors;
            if (!this->beginRow(km, time))
                return new_factors;
            auto state = this->state();

            const unsigned int row_start = state->estimation_nodes.size() - state->spatial_dim;
            const std::shared_ptr<NodeType> &base_node = state->estimation_nodes.at(row_start);
            new_factors.push_back(std::make_shared<gtsam::PriorFactor<Pose>>(
                base_node->poseKey(), m_options.base_start_point.pose(),
                gtsam::noiseModel::Gaussian::Covariance(m_options.Q0.template topLeftCorner<dim, dim>())));
            new_factors.push_back(std::make_shared<gtsam::PriorFactor<TangentVector>>(
                base_node->strainKey(), m_options.base_start_point.epsilon(),
                gtsam::noiseModel::Gaussian::Covariance(m_options.Q0.template bottomRightCorner<dim, dim>())));
            base_node->setValues(new_values, m_options.base_start_point);
            base_node->initializeVariables(new_values, current_values);

            for (unsigned int i = row_start + 1; i < state->estimation_nodes.size(); i++)
            {
                const std::shared_ptr<NodeType> &previous_node = state->estimation_nodes.at(i - 1);
                const std::shared_ptr<NodeType> &current_node = state->estimation_nodes.at(i);
                const double ds = current_node->arclength - previous_node->arclength;
                new_factors.push_back(std::make_shared<gtsam::WnoaMotionFactor<Pose>>(
                    previous_node->poseKey(), previous_node->strainKey(),
                    current_node->poseKey(), current_node->strainKey(),
                    ds, m_Q->Q2.at(i - row_start - 1).diagonal())); // the segment [s_{n-1}, s_n]

                const ValuesType previous = previous_node->getValues(new_values);
                const ValuesType initial(previous.pose() * gtsam::traits<Pose>::Expmap(ds * previous.epsilon()), previous.epsilon());
                current_node->setValues(new_values, initial);
                current_node->initializeVariables(new_values, current_values);
            }

            return new_factors;
        }

    private:
        Prior(std::shared_ptr<StateType> state, const Options &options)
            : Prior(state, std::make_shared<const CovarianceProfiles<Pose>>(options.Q2, stateArclengths(state), options.overrides), options) {}

        Prior(std::shared_ptr<StateType> state, std::shared_ptr<const CovarianceProfiles<Pose>> profiles, const Options &options)
            : Base(std::move(state), InterpolatorType(profiles), options.fixed_noise_model, options.cache_noise_model, "WNOAQuasiStatic::Prior"),
              m_Q(std::move(profiles)), m_options(options)
        {
            warnIfTangentNotX<Pose>(options.base_start_point.epsilon(), "WNOAQuasiStatic::Prior");
        }

        std::shared_ptr<const CovarianceProfiles<Pose>> m_Q; // Q2, shared with the interpolator
        Options m_options;
    };
} // namespace Spacetime::ContinuumRobots::WNOAQuasiStatic

#endif // WNOAQUASISTATICPRIOR_HPP

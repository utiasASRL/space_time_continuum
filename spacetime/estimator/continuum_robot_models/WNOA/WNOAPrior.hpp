#ifndef WNOAPRIOR_HPP
#define WNOAPRIOR_HPP

#include <vector>
#include <concepts>
#include <array>
#include <cmath>
#include <memory>
#include <tuple>
#include <stdexcept>
#include <iterator>
#include <cassert>

#include <gtsam/base/Lie.h>
#include <gtsam/base/Testable.h>
#include <gtsam/base/VectorSpace.h>
#include <gtsam/inference/Factor.h>
#include <gtsam/nonlinear/CustomFactor.h>

#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/WNOAState.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/BinarySpaceFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/BinaryTimeFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/UnaryFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/experimental/BinarySpaceFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/experimental/BinaryTimeFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/experimental/UnaryFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/functions.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/Interpolator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/Covariances.hpp>
#include <spacetime/estimator/continuum_robot_models/InterpolationFactor.hpp>
#include <spacetime/estimator/continuum_robot_models/GridPriorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/StraightStrain.hpp>

namespace Spacetime::ContinuumRobots::WNOA
{
    /** @brief Which GP prior factors connect neighbouring nodes. */
    enum class FactorType
    {
        /// BinaryTimeFactor / BinarySpaceFactor / UnaryFactor: the GP defined on the group, as in
        /// the TRO paper (space factor of Eq. (20)).
        WNOA,
        /// The same group factors with the legacy code's ad(eps)*varpi strain-velocity coupling
        /// in the space factor (the form behind the TRO paper's published results).
        Legacy,
        /// Experimental::BinaryTimeFactor / BinarySpaceFactor / UnaryFactor (gtsam::WnoaMotionFactor,
        /// BetweenFactor and PriorFactor): the GP defined on the Lie algebra.
        Experimental
    };

    /**
     * @brief Parameters of the WNOA prior: its boundary values, covariances and factor
     *        options. Loaded from the config's "prior" and "prior.wnoa" sections by
     *        Utilities::ConfigLoader::loadWNOAPriorOptions. The covariances default to the
     *        tuned values (see internal::wnoaTunedCovariances).
     * @tparam Pose The pose Lie group (e.g. gtsam::Pose3).
     */
    template <typename Pose = gtsam::Pose3>
    struct PriorOptions
    {
        static constexpr int dim = gtsam::traits<Pose>::dimension;   ///< Pose tangent dimension.
        using MatrixN = Eigen::Matrix<double, dim, dim>;             ///< PSD block (Q1..Q4).
        using Matrix3N = Eigen::Matrix<double, 3 * dim, 3 * dim>;    ///< Whole-node block (Q0).

        /// Reference base-node values for the unary factor (pose T_ib; strain and velocity
        /// in GTSAM [rotational, translational] order). The prior warns if its strain does
        /// not have the body x axis as its tangent axis (see ContinuumRobots::warnIfTangentNotX).
        NodeValues<Pose> base_start_point = NodeValues<Pose>();
        /// Unary factor covariance over [pose, strain, velocity]; FactorType::Experimental
        /// uses only its three diagonal blocks.
        Matrix3N Q0 = std::get<0>(internal::wnoaTunedCovariances<Pose>());
        MatrixN Q1 = std::get<1>(internal::wnoaTunedCovariances<Pose>()); ///< Time-axis (pose, velocity) WNOA process PSD.
        MatrixN Q2 = std::get<2>(internal::wnoaTunedCovariances<Pose>()); ///< Arclength-axis (pose, strain) WNOA process PSD.
        MatrixN Q3 = std::get<3>(internal::wnoaTunedCovariances<Pose>()); ///< Strain random-walk-in-time PSD.
        MatrixN Q4 = std::get<4>(internal::wnoaTunedCovariances<Pose>()); ///< Velocity random-walk-in-arclength PSD.
        /// Per-arclength values of Q1..Q4 replacing the nominal ones above (see
        /// CovarianceOverrides); none by default. Its keys must be node arclengths.
        CovarianceOverrides<Pose> overrides = CovarianceOverrides<Pose>();

        /// Which GP prior factors connect neighbouring nodes.
        FactorType factor_type = FactorType::WNOA;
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
     * @brief White-noise-on-acceleration prior on the space-time grid: in time the pose
     *        integrates the velocity and the strain is a random walk; in arclength the pose
     *        integrates the strain and the velocity is a random walk (see Functions).
     *
     * Each new row gets time factors to the previous row, a unary factor on its base node
     * (first row only with PriorOptions::remove_unary), and space factors along the row, of
     * the kind selected by PriorOptions::factor_type. Q1..Q4 are assumed diagonal:
     * FactorType::Experimental passes only Q1's and Q2's diagonals to gtsam::WnoaMotionFactor, and
     * the WNOA / Legacy factors and the Interpolator invert all four as diagonal.
     *
     * Q1..Q4 may vary along the robot (see CovarianceOverrides, set as PriorOptions::overrides):
     * the time factors at node n use node n's Q1/Q3, the space factors between nodes n and
     * n+1 use segment n's Q2/Q4, and measurement interpolation in the cell [s_n, s_{n+1}]
     * uses both of these.
     *
     * @tparam NodeT The node type (see WNOA::NodeType): WNOA::Node<Pose> (the default, for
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

        // Check that Pose type is a testable Lie group
        GTSAM_CONCEPT_ASSERT(gtsam::IsTestable<Pose>);
        // We currently support vector spaces and Lie groups
        static_assert(std::is_same_v<typename gtsam::traits<Pose>::structure_category,
                                     gtsam::lie_group_tag> ||
                          std::is_same_v<typename gtsam::traits<Pose>::structure_category,
                                         gtsam::vector_space_tag>,
                      "Pose type must be either a Lie group or vector space");

        GTSAM_CONCEPT_ASSERT(gtsam::IsLieGroup<Pose>);

        static constexpr int dim = gtsam::traits<Pose>::dimension; ///< Pose tangent dimension.
        static constexpr int node_dim = NodeType::dim;              ///< Node tangent dimension (3 * dim).

        using MatrixN = Eigen::Matrix<double, dim, dim>;            ///< PSD block (Q1..Q4).
        using Matrix3N = Eigen::Matrix<double, 3 * dim, 3 * dim>;   ///< Whole-node block (Q0).
        using MatrixNode = Eigen::Matrix<double, node_dim, node_dim>;
        using VectorNode = Eigen::Matrix<double, node_dim, 1>;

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

    private:
        Prior(std::shared_ptr<StateType> state, const Options &options)
            : Prior(state, std::make_shared<const CovarianceProfiles<Pose>>(options.Q1, options.Q2, options.Q3, options.Q4,
                                                                            stateArclengths(state), options.overrides),
                    options) {}

        Prior(std::shared_ptr<StateType> state, std::shared_ptr<const CovarianceProfiles<Pose>> profiles, const Options &options)
            : Base(std::move(state), InterpolatorType(profiles), options.fixed_noise_model, options.cache_noise_model, "WNOA::Prior"),
              m_Q(std::move(profiles)), m_options(options)
        {
            warnIfTangentNotX<Pose>(options.base_start_point.epsilon(), "WNOA::Prior");
        }

    public:

        /// The options this prior was built with.
        const Options &options() const { return m_options; }

        /// Q1..Q4 resolved over the state's nodes and segments (see CovarianceOverrides).
        const CovarianceProfiles<Pose> &covarianceProfiles() const { return *m_Q; }

        /// The prior factors a hook returns (see unaryFactors, timeFactors, spaceFactors, nodeFactors).
        using Factors = std::vector<std::shared_ptr<gtsam::NonlinearFactor>>;

        /**
         * @brief Append a node row at `time` (see GridPriorBase::beginRow) and return its prior
         *        factors, which the hooks below build: for each new node, timeFactors to the
         *        previous row, unaryFactors on the base node (every row's, or the first row's
         *        only with PriorOptions::remove_unary), spaceFactors to the previous node of the
         *        row, and nodeFactors. Initial values average the zero-error predictions from
         *        the previous row and from the unary reference / previous spatial node, whatever
         *        the hooks return.
         * @return No factors if `time` is not after the last row.
         * @throws std::runtime_error if the state holds a node that is not a NodeT.
         */
        Factors extendState(Types::KeyManager &km, double time, const gtsam::Values &current_values, gtsam::Values &new_values) override
        {
            Factors new_factors;
            if (!this->beginRow(km, time))
                return new_factors;
            auto state = this->state();

            // Add relevant factors for new nodes
            const unsigned int row_start = state->estimation_nodes.size() - state->spatial_dim;
            for (unsigned int i = row_start; i < state->estimation_nodes.size(); i++)
            {
                const unsigned int n = i - row_start; // spatial index
                auto current_node = std::dynamic_pointer_cast<NodeType>(state->estimation_nodes.at(i));
                if (!current_node)
                    throw std::runtime_error("WNOA::Prior::extendState expected a WNOA node in the state.");

                typename NodeType::ValuesType temporal_reference_values;
                typename NodeType::ValuesType spatial_reference_values;

                // Time factors if there is a previous temporal node to connect to
                std::shared_ptr<NodeType> previous_temporal_node = state->getPreviousTemporalNode(current_node);
                if (previous_temporal_node != nullptr)
                {
                    appendFactors(new_factors, timeFactors(previous_temporal_node, current_node, n));
                    const double dt = current_node->time - previous_temporal_node->time;
                    typename NodeType::ValuesType previous_temporal_values = previous_temporal_node->getValues(current_values);
                    temporal_reference_values = BinaryTimeFactor::Factor<Pose>::getZeroErrorNode(previous_temporal_values, dt);
                }

                if (n == 0)
                {
                    // Boundary (unary) factors on the base node of every row, or of the first
                    // row only with remove_unary
                    if (!m_options.remove_unary || previous_temporal_node == nullptr)
                        appendFactors(new_factors, unaryFactors(current_node));

                    typename NodeType::ValuesType initial_values = (previous_temporal_node != nullptr)
                                                                       ? Functions<Pose>::average(temporal_reference_values, m_options.base_start_point)
                                                                       : m_options.base_start_point;
                    current_node->setValues(new_values, initial_values);
                }
                else
                {
                    // Space factors to the previous node of the row
                    auto previous_spatial_node = std::dynamic_pointer_cast<NodeType>(state->estimation_nodes.at(i - 1));
                    if (!previous_spatial_node)
                        throw std::runtime_error("WNOA::Prior::extendState expected a WNOA node in the state.");
                    appendFactors(new_factors, spaceFactors(previous_spatial_node, current_node, n - 1));

                    const double ds = current_node->arclength - previous_spatial_node->arclength;
                    typename NodeType::ValuesType previous_spatial_values = previous_spatial_node->getValues(new_values);
                    // FactorType::Experimental keeps the coupled guess it has always used.
                    spatial_reference_values = BinarySpaceFactor::Factor<Pose>::getZeroErrorNode(previous_spatial_values, ds, m_options.factor_type != FactorType::WNOA);

                    if (previous_temporal_node != nullptr)
                        current_node->setValues(new_values, Functions<Pose>::average(temporal_reference_values, spatial_reference_values));
                    else
                        current_node->setValues(new_values, spatial_reference_values);
                }
                current_node->initializeVariables(new_values, current_values);
                appendFactors(new_factors, nodeFactors(current_node, previous_temporal_node, n));
            }

            return new_factors;
        }

        /**
         * @name Factor hooks
         * What extendState adds for each new node. Override one in a derived prior (in C++ or
         * Python) to change the prior's factors, e.g. to replace the WNOA space factors or to add
         * priors on a custom node's variables; call this class's to keep its factors. The hooks
         * only build factors: extendState sets every node's initial guess itself, so the
         * variables they constrain already exist (in the new or current values).
         * @{
         */

        /**
         * @brief The unary (boundary) factors on a row's base node: pulling its pose, strain and
         *        velocity towards PriorOptions::base_start_point with covariance Q0.
         * @param base The row's base node (arclength 0).
         */
        virtual Factors unaryFactors(const std::shared_ptr<NodeType> &base) const
        {
            if (m_options.factor_type == FactorType::Experimental)
                return Experimental::UnaryFactor::createFactors<Pose>(base, m_options.base_start_point, m_options.Q0);
            return {UnaryFactor::createFactor<Pose>(base, m_options.base_start_point, m_options.Q0)};
        }

        /**
         * @brief The time factors between a node and the same node of the previous row: the
         *        pose integrates the velocity, the strain is a random walk (Q1, Q3 of node n).
         * @param previous The node at the same arclength in the previous row.
         * @param node The new node.
         * @param n The nodes' spatial index along the row (0 at the base).
         */
        virtual Factors timeFactors(const std::shared_ptr<NodeType> &previous, const std::shared_ptr<NodeType> &node, unsigned int n) const
        {
            const MatrixN &Q1 = m_Q->Q1.at(n);
            const MatrixN &Q3 = m_Q->Q3.at(n);
            if (m_options.factor_type == FactorType::Experimental)
                return Experimental::BinaryTimeFactor::createFactors<Pose>(previous, node, Q1, Q3);
            return {BinaryTimeFactor::createFactor<Pose>(previous, node, Q1, Q3)};
        }

        /**
         * @brief The space factors between consecutive nodes of a row: the pose integrates the
         *        strain, the velocity is a random walk (Q2, Q4 of segment `segment`).
         * @param previous The row's node before `node` (lower arclength).
         * @param node The new node.
         * @param segment The segment's index: `previous`'s spatial index.
         */
        virtual Factors spaceFactors(const std::shared_ptr<NodeType> &previous, const std::shared_ptr<NodeType> &node, unsigned int segment) const
        {
            const MatrixN &Q2 = m_Q->Q2.at(segment); // the segment [s_segment, s_segment+1]
            const MatrixN &Q4 = m_Q->Q4.at(segment);
            if (m_options.factor_type == FactorType::Experimental)
                return Experimental::BinarySpaceFactor::createFactors<Pose>(previous, node, Q2, Q4);
            return {BinarySpaceFactor::createFactor<Pose>(previous, node, Q2, Q4, m_options.factor_type == FactorType::Legacy)};
        }

        /**
         * @brief More factors for each new node, after its initial guess is set
         *        (Types::Node::initializeVariables): none by default. E.g. a node with extra
         *        variables (a bias) gives them priors here, so they stay observable.
         * @param node The new node.
         * @param previous The node at the same arclength in the previous row, or null in the first row.
         * @param n The node's spatial index along the row (0 at the base).
         */
        virtual Factors nodeFactors(const std::shared_ptr<NodeType> &node, const std::shared_ptr<NodeType> &previous, unsigned int n) const
        {
            (void)node;
            (void)previous;
            (void)n;
            return {};
        }
        /// @}

    private:
        static void appendFactors(Factors &factors, Factors &&more)
        {
            factors.insert(factors.end(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end()));
        }

        std::shared_ptr<const CovarianceProfiles<Pose>> m_Q; // Q1..Q4, shared with the interpolator
        Options m_options;
    };
} // namespace Spacetime::ContinuumRobots::WNOA

#endif // WNOAPRIOR_HPP

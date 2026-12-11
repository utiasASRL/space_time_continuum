#ifndef WNOAQUASISTATIC_INTERPOLATOR_HPP
#define WNOAQUASISTATIC_INTERPOLATOR_HPP

#include <memory>
#include <optional>
#include <stdexcept>

#include <Eigen/Dense>
#include <gtsam/base/Lie.h>
#include <gtsam/base/Testable.h>

#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/GridInterpolator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/Interpolator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/WNOAQuasiStaticState.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/InterpolatedKeys.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/Covariances.hpp>

namespace Spacetime::ContinuumRobots::WNOAQuasiStatic
{
    /**
     * @brief The node-value-independent part of resolving a query along one quasi-static
     *        axis (see ContinuumRobots::GridInterpolator's AxisPlanT).
     *
     * Arclength keeps the offsets for the WNOA interpolation; time only records which of
     * the two bordering rows is nearer.
     */
    struct AxisPlan
    {
        bool space = false;      ///< Whether this is the arclength axis.
        double delta_i = 0.0;    ///< Arclength: the query's offset past the left node.
        double delta = 0.0;      ///< Arclength: the right node's offset (0 when extrapolating).
        bool take_right = false; ///< Time: the right row is the nearer one.
        std::optional<double> cell_arclength; ///< Arclength: the cell whose Q2 applies (nullopt: the nominal one).
    };

    /**
     * @class Interpolator
     * @brief Quasi-static interpolator: WNOA in arclength, nearest-row in time.
     *
     * Arclength: the (pose, strain) WNOA interpolation of WNOA::Interpolator, which this
     * class delegates to with a zero velocity. Along arclength, WNOA's pose and strain
     * never depend on the velocity (Phi_s, Q_s and the chart are block-triangular with the
     * velocity last), so the top-left 2*dim x 2*dim blocks (12 x 12 for Pose3) of its
     * mean, Jacobian and conditional covariance are exactly the quasi-static ones.
     *
     * Time: the quasi-static prior has no motion model, so a query between two rows
     * resolves to the nearer row (the left one on a tie), and past the last row to that
     * row. Either adds no conditional covariance: the snapped node's posterior is the
     * row's own.
     *
     * @tparam NodeT The node type (see WNOAQuasiStatic::NodeType; WNOAQuasiStatic::Node<gtsam::Pose3> by default).
     */
    template <NodeType NodeT = Node<gtsam::Pose3>>
    class Interpolator : public GridInterpolator<Interpolator<NodeT>, NodeT, WNOAQuasiStatic::InterpolatedKeys<PoseOf<NodeT>>, AxisPlan>
    {
    public:
        using Pose = PoseOf<NodeT>; ///< The pose Lie group (e.g. gtsam::Pose3).

    private:
        using Base = GridInterpolator<Interpolator<NodeT>, NodeT, WNOAQuasiStatic::InterpolatedKeys<Pose>, AxisPlan>;
        using WNOAInterpolator = WNOA::Interpolator<WNOA::Node<Pose>>;
        using WNOAValues = WNOA::NodeValues<Pose>;

        GTSAM_CONCEPT_ASSERT(gtsam::IsTestable<Pose>);
        GTSAM_CONCEPT_ASSERT(gtsam::IsLieGroup<Pose>);

    public:
        using NodeType = NodeT;                            ///< Quasi-static grid node.
        using ValuesType = typename NodeType::ValuesType; ///< Quasi-static node values (pose, strain).
        /// Interpolated-key layout, exposed for ContinuumRobots::InterpolationFactor (see Types::InterpolatedKeyMap).
        using InterpolatedKeys = WNOAQuasiStatic::InterpolatedKeys<Pose>;

        static constexpr int dim = gtsam::traits<Pose>::dimension; ///< Pose tangent dimension.
        static constexpr int node_dim = NodeType::dim;              ///< Node tangent dimension (2 * dim).

        using MatrixN = Eigen::Matrix<double, dim, dim>;
        using MatrixNode = typename Base::MatrixNode;
        using AxisJacobian = typename Base::AxisJacobian;

        /// @param Q2 Arclength-axis (pose, strain) WNOA process PSD (the prior's Q2).
        explicit Interpolator(const MatrixN &Q2)
            : Interpolator(std::make_shared<const CovarianceProfiles<Pose>>(Q2)) {}

        /**
         * @param profiles The prior's Q2 resolved over its segments (see
         *        WNOAQuasiStatic::CovarianceOverrides): a query in the cell [s_n, s_{n+1}]
         *        uses segment n's Q2.
         * @throws std::invalid_argument for a null `profiles`.
         */
        explicit Interpolator(std::shared_ptr<const CovarianceProfiles<Pose>> profiles)
            : m_profiles(requireProfiles(std::move(profiles))),
              m_wnoa(std::make_shared<const WNOA::CovarianceProfiles<Pose>>(
                  typename WNOA::CovarianceProfiles<Pose>::Profile(MatrixN::Identity(), CovarianceAxis::Time), m_profiles->Q2,
                  typename WNOA::CovarianceProfiles<Pose>::Profile(MatrixN::Identity(), CovarianceAxis::Time),
                  typename WNOA::CovarianceProfiles<Pose>::Profile(MatrixN::Identity(), CovarianceAxis::Space))) {}

        /// The Q2 this interpolator uses.
        const CovarianceProfiles<Pose> &covarianceProfiles() const { return *m_profiles; }

    private:
        friend Base;
        using WNOAMatrixNode = typename WNOAInterpolator::MatrixNode;

        /// GridInterpolator hook: arclength keeps the offsets; time picks the nearer row.
        AxisPlan planInterpolate(bool space, double delta_i, double delta, std::optional<double> cell_arclength) const
        {
            AxisPlan plan;
            plan.space = space;
            if (space)
            {
                plan.delta_i = delta_i;
                plan.delta = delta;
                plan.cell_arclength = cell_arclength;
            }
            else
                plan.take_right = delta_i > 0.5 * delta;
            return plan;
        }

        /// GridInterpolator hook: arclength extrapolates along the strain; time holds the anchor row.
        AxisPlan planExtrapolate(bool space, double delta_i, std::optional<double> cell_arclength) const
        {
            AxisPlan plan;
            plan.space = space;
            if (space)
            {
                plan.delta_i = delta_i;
                plan.cell_arclength = cell_arclength;
            }
            return plan;
        }

        static std::shared_ptr<const CovarianceProfiles<Pose>> requireProfiles(std::shared_ptr<const CovarianceProfiles<Pose>> profiles)
        {
            if (!profiles)
                throw std::invalid_argument("WNOAQuasiStatic::Interpolator: null covariance profiles.");
            return profiles;
        }

        /// GridInterpolator hook: WNOA interpolation in arclength, nearest row in time.
        ValuesType resolveInterpolate(
            const AxisPlan &plan,
            const ValuesType &n0, const ValuesType &n1,
            AxisJacobian *jac,
            MatrixNode *cov) const
        {
            if (!plan.space) // time: snap
            {
                if (jac)
                {
                    jac->setZero();
                    if (plan.take_right)
                        jac->template rightCols<node_dim>().setIdentity();
                    else
                        jac->template leftCols<node_dim>().setIdentity();
                }
                if (cov)
                    cov->setZero();
                return plan.take_right ? n1 : n0;
            }

            gtsam::Matrix wnoa_jac;
            WNOAMatrixNode wnoa_cov;
            const WNOAValues result = m_wnoa.interpolateSpace(
                0.0, plan.delta, plan.delta_i, toWNOA(n0), toWNOA(n1), jac ? &wnoa_jac : nullptr, cov ? &wnoa_cov : nullptr,
                plan.cell_arclength);
            if (jac)
                *jac << wnoa_jac.block(0, 0, node_dim, node_dim), wnoa_jac.block(0, WNOAInterpolator::node_dim, node_dim, node_dim);
            if (cov)
                *cov = wnoa_cov.template topLeftCorner<node_dim, node_dim>();
            return fromWNOA(result);
        }

        /// GridInterpolator hook: WNOA extrapolation in arclength, the anchor row held in time.
        ValuesType resolveExtrapolate(
            const AxisPlan &plan, const ValuesType &n0,
            AxisJacobian *jac,
            MatrixNode *cov) const
        {
            if (!plan.space) // time: hold
            {
                if (jac)
                {
                    jac->setZero();
                    jac->template leftCols<node_dim>().setIdentity();
                }
                if (cov)
                    cov->setZero();
                return n0;
            }

            gtsam::Matrix wnoa_jac;
            WNOAMatrixNode wnoa_cov;
            const WNOAValues result = m_wnoa.extrapolateSpace(
                0.0, plan.delta_i, toWNOA(n0), jac ? &wnoa_jac : nullptr, cov ? &wnoa_cov : nullptr, plan.cell_arclength);
            if (jac)
                *jac << wnoa_jac.block(0, 0, node_dim, node_dim), MatrixNode::Zero();
            if (cov)
                *cov = wnoa_cov.template topLeftCorner<node_dim, node_dim>();
            return fromWNOA(result);
        }

        /// The same pose and strain as a WNOA node, with a zero velocity.
        static WNOAValues toWNOA(const ValuesType &v)
        {
            WNOAValues out;
            out.pose(v.pose());
            out.epsilon(v.epsilon());
            return out;
        }

        /// The pose and strain of a WNOA node, dropping its velocity.
        static ValuesType fromWNOA(const WNOAValues &v) { return ValuesType(v.pose(), v.epsilon()); }

        std::shared_ptr<const CovarianceProfiles<Pose>> m_profiles; // shared, immutable
        WNOAInterpolator m_wnoa; // its Q1, Q3 and Q4 never enter the arclength pose/strain blocks
    };
} // namespace Spacetime::ContinuumRobots::WNOAQuasiStatic

#endif // WNOAQUASISTATIC_INTERPOLATOR_HPP

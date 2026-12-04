/**
 * @file ContinuumRobotModels.hpp
 * @brief Short names for the continuum robot models (the priors that build and own a robot's
 *        grid state): ContinuumRobots::WNOAModel, WNOVModel and WNOAQuasiStaticModel, each the
 *        prior of its namespace, e.g. WNOAModel<> is WNOA::Prior<> and WNOAModel<CustomNode>
 *        is WNOA::Prior<CustomNode> (a node derived from WNOA::Node, see WNOA::NodeType).
 */

#ifndef SPACETIME_CONTINUUMROBOTMODELS_HPP
#define SPACETIME_CONTINUUMROBOTMODELS_HPP

#include <gtsam/geometry/Pose3.h>

#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV.hpp>

namespace Spacetime::ContinuumRobots
{
    /// The white-noise-on-acceleration robot, WNOA::Prior. @tparam N Its node type (see WNOA::NodeType).
    template <WNOA::NodeType N = WNOA::Node<gtsam::Pose3>>
    using WNOAModel = WNOA::Prior<N>;

    /// The white-noise-on-velocity robot, WNOV::Prior. @tparam N Its node type (see WNOV::NodeType).
    template <WNOV::NodeType N = WNOV::Node<gtsam::Pose3>>
    using WNOVModel = WNOV::Prior<N>;

    /// The quasi-static robot (WNOA in arclength only), WNOAQuasiStatic::Prior. @tparam N Its node type (see WNOAQuasiStatic::NodeType).
    template <WNOAQuasiStatic::NodeType N = WNOAQuasiStatic::Node<gtsam::Pose3>>
    using WNOAQuasiStaticModel = WNOAQuasiStatic::Prior<N>;
} // namespace Spacetime::ContinuumRobots

#endif // SPACETIME_CONTINUUMROBOTMODELS_HPP

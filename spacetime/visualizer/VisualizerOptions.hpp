/**
 * @file VisualizerOptions.hpp
 * @brief Backend-agnostic visualizer options.
 * @author Spencer Teetaert
 */

#ifndef VISUALIZEROPTIONS_HPP
#define VISUALIZEROPTIONS_HPP

#include <optional>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

namespace Spacetime::Visualization
{
    /**
     * @brief A square ground plane, drawn only where a program adds one (e.g.
     *        Default::GroundPlane, or visualizer.ground_plane in a config, see
     *        Utilities::ConfigLoader::loadGroundPlaneOptions).
     */
    struct GroundPlaneOptions
    {
        Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();    ///< Plane normal (world frame); need not be unit length, but must be nonzero.
        Eigen::Vector3d position = Eigen::Vector3d::Zero();   ///< Centre of the plane [m].
        double size = 1.0;                                    ///< Side length of the square [m]; must be positive.
    };

    /**
     * @brief How an STL mesh is drawn, whether attached to a robot (Default::ContinuumRobot::addSTL)
     *        or placed in the scene on its own (Default::SceneMesh). The mesh is scaled in its own
     *        frame, then placed by `offset`: the mesh is drawn at `T * offset * Scale(scale)`, where
     *        T is the robot's frame at the mesh's arclength, or the world frame for a scene mesh.
     */
    struct MeshOptions
    {
        double scale = 1.0;                   ///< Uniform scale of the mesh in its own frame (e.g. 0.001 for a mesh in millimetres); positive.
        gtsam::Pose3 offset;                  ///< Where the mesh's frame sits: relative to the robot's frame at its arclength (point_T_mesh), or in the world (world_T_mesh) for a scene mesh.
        std::optional<Eigen::Vector3d> color; ///< RGB, each in [0, 1]; unset: VTK's default (white), shaded like the backbones.
        double opacity = 1.0;                 ///< In (0, 1]: 1 is opaque.
    };

    /// Runtime options shared by every visualizer backend. Backends ignore the fields that don't apply to them.
    struct VisualizerOptions
    {
        /// A camera viewpoint (world frame). The first configured camera is the interactive view; the rest are only used for extra recorded screenshots.
        /// The defaults are the view used without a configured camera: from the front (-y), slightly to the side and above, at a robot of about half a metre standing at the origin.
        struct CameraOptions
        {
            Eigen::Vector3d position = Eigen::Vector3d(0.1, -1, 0.3);  ///< Camera position [m].
            Eigen::Vector3d focal_point = Eigen::Vector3d(0, 0, 0.1); ///< Point looked at [m].
            Eigen::Vector3d view_up = Eigen::Vector3d(0, 0, 1);     ///< Up direction.
        };
        /// Configured viewpoints. If empty, the default backend starts from CameraOptions' default viewpoint, and its
        /// camera reset (R) and the video renderer look from that direction, backed off to fit the scene.
        std::vector<CameraOptions> cameras;

        /// How the robot views are drawn. Programs copy these onto each robot view (e.g. Default::ContinuumRobot::radius).
        struct RobotOptions
        {
            /// Backbone tube radius [m]; also scales the node frames.
            double radius = 0.01;
            /// Extra backbone points drawn between each pair of adjacent nodes at startup ([ / ] adjust it at runtime);
            /// at most Default::ContinuumRobot::kMaxSpatialInterpolationPoints (10).
            unsigned int spatial_interpolation_points = 3;
        };
        RobotOptions robot; ///< See RobotOptions.

        bool show_world_frame = true;        ///< Draw the world coordinate frame.
        bool show_diagnostics_label = false; ///< Show the diagnostics overlay at startup.
        bool show_timeline_widget = false;   ///< Show the timeline (scrubber) at startup.

        /// Seconds since a non-static Visualizable's last data before it's hidden entirely; static objects are always shown.
        double stale_timeout = 0.2;

        // The run's period, real-time mode and estimator window are not options: a session
        // gives them to its viewer (Interface::RunInfo, see Interface::ViewerBase::setRunInfo).
    };
} // namespace Spacetime::Visualization

#endif // VISUALIZEROPTIONS_HPP

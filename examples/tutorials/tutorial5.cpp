/**
 * @file tutorial5.cpp
 * @brief Tutorial 5: customizing the visualizer.
 *
 * Spacetime::Visualizer(estimator) draws the estimator's models by itself: robots, end effectors,
 * joints and pose sensors, plus the estimator's timing bar. This tutorial adds the rest:
 *   - VisualizerOptions: cameras, the robots' look, what is shown at startup;
 *   - a mesh (STL) attached to a robot, here a tool at its tip;
 *   - a mesh fixed in the scene, here an obstacle, and a ground plane;
 *   - a plot panel of the robot's state;
 *   - messages shown in the window;
 *   - the keys, screenshots and videos;
 *   - rendering a video without a window (Spacetime::Renderer).
 *
 * Views are added in a build function, which the visualizer runs on its own (GUI) thread when
 * the session opens it, after it has drawn the estimator's models: there, Default::robotView
 * finds the view of a robot to attach to.
 *
 * Usage: tutorial5 [--headless] [--video <file.mp4>] [--assets <dir>]
 *    --headless  Estimate only, without a window.
 *    --video     Render the run to an mp4 instead of opening a window (needs ffmpeg).
 *    --assets    Where tool_tip.stl and obstacle.stl are (default: the repository's assets/examples).
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;
namespace Vis = Spacetime::Visualization;

constexpr double kLength = 0.3;  // [m]
constexpr double kEndTime = 4.0; // [s]

int main(int argc, char *argv[])
{
    bool headless = false;
    std::string video, assets = SPACETIME_EXAMPLE_ASSETS; // set by examples/CMakeLists.txt
    for (int i = 1; i < argc; i++)
    {
        if (std::strcmp(argv[i], "--headless") == 0)
            headless = true;
        else if (std::strcmp(argv[i], "--video") == 0 && i + 1 < argc)
            video = argv[++i];
        else if (std::strcmp(argv[i], "--assets") == 0 && i + 1 < argc)
            assets = argv[++i];
    }

    // The robot of tutorial 1, its tip measured as it bends one way, then the other.
    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, 6, prior_options);
    prior->state()->lock("pose", 0.0);
    auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
    for (int k = 0; k * 0.05 <= kEndTime + 1e-9; k++)
    {
        const double t = k * 0.05;
        const gtsam::Vector6 strain = (gtsam::Vector6() << 0, 3.0 * std::sin(2 * M_PI * t / kEndTime), 1.0 * std::sin(M_PI * t / kEndTime), 1, 0, 0).finished();
        sensor->addMeasurement(kLength, t, (upright * gtsam::Pose3::Expmap(kLength * strain)).matrix());
    }

    Spacetime::EstimatorOptions estimator_options;
    estimator_options.compute_covariance = true; // then the covariance ellipsoids are drawn (C hides them)
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);

    // ---------------------------------------------------------------------------------------
    // Options (tutorial 4 lists them all).
    // ---------------------------------------------------------------------------------------
    Spacetime::VisualizerOptions options;
    Spacetime::VisualizerOptions::CameraOptions camera;
    camera.position = Eigen::Vector3d(0.6, -0.85, 0.45);
    camera.focal_point = Eigen::Vector3d(0.1, 0, 0.1);
    options.cameras = {camera};
    options.robot.radius = 0.006;
    options.show_timeline_widget = true;

    // ---------------------------------------------------------------------------------------
    // The build function: what to add to the scene, run once on the visualizer's thread.
    // ---------------------------------------------------------------------------------------
    const auto build = [&](Vis::Default::Scene &scene)
    {
        // A mesh attached to the robot at an arclength, moving with it: the tool at the tip.
        // MeshOptions: `scale` first (e.g. 0.001 for a mesh in millimetres), then `offset`, the
        // mesh in the robot's frame there (T_point_mesh; the robot's x axis is its backbone),
        // then its colour (RGB in [0, 1]; unset: the default material) and opacity.
        Vis::MeshOptions tool;
        tool.color = Eigen::Vector3d(0.85, 0.55, 0.1);
        Vis::Default::robotView(scene, *prior)->addSTL(assets + "/tool_tip.stl", kLength, tool);

        // A mesh fixed in the world, independent of any robot: an obstacle. Its offset is its pose
        // in the world (T_world_mesh). G shows and hides every mesh.
        Vis::MeshOptions obstacle;
        obstacle.offset = gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(0.3, 0.15, 0.0));
        obstacle.color = Eigen::Vector3d(0.3, 0.45, 0.8);
        obstacle.opacity = 0.6;
        scene.addVisualizable(std::make_shared<Vis::Default::SceneMesh>(assets + "/obstacle.stl", obstacle));

        // A ground plane: a square of `size` metres at `position`, facing `normal` (P toggles it).
        Vis::GroundPlaneOptions ground;
        ground.size = 1.0;
        scene.addVisualizable(std::make_shared<Vis::Default::GroundPlane>(ground));

        // A plot panel of the robot: the selected node's pose, strain and velocity against time,
        // or every node's against arclength (M switches). J/K, or a click on a node frame (A),
        // select the node. Pose sensors given here are drawn over the pose plots as ground truth.
        // H shows it, with the diagnostics panel and the estimator's timing bar.
        scene.addVisualizable(std::make_shared<Vis::Default::PlotWidget<Prior::NodeType>>(
            Vis::Default::robotView(scene, *prior), std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>>{sensor}));
    };

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = 0.05;
    Spacetime::Session session(session_options);

    if (headless)
    {
        session.start(estimator);
        session.join();
        return 0;
    }
    if (!video.empty())
    {
        // ---------------------------------------------------------------------------------------
        // A video without a window: the same scene, one frame per estimate, written with ffmpeg.
        // ---------------------------------------------------------------------------------------
        Vis::Default::VideoOptions video_options;
        video_options.path = video;
        Spacetime::Renderer renderer(estimator, options, video_options, build);
        session.start(estimator, renderer);
        session.join(); // estimates, then renders
        std::cout << "Wrote " << video << std::endl;
        return 0;
    }

    // ---------------------------------------------------------------------------------------
    // The window. Its keys (the diagnostics panel, H, lists them too):
    //   Space  pause / play           Left / Right  step back / forward (paused)
    //   Up / Down  faster / slower    , / .  playback delay behind the estimate (online)
    //   L  loop the replay            Y  timeline (drag it to scrub)
    //   B  backbones   S  sensors   N  joints   E  end effectors   P  ground planes   G  meshes
    //   A  node frames   C  covariance ellipsoids   T  temporal interpolation   [ / ]  backbone points
    //   H  diagnostics, plots and timings   M / J / K  plot mode and node
    //   O  orbit the camera   R  reset it   + / -  zoom
    //   X  screenshot   V  record a video (offline)   Q  quit
    // Screenshots and videos go under the output path (the third constructor argument;
    // default: the working directory).
    // ---------------------------------------------------------------------------------------
    Spacetime::Visualizer visualizer(estimator, options, /*output_path=*/"", build);
    session.start(estimator, visualizer);
    // A message in the window, from any thread: shown until replaced or hidden, or for a duration [ms].
    visualizer.sendMessage("Tutorial 5: press H for the plots, G for the meshes", 5000);
    session.join();
    return 0;
}

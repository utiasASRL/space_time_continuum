/**
 * @file tutorial4.cpp
 * @brief Tutorial 4: session, estimator and visualizer options.
 *
 * Three option structs control a run:
 *   - SessionOptions: when estimation happens (start, end, period) and against which clock.
 *   - EstimatorOptions: how the problem is solved (batch or sliding window, solver settings).
 *   - VisualizerOptions: how the result is shown.
 * Each field is set below, most to a value other than its default, with what it does. The
 * problem itself is tutorial 1's robot with only its tip pose measured.
 *
 * "Real time" is declared once, in SessionOptions::real_time: the estimator follows the
 * session's clock, and the visualizer follows the session too (live playback in real time, a
 * replay after estimation otherwise). The visualizer also takes the estimation period and the
 * sliding window's length from the session and estimator, so neither is set here.
 *
 * Usage: tutorial4 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;

constexpr double kLength = 0.3; // [m]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // ---------------------------------------------------------------------------------------
    // SessionOptions
    // ---------------------------------------------------------------------------------------
    Spacetime::SessionOptions session_options;
    // The first estimate's time [s].
    session_options.start_time = 0.0;
    // When to stop [s]. Negative (the default): when the data runs out. SessionOptions::UNTIL_STOPPED:
    // never, until Session::requestStop() or the window is closed (see tutorial 2).
    session_options.end_time = 3.0;
    // The time between estimates [s]. Every estimate adds a row of nodes, so this is also the
    // prior's spacing in time.
    session_options.period = 0.1;
    // false (the default): estimate as fast as possible, waiting for all the data up to each
    // estimate's time, so the result is deterministic; the visualizer replays the run afterwards.
    // true: follow a wall clock, never waiting for data; the visualizer plays live (tutorial 2).
    session_options.real_time = false;

    // ---------------------------------------------------------------------------------------
    // EstimatorOptions
    // ---------------------------------------------------------------------------------------
    Spacetime::EstimatorOptions estimator_options;
    // Estimator::BATCH_LAG (-1, the default) is batch mode: keep everything and solve once at the
    // end (offline only). A positive value is a sliding window of that many seconds: each
    // estimate is solved at once, and states older than the window are marginalized out.
    estimator_options.smootherLag = 1.0;
    // The sliding-window solver: Smoother::Batch re-solves the window with Levenberg-Marquardt
    // (lm_params) every estimate; Smoother::Incremental updates it with iSAM2 (isam2_params),
    // which is faster for real time.
    estimator_options.smoother = Spacetime::EstimatorOptions::Smoother::Incremental;
    // GTSAM's Levenberg-Marquardt parameters, used by the batch solve and the batch smoother.
    estimator_options.lm_params.maxIterations = 50;
    // GTSAM's iSAM2 parameters, used by the incremental smoother.
    estimator_options.isam2_params.relinearizeThreshold = 0.01;
    // Extract posterior covariances after every solve (see tutorial 3); costs time.
    estimator_options.compute_covariance = true;
    // Quasi-static estimation: add a state only at each new measurement time rather than at
    // every estimate (for robots that move slowly, between which nothing is measured).
    estimator_options.quasi_static = false;

    // ---------------------------------------------------------------------------------------
    // VisualizerOptions (tutorial 5 covers the visualizer in full)
    // ---------------------------------------------------------------------------------------
    Spacetime::VisualizerOptions visualizer_options;
    // Camera viewpoints, in the world frame. The first is the interactive view (O orbits it), the
    // others are only used for extra screenshots (X). With none, the window starts at
    // position (0.1, -1, 0.3) looking at (0, 0, 0.1), and R fits that view to the scene.
    Spacetime::VisualizerOptions::CameraOptions camera;
    camera.position = Eigen::Vector3d(0.6, -0.85, 0.35);
    camera.focal_point = Eigen::Vector3d(0, 0, 0.1);
    camera.view_up = Eigen::Vector3d(0, 0, 1);
    visualizer_options.cameras = {camera};
    // How robots are drawn: the backbone's radius [m], and how many extra points are drawn
    // between neighbouring nodes ([ and ] change it in the window; default 3).
    visualizer_options.robot.radius = 0.008;
    visualizer_options.robot.spatial_interpolation_points = 4;
    // Draw the world frame at the origin.
    visualizer_options.show_world_frame = true;
    // Start with the diagnostics panel (H) and the timeline (Y) shown.
    visualizer_options.show_diagnostics_label = true;
    visualizer_options.show_timeline_widget = true;
    // Hide a view whose data is older than this [s] (e.g. a sensor that stopped publishing).
    visualizer_options.stale_timeout = 0.5;

    // ---------------------------------------------------------------------------------------
    // The problem: tutorial 1's robot, its tip measured as it bends and returns.
    // ---------------------------------------------------------------------------------------
    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, 6, prior_options);
    prior->state()->lock("pose", 0.0);
    prior->state()->lock("strain", -1.0);

    auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
    for (int k = 0; k * session_options.period <= session_options.end_time + 1e-9; k++)
    {
        const double t = k * session_options.period;
        const double curvature = 4.0 * std::sin(M_PI * t / session_options.end_time);
        const gtsam::Pose3 tip = upright * gtsam::Pose3::Expmap(kLength * (gtsam::Vector6() << 0, curvature, 0, 1, 0, 0).finished());
        sensor->addMeasurement(kLength, t, tip.matrix());
    }

    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);

    Spacetime::Session session(session_options);
    Spacetime::Visualizer visualizer(estimator, visualizer_options);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // What the run cost, per estimate (graph construction, solve, covariance extraction).
    const auto snapshot = estimator.getSnapshot();
    const auto average = snapshot->runtime.average();
    std::cout << "Per estimate: solve " << average.solve * 1e3 << " ms, covariance " << average.covariance * 1e3 << " ms" << std::endl;
    return 0;
}

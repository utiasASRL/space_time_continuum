/**
 * @file tutorial2.cpp
 * @brief Tutorial 2: online (real-time) estimation.
 *
 * Until now all the data was known before estimation started, and the session ran as fast as
 * it could. Online, the data arrives while the estimator runs: here a thread of our own
 * reads a (simulated) tendon controller and feeds each reading to the actuator as it comes.
 *
 * Three settings make a run online:
 *   - SessionOptions::real_time = true: the session follows a wall clock, estimating every
 *     `period` seconds of real time, and never waits for data. The visualizer follows the
 *     session: it plays live instead of replaying the run afterwards.
 *   - SessionOptions::end_time = UNTIL_STOPPED: there is no end; the run lasts until the
 *     window is closed or Session::requestStop() is called.
 *   - A sliding window (EstimatorOptions::smootherLag > 0): each estimate is solved at once,
 *     keeping only the last smootherLag seconds of states. Batch mode cannot run online.
 *
 * Measurements are stamped with the session's clock (Session::now()), the estimator's time.
 * Adding a measurement is thread-safe: any thread may feed a sensor or actuator at any time.
 *
 * Usage: tutorial2 [--headless]
 *    --headless  Run for three seconds without a window, then stop.
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using KinematicTendon = Spacetime::Actuators::KinematicTendon<Prior>;

constexpr double kLength = 0.3; // [m]

/// The (simulated) tendon controller: the tendon length it commands at time t [s]. The tendon
/// is pulled in and let out, 1 cm either side of its straight length, every four seconds.
double drive(double t)
{
    return kLength - 0.01 * (1.0 - std::cos(2.0 * M_PI * t / 4.0));
}

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // An upright robot, its base pose locked.
    Prior::Options prior_options;
    prior_options.base_start_point.pose(gtsam::Pose3(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0)));
    // A tendon's length alone cannot tell bending from compressing the backbone. We make the
    // robot nearly inextensible: the elongation entries of the base's reference strain (Q0, the
    // strain's x translation at index 9) and of its change along the robot (Q2) are tightened.
    prior_options.Q0(9, 9) *= 1e-2;
    prior_options.Q2(3, 3) *= 1e-2;
    auto prior = std::make_shared<Prior>(kLength, 5, prior_options);
    prior->state()->lock("pose", 0.0);

    // One actuator: a tendon 1 cm from the backbone, on body -z. Shortening it bends the robot.
    auto tendon = std::make_shared<KinematicTendon>(prior, 0.01, -M_PI / 2, kLength, 0.05, Eigen::MatrixXd::Constant(1, 1, 1e-8));

    // A sliding window of 0.5 s, updated incrementally (iSAM2): fast enough for real time.
    Spacetime::EstimatorOptions estimator_options;
    estimator_options.smootherLag = 0.5;
    estimator_options.smoother = Spacetime::EstimatorOptions::Smoother::Incremental;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addActuator(tendon);

    // Real time, until stopped: the only place the run is declared online.
    Spacetime::SessionOptions session_options;
    session_options.real_time = true;
    session_options.end_time = Spacetime::SessionOptions::UNTIL_STOPPED;
    session_options.period = 0.05; // estimate at 20 Hz
    Spacetime::Session session(session_options);

    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer); // the window opens and plays live

    // Our own thread, reading the controller at 50 Hz and feeding the actuator. In a real system
    // this would be a hardware driver's callback. It runs until the session finishes.
    std::atomic<bool> stop{false};
    std::thread feeder([&]()
                       {
        while (!stop && !session.finished())
        {
            const double t = session.now(); // the estimator's clock
            tendon->addMeasurement(0.0, t, Eigen::MatrixXd::Constant(1, 1, drive(t)));
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        } });

    if (headless)
    {
        std::this_thread::sleep_for(std::chrono::seconds(3));
        session.requestStop(); // e.g. on a shutdown request
    }
    session.join(); // with the window: runs it until it is closed, which stops the session
    stop = true;
    feeder.join();

    // The latest estimate: the tip, at the newest time the sliding window holds.
    const auto snapshot = estimator.getSnapshot();
    const auto tip = snapshot ? prior->query(snapshot->time, kLength, *snapshot) : nullptr;
    if (tip)
        std::cout << "Tip at t = " << snapshot->time << " s: " << tip->pose().translation().transpose() << " (commanded tendon length "
                  << drive(snapshot->time) << " m)" << std::endl;
    return 0;
}

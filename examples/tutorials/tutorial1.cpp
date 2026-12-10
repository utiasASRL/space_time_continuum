/**
 * @file tutorial1.cpp
 * @brief Tutorial 1: a minimal example.
 *
 * We estimate the shape of one continuum robot over time from two kinds of data: a pose sensor
 * at its tip, and the length of a tendon routed along it. This walks through the parts every
 * spacetime problem has:
 *   1. a prior, which owns the robot's state and says how it may bend and move;
 *   2. locks, which fix parts of the state we know exactly (here the base pose and tip strain);
 *   3. sensors and actuators, each fed measurements;
 *   4. an estimator, a session to run it, and a visualizer to show the result.
 *
 * The data here is synthetic: the robot bends one way and back over two seconds.
 *
 * Usage: tutorial1 [--headless]
 *    --headless  Estimate and print the result, without opening the visualizer.
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>; // a WNOA prior on gtsam::Pose3 nodes
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;
using KinematicTendon = Spacetime::Actuators::KinematicTendon<Prior>;

constexpr double kLength = 0.3;     // robot length [m]
constexpr unsigned kNodes = 6;      // estimation nodes along the robot
constexpr double kPeriod = 0.05;    // time between estimates (and between node rows) [s]
constexpr double kEndTime = 2.0;    // [s]
constexpr double kTendonRadius = 0.01; // the tendon's distance from the backbone [m]

/// A constant-curvature strain [rot, trans]: bending about the body y axis, unit stretch along body x (the backbone).
gtsam::Vector6 bent(double curvature)
{
    return (gtsam::Vector6() << 0, curvature, 0, 1, 0, 0).finished();
}

/// The robot's (synthetic) curvature at time t: it bends to 4 rad/m and back.
double curvatureAt(double t)
{
    return 4.0 * std::sin(M_PI * t / kEndTime);
}

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // ---------------------------------------------------------------------------------------
    // 1. The prior.
    //
    // We will use the WNOA (white-noise-on-acceleration) prior: a Gaussian process over both
    // arclength and time. Its options hold everything about it: its covariances (the tuned
    // defaults here) and the reference values its base is pulled towards. The prior builds and
    // owns the robot's state: kNodes nodes along kLength, one new row of nodes per estimate.
    //
    // The robot's backbone is its body x axis. We stand it up: body x along world z.
    // ---------------------------------------------------------------------------------------
    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, kNodes, prior_options);

    // ---------------------------------------------------------------------------------------
    // 2. Locks.
    //
    // A lock holds a variable of every node row at a fixed value rather than estimating it. We
    // know the base is clamped, so its pose is locked; and with nothing pushing on the tip its
    // strain is straight, so that is locked too. Given no value, a lock takes the prior's
    // initial guess (the upright base pose; the straight strain). An arclength of -1 means the tip.
    // ---------------------------------------------------------------------------------------
    prior->state()->lock("pose", 0.0);
    prior->state()->lock("strain", -1.0);

    // ---------------------------------------------------------------------------------------
    // 3. A sensor and an actuator.
    //
    // We will use the PoseSensor sensor model: it measures the pose (T_ib, a 4 x 4 matrix) of the
    // robot at an arclength. Its covariance R (6 x 6, [rot, trans]) weights every measurement.
    //
    // We will use the KinematicTendon actuation model: a tendon routed kTendonRadius from the
    // backbone through disks every 5 cm, whose measured length the estimate must match. The
    // angle places it about the backbone, from body y towards body z: -pi/2 is body -z, the
    // inside of our bend.
    // ---------------------------------------------------------------------------------------
    const Eigen::MatrixXd pose_covariance = (Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal();
    auto sensor = std::make_shared<PoseSensor>(prior, pose_covariance);
    auto tendon = std::make_shared<KinematicTendon>(prior, kTendonRadius, -M_PI / 2, kLength, 0.05,
                                                    Eigen::MatrixXd::Constant(1, 1, 1e-8)); // length variance [m^2]

    // Fill both with measurements. They are queued, and each estimate takes those due by then.
    // In a real system they would come from hardware, possibly from another thread (tutorial 2).
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const double curvature = curvatureAt(t);

        // The tip's pose: the base, then a constant-curvature arc of kLength.
        const gtsam::Pose3 tip = upright * gtsam::Pose3::Expmap(kLength * bent(curvature));
        sensor->addMeasurement(kLength, t, tip.matrix());

        // The tendon's length: the straight segments between its routing points on the same arc.
        double length = 0.0;
        const std::vector<double> &disks = tendon->arclengths();
        for (size_t i = 0; i + 1 < disks.size(); i++)
        {
            const gtsam::Point3 a = gtsam::Pose3::Expmap(disks[i] * bent(curvature)).transformFrom(tendon->offset());
            const gtsam::Point3 b = gtsam::Pose3::Expmap(disks[i + 1] * bent(curvature)).transformFrom(tendon->offset());
            length += (b - a).norm();
        }
        // An actuator's measurements have no arclength (0): the tendon spans the robot.
        tendon->addMeasurement(0.0, t, Eigen::MatrixXd::Constant(1, 1, length));
    }

    // ---------------------------------------------------------------------------------------
    // 4. Estimate.
    //
    // The estimator holds the models. Default options solve in batch: every estimate adds a
    // row of nodes, and the whole problem is solved once at the end. The session steps the
    // estimator from start_time to end_time, every `period`; the visualizer then replays it.
    // ---------------------------------------------------------------------------------------
    Spacetime::EstimatorOptions estimator_options; // batch (smootherLag = Estimator::BATCH_LAG)
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);
    estimator.addActuator(tendon);

    Spacetime::SessionOptions session_options;
    session_options.start_time = 0.0;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);

    // Visualizer(estimator) draws the estimator's models: the robot and its pose sensor.
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join(); // estimates, then (with the window) replays the run until the window is closed

    // The estimated tip at the end, compared with the measured one (tutorial 3 covers queries).
    const auto snapshot = estimator.getSnapshot();
    const auto tip = prior->query(kEndTime / 2, kLength, *snapshot);
    const gtsam::Pose3 measured = upright * gtsam::Pose3::Expmap(kLength * bent(curvatureAt(kEndTime / 2)));
    std::cout << "Tip at t = " << kEndTime / 2 << " s: estimated " << tip->pose().translation().transpose() << ", measured "
              << measured.translation().transpose() << std::endl;
    return 0;
}

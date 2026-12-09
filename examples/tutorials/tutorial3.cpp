/**
 * @file tutorial3.cpp
 * @brief Tutorial 3: querying the estimator.
 *
 * The estimate is a continuous function of time and arclength: the Gaussian-process prior
 * interpolates between its nodes. This tutorial reads it:
 *   1. snapshots: the estimator publishes one after every solve (Estimator::getSnapshot), an
 *      immutable copy of the values (and covariances) safe to read from any thread;
 *   2. query: the robot's state (pose, strain, velocity) at any (time, arclength), between
 *      nodes included, typed as the prior's values;
 *   3. queryCovariance: with it, how uncertain that state is;
 *   4. the variables themselves: a node's keys, the snapshot's values and covariance blocks;
 *   5. online, waiting for each new snapshot from a thread of our own, while the robot keeps
 *      moving until the window is closed.
 *
 * A sliding-window estimator's snapshot holds only its window: a query before it (or before the
 * first node row, or after the last) returns null.
 *
 * Usage: tutorial3 [--headless]
 *    --headless  Without the visualizer window in the online part, which then stops after three seconds.
 */

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <thread>
#include <utility>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;

constexpr double kLength = 0.3;  // [m]
constexpr double kEndTime = 2.0; // [s] of the offline run; the motion repeats every 2 * kEndTime
constexpr double kPeriod = 0.1;  // [s]

const gtsam::Pose3 kUpright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));

/// The tip's pose at time t: the robot bends one way and back, then the other way and back.
gtsam::Pose3 tipPose(double t)
{
    const gtsam::Vector6 strain = (gtsam::Vector6() << 0, 4.0 * std::sin(M_PI * t / kEndTime), 0, 1, 0, 0).finished();
    return kUpright * gtsam::Pose3::Expmap(kLength * strain);
}

/// Tutorial 1's robot and a sensor at its tip, added to `estimator`.
std::pair<std::shared_ptr<Prior>, std::shared_ptr<PoseSensor>> makeRobot(Spacetime::Estimator &estimator)
{
    Prior::Options options;
    options.base_start_point.pose(kUpright);
    auto prior = std::make_shared<Prior>(kLength, 4, options);
    prior->state()->lock("pose", 0.0);
    auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5).finished().asDiagonal()));
    estimator.addPrior(prior);
    estimator.addSensor(sensor);
    return {prior, sensor};
}

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // ---------------------------------------------------------------------------------------
    // A batch run, with posterior covariances.
    // ---------------------------------------------------------------------------------------
    Spacetime::EstimatorOptions options;
    options.compute_covariance = true;
    Spacetime::Estimator estimator(options);
    auto [prior, sensor] = makeRobot(estimator);
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++) // the measurements of the offline run, up front
        sensor->addMeasurement(kLength, k * kPeriod, tipPose(k * kPeriod).matrix());
    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    {
        Spacetime::Session session(session_options);
        session.start(estimator);
        session.join();
    }

    // 1. The latest snapshot: the estimate's time, its values, and (with compute_covariance) the
    //    posterior covariance blocks. It never changes once published.
    const std::shared_ptr<const Spacetime::EstimatorSnapshot> snapshot = estimator.getSnapshot();
    std::cout << "Snapshot at t = " << snapshot->time << " s: " << snapshot->values.size() << " values" << std::endl;

    // 2. The state at any (time, arclength): here between node rows (every 0.1 s) and between
    //    nodes (every 0.1 m). Prior::ValuesType is WNOA::NodeValues: pose(), epsilon() (the
    //    strain) and varpi() (the velocity), the last two [rot, trans] in the body frame.
    const auto values = prior->query(1.05, 0.25, *snapshot);
    std::cout << "At t = 1.05 s, s = 0.25 m: position " << values->pose().translation().transpose() << ", curvature "
              << values->epsilon()(1) << " rad/m, velocity " << values->varpi().transpose() << std::endl;

    // The whole backbone at one time, as finely as we like.
    std::cout << "Backbone at t = 1 s:";
    for (int i = 0; i <= 8; i++)
        std::cout << " " << prior->query(1.0, kLength * i / 8, *snapshot)->pose().translation().z();
    std::cout << " (z [m])" << std::endl;

    // 3. With its covariance. `conditional` is what the interpolation adds (zero at a node);
    //    `posterior` the full covariance there, in the node's tangent space: [pose (rot, trans),
    //    strain, velocity], 18 x 18. Its translation block is in the body frame: rotate it into
    //    the world's for a 3-sigma bound on the tip's position.
    const auto result = prior->queryCovariance(1.05, kLength, *snapshot);
    const Eigen::Matrix3d R = result.values->pose().rotation().matrix();
    const Eigen::Matrix3d position_covariance = R * result.posterior.block<3, 3>(3, 3) * R.transpose();
    std::cout << "Tip at t = 1.05 s: 3-sigma position bounds [mm] " << (3e3 * position_covariance.diagonal().cwiseSqrt()).transpose() << std::endl;

    // 4. The variables: each node holds its keys (poseKey, strainKey, velocityKey), read from the
    //    snapshot's values and covariance blocks (or Estimator::getCurrentValues, on the
    //    estimation thread).
    const auto nodes = prior->state()->snapshotEstimationNodes();
    const auto &tip = nodes.back(); // the last row's tip node
    std::cout << "Tip node (t = " << tip->time << " s): pose\n"
              << snapshot->values.at<gtsam::Pose3>(tip->poseKey()).matrix() << "\nstrain variances "
              << snapshot->covariance->covariance(tip->strainKey()).diagonal().transpose() << std::endl;

    // ---------------------------------------------------------------------------------------
    // 5. Online: a real-time sliding-window run that lasts until the window is closed. One thread
    //    of ours measures the robot as it keeps moving (as in tutorial 2), another reads the
    //    estimate as it goes.
    // ---------------------------------------------------------------------------------------
    Spacetime::EstimatorOptions online_options;
    online_options.smootherLag = 0.5;
    online_options.smoother = Spacetime::EstimatorOptions::Smoother::Incremental;
    Spacetime::Estimator online(online_options);
    auto [online_prior, online_sensor] = makeRobot(online);
    session_options.real_time = true;
    session_options.end_time = Spacetime::SessionOptions::UNTIL_STOPPED;
    Spacetime::Session session(session_options);
    Spacetime::Visualizer visualizer(online);
    if (headless)
        session.start(online);
    else
        session.start(online, visualizer);

    std::thread feeder([&]()
                       {
        while (!session.finished())
        {
            const double t = session.now(); // the estimator's clock
            online_sensor->addMeasurement(kLength, t, tipPose(t).matrix());
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        } });

    std::thread reader([&]()
                       {
        double last = -1.0;
        int count = 0;
        while (!session.finished())
        {
            // Blocks until a snapshot newer than `last` is published, or the timeout passes (null).
            const auto latest = online.waitForSnapshotNewerThan(last, std::chrono::milliseconds(200));
            if (!latest)
                continue;
            last = latest->time;
            const auto tip = online_prior->query(latest->time, kLength, *latest); // at the window's newest time
            if (tip && count++ % 5 == 0) // print every fifth
                std::cout << "  live: t = " << latest->time << " s, tip x = " << tip->pose().translation().x() << " m" << std::endl;
            // The window holds the last 0.5 s only: earlier, the query returns null.
            if (latest->time > 1.0 && online_prior->query(latest->time - 1.0, kLength, *latest))
                std::cout << "  (unexpected: a query before the window resolved)" << std::endl;
        } });
    if (headless)
    {
        std::this_thread::sleep_for(std::chrono::seconds(3));
        session.requestStop(); // in the window, closing it stops the session
    }
    session.join();
    feeder.join();
    reader.join();
    return 0;
}

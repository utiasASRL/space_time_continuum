/**
 * @file tutorial6.cpp
 * @brief Tutorial 6: joints and end effectors.
 *
 * Robots can be connected in two ways:
 *   - A joint holds a point of one robot to a point of another: their poses (and velocities)
 *     are tied together, up to a fixed offset, by soft factors. Neither robot owns the joint;
 *     both are estimated as usual and the joint only adds factors between them.
 *   - An end effector is a rigid body of its own: a state (a pose and a velocity over time,
 *     with a prior of its own) that robots attach to through joints. It is positioned only by
 *     the robots holding it, and sensors can measure it directly.
 *
 * One system here uses both: two upright robots side by side form a small parallel robot.
 * A joint links their mid-points with a rigid crossbar, and an end effector, a platform, is
 * attached to both tips. Only the platform is measured: as it swings sideways, dips and
 * twists about the vertical, both robots must bend and twist to follow it, and the crossbar
 * keeps their mid-points together.
 *
 * Usage: tutorial6 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Joint = Spacetime::Joints::Joint<Prior, Prior>;       // a joint between two WNOA robots
using EndEffector = Spacetime::Joints::EndEffector<>;      // a rigid body (gtsam::Pose3)
using PlatformSensor = Spacetime::Sensors::PoseSensor<Spacetime::Joints::EndEffectorNodeValues<gtsam::Pose3>>;

constexpr double kLength = 0.3;    // each robot's length [m]
constexpr double kSpacing = 0.2;   // distance between the two bases [m]
constexpr double kPeriod = 0.05;   // [s]
constexpr double kEndTime = 3.0;   // [s]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // Two upright robots (body x along world z), at x = -0.1 and x = +0.1. With the base pose
    // locked and no other information each would stand straight.
    const gtsam::Rot3 upright = gtsam::Rot3::Ry(-M_PI / 2);
    const auto makeRobot = [&](double x)
    {
        Prior::Options options;
        options.base_start_point.pose(gtsam::Pose3(upright, gtsam::Point3(x, 0, 0)));
        auto prior = std::make_shared<Prior>(kLength, 5, options);
        prior->state()->lock("pose", 0.0);
        return prior;
    };
    auto robot_a = makeRobot(-kSpacing / 2);
    auto robot_b = makeRobot(kSpacing / 2);

    // The straight robots' poses at an arclength: where things are attached, at the start.
    const auto straightPose = [&](double x, double s)
    { return gtsam::Pose3(upright, gtsam::Point3(x, 0, s)); };
    const Eigen::MatrixXd stiff = Eigen::MatrixXd::Identity(6, 6) * 1e-6; // 1 mm / 1 mrad offset uncertainty

    // ---------------------------------------------------------------------------------------
    // A joint: robot A's mid-point to robot B's mid-point. JointOptions::offset is B's point in
    // A's point's frame (T_ab): here the crossbar, kSpacing long. The default type is Rigid
    // (pose and twist joined); Spherical would join only positions, leaving rotations free.
    // ---------------------------------------------------------------------------------------
    Spacetime::Joints::JointOptions crossbar;
    crossbar.offset = straightPose(-kSpacing / 2, kLength / 2).between(straightPose(kSpacing / 2, kLength / 2));
    auto joint = std::make_shared<Joint>(robot_a, kLength / 2, robot_b, kLength / 2, stiff, crossbar);

    // ---------------------------------------------------------------------------------------
    // An end effector: the platform, starting between the two tips. attach() creates the
    // joint from a robot's point to the platform; its offset is the platform in the robot
    // point's frame (T_point_ee). The end effector owns these joints and its own prior.
    // ---------------------------------------------------------------------------------------
    const gtsam::Pose3 platform_start(upright, gtsam::Point3(0, 0, kLength));
    auto platform = std::make_shared<EndEffector>(platform_start);
    for (const auto &[robot, x] : {std::pair{robot_a, -kSpacing / 2}, std::pair{robot_b, kSpacing / 2}})
    {
        Spacetime::Joints::JointOptions mount;
        mount.offset = straightPose(x, kLength).between(platform_start);
        platform->attach(robot, kLength, stiff, mount);
    }

    // Measure the platform's pose. It swings 10 cm to each side (world x, across the default
    // view), dipping 3 cm as it goes, and twists up to 0.6 rad (about 35 degrees) about the
    // vertical, twice per swing. A sensor on an end effector is built on its prior, exactly as
    // one on a robot.
    auto sensor = std::make_shared<PlatformSensor>(platform->endEffectorPrior(),
                                                   Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const double phase = 2 * M_PI * t / kEndTime;
        const gtsam::Rot3 twist = gtsam::Rot3::Rz(0.6 * std::sin(2 * phase)); // about world z
        const gtsam::Pose3 measured(twist * upright, gtsam::Point3(0.1 * std::sin(phase), 0, kLength - 0.03 * std::pow(std::sin(phase), 2)));
        sensor->addMeasurement(0.0, t, measured.matrix()); // an end effector has one point, at arclength 0
    }

    // Add the robots first, then what connects them. The end effector is added once: it runs
    // its prior and its joints (do not add those separately).
    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(robot_a);
    estimator.addPrior(robot_b);
    estimator.addModel(joint);
    estimator.addModel(platform);
    estimator.addSensor(sensor);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);
    // The visualizer draws joints (toggle N) and end effectors (toggle E) along with the robots.
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // How well the joints hold: the gap between the joined points at the widest swing.
    const auto snapshot = estimator.getSnapshot();
    const double t = kEndTime / 4;
    const gtsam::Pose3 mid_a = robot_a->query(t, kLength / 2, *snapshot)->pose();
    const gtsam::Pose3 mid_b = robot_b->query(t, kLength / 2, *snapshot)->pose();
    const gtsam::Pose3 tip_a = robot_a->query(t, kLength, *snapshot)->pose();
    std::cout << "At t = " << t << " s: crossbar error " << (mid_a.compose(crossbar.offset).translation() - mid_b.translation()).norm() * 1e3
              << " mm; robot A's tip at " << tip_a.translation().transpose() << std::endl;
    return 0;
}

/**
 * @file tutorial7.cpp
 * @brief Tutorial 7: ROS2.
 *
 * The same estimator can take its data from ROS2 topics instead of being fed by our own code:
 * only the session changes. The ROS2 session (Session<INTERFACE_ROS2>) runs the estimator on a
 * ROS2 node, and one node per sensor or actuator, each subscribing to a topic and feeding the
 * model's measurement queue:
 *   - addPoseSensor:      a pose from TF (a parent_frame -> child_frame edge on /tf);
 *   - addIMU / addGyro / addAccelerometer: sensor_msgs/Imu (default topic /imu/data);
 *   - addKinematicTendon: one joint of sensor_msgs/JointState (default topic /joint_states).
 * Time is ROS time (live, or a replayed bag's /clock with use_sim_time), so a ROS2 session is
 * always real time, and needs a sliding-window estimator.
 *
 * To see the estimate in RViz, a SnapshotPublisherNode publishes each new estimate: the robot's
 * tube as markers on /spacetime/markers, its backbone as a PoseArray on
 * /spacetime/<robot>/poses, and (optionally) its nodes on TF as <robot>/node_<i>, all in the
 * frame "world". The default visualizer window works here too, playing live.
 *
 * Building this tutorial needs the ROS2 interface (cmake -DInterfaceROS2=ON, with ROS2 sourced).
 * Run it, then in other terminals (with ROS2 sourced):
 *
 *   rviz2 -d assets/examples/spacetime.rviz
 *
 *   # The tip sensor: a TF edge world -> tip_sensor, 20 times a second (straight up: z = 0.3 m) ...
 *   ros2 topic pub -r 20 /tf tf2_msgs/msg/TFMessage "{transforms: [{header: {stamp: now, frame_id: world},
 *     child_frame_id: tip_sensor, transform: {translation: {x: 0.0, y: 0.0, z: 0.3},
 *     rotation: {x: 0.0, y: -0.7071, z: 0.0, w: 0.7071}}}]}"
 *   # ... or bent at 2 rad/m:
 *   ros2 topic pub -r 20 /tf tf2_msgs/msg/TFMessage "{transforms: [{header: {stamp: now, frame_id: world},
 *     child_frame_id: tip_sensor, transform: {translation: {x: 0.0873, y: 0.0, z: 0.2823},
 *     rotation: {x: 0.0, y: -0.4666, z: 0.0, w: 0.8845}}}]}"
 *
 *   # The tendon: joint "tendon" of /joint_states, its position the tendon length [m].
 *   ros2 topic pub -r 20 /joint_states sensor_msgs/msg/JointState "{header: {stamp: now}, name: [tendon], position: [0.294]}"
 *
 * Usage: tutorial7 [--headless] [ROS arguments, e.g. --ros-args -p use_sim_time:=true]
 *    --headless  No window: estimate (and publish for RViz) for ten seconds, then stop.
 */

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
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;
using KinematicTendon = Spacetime::Actuators::KinematicTendon<Prior>;
namespace Ros2 = Spacetime::Interface::Ros2;

constexpr double kLength = 0.3; // [m]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    // Start ROS2 first; it takes its own arguments (--ros-args ...) from the command line.
    Ros2::init(argc, argv);

    // The models are the same as with any other session: an upright robot in the frame "world",
    // a pose sensor at its tip and a tendon on body -z.
    Prior::Options prior_options;
    prior_options.base_start_point.pose(gtsam::Pose3(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0)));
    auto prior = std::make_shared<Prior>(kLength, 5, prior_options);
    prior->state()->lock("pose", 0.0);
    auto sensor = std::make_shared<PoseSensor>(prior);
    auto tendon = std::make_shared<KinematicTendon>(prior, 0.01, -M_PI / 2, kLength, 0.05);

    Spacetime::EstimatorOptions estimator_options;
    estimator_options.smootherLag = 1.0; // a sliding window: ROS2 runs in real time
    estimator_options.smoother = Spacetime::EstimatorOptions::Smoother::Incremental;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);
    estimator.addActuator(tendon);

    // The ROS2 session: its SessionOptions as before (real_time is implied), and ROS options
    // (node names, node options such as use_sim_time, thread priorities).
    Spacetime::SessionOptions session_options;
    session_options.period = 0.05;
    session_options.end_time = Spacetime::SessionOptions::UNTIL_STOPPED; // until stopped, or ROS2 shuts down (Ctrl-C)
    Ros2::SessionRosOptions ros_options;
    ros_options.node_prefix = "spacetime"; // the estimator node is spacetime_estimator
    Spacetime::Session<Spacetime::INTERFACE_ROS2> session(session_options, ros_options);

    // Connect each model to its topic. The pose sensor listens to the TF edge world ->
    // tip_sensor; the sensor is mounted at the tip (offset: its pose in the robot's frame there).
    Ros2::PoseSensorOptions tip;
    tip.parent_frame = "world";
    tip.child_frame = "tip_sensor";
    tip.arclength = kLength;
    tip.offset = gtsam::Pose3();
    tip.covariance = (Eigen::Matrix<double, 6, 1>() << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal(); // [rot, trans]
    session.addPoseSensor(sensor, tip);

    Ros2::KinematicTendonOptions tendon_options;
    tendon_options.topic = "/joint_states";
    tendon_options.joint_name = "tendon";
    tendon_options.variance = 1e-8; // of the measured length [m^2]
    session.addKinematicTendon(tendon, tendon_options);

    // Publish every new estimate for RViz, as robot "robot", with its node frames on TF.
    auto publisher = std::make_shared<Spacetime::Visualization::Rviz::SnapshotPublisherNode>([&estimator]()
                                                                                          { return estimator.getSnapshot(); },
                                                                                          session.clock());
    Spacetime::Visualization::Rviz::RobotDisplayOptions display;
    display.frame_id = "world";
    display.node_frames = true;
    publisher->addRobot("robot", prior, display);
    session.addNode(publisher);

    std::cout << "Listening on /tf (world -> tip_sensor) and /joint_states (tendon); publishing /spacetime/markers." << std::endl;
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer); // plays live
    if (headless)
    {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        session.requestStop();
    }
    session.join();

    // The latest estimate of the tip, if any data came.
    const auto snapshot = estimator.getSnapshot();
    if (const auto estimate = snapshot ? prior->query(snapshot->time, kLength, *snapshot) : nullptr)
        std::cout << "Tip at t = " << snapshot->time << " s: " << estimate->pose().translation().transpose() << std::endl;
    Ros2::shutdown();
    return 0;
}

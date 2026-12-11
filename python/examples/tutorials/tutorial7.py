"""Tutorial 7: ROS2.

The same estimator can take its data from ROS2 topics instead of being fed by our own code: only
the session changes. spacetime.setInterface("ros2") makes spacetime.Session the ROS2 session,
which runs the estimator on a ROS2 node, and one node per sensor or actuator, each subscribing to
a topic and feeding the model's measurement queue:
  - addPoseSensor:      a pose from TF (a parent_frame -> child_frame edge on /tf);
  - addIMU / addGyro / addAccelerometer: sensor_msgs/Imu (default topic /imu/data);
  - addKinematicTendon: one joint of sensor_msgs/JointState (default topic /joint_states).
Time is ROS time (live, or a replayed bag's /clock with use_sim_time), so a ROS2 session is always
real time, and needs a sliding-window estimator.

To see the estimate in RViz, a SnapshotPublisher publishes each new estimate: the robot's tube as
markers on /spacetime/markers, its backbone as a PoseArray on /spacetime/<robot>/poses, and
(optionally) its nodes on TF as <robot>/node_<i>, all in the frame "world". The default visualizer
window works here too, playing live.

This needs spacetime built with the ROS2 interface, and ROS2 sourced. Run it, then in other
terminals (with ROS2 sourced):

    rviz2 -d assets/examples/spacetime.rviz

    # The tip sensor: a TF edge world -> tip_sensor, 20 times a second (straight up: z = 0.3 m) ...
    ros2 topic pub -r 20 /tf tf2_msgs/msg/TFMessage "{transforms: [{header: {stamp: now, frame_id: world},
      child_frame_id: tip_sensor, transform: {translation: {x: 0.0, y: 0.0, z: 0.3},
      rotation: {x: 0.0, y: -0.7071, z: 0.0, w: 0.7071}}}]}"
    # ... or bent at 2 rad/m:
    ros2 topic pub -r 20 /tf tf2_msgs/msg/TFMessage "{transforms: [{header: {stamp: now, frame_id: world},
      child_frame_id: tip_sensor, transform: {translation: {x: 0.0873, y: 0.0, z: 0.2823},
      rotation: {x: 0.0, y: -0.4666, z: 0.0, w: 0.8845}}}]}"

    # The tendon: joint "tendon" of /joint_states, its position the tendon length [m].
    ros2 topic pub -r 20 /joint_states sensor_msgs/msg/JointState "{header: {stamp: now}, name: [tendon], position: [0.294]}"

Usage: python tutorial7.py [--headless] [ROS arguments, e.g. --ros-args -p use_sim_time:=true]
    --headless  No window: estimate (and publish for RViz) for ten seconds, then stop.
"""

import math
import sys
import time

import gtsam
import numpy as np

import spacetime as st
from spacetime import actuators, sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]


def main(headless=False, ros_args=()):
    if not hasattr(st.interface, "ros2"):
        sys.exit("This spacetime was built without the ROS2 interface (InterfaceROS2=ON).")
    from spacetime.interface import ros2
    from spacetime.visualizer import rviz

    # Start ROS2 first, with its own arguments (--ros-args ...), and select the ROS2 session.
    ros2.init(list(ros_args))
    st.setInterface("ros2")

    # The models are the same as with any other session: an upright robot in the frame "world", a
    # pose sensor at its tip and a tendon on body -z.
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0)))
    prior = wnoa.Prior(LENGTH, 5, prior_options)
    prior.state().lock("pose", 0.0)
    sensor = sensors.PoseSensor(prior)
    tendon = actuators.KinematicTendon(prior, radius=0.01, angle=-math.pi / 2, termination=LENGTH, discretization=0.05)

    estimator_options = st.EstimatorOptions()
    estimator_options.smootherLag = 1.0  # a sliding window: ROS2 runs in real time
    estimator_options.smoother = st.EstimatorOptions.Smoother.Incremental
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addSensor(sensor)
    estimator.addActuator(tendon)

    # The ROS2 session: its SessionOptions as before (real_time is implied), and ROS options (node
    # names, node options such as use_sim_time, thread priorities).
    session_options = st.SessionOptions()
    session_options.period = 0.05
    session_options.end_time = st.SessionOptions.UNTIL_STOPPED  # until stopped, or ROS2 shuts down (Ctrl-C)
    ros_options = ros2.SessionRosOptions()
    ros_options.node_prefix = "spacetime"  # the estimator node is spacetime_estimator
    session = st.Session(session_options, ros_options)

    # Connect each model to its topic. The pose sensor listens to the TF edge world -> tip_sensor;
    # the sensor is mounted at the tip (offset: its pose in the robot's frame there).
    tip = ros2.PoseSensorOptions()
    tip.parent_frame = "world"
    tip.child_frame = "tip_sensor"
    tip.arclength = LENGTH
    tip.offset = gtsam.Pose3()
    tip.covariance = np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6])  # [rot, trans]
    session.addPoseSensor(sensor, tip)

    tendon_options = ros2.KinematicTendonOptions()
    tendon_options.topic = "/joint_states"
    tendon_options.joint_name = "tendon"
    tendon_options.variance = 1e-8  # of the measured length [m^2]
    session.addKinematicTendon(tendon, tendon_options)

    # Publish every new estimate for RViz, as robot "robot", with its node frames on TF.
    publisher = rviz.SnapshotPublisher(estimator, session.clock())
    display = rviz.RobotDisplayOptions()
    display.frame_id = "world"
    display.node_frames = True
    publisher.addRobot("robot", prior, display)
    session.addNode(publisher)

    print("Listening on /tf (world -> tip_sensor) and /joint_states (tendon); publishing /spacetime/markers.")
    if headless:
        session.start(estimator)
        time.sleep(10.0)
        session.requestStop()
    else:
        session.start(estimator, st.Visualizer(estimator))  # plays live
    session.join()

    # The latest estimate of the tip, if any data came.
    snapshot = estimator.getSnapshot()
    estimate = prior.query(snapshot.time, LENGTH, snapshot) if snapshot else None
    if estimate is not None:
        print(f"Tip at t = {snapshot.time:.3f} s: {estimate.pose().translation()}")
    ros2.shutdown()


if __name__ == "__main__":
    args = sys.argv[1:]
    main(headless="--headless" in args, ros_args=[a for a in args if a != "--headless"])

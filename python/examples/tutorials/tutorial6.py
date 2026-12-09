"""Tutorial 6: joints and end effectors.

Robots can be connected in two ways:
  - A joint holds a point of one robot to a point of another: their poses (and velocities) are
    tied together, up to a fixed offset, by soft factors. Neither robot owns the joint; both are
    estimated as usual and the joint only adds factors between them.
  - An end effector is a rigid body of its own: a state (a pose and a velocity over time, with a
    prior of its own) that robots attach to through joints. It is positioned only by the robots
    holding it, and sensors can measure it directly.

One system here uses both: two upright robots side by side form a small parallel robot. A joint
links their mid-points with a rigid crossbar, and an end effector, a platform, is attached to both
tips. Only the platform is measured: as it swings sideways, dips and twists about the vertical,
both robots must bend and twist to follow it, and the crossbar keeps their mid-points together.

Usage: python tutorial6.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import joints, sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # each robot's length [m]
SPACING = 0.2  # distance between the two bases [m]
PERIOD = 0.05  # [s]
END_TIME = 3.0  # [s]

UPRIGHT = gtsam.Rot3.Ry(-math.pi / 2)  # body x (the backbone) along world z


def make_robot(x):
    """An upright robot with its base locked at world (x, 0, 0)."""
    options = wnoa.PriorOptions()
    options.base_start_point.pose(gtsam.Pose3(UPRIGHT, gtsam.Point3(x, 0, 0)))
    prior = wnoa.Prior(LENGTH, 5, options)
    prior.state().lock("pose", 0.0)
    return prior


def straight_pose(x, s):
    """A straight robot's pose at arclength s: where things are attached, at the start."""
    return gtsam.Pose3(UPRIGHT, gtsam.Point3(x, 0, s))


def main(headless=False):
    robot_a = make_robot(-SPACING / 2)
    robot_b = make_robot(SPACING / 2)
    stiff = np.eye(6) * 1e-6  # 1 mm / 1 mrad offset uncertainty

    # -------------------------------------------------------------------------------------------
    # A joint: robot A's mid-point to robot B's mid-point. JointOptions.offset is B's point in A's
    # point's frame (T_ab): here the crossbar, SPACING long. The default type is Rigid (pose and
    # twist joined); Spherical would join only positions, leaving rotations free.
    # -------------------------------------------------------------------------------------------
    crossbar = joints.JointOptions()
    crossbar.offset = straight_pose(-SPACING / 2, LENGTH / 2).between(straight_pose(SPACING / 2, LENGTH / 2))
    joint = joints.Joint(robot_a, LENGTH / 2, robot_b, LENGTH / 2, stiff, crossbar)

    # -------------------------------------------------------------------------------------------
    # An end effector: the platform, starting between the two tips. attach() creates the joint
    # from a robot's point to the platform; its offset is the platform in the robot point's frame
    # (T_point_ee). The end effector owns these joints and its own prior.
    # -------------------------------------------------------------------------------------------
    platform_start = gtsam.Pose3(UPRIGHT, gtsam.Point3(0, 0, LENGTH))
    platform = joints.EndEffector(platform_start)
    for robot, x in ((robot_a, -SPACING / 2), (robot_b, SPACING / 2)):
        mount = joints.JointOptions()
        mount.offset = straight_pose(x, LENGTH).between(platform_start)
        platform.attach(robot, LENGTH, stiff, mount)

    # Measure the platform's pose. It swings 10 cm to each side (world x, across the default view),
    # dipping 3 cm as it goes, and twists up to 0.6 rad (about 35 degrees) about the vertical, twice
    # per swing. A sensor on an end effector is built on its prior, exactly as one on a robot.
    sensor = sensors.PoseSensor(platform.endEffectorPrior(), covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))
    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        phase = 2 * math.pi * t / END_TIME
        twist = gtsam.Rot3.Rz(0.6 * math.sin(2 * phase))  # about world z
        measured = gtsam.Pose3(twist.compose(UPRIGHT), gtsam.Point3(0.1 * math.sin(phase), 0, LENGTH - 0.03 * math.sin(phase) ** 2))
        sensor.addMeasurement(0.0, t, measured.matrix())  # an end effector has one point, at arclength 0

    # Add the robots first, then what connects them. The end effector is added once: it runs its
    # prior and its joints (do not add those separately).
    estimator = st.Estimator(st.EstimatorOptions())
    estimator.addPrior(robot_a)
    estimator.addPrior(robot_b)
    estimator.addModel(joint)
    estimator.addModel(platform)
    estimator.addSensor(sensor)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        # The visualizer draws joints (toggle N) and end effectors (toggle E) along with the robots.
        session.start(estimator, st.Visualizer(estimator))
    session.join()

    # How well the joints hold: the gap between the joined points at the widest swing.
    snapshot = estimator.getSnapshot()
    t = END_TIME / 4
    mid_a = robot_a.query(t, LENGTH / 2, snapshot).pose()
    mid_b = robot_b.query(t, LENGTH / 2, snapshot).pose()
    tip_a = robot_a.query(t, LENGTH, snapshot).pose()
    gap = np.linalg.norm(mid_a.compose(crossbar.offset).translation() - mid_b.translation())
    print(f"At t = {t:g} s: crossbar error {gap * 1e3:.3g} mm; robot A's tip at {tip_a.translation()}")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

"""Tutorial 1: a minimal example.

We estimate the shape of one continuum robot over time from two kinds of data: a pose sensor at
its tip, and the length of a tendon routed along it. This walks through the parts every spacetime
problem has:
  1. a prior, which owns the robot's state and says how it may bend and move;
  2. locks, which fix parts of the state we know exactly (here the base pose and tip strain);
  3. sensors and actuators, each fed measurements;
  4. an estimator, a session to run it, and a visualizer to show the result.

The data here is synthetic: the robot bends one way and back over two seconds.

Usage: python tutorial1.py [--headless]
    --headless  Estimate and print the result, without opening the visualizer.
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import actuators, sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # robot length [m]
NODES = 6  # estimation nodes along the robot
PERIOD = 0.05  # time between estimates (and between node rows) [s]
END_TIME = 2.0  # [s]
TENDON_RADIUS = 0.01  # the tendon's distance from the backbone [m]


def bent(curvature):
    """A constant-curvature strain [rot, trans]: bending about the body y axis, unit stretch along body x (the backbone)."""
    return np.array([0.0, curvature, 0.0, 1.0, 0.0, 0.0])


def curvature_at(t):
    """The robot's (synthetic) curvature at time t: it bends to 4 rad/m and back."""
    return 4.0 * math.sin(math.pi * t / END_TIME)


def main(headless=False):
    # -------------------------------------------------------------------------------------------
    # 1. The prior.
    #
    # We will use the WNOA (white-noise-on-acceleration) prior: a Gaussian process over both
    # arclength and time. Its options hold everything about it: its covariances (the tuned
    # defaults here) and the reference values its base is pulled towards. The prior builds and
    # owns the robot's state: NODES nodes along LENGTH, one new row of nodes per estimate.
    #
    # The robot's backbone is its body x axis. We stand it up: body x along world z.
    # -------------------------------------------------------------------------------------------
    upright = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(upright)
    prior = wnoa.Prior(LENGTH, NODES, prior_options)

    # -------------------------------------------------------------------------------------------
    # 2. Locks.
    #
    # A lock holds a variable of every node row at a fixed value rather than estimating it. We
    # know the base is clamped, so its pose is locked; and with nothing pushing on the tip its
    # strain is straight, so that is locked too. Given no value, a lock takes the prior's initial
    # guess (the upright base pose; the straight strain). An arclength of -1 means the tip.
    # -------------------------------------------------------------------------------------------
    prior.state().lock("pose", 0.0)
    prior.state().lock("strain", -1.0)

    # -------------------------------------------------------------------------------------------
    # 3. A sensor and an actuator.
    #
    # We will use the PoseSensor sensor model: it measures the pose (T_ib, a 4 x 4 matrix) of the
    # robot at an arclength. Its covariance R (6 x 6, [rot, trans]) weights every measurement.
    #
    # We will use the KinematicTendon actuation model: a tendon routed TENDON_RADIUS from the
    # backbone through disks every 5 cm, whose measured length the estimate must match. The angle
    # places it about the backbone, from body y towards body z: -pi/2 is body -z, the inside of
    # our bend.
    # -------------------------------------------------------------------------------------------
    sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))
    tendon = actuators.KinematicTendon(prior, radius=TENDON_RADIUS, angle=-math.pi / 2, termination=LENGTH, discretization=0.05,
                                       covariance=np.array([[1e-8]]))  # length variance [m^2]

    # Fill both with measurements. They are queued, and each estimate takes those due by then. In
    # a real system they would come from hardware, possibly from another thread (tutorial 2).
    disks = tendon.arclengths()
    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        curvature = curvature_at(t)

        # The tip's pose: the base, then a constant-curvature arc of LENGTH.
        tip = upright.compose(gtsam.Pose3.Expmap(LENGTH * bent(curvature)))
        sensor.addMeasurement(LENGTH, t, tip.matrix())

        # The tendon's length: the straight segments between its routing points on the same arc.
        points = [gtsam.Pose3.Expmap(s * bent(curvature)).transformFrom(tendon.offset) for s in disks]
        length = sum(np.linalg.norm(b - a) for a, b in zip(points[:-1], points[1:]))
        tendon.addMeasurement(time=t, value=length)  # an actuator's measurements have no arclength

    # -------------------------------------------------------------------------------------------
    # 4. Estimate.
    #
    # The estimator holds the models. Default options solve in batch: every estimate adds a row
    # of nodes, and the whole problem is solved once at the end. The session steps the estimator
    # from start_time to end_time, every `period`; the visualizer then replays it.
    # -------------------------------------------------------------------------------------------
    estimator = st.Estimator(st.EstimatorOptions())  # batch (smootherLag = Estimator.BATCH_LAG)
    estimator.addPrior(prior)
    estimator.addSensor(sensor)
    estimator.addActuator(tendon)

    session_options = st.SessionOptions()
    session_options.start_time = 0.0
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)

    if headless:
        session.start(estimator)
    else:
        # Visualizer(estimator) draws the estimator's models: the robot and its pose sensor.
        session.start(estimator, st.Visualizer(estimator))
    session.join()  # estimates, then (with the window) replays the run until the window is closed

    # The estimated tip halfway through, compared with the measured one (tutorial 3 covers queries).
    tip = prior.query(END_TIME / 2, LENGTH, estimator.getSnapshot())
    measured = upright.compose(gtsam.Pose3.Expmap(LENGTH * bent(curvature_at(END_TIME / 2))))
    print(f"Tip at t = {END_TIME / 2:g} s: estimated {tip.pose().translation()}, measured {measured.translation()}")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

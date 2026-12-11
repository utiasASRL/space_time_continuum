"""Tutorial 8: covariance overrides.

A prior's covariances need not be the same along the whole robot: PriorOptions.overrides replaces
them at chosen nodes (or segments). Here we give a robot a base with higher inertia.

In the WNOA prior, Q1 is the power spectral density of the white noise driving the pose's
acceleration in time, and Q3 that of the strain's change in time. The smaller they are at a node,
the more confident the prior is that the node keeps moving as it was: the node behaves as if it
were heavier. We shrink both at the base node (arclength 0).

The base here is not clamped: it rests on a compliant mount, so nothing locks its pose, and only
the tip is measured. Two robots, side by side, receive the same tip motion: a stock one, whose base
is as light as the rest of it, and one with a heavy base. The light base is dragged along by the
tip; the heavy base barely moves, so the robot bends instead.

Usage: python tutorial8.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
PERIOD = 0.05  # [s]
END_TIME = 3.0  # [s]
HEAVY = 1e-4  # how much more confident the heavy base is (Q1 and Q3 scale)
UPRIGHT = gtsam.Rot3.Ry(-math.pi / 2)  # body x (the backbone) along world z


def make_robot(x, heavy_base):
    options = wnoa.PriorOptions()
    options.base_start_point.pose(gtsam.Pose3(UPRIGHT, gtsam.Point3(x, 0, 0)))

    # remove_unary: the prior's unary factor pulls a row's base node towards base_start_point. By
    # default every row gets one, which would pin the base in place at every time and hide the
    # effect of its inertia. With remove_unary only the first row's base has it: it says where the
    # robot starts, and from then on the time factors (Q1, Q3) alone govern how the base moves.
    options.remove_unary = True

    if heavy_base:
        # Point overrides of the time-axis covariances are keyed by a node's arclength: 0.0 is the
        # base node. Every other node keeps the nominal (tuned) Q1 and Q3.
        options.overrides.overrideQ1(0.0, HEAVY * options.Q1)
        options.overrides.overrideQ3(0.0, HEAVY * options.Q3)

    prior = wnoa.Prior(LENGTH, 6, options)
    # The robot starts at rest: lock the base's velocity to zero in the first row only (t = 0). A
    # heavy base keeps the velocity it has; without this, its starting velocity would be barely
    # constrained, and it would drift at whatever pace fit.
    prior.state().lock("velocity", 0.0, np.zeros(6), t=0.0)
    return prior


def main(headless=False):
    stock = make_robot(-0.15, heavy_base=False)
    heavy = make_robot(0.15, heavy_base=True)

    # The overrides are resolved per node when the prior is built; covarianceProfiles() shows them.
    Q1 = heavy.covarianceProfiles().Q1
    print("Heavy-base robot, diagonal of Q1 per node:")
    for n, s in enumerate(heavy.state().arclengths):
        print(f"  node {n} (s = {s:g}): {np.diag(Q1.at(n))}")

    # The same tip motion for both, relative to each robot's start: 8 cm sideways (world x, across the
    # default view) and back, then the other way.
    estimator = st.Estimator(st.EstimatorOptions())
    for prior, x in ((stock, -0.15), (heavy, 0.15)):
        sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6]))
        for k in range(round(END_TIME / PERIOD) + 1):
            t = k * PERIOD
            tip = gtsam.Pose3(UPRIGHT, gtsam.Point3(x + 0.08 * math.sin(2 * math.pi * t / END_TIME), 0, LENGTH))
            sensor.addMeasurement(LENGTH, t, tip.matrix())
        estimator.addPrior(prior)
        estimator.addSensor(sensor)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator))
    session.join()

    # How far each base moved sideways (from its start) at the widest swing.
    snapshot = estimator.getSnapshot()
    t = END_TIME / 4
    print(f"Base displacement at t = {t:g} s: stock {(stock.query(t, 0.0, snapshot).pose().x() + 0.15) * 1e3:.4g} mm, "
          f"heavy {(heavy.query(t, 0.0, snapshot).pose().x() - 0.15) * 1e3:.4g} mm")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

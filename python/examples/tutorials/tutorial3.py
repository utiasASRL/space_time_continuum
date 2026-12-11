"""Tutorial 3: querying the estimator.

The estimate is a continuous function of time and arclength: the Gaussian-process prior
interpolates between its nodes. This tutorial reads it:
  1. snapshots: the estimator publishes one after every solve (Estimator.getSnapshot), an immutable
     copy of the values (and covariances) safe to read from any thread;
  2. query: the robot's state (pose, strain, velocity) at any (time, arclength), between nodes
     included;
  3. queryCovariance: with it, how uncertain that state is;
  4. the variables themselves: a node's keys, the snapshot's values and covariance blocks;
  5. online, waiting for each new snapshot from a thread of our own, while the robot keeps moving
     until the window is closed.

A sliding-window estimator's snapshot holds only its window: a query before it (or before the first
node row, or after the last) returns None.

Usage: python tutorial3.py [--headless]
    --headless  Without the visualizer window in the online part, which then stops after three seconds.
"""

import math
import sys
import threading
import time

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
END_TIME = 2.0  # [s] of the offline run; the motion repeats every 2 * END_TIME
PERIOD = 0.1  # [s]


UPRIGHT = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))


def tip_pose(t):
    """The tip's pose at time t: the robot bends one way and back, then the other way and back."""
    strain = np.array([0, 4.0 * math.sin(math.pi * t / END_TIME), 0, 1, 0, 0])
    return UPRIGHT.compose(gtsam.Pose3.Expmap(LENGTH * strain))


def make_robot(estimator):
    """Tutorial 1's robot and a sensor at its tip, added to `estimator`."""
    options = wnoa.PriorOptions()
    options.base_start_point.pose(UPRIGHT)
    prior = wnoa.Prior(LENGTH, 4, options)
    prior.state().lock("pose", 0.0)
    sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-3, 1e-3, 1e-3, 1e-5, 1e-5, 1e-5]))
    estimator.addPrior(prior)
    estimator.addSensor(sensor)
    return prior, sensor


def main(headless=False):
    # -------------------------------------------------------------------------------------------
    # A batch run, with posterior covariances.
    # -------------------------------------------------------------------------------------------
    options = st.EstimatorOptions()
    options.compute_covariance = True
    estimator = st.Estimator(options)
    prior, sensor = make_robot(estimator)
    for k in range(round(END_TIME / PERIOD) + 1):  # the measurements of the offline run, up front
        sensor.addMeasurement(LENGTH, k * PERIOD, tip_pose(k * PERIOD).matrix())
    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    session.start(estimator)
    session.join()

    # 1. The latest snapshot: the estimate's time, its values, and (with compute_covariance) the
    #    posterior covariance blocks. It never changes once published.
    snapshot = estimator.getSnapshot()
    print(f"Snapshot at t = {snapshot.time:g} s: {snapshot.values.size()} values")

    # 2. The state at any (time, arclength): here between node rows (every 0.1 s) and between nodes
    #    (every 0.1 m). The values are wnoa.NodeValues: pose(), epsilon() (the strain) and varpi()
    #    (the velocity), the last two [rot, trans] in the body frame.
    values = prior.query(1.05, 0.25, snapshot)
    print(f"At t = 1.05 s, s = 0.25 m: position {values.pose().translation()}, curvature {values.epsilon()[1]:.4g} rad/m, "
          f"velocity {values.varpi()}")

    # The whole backbone at one time, as finely as we like.
    z = [prior.query(1.0, LENGTH * i / 8, snapshot).pose().z() for i in range(9)]
    print("Backbone at t = 1 s:", np.round(z, 4), "(z [m])")

    # 3. With its covariance. `conditional` is what the interpolation adds (zero at a node);
    #    `posterior` the full covariance there, in the node's tangent space: [pose (rot, trans),
    #    strain, velocity], 18 x 18. Its translation block is in the body frame: rotate it into the
    #    world's for a 3-sigma bound on the tip's position.
    values, conditional, posterior = prior.queryCovariance(1.05, LENGTH, snapshot)
    R = values.pose().rotation().matrix()
    position_covariance = R @ posterior[3:6, 3:6] @ R.T
    print("Tip at t = 1.05 s: 3-sigma position bounds [mm]", np.round(3e3 * np.sqrt(np.diag(position_covariance)), 3))

    # 4. The variables: each node holds its keys (poseKey, strainKey, velocityKey), read from the
    #    snapshot's values and covariance blocks (or estimator.getCurrentValues()).
    tip = prior.state().snapshotEstimationNodes()[-1]  # the last row's tip node
    print(f"Tip node (t = {tip.time:g} s): pose\n{snapshot.values.atPose3(tip.poseKey()).matrix()}\n"
          f"strain variances {np.diag(snapshot.covariance.covariance(tip.strainKey()))}")

    # -------------------------------------------------------------------------------------------
    # 5. Online: a real-time sliding-window run that lasts until the window is closed. One thread of
    #    ours measures the robot as it keeps moving (as in tutorial 2), another reads the estimate as
    #    it goes.
    # -------------------------------------------------------------------------------------------
    online_options = st.EstimatorOptions()
    online_options.smootherLag = 0.5
    online_options.smoother = st.EstimatorOptions.Smoother.Incremental
    online = st.Estimator(online_options)
    online_prior, online_sensor = make_robot(online)
    session_options.real_time = True
    session_options.end_time = st.SessionOptions.UNTIL_STOPPED
    session = st.Session(session_options)
    if headless:
        session.start(online)
    else:
        session.start(online, st.Visualizer(online))

    def feed():
        while not session.finished():
            t = session.now()  # the estimator's clock
            online_sensor.addMeasurement(LENGTH, t, tip_pose(t).matrix())
            time.sleep(0.05)

    def read():
        last = -1.0
        count = 0
        while not session.finished():
            # Blocks until a snapshot newer than `last` is published, or the timeout [s] passes (None).
            latest = online.waitForSnapshotNewerThan(last, 0.2)
            if latest is None:
                continue
            last = latest.time
            tip = online_prior.query(latest.time, LENGTH, latest)  # at the window's newest time
            if tip is not None and count % 5 == 0:  # print every fifth
                print(f"  live: t = {latest.time:.3f} s, tip x = {tip.pose().x():.4f} m")
            # The window holds the last 0.5 s only: earlier, the query returns None.
            if latest.time > 1.0 and online_prior.query(latest.time - 1.0, LENGTH, latest) is not None:
                print("  (unexpected: a query before the window resolved)")
            count += tip is not None

    feeder = threading.Thread(target=feed)
    reader = threading.Thread(target=read)
    feeder.start()
    reader.start()
    if headless:
        time.sleep(3.0)
        session.requestStop()  # in the window, closing it stops the session
    session.join()
    feeder.join()
    reader.join()


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

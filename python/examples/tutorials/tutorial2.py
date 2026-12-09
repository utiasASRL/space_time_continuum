"""Tutorial 2: online (real-time) estimation.

Until now all the data was known before estimation started, and the session ran as fast as it
could. Online, the data arrives while the estimator runs: here a thread of our own reads a
(simulated) tendon controller and feeds each reading to the actuator as it comes.

Three settings make a run online:
  - SessionOptions.real_time = True: the session follows a wall clock, estimating every `period`
    seconds of real time, and never waits for data. The visualizer follows the session: it plays
    live instead of replaying the run afterwards.
  - SessionOptions.end_time = UNTIL_STOPPED: there is no end; the run lasts until the window is
    closed or Session.requestStop() is called.
  - A sliding window (EstimatorOptions.smootherLag > 0): each estimate is solved at once, keeping
    only the last smootherLag seconds of states. Batch mode cannot run online.

Measurements are stamped with the session's clock (Session.now()), the estimator's time. Adding a
measurement is thread-safe: any thread may feed a sensor or actuator at any time.

Usage: python tutorial2.py [--headless]
    --headless  Run for three seconds without a window, then stop.
"""

import math
import sys
import threading
import time

import gtsam

import spacetime as st
from spacetime import actuators
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]


def drive(t):
    """The (simulated) tendon controller: the tendon length it commands at time t [s]. The tendon is
    pulled in and let out, 1 cm either side of its straight length, every four seconds."""
    return LENGTH - 0.01 * (1.0 - math.cos(2.0 * math.pi * t / 4.0))


def main(headless=False):
    # An upright robot, its base pose locked.
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0)))
    # A tendon's length alone cannot tell bending from compressing the backbone. We make the robot
    # nearly inextensible: the elongation entries of the base's reference strain (Q0, the strain's
    # x translation at index 9) and of its change along the robot (Q2) are tightened.
    Q0, Q2 = prior_options.Q0.copy(), prior_options.Q2.copy()  # the options give read-only arrays: change copies, assign them back
    Q0[9, 9] *= 1e-2
    Q2[3, 3] *= 1e-2
    prior_options.Q0, prior_options.Q2 = Q0, Q2
    prior = wnoa.Prior(LENGTH, 5, prior_options)
    prior.state().lock("pose", 0.0)

    # One actuator: a tendon 1 cm from the backbone, on body -z. Shortening it bends the robot.
    tendon = actuators.KinematicTendon(prior, radius=0.01, angle=-math.pi / 2, termination=LENGTH, discretization=0.05,
                                       covariance=[[1e-8]])

    # A sliding window of 0.5 s, updated incrementally (iSAM2): fast enough for real time.
    estimator_options = st.EstimatorOptions()
    estimator_options.smootherLag = 0.5
    estimator_options.smoother = st.EstimatorOptions.Smoother.Incremental
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addActuator(tendon)

    # Real time, until stopped: the only place the run is declared online.
    session_options = st.SessionOptions()
    session_options.real_time = True
    session_options.end_time = st.SessionOptions.UNTIL_STOPPED
    session_options.period = 0.05  # estimate at 20 Hz
    session = st.Session(session_options)

    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator))  # the window opens and plays live

    # Our own thread, reading the controller at 50 Hz and feeding the actuator. In a real system
    # this would be a hardware driver's callback. It runs until the session finishes.
    stop = threading.Event()

    def feed():
        while not stop.is_set() and not session.finished():
            t = session.now()  # the estimator's clock
            tendon.addMeasurement(time=t, value=drive(t))
            time.sleep(0.02)

    feeder = threading.Thread(target=feed)
    feeder.start()

    if headless:
        time.sleep(3.0)
        session.requestStop()  # e.g. on a shutdown request
    session.join()  # with the window: runs it until it is closed, which stops the session
    stop.set()
    feeder.join()

    # The latest estimate: the tip, at the newest time the sliding window holds.
    snapshot = estimator.getSnapshot()
    tip = prior.query(snapshot.time, LENGTH, snapshot) if snapshot else None
    if tip is not None:
        print(f"Tip at t = {snapshot.time:.3f} s: {tip.pose().translation()} (commanded tendon length {drive(snapshot.time):.4f} m)")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

"""Tutorial 4: session, estimator and visualizer options.

Three option objects control a run:
  - SessionOptions: when estimation happens (start, end, period) and against which clock.
  - EstimatorOptions: how the problem is solved (batch or sliding window, solver settings).
  - VisualizerOptions: how the result is shown.
Each field is set below, most to a value other than its default, with what it does. The problem
itself is tutorial 1's robot with only its tip pose measured.

"Real time" is declared once, in SessionOptions.real_time: the estimator follows the session's
clock, and the visualizer follows the session too (live playback in real time, a replay after
estimation otherwise). The visualizer also takes the estimation period and the sliding window's
length from the session and estimator, so neither is set here.

Usage: python tutorial4.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors, visualizer
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]


def main(headless=False):
    # -------------------------------------------------------------------------------------------
    # SessionOptions
    # -------------------------------------------------------------------------------------------
    session_options = st.SessionOptions()
    # The first estimate's time [s].
    session_options.start_time = 0.0
    # When to stop [s]. Negative (the default): when the data runs out. SessionOptions.UNTIL_STOPPED:
    # never, until Session.requestStop() or the window is closed (see tutorial 2).
    session_options.end_time = 3.0
    # The time between estimates [s]. Every estimate adds a row of nodes, so this is also the
    # prior's spacing in time.
    session_options.period = 0.1
    # False (the default): estimate as fast as possible, waiting for all the data up to each
    # estimate's time, so the result is deterministic; the visualizer replays the run afterwards.
    # True: follow a wall clock, never waiting for data; the visualizer plays live (tutorial 2).
    session_options.real_time = False

    # -------------------------------------------------------------------------------------------
    # EstimatorOptions
    # -------------------------------------------------------------------------------------------
    estimator_options = st.EstimatorOptions()
    # Estimator.BATCH_LAG (-1, the default) is batch mode: keep everything and solve once at the
    # end (offline only). A positive value is a sliding window of that many seconds: each estimate
    # is solved at once, and states older than the window are marginalized out.
    estimator_options.smootherLag = 1.0
    # The sliding-window solver: Smoother.Batch re-solves the window with Levenberg-Marquardt
    # (lm_params) every estimate; Smoother.Incremental updates it with iSAM2 (isam2_params), which
    # is faster for real time.
    estimator_options.smoother = st.EstimatorOptions.Smoother.Incremental
    # GTSAM's Levenberg-Marquardt parameters, used by the batch solve and the batch smoother.
    estimator_options.lm_params.setMaxIterations(50)
    # GTSAM's iSAM2 parameters, used by the incremental smoother.
    estimator_options.isam2_params.setRelinearizeThreshold(0.01)
    # Extract posterior covariances after every solve (see tutorial 3); costs time.
    estimator_options.compute_covariance = True
    # Quasi-static estimation: add a state only at each new measurement time rather than at every
    # estimate (for robots that move slowly, between which nothing is measured).
    estimator_options.quasi_static = False

    # -------------------------------------------------------------------------------------------
    # VisualizerOptions (tutorial 5 covers the visualizer in full)
    # -------------------------------------------------------------------------------------------
    visualizer_options = st.VisualizerOptions()
    # Camera viewpoints, in the world frame. The first is the interactive view (O orbits it), the
    # others are only used for extra screenshots (X). With none, the window starts at
    # position (0.1, -1, 0.3) looking at (0, 0, 0.1), and R fits that view to the scene.
    camera = visualizer.CameraOptions()
    camera.position = np.array([0.6, -0.85, 0.35])
    camera.focal_point = np.array([0.0, 0.0, 0.1])
    camera.view_up = np.array([0.0, 0.0, 1.0])
    visualizer_options.cameras = [camera]
    # How robots are drawn: the backbone's radius [m], and how many extra points are drawn between
    # neighbouring nodes ([ and ] change it in the window; default 3).
    visualizer_options.robot.radius = 0.008
    visualizer_options.robot.spatial_interpolation_points = 4
    # Draw the world frame at the origin.
    visualizer_options.show_world_frame = True
    # Start with the diagnostics panel (H) and the timeline (Y) shown.
    visualizer_options.show_diagnostics_label = True
    visualizer_options.show_timeline_widget = True
    # Hide a view whose data is older than this [s] (e.g. a sensor that stopped publishing).
    visualizer_options.stale_timeout = 0.5

    # -------------------------------------------------------------------------------------------
    # The problem: tutorial 1's robot, its tip measured as it bends and returns.
    # -------------------------------------------------------------------------------------------
    upright = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(upright)
    prior = wnoa.Prior(LENGTH, 6, prior_options)
    prior.state().lock("pose", 0.0)
    prior.state().lock("strain", -1.0)

    sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))
    steps = round(session_options.end_time / session_options.period)
    for k in range(steps + 1):
        t = k * session_options.period
        curvature = 4.0 * math.sin(math.pi * t / session_options.end_time)
        tip = upright.compose(gtsam.Pose3.Expmap(LENGTH * np.array([0, curvature, 0, 1, 0, 0])))
        sensor.addMeasurement(LENGTH, t, tip.matrix())

    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addSensor(sensor)

    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator, visualizer_options))
    session.join()

    # What the run cost, per estimate (graph construction, solve, covariance extraction).
    average = estimator.getSnapshot().runtime.average()
    print(f"Per estimate: solve {average.solve * 1e3:.3g} ms, covariance {average.covariance * 1e3:.3g} ms")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

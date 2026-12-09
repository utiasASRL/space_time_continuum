"""Tutorial 5: customizing the visualizer.

Visualizer(estimator) draws the estimator's models by itself: robots, end effectors, joints and
pose sensors, plus the estimator's timing bar. This tutorial adds the rest:
  - VisualizerOptions: cameras, the robots' look, what is shown at startup;
  - a mesh (STL) attached to a robot, here a tool at its tip;
  - a mesh fixed in the scene, here an obstacle, and a ground plane;
  - a plot panel of the robot's state;
  - messages shown in the window;
  - the keys, screenshots and videos;
  - rendering a video without a window (Renderer).

Views are registered on the visualizer before the session starts. A robot is registered with
addPrior before anything attached to it (meshes, plots); robots not registered are still drawn.

Usage: python tutorial5.py [--headless] [--video <file.mp4>] [--assets <dir>]
    --headless  Estimate only, without a window.
    --video     Render the run to an mp4 instead of opening a window (needs ffmpeg).
    --assets    Where tool_tip.stl and obstacle.stl are (default: the repository's assets/examples).
"""

import argparse
import math
from pathlib import Path

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors, visualizer
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
END_TIME = 4.0  # [s]
ASSETS = Path(__file__).resolve().parents[3] / "assets" / "examples"


def add_views(scene, prior, sensor, assets):
    """What to add to the scene: works on a Visualizer and on a Renderer alike."""
    scene.addPrior(prior)  # register the robot first, to attach things to it

    # A mesh attached to the robot at an arclength, moving with it: the tool at the tip.
    # MeshOptions: `scale` first (e.g. 0.001 for a mesh in millimetres), then `offset`, the mesh in
    # the robot's frame there (T_point_mesh; the robot's x axis is its backbone), then its colour
    # (RGB in [0, 1]; None: the default material) and opacity.
    scene.addSTL(prior, str(assets / "tool_tip.stl"), LENGTH, visualizer.MeshOptions(color=[0.85, 0.55, 0.1]))

    # A mesh fixed in the world, independent of any robot: an obstacle. Its offset is its pose in
    # the world (T_world_mesh). G shows and hides every mesh.
    obstacle = visualizer.MeshOptions(offset=gtsam.Pose3(gtsam.Rot3(), gtsam.Point3(0.3, 0.15, 0.0)), color=[0.3, 0.45, 0.8], opacity=0.6)
    scene.addSTL(str(assets / "obstacle.stl"), obstacle)

    # A ground plane: a square of `size` metres at `position`, facing `normal` (P toggles it).
    scene.addGroundPlane(visualizer.GroundPlaneOptions(size=1.0))

    # A plot panel of the robot: the selected node's pose, strain and velocity against time, or
    # every node's against arclength (M switches). J/K, or a click on a node frame (A), select the
    # node. Pose sensors given here are drawn over the pose plots as ground truth. H shows it, with
    # the diagnostics panel and the estimator's timing bar.
    scene.addPlotWidget(prior, [sensor])


def main(headless=False, video=None, assets=ASSETS):
    # The robot of tutorial 1, its tip measured as it bends one way, then the other.
    upright = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(upright)
    prior = wnoa.Prior(LENGTH, 6, prior_options)
    prior.state().lock("pose", 0.0)
    sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))
    for k in range(round(END_TIME / 0.05) + 1):
        t = k * 0.05
        strain = np.array([0, 3.0 * math.sin(2 * math.pi * t / END_TIME), 1.0 * math.sin(math.pi * t / END_TIME), 1, 0, 0])
        sensor.addMeasurement(LENGTH, t, upright.compose(gtsam.Pose3.Expmap(LENGTH * strain)).matrix())

    estimator_options = st.EstimatorOptions()
    estimator_options.compute_covariance = True  # then the covariance ellipsoids are drawn (C hides them)
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addSensor(sensor)

    # Options (tutorial 4 lists them all).
    options = st.VisualizerOptions()
    options.cameras = [visualizer.CameraOptions()]
    options.cameras[0].position = np.array([0.6, -0.85, 0.45])
    options.cameras[0].focal_point = np.array([0.1, 0.0, 0.1])
    options.robot.radius = 0.006
    options.show_timeline_widget = True

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = 0.05
    session = st.Session(session_options)

    if headless:
        session.start(estimator)
        session.join()
        return
    if video:
        # A video without a window: the same scene, one frame per estimate, written with ffmpeg.
        renderer = st.Renderer(estimator, video, options)
        add_views(renderer, prior, sensor, assets)
        session.start(estimator, renderer)
        session.join()  # estimates, then renders
        print(f"Wrote {video}")
        return

    # The window. Its keys (the diagnostics panel, H, lists them too):
    #   Space  pause / play           Left / Right  step back / forward (paused)
    #   Up / Down  faster / slower    , / .  playback delay behind the estimate (online)
    #   L  loop the replay            Y  timeline (drag it to scrub)
    #   B  backbones   S  sensors   N  joints   E  end effectors   P  ground planes   G  meshes
    #   A  node frames   C  covariance ellipsoids   T  temporal interpolation   [ / ]  backbone points
    #   H  diagnostics, plots and timings   M / J / K  plot mode and node
    #   O  orbit the camera   R  reset it   + / -  zoom
    #   X  screenshot   V  record a video (offline)   Q  quit
    # Screenshots and videos go under output_path (default: the working directory).
    window = st.Visualizer(estimator, options, output_path="")
    add_views(window, prior, sensor, assets)
    session.start(estimator, window)
    # A message in the window, from any thread: shown until replaced or hidden, or for a duration [ms].
    window.sendMessage("Tutorial 5: press H for the plots, G for the meshes", 5000)
    session.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    args = parser.parse_args()
    main(args.headless, args.video, args.assets)

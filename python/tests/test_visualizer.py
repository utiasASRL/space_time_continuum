"""Visualizer options and registration (for the window and the video renderer alike), a session running
the window (offscreen), and a session rendering a video with no window."""

import numpy as np
import pytest

from spacetime import visualizer

from conftest import batch_estimator, make_wnoa_robot  # noqa: E402

# What a scene's views are registered with: the window and the windowless video renderer.
SCENES = ["Visualizer", "VideoRenderer"]


def new_scene(kind, options=None):
    """A `kind` (one of SCENES) to register views with."""
    options = visualizer.VisualizerOptions() if options is None else options
    if kind == "VideoRenderer":
        return visualizer.VideoRenderer(options, "unused.mp4")
    return visualizer.Visualizer(options)


def test_cameras_are_editable():
    options = visualizer.VisualizerOptions()
    camera = visualizer.CameraOptions()
    camera.position = np.array([1.0, 2.0, 3.0])
    options.cameras = [camera, visualizer.CameraOptions()]
    assert len(options.cameras) == 2
    np.testing.assert_array_equal(options.cameras[0].position, [1, 2, 3])


def test_ground_plane_options():
    plane = visualizer.GroundPlaneOptions()
    np.testing.assert_array_equal(plane.normal, [0, 0, 1])
    np.testing.assert_array_equal(plane.position, [0, 0, 0])
    assert plane.size == 1.0
    plane = visualizer.GroundPlaneOptions(normal=[0, 1, 0], position=[1, 2, 3], size=0.5)
    np.testing.assert_array_equal(plane.normal, [0, 1, 0])
    np.testing.assert_array_equal(plane.position, [1, 2, 3])
    assert plane.size == 0.5
    assert not hasattr(visualizer.VisualizerOptions(), "show_floor")  # the floor is an object one adds


@pytest.mark.parametrize("kind", SCENES)
def test_ground_plane_registration_is_checked(kind):
    vis = new_scene(kind)
    vis.addGroundPlane()
    vis.addGroundPlane(visualizer.GroundPlaneOptions(normal=[1, 0, 0], position=[0, 0, 0.1], size=0.3))
    for bad in (visualizer.GroundPlaneOptions(normal=[0, 0, 0]), visualizer.GroundPlaneOptions(size=0.0),
                visualizer.GroundPlaneOptions(size=-1.0)):
        with pytest.raises(ValueError):
            vis.addGroundPlane(bad)


def test_robot_options_are_editable_in_place():
    options = visualizer.VisualizerOptions()
    options.robot.radius = 0.025
    assert options.robot.radius == pytest.approx(0.025)
    robot = visualizer.RobotOptions()
    robot.radius = 0.03
    options.robot = robot
    assert options.robot.radius == pytest.approx(0.03)
    assert options.robot.spatial_interpolation_points == 3  # the default
    options.robot.spatial_interpolation_points = 4
    assert options.robot.spatial_interpolation_points == 4
    # The run's period, mode and window come from the session (RunInfo), not the options.
    assert not hasattr(options, "estimation_period")
    assert not hasattr(options, "estimator_window")
    assert not hasattr(options, "online")


@pytest.mark.parametrize("kind", SCENES)
def test_too_many_spatial_interpolation_points_are_rejected(kind):
    options = visualizer.VisualizerOptions()
    options.robot.spatial_interpolation_points = 11
    with pytest.raises(ValueError):
        new_scene(kind, options)


@pytest.mark.parametrize("kind", SCENES)
def test_registration_before_start(kind):
    from spacetime import joints
    _, prior = make_wnoa_robot()
    _, other = make_wnoa_robot()
    joint = joints.Joint(prior, 0.2, other, 0.0, np.eye(6) * 1e-6)
    vis = new_scene(kind)
    vis.addPrior(prior)
    vis.addPrior(other)
    vis.addJoint(joint)
    assert vis.robotCount() == 2


@pytest.mark.parametrize("kind", SCENES)
def test_joint_needs_its_robots_registered_first(kind):
    from spacetime import joints
    _, prior = make_wnoa_robot()
    _, other = make_wnoa_robot()
    vis = new_scene(kind)
    vis.addPrior(prior)
    with pytest.raises(ValueError):
        vis.addJoint(joints.Joint(prior, 0.2, other, 0.0, np.eye(6) * 1e-6))


BOX_STL = """solid box
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid box
"""


@pytest.mark.parametrize("kind", SCENES)
def test_stl_registration_before_start(kind, tmp_path):
    import gtsam
    mesh = tmp_path / "box.stl"
    mesh.write_text(BOX_STL)
    _, prior = make_wnoa_robot(length=0.2)
    vis = new_scene(kind)
    vis.addPrior(prior)
    vis.addSTL(prior, str(mesh), 0.1)
    vis.addSTL(prior, str(mesh), 0.0, visualizer.MeshOptions(scale=0.001, offset=gtsam.Pose3(gtsam.Rot3(), np.array([0.0, 0.0, 0.01])),
                                                         color=[1.0, 0.0, 0.0], opacity=0.5))
    vis.addSTL(prior, str(mesh), 0.2)


@pytest.mark.parametrize("kind", SCENES)
def test_stl_arguments_are_checked(kind, tmp_path):
    mesh = tmp_path / "box.stl"
    mesh.write_text(BOX_STL)
    _, prior = make_wnoa_robot(length=0.2)
    _, other = make_wnoa_robot()
    vis = new_scene(kind)
    vis.addPrior(prior)
    with pytest.raises(ValueError):
        vis.addSTL(other, str(mesh), 0.1)  # robot not added
    for arclength in (-0.01, 0.21, float("nan")):
        with pytest.raises(ValueError):
            vis.addSTL(prior, str(mesh), arclength)
    for scale in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            vis.addSTL(prior, str(mesh), 0.1, visualizer.MeshOptions(scale=scale))
    for opacity in (0.0, 1.5):
        with pytest.raises(ValueError):
            vis.addSTL(prior, str(mesh), 0.1, visualizer.MeshOptions(opacity=opacity))
    with pytest.raises(ValueError):
        vis.addSTL(prior, str(mesh), 0.1, visualizer.MeshOptions(color=[0.0, 2.0, 0.0]))
    with pytest.raises(ValueError):
        vis.addSTL(prior, str(tmp_path / "missing.stl"), 0.1)
    garbage = tmp_path / "garbage.stl"
    garbage.write_text("not an stl")
    with pytest.raises(ValueError):
        vis.addSTL(prior, str(garbage), 0.1)


def test_mesh_options_defaults_and_fields():
    import gtsam
    options = visualizer.MeshOptions()
    assert options.scale == 1.0 and options.opacity == 1.0 and options.color is None
    assert options.offset.equals(gtsam.Pose3(), 1e-12)
    options.color = [0.1, 0.2, 0.3]
    np.testing.assert_allclose(options.color, [0.1, 0.2, 0.3])
    options.color = None
    assert options.color is None


@pytest.mark.parametrize("kind", SCENES)
def test_scene_stl_registration_and_checks(kind, tmp_path):
    """A mesh fixed in the world, with no robot: the same options as a robot's meshes."""
    import gtsam
    mesh = tmp_path / "box.stl"
    mesh.write_text(BOX_STL)
    vis = new_scene(kind)
    vis.addSTL(str(mesh))
    vis.addSTL(str(mesh), visualizer.MeshOptions(scale=2.0, offset=gtsam.Pose3(gtsam.Rot3.Rz(0.3), np.array([1.0, 0.0, 0.0])),
                                                 color=[0.5, 0.5, 0.5], opacity=0.3))
    assert vis.robotCount() == 0
    with pytest.raises(ValueError):
        vis.addSTL(str(tmp_path / "missing.stl"))
    with pytest.raises(ValueError):
        vis.addSTL(str(mesh), visualizer.MeshOptions(scale=-1.0))


@pytest.mark.parametrize("kind", SCENES)
def test_plot_and_runtime_widget_registration(kind):
    from spacetime import sensors
    _, prior = make_wnoa_robot()
    _, other = make_wnoa_robot()
    vis = new_scene(kind)
    with pytest.raises(ValueError):
        vis.addPlotWidget(prior)  # robot not added yet
    vis.addPrior(prior)
    vis.addPlotWidget(prior, [sensors.PoseSensor(prior)])
    with pytest.raises(ValueError):
        vis.addPlotWidget(prior)  # one panel per robot
    with pytest.raises(ValueError):
        vis.addPlotWidget(other)
    vis.addRuntimeWidget()


@pytest.mark.parametrize("kind", SCENES)
def test_bias_plot_registration(kind):
    import gtsam
    import numpy as np
    from spacetime import sensors
    vis = new_scene(kind)
    vis.addBiasPlot(sensors.BiasModel3(), "vector", [(0.0, np.zeros(3)), (0.1, np.ones(3))])
    vis.addBiasPlot(sensors.BiasModelPose3(), "pose", [(0.0, gtsam.Pose3())])
    vis.addBiasPlot(sensors.BiasModelPose3())  # no ground truth
    with pytest.raises(ValueError):
        vis.addBiasPlot(sensors.BiasModel3(), "unordered", [(0.1, np.zeros(3)), (0.0, np.zeros(3))])


def test_messages_can_be_sent_before_the_window_opens():
    vis = visualizer.Visualizer()
    vis.sendMessage("queued", 500)
    vis.hideMessage()
    vis.sendMessage("until replaced")


@pytest.mark.parametrize("kind", SCENES)
def test_quasi_static_robot_and_stl_registration(kind, tmp_path):
    import gtsam
    from spacetime.continuum_robots import wnoa_quasi_static
    mesh = tmp_path / "box.stl"
    mesh.write_text(BOX_STL)
    options = wnoa_quasi_static.PriorOptions()  # base at the identity, straight strain
    options.Q0, options.Q2 = np.eye(12), np.eye(6)
    prior = wnoa_quasi_static.Prior(0.2, 3, options)
    vis = new_scene(kind)
    vis.addPrior(prior)
    assert vis.robotCount() == 1
    vis.addSTL(prior, str(mesh), 0.2, visualizer.MeshOptions(color=[0.0, 0.0, 1.0]))
    with pytest.raises(ValueError):
        vis.addSTL(prior, str(mesh), 0.3)


@pytest.mark.parametrize("kind", SCENES)
def test_joints_and_end_effectors_of_any_robot_prior_register(kind):
    import gtsam
    from spacetime import joints
    from spacetime.continuum_robots import wnoa_quasi_static
    quasi_static = wnoa_quasi_static.Prior(0.2, 3)  # base at the identity, straight strain
    _, wnoa_prior = make_wnoa_robot()
    ee = joints.EndEffector(gtsam.Pose3())
    ee.attach(quasi_static, 0.2, np.eye(6) * 1e-6)
    vis = new_scene(kind)
    vis.addPrior(quasi_static)
    vis.addPrior(wnoa_prior)
    vis.addJoint(joints.Joint(quasi_static, 0.2, wnoa_prior, 0.0, np.eye(6) * 1e-6))
    vis.addEndEffector(ee)
    with pytest.raises(ValueError):  # an end effector's joint is drawn by addEndEffector
        vis.addJoint(ee.joints()[0])
    with pytest.raises(TypeError):
        vis.addPrior(ee.endEffectorPrior())


# What spacetime raises where VTK cannot render (see Scene::attachRenderWindow and VideoRenderer::open).
NO_OPENGL = "cannot create an OpenGL 3.2 context"


def skip_if_cannot_render(error):
    """Skips the test if `error` says VTK cannot render here (no OpenGL 3.2, or an X-only VTK without a display)."""
    if NO_OPENGL in str(error) or "renders through X only" in str(error):
        pytest.skip(str(error))


WINDOW_SCRIPT = """
import sys, threading
sys.path.insert(0, sys.argv[2])
from conftest import batch_estimator, make_wnoa_robot  # first: loads a test OpenGL, if any (see conftest)
import spacetime as st
from spacetime import visualizer

_, prior = make_wnoa_robot()
estimator = batch_estimator()
estimator.addModel(prior)
options = st.SessionOptions()
options.end_time = 0.5
options.period = 0.25
session = st.Session(options)
window = visualizer.Visualizer(visualizer.VisualizerOptions(), host_mode=getattr(visualizer.HostMode, sys.argv[1]),
                              window_mode=visualizer.WindowMode.Offscreen)
window.addPrior(prior)
# The scene mesh, robot mesh, plot panel and runtime bar are built on the GUI thread when the session opens the window.
import os, tempfile
mesh = os.path.join(tempfile.mkdtemp(), "box.stl")
with open(mesh, "w") as f:
    f.write("solid box\\nfacet normal 0 0 1\\nouter loop\\nvertex 0 0 0\\nvertex 1 0 0\\nvertex 0 1 0\\nendloop\\nendfacet\\nendsolid box\\n")
window.addSTL(mesh, visualizer.MeshOptions(scale=0.1, color=[0.2, 0.6, 0.2], opacity=0.5))
window.addSTL(prior, mesh, 0.1, visualizer.MeshOptions(scale=0.01))
window.addPlotWidget(prior)
window.addRuntimeWidget()
window.sendMessage("hello", 200)
assert isinstance(window, st.interface.ViewerBase)
session.start(estimator, window)
window.sendMessage("from the control thread")
try:
    window.addPrior(prior)
    raise AssertionError("adding after Session.start must raise")
except RuntimeError:
    pass
session.joinEstimation()
assert session.finished()
closer = threading.Timer(0.5, window.requestClose)  # as the user closing the window, from another thread
closer.start()
session.join()
closer.cancel()
assert session.viewerExitCode() == 0
print("WINDOW-OK", flush=True)
"""


@pytest.mark.parametrize("host_mode", ["WorkerThread", "CallingThread"])
def test_session_runs_the_window_until_it_is_closed(host_mode, tmp_path):
    """In its own process, on the GUI thread the host mode picks (the main thread in CallingThread mode), offscreen."""
    import os
    import subprocess
    import sys

    if sys.platform == "darwin" and host_mode == "WorkerThread":
        pytest.skip("macOS only allows a GUI on the main thread")
    script = tmp_path / "window.py"
    script.write_text(WINDOW_SCRIPT)
    tests = os.path.dirname(os.path.abspath(__file__))
    result = subprocess.run([sys.executable, str(script), host_mode, tests], capture_output=True, text=True, timeout=120,
                            env=os.environ)
    if NO_OPENGL in result.stderr:
        pytest.skip(NO_OPENGL)
    assert "WINDOW-OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]
    assert result.returncode == 0, result.stderr[-2000:]


def test_video_renderer_options_are_checked(tmp_path):
    import spacetime as st
    options = visualizer.VisualizerOptions()
    for width, height in ((1, 100), (100, 0)):
        with pytest.raises(ValueError):
            visualizer.VideoRenderer(options, str(tmp_path / "a.mp4"), width, height)
    video = visualizer.VideoRenderer(options, str(tmp_path / "a.mp4"), width=161, height=91)
    with pytest.raises(ValueError):  # a video replays a finished run: a real-time session is refused
        video.setRunInfo(st.interface.RunInfo(period=0.1, real_time=True))
    video.setRunInfo(st.interface.RunInfo(period=0.1))
    assert isinstance(video, st.interface.ViewerBase)
    assert not video.isOnline()
    assert (video.width, video.height) == (160, 90)
    assert video.path == str(tmp_path / "a.mp4")
    assert video.framesWritten() == 0


def probe_frames(path):
    """(frames, width, height, fps) of the video at `path`, by ffprobe."""
    import subprocess
    output = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                             "stream=nb_read_frames,width,height,r_frame_rate", "-of", "default=noprint_wrappers=1", str(path)],
                            capture_output=True, text=True, check=True).stdout
    fields = dict(line.split("=", 1) for line in output.split())
    numerator, denominator = fields["r_frame_rate"].split("/")
    return int(fields["nb_read_frames"]), int(fields["width"]), int(fields["height"]), float(numerator) / float(denominator)


def test_session_renders_one_video_frame_per_estimation_tick(tmp_path):
    import shutil
    import spacetime as st
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)

    vis_options = visualizer.VisualizerOptions()
    path = tmp_path / "videos" / "run.mp4"
    video = visualizer.VideoRenderer(vis_options, str(path), width=320, height=240)
    video.addPrior(prior)
    video.addGroundPlane()
    try:
        session.start(estimator, video)
    except RuntimeError as error:
        skip_if_cannot_render(error)
        raise
    with pytest.raises(RuntimeError):  # registration ends when the session opens it
        video.addPrior(prior)
    session.join()

    assert video.framesWritten() == 3  # 0, 0.25, 0.5
    assert path.exists()
    assert probe_frames(path) == (3, 320, 240, pytest.approx(4.0))


def test_renderer_opens_and_closes_before_rendering(tmp_path):
    """Opening builds the views in an offscreen render window (VTK's headless backend without a
    display); closing before join renders nothing, so this needs no ffmpeg."""
    import spacetime as st
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)
    vis_options = visualizer.VisualizerOptions()
    path = tmp_path / "closed.mp4"
    video = visualizer.VideoRenderer(vis_options, str(path))
    video.addPrior(prior)
    video.addGroundPlane()
    try:
        session.start(estimator, video)
    except RuntimeError as error:
        skip_if_cannot_render(error)
        raise
    video.requestClose()
    session.join()
    assert video.framesWritten() == 0
    assert not path.exists()


def test_the_viewer_keeps_its_estimator_alive():
    """A viewer's views read its estimator, so the viewer keeps it alive (its C++ contract), whatever
    order Python frees the session, estimator and viewer in."""
    import gc
    import weakref

    import spacetime as st
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)
    vis_options = visualizer.VisualizerOptions()
    video = visualizer.VideoRenderer(vis_options, "unused.mp4")
    video.addPrior(prior)
    try:
        session.start(estimator, video)
    except RuntimeError as error:
        skip_if_cannot_render(error)
        raise
    video.requestClose()
    session.join()

    alive = weakref.ref(estimator)
    del estimator, session
    gc.collect()
    assert alive() is not None, "the viewer keeps it"
    del video
    gc.collect()
    assert alive() is None


def test_visualizer_from_an_estimator_must_be_opened_on_it():
    import spacetime as st
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    estimator.addModel(prior)
    assert estimator.models() == [prior]
    window = visualizer.Visualizer(estimator, window_mode=visualizer.WindowMode.Offscreen)
    window.addGroundPlane()  # drawn with the estimator's models
    with pytest.raises(ValueError):
        st.Session().start(batch_estimator(), window)


def test_renderer_from_an_estimator_takes_the_session_period(tmp_path):
    import shutil
    import spacetime as st
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")
    _, prior = make_wnoa_robot()
    estimator = batch_estimator()
    sensor = st.sensors.PoseSensor(prior, covariance=np.eye(6) * 1e-4)
    estimator.addModel(prior)
    estimator.addModel(sensor)
    options = st.SessionOptions()
    options.end_time = 0.5
    options.period = 0.25
    session = st.Session(options)
    path = tmp_path / "run.mp4"
    video = st.Renderer(estimator, str(path), width=320, height=240)  # no estimation period: the session's
    try:
        session.start(estimator, video)
    except RuntimeError as error:
        skip_if_cannot_render(error)
        raise
    session.join()
    assert video.framesWritten() == 3
    assert probe_frames(path) == (3, 320, 240, pytest.approx(4.0))

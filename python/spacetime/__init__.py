"""Continuum robot state estimation in space and time, on GTSAM.

The Python interface to the spacetime C++ library. GTSAM objects (gtsam.Pose3, gtsam.Values,
factors, noise models, ...) are GTSAM's own Python types, passed to and from the library as is.

Running the estimator:
    from spacetime import *
    estimator = Estimator()
    estimator.addModel(prior)        # priors, sensors, joints, end effectors, ...
    session = Session()              # the default (standalone) interface; or Session(SessionOptions())
    window = Visualizer(estimator)   # draws the estimator's models (robots, end effectors, joints, pose sensors)
    session.start(estimator, window) # with a window (any interface.ViewerBase)
    session.join()                   # estimates, and shows the window until it is closed
                                     # (on macOS, start and join from the main thread)

    video = Renderer(estimator, "run.mp4")  # no window (e.g. a notebook)
    session.start(estimator, video)
    session.join()                   # estimates, then writes run.mp4 (one frame per tick)

    window = Visualizer(VisualizerOptions())  # or draw only what is added to it
    window.addPrior(prior)

Top-level names: Estimator, EstimatorOptions, Session, SessionOptions, Visualizer
(visualizer.Visualizer), Renderer (visualizer.VideoRenderer) and VisualizerOptions.

    spacetime.setInterface("ros2")  # "default", "ros2" or "mujoco" (not implemented yet)
    session = spacetime.Session(options, ros_options)       # now the ROS2 session

spacetime.Session always creates a session of the interface selected last with setInterface,
however it was imported (`import spacetime`, `from spacetime import Session` or
`from spacetime import *`). It is a function returning an instance of that interface's session
class (spacetime.interface.Session or spacetime.interface.ros2.Session); use those classes for
isinstance checks.

Submodules:
    types       Base classes, each subclassable in Python: Model, StatefulModelBase, SensorBase,
                ActuatorBase, State, Node, NodeValues; Robot (a list of models),
                Measurement, KeyManager.
    continuum_robots.wnoa The white-noise-on-acceleration prior, its node values, nodes and grid states.
    continuum_robots.wnov The white-noise-on-velocity prior, its node values, nodes and grid states.
    continuum_robots.wnoa_quasi_static
                The quasi-static prior (WNOA in arclength only, for EstimatorOptions.quasi_static).
    joints      Joints between robots, and end effectors.
    sensors     Built-in sensors (pose, strain, gyroscope, accelerometer, IMU), their options,
                bias models and factors.
    actuators   Built-in actuators (KinematicTendon: a tendon whose measured length is compared
                with the path through its routing disks) and their factors.
    interface   The sessions behind spacetime.Session, SessionOptions, and the SnapshotHistory of
                the estimates.
    interface.ros2
                ROS2-specific helpers (if built with InterfaceROS2): init/shutdown rclcpp,
                SessionRosOptions, sensor nodes (pose from TF, gyroscope / accelerometer / IMU
                from sensor_msgs/Imu, tendon length from sensor_msgs/JointState), waitForTransform.
    utilities   Configuration loading and result export.
    visualizer  The visualizer window (Visualizer), the video renderer (VideoRenderer, no
                window), and visualizer.rviz: publishing the estimate for rviz2 (if built with
                InterfaceROS2).

Conventions (as in the C++ library): poses are T_ib (the body frame in the inertial frame),
and tangent vectors (strain, velocity) are in GTSAM's [rotational, translational] order.
"""

import os
import sys


def _add_dll_directories():
    """Windows: lets the extension and GTSAM's module find their DLLs (gtsam.dll, jsoncpp.dll, ...).

    Python does not search PATH for an extension's DLLs, only the directories registered with
    os.add_dll_directory: this package's, the bundled gtsam package's, and any `*.libs` folder a
    wheel repair tool (e.g. delvewheel) put next to them.
    """
    package = os.path.dirname(os.path.abspath(__file__))
    site = os.path.dirname(package)
    candidates = [package, os.path.join(site, "gtsam")]
    candidates += [os.path.join(site, name) for name in os.listdir(site) if name.endswith(".libs")]
    for directory in candidates:
        if os.path.isdir(directory):
            os.add_dll_directory(directory)


if os.name == "nt":
    _add_dll_directories()

from . import _build  # noqa: E402  -- what the extension was built with (generated)


def _load_pip_vtk():
    """Loads the libraries of the pip `vtk` wheel the extension links to (the wheels' visualizer, see
    pyproject.toml), so they are found whatever rpath the wheel repair tool left it.

    The extension is built against one exact VTK version, whose ABI it needs: another raises.
    """
    import importlib
    try:
        import vtkmodules
        from vtkmodules.vtkCommonCore import vtkVersion
    except ImportError as error:
        raise ImportError(f"spacetime needs the vtk package it was built against: pip install vtk=={_build.VTK_VERSION}") from error
    installed = vtkVersion.GetVTKVersion()
    if installed != _build.VTK_VERSION:
        raise ImportError(f"spacetime was built against vtk {_build.VTK_VERSION}, but vtk {installed} is installed: "
                          f"pip install vtk=={_build.VTK_VERSION}")
    if os.name == "nt":
        # The vtk wheel's DLLs are in site-packages/vtk.libs (where its repair tool put them).
        site_packages = os.path.dirname(os.path.dirname(os.path.abspath(vtkmodules.__file__)))
        for folder in (os.path.join(site_packages, "vtk.libs"), os.path.join(site_packages, "vtkmodules")):
            if os.path.isdir(folder):
                os.add_dll_directory(folder)
    # The VTK modules the renderer uses (spacetime's CMakeLists.txt, SPACETIME_VTK_COMPONENTS); each
    # loads its library and those it depends on.
    for module in ("vtkCommonCore", "vtkCommonDataModel", "vtkCommonExecutionModel", "vtkCommonMath", "vtkCommonTransforms",
                   "vtkFiltersCore", "vtkFiltersGeneral", "vtkFiltersSources", "vtkImagingCore", "vtkIOGeometry", "vtkIOImage",
                   "vtkRenderingCore", "vtkRenderingContext2D", "vtkRenderingContextOpenGL2", "vtkRenderingFreeType",
                   "vtkRenderingOpenGL2", "vtkInteractionStyle"):
        importlib.import_module(f"vtkmodules.{module}")


if _build.LINK_PIP_VTK:
    _load_pip_vtk()

import gtsam  # noqa: E402,F401  -- registers the GTSAM types the extension takes and returns

from . import _spacetime
from ._spacetime import (  # noqa: F401
    BatchTimings,
    BetweenFactorVector6,
    Estimator,
    EstimatorOptions,
    EstimatorSnapshot,
    LockedFactor,
    PhaseTimings,
    PosteriorCovariance,
    RuntimePhase,
    RuntimeStatistics,
)


def _register(name, module):
    """Makes the extension submodule `module` importable as spacetime.<name>, recursing into its submodules.

    Args:
        name: The dotted name below the package, e.g. "continuum_robots.wnoa".
        module: The pybind11 submodule of _spacetime registered under that name.
    """
    sys.modules[f"{__name__}.{name}"] = module
    for attribute in dir(module):
        child = getattr(module, attribute)
        if type(child) is type(module):
            _register(f"{name}.{attribute}", child)


types = _spacetime.types
continuum_robots = _spacetime.continuum_robots
joints = _spacetime.joints
sensors = _spacetime.sensors
actuators = _spacetime.actuators
interface = _spacetime.interface
utilities = _spacetime.utilities
_submodules = ["types", "continuum_robots", "joints", "sensors", "actuators", "interface", "utilities"]
visualizer = _spacetime.visualizer
_submodules.append("visualizer")
for _name in _submodules:
    _register(_name, getattr(_spacetime, _name))

SessionOptions = interface.SessionOptions
Visualizer = visualizer.Visualizer
Renderer = visualizer.VideoRenderer
VisualizerOptions = visualizer.VisualizerOptions

_INTERFACES = ("default", "ros2", "mujoco")
_interface = "default"


def _sessionClass(name):
    """The Session class of interface `name`, or raises if it is unknown, unimplemented or not built."""
    if name == "default":
        return interface.Session
    if name == "ros2":
        if not hasattr(interface, "ros2"):
            raise ImportError("spacetime was built without the ROS2 interface (InterfaceROS2=OFF).")
        return interface.ros2.Session
    if name == "mujoco":
        raise NotImplementedError("The MuJoCo interface is not implemented yet.")
    raise ValueError(f"Unknown interface {name!r}: expected one of {', '.join(map(repr, _INTERFACES))}.")


def setInterface(name):
    """Selects the interface spacetime.Session runs the estimator on.

    Args:
        name: "default" (the standalone interface: replays recorded data), "ros2" (live or
            rosbag estimation on ROS2 nodes) or "mujoco" (not implemented yet).

    Raises:
        ValueError: for an unknown name.
        NotImplementedError: for "mujoco".
        ImportError: for an interface spacetime was built without.
    """
    global _interface
    _sessionClass(name)
    _interface = name


def getInterface():
    """The name of the interface spacetime.Session currently runs on (see setInterface)."""
    return _interface


def Session(*args, **kwargs):
    """Creates a session of the interface selected with setInterface ("default" unless changed).

    Takes the arguments of that interface's session class: (options) for the default
    interface (spacetime.interface.Session), and (options, ros_options) for ROS2
    (spacetime.interface.ros2.Session). It looks the interface up on every call, so it follows
    setInterface however it was imported.

    Returns:
        An instance of the selected interface's session class.
    """
    return _sessionClass(_interface)(*args, **kwargs)

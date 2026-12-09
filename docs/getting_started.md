# Getting Started

This page introduces the library's concepts and shows minimal examples in C++ and Python. It assumes spacetime is installed: with `pip` (see [Quick Start](../README.md#quick-start)) or from source (see [Installation](../INSTALL.md)). The API reference documents every class.

## Core concepts

- **States.** A robot's state is a grid of nodes in time and arclength. Each node holds the variables estimated at its (time, arclength): for a WNOA robot, its pose, strain and velocity. The grid has a fixed number of nodes along its arclength (`nodes` evenly spaced over `length`, or chosen ones), and grows by one row of nodes at every estimation step. Between nodes, the state is interpolated, first in space and then in time, so it can be read at any (time, arclength). A state also holds *locks*, which fix a variable to a known value (e.g. a fixed base pose, `prior->state()->lock("pose", 0.0, Pose())`), or, without a value, to the initial guess the prior gives it when the node is first added (`prior->state()->lock("strain", 1.0)`). Add locks before the first estimate.
- **Models.** The estimator solves a maximum a posteriori (MAP) problem: it finds the state that best explains the prior knowledge of the robot and every measurement, by minimizing the sum of the factors' squared, covariance-weighted errors. Everything the estimator builds factors from is a `Types::Model`. Each `Estimator::estimate(time)` call runs two phases over the models, in the order they were added. First, `extendState` adds new variables (and optionally, factors on them). Then `getNewFactors` adds factors on variables that now exist (see `spacetime/estimator/types/Model.hpp`). There are three kinds of model:
  - A **prior** (a continuum robot model, the motion model) says how the state is expected to vary between neighbouring nodes in time and arclength without any data: the white-noise-on-acceleration `ContinuumRobots::WNOA::Prior<>(length, nodes, options)` (also `ContinuumRobots::WNOAModel<>`), white-noise-on-velocity `WNOVModel` and quasi-static `WNOAQuasiStaticModel`. A prior builds and owns its state (`prior->state()`), adds each new row of nodes, and links it to its neighbours with factors weighted by its covariances. Everything else about it is in its `PriorOptions` (`Prior::Options`): the base node's reference values, the covariances Q0..Q4, per-arclength covariance overrides and the factor options. The covariances default to tuned values (for WNOA, the experiment tuning of [1]). Keep a reference to the prior while it is in use.
  - A **measurement model** (a sensor, derived from `Sensors::SensorBase`) ties what a sensor reads to the state at the reading's (time, arclength), e.g. `PoseSensor`, `GyroSensor`, `AccelerometerSensor`, `IMUSensor`. It adds no variables of its own, other than an optional bias model.
  - An **actuation model** (an actuator, derived from `Actuators::ActuatorBase`, e.g. `KinematicTendon`) relates a measured input, such as a tendon's length, to the state at one or more arclengths. Each input becomes an estimated variable, tied to its measured value, so the input's uncertainty is counted once across every factor it enters.

  Joints and end effectors are models too, joining robots to each other (see [Joining robots](#joining-robots)).
- **Keys and values.** In GTSAM, every variable of the problem is named by a `gtsam::Key`, here a `gtsam::Symbol`: a character and an index (e.g. `p3`, the fourth pose; `s` is strain and `v` velocity). A `gtsam::Values` maps keys to their values, and is what the estimator solves for: `Estimator::getCurrentValues()` returns one. Each node registers its variables' keys (`Types::Node::key("pose")`, `keys()`), allocated by the estimator's `Types::KeyManager`, which also stamps each key with its node's time so a fixed-lag smoother knows when to marginalize it. `Types::NodeValues` is the typed view of one node's entries in a `gtsam::Values`: each prior's own are `<Prior>::NodeValues` (e.g. `ContinuumRobots::WNOA::NodeValues<Pose>`, also `Prior::ValuesType`, with `pose()`, `epsilon()` (strain) and `varpi()` (velocity)), read from a `gtsam::Values` with the node's `getValues(values)`, and returned by a prior's queries at any (time, arclength). The backbone runs along each node's body x axis: a straight robot has strain `[0, 0, 0, 1, 0, 0]` (`ContinuumRobots::straightStrain<Pose>()`), which is the default strain of the node values, and a prior warns when its nominal strain has another tangent axis.
- **Measurements.** A sensor or actuator is given measurements through its measurement queue (`addMeasurement`, or a `Types::Measurement` with an arclength, a time, a value and an optional covariance). At each estimate, the measurements up to that time become factors. A sensor returns an *inner factor* on the interpolated state, and the prior wraps that in the interpolation between the measurement's neighbouring nodes, so measurements need not fall on nodes and may be asynchronous. 6-vectors use GTSAM's [rotational, translational] ordering. Each factor is weighted by R⁻¹: R is the covariance the sensor was built with (every sensor and actuator constructor takes an optional `covariance`), or else the measurement's own `covariance`, which is optional when the sensor or actuator has one.
- **Results.** `Estimator::getCurrentValues()` returns the latest estimate as a `gtsam::Values`. `getSnapshot()` and `waitForSnapshotNewerThan()` give thread-safe access to published results (an `EstimatorSnapshot`), including covariances when `compute_covariance` is set. A prior queries its state at any (time, arclength) from a snapshot (`prior->query(time, arclength, snapshot)`, and `queryCovariance`), returning its `NodeValues`.

## A minimal example in C++

This example estimates one robot with a fixed base, a WNOA prior, and a pose sensor at its tip, in batch mode, through the standalone interface. The demos in `examples/` are complete versions of it (start with `examples/JointDemo.hpp`).

```cpp
#include <spacetime> // the whole library: the estimator, priors, sensors, joints, Spacetime::Session and Spacetime::Visualizer

using Pose = gtsam::Pose3;
using Prior = Spacetime::ContinuumRobots::WNOAModel<>; // WNOA::Prior<>: the white-noise-on-acceleration robot

// The robot: 0.4 m long with 5 nodes, its base fixed at the origin.
Prior::Options prior_options;                                      // the prior mean: identity pose, straight strain, at rest; the tuned weights
// or your own weights: prior_options.Q1 = ...; per-arclength ones: prior_options.overrides.overrideQ2(0.0, Q)
auto prior = std::make_shared<Prior>(0.4, 5, prior_options);       // the prior builds and owns the robot's grid state
prior->state()->lock("pose", 0.0, Pose());

// A pose sensor at the tip, its covariance R (GTSAM's [rotational, translational] order) weighting every measurement.
Eigen::MatrixXd R = Eigen::MatrixXd::Identity(6, 6) * 1e-6;
auto sensor = std::make_shared<Spacetime::Sensors::PoseSensor<Prior::ValuesType>>(prior, R);
const Pose measured_tip = /* e.g. from your tracker */ Pose();
sensor->addMeasurement(/*arclength*/ 0.4, /*time*/ 0.5, measured_tip.matrix()); // or with a covariance of its own (sensor built without R)

Spacetime::EstimatorOptions options;
options.smootherLag = Spacetime::Estimator::BATCH_LAG;               // batch; see "When to Use Each Solver" in the README
Spacetime::Estimator estimator(options);
estimator.addPrior(prior);
estimator.addSensor(sensor);

// Run it offline over [0, 1] s, one node row every 1/30 s.
Spacetime::SessionOptions session_options;
session_options.end_time = 1.0;
session_options.period = 1.0 / 30.0;
Spacetime::Session session(session_options);                         // the default (standalone) interface
session.start(estimator);                                             // replays what is loaded into its sensors' queues
session.join();                                                       // batch mode is solved here
const gtsam::Values &estimate = estimator.getCurrentValues();
```

To watch the run, give the session a visualizer built from the estimator. It draws every model it has a view for: robots, end effectors, joints and pose sensors.

```cpp
Spacetime::Visualizer visualizer(estimator); // or (estimator, options); Spacetime::Renderer renders a video instead
session.start(estimator, visualizer);
session.join();                              // estimates, then shows the window until it is closed
```

Priors, estimator options and sensor data can also be loaded from JSON configuration files with `Utilities::ConfigLoader` (`spacetime/estimator/utilities/ConfigLoader.hpp`) and replayed from CSV files with `Interface::Standalone::FileDataloader`. The [paper reproduction](../papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots/README.md) is set up this way.

See [the tutorials](tutorials.md) for more worked examples.

## The visualizer

The default visualizer is a VTK 3D view running on its own low-priority thread (see [Threading and interfaces](#threading-and-interfaces)). It draws the robot backbones, node frames, covariance ellipsoids, STL meshes, joints, end effectors and pose sensors. Around the view are a diagnostics overlay, a timeline (highlighting the sliding window, if any), a runtime bar (solve, graph construction and covariance timings), and an optional plot panel of the state with ±3σ bounds and ground truth, against time or arclength.

`Spacetime::Visualizer` (`Visualization::Default::VisualizerHost`, Python: `spacetime.Visualizer`) is the window a session runs. Built from an estimator (`Visualizer(estimator)`), it draws the estimator's models when the session opens it: the robots (WNOA, WNOV and quasi-static priors), end effectors, joints and pose sensors. `Visualization::Default::ModelViewRegistry` decides what each model is drawn as. Register a builder for a model type of your own with `ModelViewRegistry::add<ModelT>(pass, fn)`, or a robot view for another prior with `addRobot<PriorT>()`. In C++, a `VisualizerHost` built without an estimator draws what its `build` function adds. A Python `Visualizer(options)` draws what is added to it (`addPrior`, `addJoint`, `addEndEffector`). Both draw anything added on top of the estimator's models. In C++ the `build` function finds a robot's view with `Default::robotView(scene, *prior)`, e.g. to attach an STL mesh at an arclength (`ContinuumRobot::addSTL(path, arclength, MeshOptions)`) or plot it (`Default::PlotWidget`); in Python, register the robot (`addPrior`) before what attaches to it (`addSTL(prior, path, arclength, MeshOptions)`, `addPlotWidget`). A mesh can also stand in the scene on its own (`Default::SceneMesh(path, MeshOptions)`, Python: `addSTL(path, MeshOptions)`), its `MeshOptions::offset` then its pose in the world. `VisualizerHost::sendMessage` shows a message in the window, from any thread. The viewer takes the run's period, mode (real time or not) and sliding-window length from the session (`ViewerBase::setRunInfo`, called by `session.start`); none of them is a visualizer option. [Tutorial 5](tutorials.md) shows all of this.

Without a configured camera (`VisualizerOptions::cameras`), the window looks from (0.1, -1, 0.3) at (0, 0, 0.1), the defaults of `CameraOptions`, and R fits that view to the scene.

Nothing draws a ground plane by default. To get one, add a `Spacetime::Visualization::Default::GroundPlane(normal, position, size)` (position is the plane's centre, size the side of the square), call `Visualizer.addGroundPlane(visualizer.GroundPlaneOptions(...))` in Python, or set `visualizer.ground_plane` in a config and read it with `ConfigLoader::loadGroundPlaneOptions()`.

| Keys | Action |
|---|---|
| Space | Play / pause |
| ↑ / ↓ | Playback speed |
| ← / → | Step one estimation tick (offline) |
| `,` / `.` | Phase delay |
| L | Loop |
| Drag or click the timeline | Seek (offline) |
| R, `=` / `-`, O | Reset the camera, zoom, orbit |
| X | Save a screenshot to `<output>/screenshots/` |
| V | Record an mp4 of every tick to `<output>/videos/` (offline; needs ffmpeg) |
| H, Y | Toggle the panels, the timeline |
| `[` / `]`, T, C, A, G | Per robot: spatial interpolation points (3 by default), temporal interpolation, covariance (shown by default when the estimator computes it), node frames, meshes |
| M, J / K | Plot panel: switch mode, pick the node (or click a frame) |
| P | Toggle the ground plane (if one was added) |
| Q | Quit |

### Rendering a video without a window

`Spacetime::Visualization::Default::VideoRenderer` (Python: `spacetime.visualizer.VideoRenderer`) draws the same views into an offscreen render window and writes one frame per estimation tick of a finished run to an mp4, played in real time. It needs no display, so it works in a notebook (e.g. Google Colab) or on a server: VTK renders through EGL or, failing that, OSMesa (`apt-get install libosmesa6` on a machine with neither a display nor a GPU). It needs ffmpeg on `PATH`. It is a viewer like the window, so a session runs it:

```python
from spacetime import Renderer

video = Renderer(estimator, "run.mp4", width=1280, height=720)  # one frame per tick of the session's period
video.addGroundPlane()                                          # the same registration as Visualizer
session.start(estimator, video)
session.join()                                                  # estimates, then writes run.mp4
```

`visualizer.VideoRenderer(options, path)` draws only what is added to it. A renderer replays a finished run, so it refuses a real-time session.

Without a configured camera (`options.cameras`), the camera looks at the scene from the front and slightly above, and is fitted to everything the run shows. Each frame draws the estimate as it was at that tick, so a fixed-lag run is drawn throughout, not only within its last window. In C++, views you build yourself get this by binding `scene.snapshotSource(estimator)` (e.g. `ContinuumRobot::bindSnapshotSource`) instead of `estimator.getSnapshot()`. The demos take `--video <file>` to do the same. `ci/colab_test.ipynb` shows a video inline in a notebook with `IPython.display.Video(path, embed=True)`.

## Threading and interfaces

The interface layer (`spacetime/interface/`) defines what every interface builds on, and starts no threads itself: an `Interface::ClockBase`, `Interface::Dataloader` with a delivery watermark, an `Interface::EstimationSchedule` (when to estimate) and an `Interface::EstimatorDriver` (one `step(time)` per estimate). Each interface decides how threads are handled. The standalone interface runs these threads:

| Thread | Priority | Role |
|---|---|---|
| Control (`main()`) | default | Owns the lifecycle: builds the models, starts, stops and joins the other threads. |
| Estimator | highest: raised on macOS and Windows, default on Linux | `Standalone::EstimatorRunner`: steps the estimator once per period, paced by a `Standalone::PacingClockBase`. |
| Dataloader(s) | default | One `Standalone::ThreadedDataloaderBase` each (e.g. `Standalone::FileDataloader`), filling the models' measurement queues. |
| Visualizer GUI (optional, not with `--headless`) | lowered | `Visualization::Default::VisualizerHost`: owns the window's VTK objects and reads the estimator's published snapshots. It runs on its own thread on Linux, and on the control thread on macOS and Windows (see below). |
| Queries (optional) | lowered | Read results through `Estimator::getSnapshot()` / `waitForSnapshotNewerThan()`, or an `Interface::SnapshotHistory`. |

The estimator is always the highest-priority spacetime thread. It raises itself where the OS allows that without privileges (`prioritizeEstimatorThread`, on macOS and Windows), and every other spacetime thread lowers itself (`lowerCurrentThreadPriority`).

**Running a visualizer.** A session runs a viewer (any `Interface::ViewerBase`, e.g. the default visualizer's `VisualizerHost`) with `session.start(estimator, viewer)` and `session.join()`. `join()` shows the viewer until it is closed, and closing it stops the session. The viewer follows the session's `SessionOptions::real_time`, the one place a run's mode is declared: in real time it plays back live while the estimator runs, and otherwise it replays the run once estimation has ended. Call `session.joinEstimation()` first to report results before the replay. The viewer is opened before estimation starts and runs on the thread that calls `start()` and `join()`. Where its GUI thread runs depends on `Visualization::Default::HostMode`:

- `WorkerThread` (the default on Linux): a thread of the host's own, lowered for good.
- `CallingThread` (the default on macOS and Windows): the control thread. It is lowered only while the window is shown, when the estimator thread already exists, and restored afterwards. macOS only allows a GUI on the process's main thread, so there `start()` and `join()` must be called from the main thread. On Linux an unprivileged thread cannot raise its priority back, which is why Linux uses `WorkerThread`.

Offline (`Standalone::SteppedClock`), the estimator steps as fast as possible and waits at each step until every dataloader has delivered its data up to that step, so results are deterministic. In real time (`Standalone::WallClock`, `SessionOptions::real_time = true`), it never waits for data.

Interfaces are build-time options, each implementing the layer under `spacetime/interface/<name>/`:

| Option | Default | Interface |
|---|---|---|
| `InterfaceStandalone` | `ON` | Replays recorded data, either as fast as possible or in real time. Used by the demos and the Python bindings. |
| `InterfaceROS2` | `OFF` | Live (or rosbag) estimation on ROS2 nodes: an estimator node, one node per sensor, and a snapshot publisher for rviz2, all in one process. ROS executors own the threads. |
| `InterfaceMujoco` | `OFF` | Live, through Mujoco. Not implemented yet. |

**Selecting an interface.** Downstream code links `spacetime::interfaces`, includes the package-level `<spacetime>` header, and runs the estimator through `Spacetime::Session`. The interface is chosen at compile time by its template argument, one of `Spacetime::INTERFACE_STANDALONE` (the default), `Spacetime::INTERFACE_ROS2` and `Spacetime::INTERFACE_MUJOCO` (not implemented yet). Selecting an interface spacetime was built without is a compile error. A `Session` is constructed from `Spacetime::SessionOptions` and is run with `start(estimator)` / `requestStop()` / `join()` (`spacetime/interface/InterfaceConcept.hpp` documents every hook). `start(estimator)` reads the estimator's measurement queues itself, so every model and measurement added before it is covered. Measurement observers (e.g. a visualizer) can subscribe at any point and see each measurement exactly once:

```cpp
#include <spacetime>

Spacetime::SessionOptions options; // start_time, end_time, period, real_time
Spacetime::Session session(options); // the default interface; Spacetime::Session<Spacetime::INTERFACE_ROS2> for ROS2
session.start(estimator);            // or session.start(estimator, viewer): see "Running a visualizer" above
session.join();
```

`Spacetime::Session<I>` is that interface's own session (it derives from e.g. `Interface::Ros2::Session`), so interface-specific constructor arguments and methods are available too. In Python, `spacetime.Session` and `spacetime.SessionOptions` work the same way, and `spacetime.setInterface("ros2")` (`"default"`, `"ros2"` or `"mujoco"`) selects the interface at runtime.

### ROS2

With `-DInterfaceROS2=ON` (build in a shell where a ROS2 distribution is sourced), `Spacetime::Session<Spacetime::INTERFACE_ROS2>` (`spacetime/interface/ros2/Interface.hpp`) runs the estimator on ROS2 nodes. It is provided as a library, with no launch files or ROS package: you write your own `main()`, which:

- calls `rclcpp::init`, builds the estimator, and creates `Spacetime::Session<Spacetime::INTERFACE_ROS2> session(options, ros_options)` (`ros_options` is an `Interface::Ros2::SessionRosOptions`)
- calls `session.addPoseSensor(...)` once per pose sensor, given the sensor's measurement queue and its `PoseSensorOptions` (parent and child TF frames, offset, arclength, covariance and mask)
- calls `session.addGyro(...)`, `session.addAccelerometer(...)` or `session.addIMU(...)` once per gyroscope, accelerometer or IMU sensor, given its queue and its `ImuSensorOptions` (topic, optional frame id, arclength, covariances and mask), and `session.addKinematicTendon(...)` once per `KinematicTendon`, given its queue and its `KinematicTendonOptions` (topic, joint name, variance, and the scale and offset from joint position to tendon length)
- optionally adds a `Spacetime::Visualization::Rviz::SnapshotPublisherNode` with `session.addNode(...)`
- then calls `start(estimator)` and `join()`

What runs:

- **Estimator node.** It estimates on a timer of the ROS clock, so it follows `use_sim_time` and a rosbag's `/clock`.
- **Pose sensor nodes.** Each reads `tf2_msgs/TFMessage` on `/tf`. Only the direct parent→child transform is matched; there is no chain lookup.
- **IMU sensor nodes.** Each reads `sensor_msgs/Imu` and queues the angular velocity (gyroscope), the linear acceleration (accelerometer) or both (IMU), in the message's sensor frame. The mounting offset belongs to the estimator sensor's options. The covariance comes from the options, or from each message with `use_message_covariance`.
- **Tendon nodes.** Each reads `sensor_msgs/JointState` and queues the position of its named joint, scaled and offset to a tendon length.
- **Snapshot publisher (optional).** It publishes `geometry_msgs/PoseArray` on `spacetime/<robot>/poses`, a `visualization_msgs/MarkerArray` on `spacetime/markers` (backbone tubes, joints, covariance ellipsoids), and the node frames on `/tf`, for rviz2.

`Spacetime::Interface::Ros2::waitForTransform()` helps to initialise a prior from TF before starting. The same API is available from Python: `spacetime.setInterface("ros2")` makes `spacetime.Session` the ROS2 session, and the ROS-specific helpers are in `spacetime.interface.ros2` and `spacetime.visualizer.rviz`.

## Joining robots

A `Spacetime::Joints::Joint` (`spacetime/estimator/joint_models/Joint.hpp`) is a model that joins two robots. It holds the point at arclength `s_a` on robot A to the point at `s_b` on robot B, optionally through an offset `T_AB` (`T_B = T_A T_AB`). It softly constrains either the full pose (`JointType::Rigid`) or only the position (`JointType::Spherical`). It also constrains the velocities of the two points whenever both robots have them. The joint points may lie between nodes. The offset covariance must be positive-definite, so hard constraints are not supported. Construct the robots' priors first:

```cpp
auto joint = std::make_shared<Spacetime::Joints::Joint<WNOAPrior, WNOAPrior>>(
    robot_a, s_a, robot_b, s_b, offset_covariance, options); // options: type, offset, velocity_sigma_floor
estimator.addModel(joint);
```

Several robots can also attach to one `Spacetime::Joints::EndEffector` (`spacetime/estimator/joint_models/EndEffector.hpp`). This is a rigid body with no length, holding only a pose and a velocity, linked over time by GTSAM's WNOA motion factors. It has no anchor of its own: the robots attached to it position it, and estimating it with none attached throws. It owns its prior and its joints, so a single `addModel` registers all of them:

```cpp
auto platform = std::make_shared<Spacetime::Joints::EndEffector<Spacetime::Joints::EndEffectorNode<gtsam::Pose3>>>(initial_pose);
platform->attach(robot_prior, s, offset_covariance, options); // options.offset = T_point_ee; returns the Joint
estimator.addModel(platform);
```

## Python

The smallest program shows an empty estimator in a window:

```python
from spacetime import *

estimator = Estimator()
session = Session()
window = Visualizer(estimator)
session.start(estimator, window)
session.join()
```

The `spacetime` Python package exposes the library: the priors (`continuum_robots.wnoa`, `continuum_robots.wnov`, `continuum_robots.wnoa_quasi_static`, each with its `NodeValues`, grid state, `PriorOptions` and `Prior`; `continuum_robots.WNOAModel`, `WNOVModel` and `WNOAQuasiStaticModel` name the priors), sensors, actuators (`actuators.KinematicTendon`), joints and end effectors, the estimator, the standalone session and the visualizer, with all of their options. GTSAM objects (`gtsam.Pose3`, `gtsam.Values`, factors, noise models) are GTSAM's own Python types. To install it, see [Quick Start](../README.md#quick-start) (prebuilt wheels) or [Python bindings](../INSTALL.md#python-bindings) (from source).

As in C++, a robot is its prior (e.g. `wnoa.Prior(length, nodes, options)`), which builds and owns its grid state (`prior.state()`, which holds its locks), and sensors, actuators and joints are built on the prior. Keep a reference to each prior while it is in use. A `PriorOptions` field that is a matrix reads as a read-only array, so assign a whole matrix (`options.Q1 = ...`). `python/examples/kinematic_tendon.py` puts these together:

```python
import numpy as np
from spacetime import *

estimator = Estimator()
prior = continuum_robots.wnoa.Prior(length=1.0, nodes=5, options=continuum_robots.wnoa.PriorOptions())  # identity base, straight, the tuned covariances
prior.state().lock("pose", 0.0)    # without a value: held at its initial guess
estimator.addPrior(prior)

tendon = actuators.KinematicTendon(prior, radius=0.01, angle=0.0, termination=1.0, discretization=0.2)
# or through disks at chosen arclengths: actuators.KinematicTendon(prior, radius=0.01, angle=0.0, arclengths=[0.0, 0.3, 0.8, 1.0])
tendon.addMeasurement(time=0.0, value=1.1, covariance=1.0)  # a tendon length
# or give the tendon its variance once: actuators.KinematicTendon(prior, ..., covariance=1.0), then Measurement(time=0.0, value=1.1)
estimator.addActuator(tendon)

session = Session()
session.start(estimator)
session.join()

# To watch it, give the session a window (on macOS, from the main thread):
window = Visualizer(estimator)  # draws the estimator's models
session = Session()
session.start(estimator, window)
session.join()  # shows the window until it is closed; Ctrl-C closes it too
```

### Writing models in Python

Every C++ base class can be subclassed in Python:

- `types.Model`
- `sensors.SensorBase` (override `getFactor`)
- `actuators.ActuatorBase`
- `types.StatefulModelBase` (e.g. a prior: override `extendState`)
- `types.State`, `types.Node` and `types.NodeValues`
- the built-in priors and sensors

`types.Robot` is a plain list of models, for `Estimator.addRobot`. Python models build their factors from existing C++ factors, either GTSAM's (e.g. `gtsam.PriorFactorPose3`) or the library's (`sensors.PoseFactor`, `sensors.StrainFactor`, `sensors.GyroFactor`), so factor evaluation stays in C++:

```python
import gtsam
from spacetime import sensors, types

class MyPoseSensor(sensors.SensorBase):
    def getFactor(self, measurement):
        noise = self.noiseModel(measurement, 6)  # from the sensor's covariance R, else the measurement's
        return sensors.PoseFactor(noise, gtsam.Pose3(measurement.value), measurement.mask)

sensor = MyPoseSensor(prior, covariance=np.eye(6) * 1e-4)  # or MyPoseSensor(prior): each measurement's own
```

## Demos

For shorter examples, one idea each, see the [Tutorials](tutorials.md) (`examples/tutorials/tutorialN.cpp`, `python/examples/tutorials/tutorialN.py`), built into `build/examples/` with the demos.

The C++ demos are built into `build/examples/` along with the standalone interface. Each runs a batch estimate, prints how well every joint holds, and replays the result in the visualizer. `--headless` skips the visualizer, and `--output <dir>` writes the estimate to `<dir>` (used by the Python regression test).

```bash
./build/examples/robot_joining [--headless]           # robot A's tip joined to robot B's mid-point through a short link; B is driven into an S shape
./build/examples/stewart_gough [--headless]           # six legs of a Stewart-Gough platform, their tips attached to an end effector, actuated by elongation
./build/examples/robot_joining_parallel [--headless]  # two fixed-base legs whose tips share an end effector, swung 27 cm sideways; only the end effector's pose is measured
./build/examples/bucky_ball [--headless]              # stress test: a bucky ball of 90 robots joined through 60 end effectors, pressed from the top
```

In the visualizer, a joint is drawn as a black cylinder between the joined points, or as a black sphere when it has no offset. An end effector is drawn as a coordinate frame. `N` toggles the joints, `E` the end-effector frames, `B` the robot backbones, and `S` the sensors.

The demos have Python ports in `python/examples/` (`robot_joining.py`, `robot_joining_parallel.py`, `stewart_gough.py`, `bucky_ball.py`, with the same options). `custom_sensor.py` shows a sensor and a model written in Python, and `kinematic_tendon.py` a robot with a pose sensor and a tendon. `python/tests/test_demo_regression.py` checks that the Python ports reproduce the C++ demos' estimates.

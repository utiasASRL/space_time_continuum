# Change Log

All notable changes to this repository will be documented here, with possible breaking changes highlighted. This repository is still under development, with breaking changes occurring semi-regularly. We hope to solidify the user-facing API and reduce the number of breaking changes moving forward.

## Dec 10, 2026

- `SessionOptions::clock` (Python: `SessionOptions(clock=...)`): a session can follow an external clock, e.g. a simulator's time, given as a function (any callable in Python) returning the current time. The session estimates as the clock passes each period, stamps each estimate with its schedule time, and waits while the clock stands still, so pausing the simulator pauses estimation and its viewer. The run is live, as in real time: the viewer plays back live, batch estimators are rejected, and `real_time` is ignored. It is backed by the new `Interface::Standalone::ExternalClock`. Standalone interface only: the ROS2 session already follows `/clock`, and rejects a clock with `std::invalid_argument` (Python: `ValueError`).
- Python's `SessionOptions` takes every option by keyword: `SessionOptions(start_time=..., end_time=..., period=..., real_time=..., clock=...)`.
- A real-time standalone session now ends right after its last estimate, instead of waiting out one more period. Its first estimate also waits for the clock to reach the start time.
- New `PacingClockBase::stampsOnSchedule()`, which says whether estimates take their schedule time or the clock's reading after each wait. The default keeps today's behaviour for `SteppedClock` and `WallClock`.
- Fixed: a real-time run could fail at random with `IndeterminateLinearSystemException`, or diverge before it, on a slow or loaded machine. An estimate that woke late, just before the next schedule boundary (or just past it), was followed by another right away. That put two node rows a fraction of a millisecond apart, which leaves the prior's time factors ill-conditioned. Real-time estimates are now at least half a period apart, in the standalone interface (`EstimationSchedule::kMinGap`) and in the ROS2 one, which skips a timer tick that comes too soon after the last estimate.
  - **Breaking:** `Interface::EstimationSchedule::next(now)` is now `next(now, last)`, `last` being the time of the estimate just made.

## Dec 9, 2026

- Tutorials: fourteen short programs, one idea each, in `examples/tutorials/tutorialN.cpp` and `python/examples/tutorials/tutorialN.py`, listed in [docs/tutorials.md](docs/tutorials.md). They cover a first robot, joints and end effectors, covariance overrides, options, online estimation, custom sensors, actuators, priors and nodes, ROS2, the visualizer, queries, a constant estimated with a constant bias, and an unknown estimated with a bias model. `python/tests/test_tutorials.py` runs them all. Their files are in the new `assets/examples/` folder: two STL meshes and an RViz configuration (`spacetime.rviz`).
- `Biases::ConstantBias<T>` (`spacetime/estimator/bias_models/ConstantBias.hpp`; Python: `sensors.ConstantBias3`, `sensors.ConstantBiasPose3`, with `ConstantBiasOptions3`/`ConstantBiasOptionsPose3`): a bias that does not change, e.g. a sensor's extrinsic found by calibration. It adds one variable, with a prior, at the first estimate, and none after; `key()` gives it to a sensor's factors, and `query(values)` and `covariance(posterior)` read it without a time or arclength. `Types::KeyManager::restamp` moves its key to each estimate's time, so a fixed-lag smoother never marginalizes it.
- `Sensors::RelativePointFactor` (Python: `sensors.RelativePointFactor`): a point seen from a pose, error T^-1 p - measured, for sensors of one's own.
- A `PlotWidget` built from named states draws each state's ground truth: `NamedState::ground_truth`, (time, components) pairs drawn over the state's first variable. In Python, `addBiasPlot(bias, name, ground_truth)` plots a `BiasModel3` or `BiasModelPose3` this way.
- Python: `sensors.BiasModelPose3`, `BiasOptionsPose3` and `BiasNodeValuesPose3` (a `BiasModel<gtsam::Pose3>`). `BiasModel3` and `BiasModelPose3` can now be constructed (`options`, `arclength`) and added to an estimator as models of their own, and their `weights(time)` give a sensor the bias node keys around a time.
- STL meshes in the scene, not attached to a robot: `Visualization::Default::SceneMesh(path, MeshOptions)`, or `addSTL(path, MeshOptions)` in Python. G toggles them together with the robots' meshes.
- New `Visualization::MeshOptions` (`scale`, `offset`, `color`, `opacity`), shared by robot and scene meshes. In Python, `visualizer.MeshOptions(scale=..., offset=..., color=..., opacity=...)`.
  - **Breaking:** `ContinuumRobot::addSTL(path, arclength, scale, offset)` is now `addSTL(path, arclength, MeshOptions = {})`. In Python, `addSTL(prior, stl_path, arclength, scale, offset, color)` is now `addSTL(prior, stl_path, arclength, options=MeshOptions())`.
- The session alone declares how a run goes, and the viewer follows it.
  - The session hands its viewer an `Interface::RunInfo` (period, `real_time`, the estimator's sliding-window length) before opening it, through the new `ViewerBase::setRunInfo`.
  - **Breaking:** `VisualizerOptions::online`, `estimation_period` and `estimator_window` are removed, as is `ViewerBase::setEstimationPeriod`. A viewer built without a session (`Scene`, `Default::Visualizer`) takes a `RunInfo` constructor argument.
  - `VideoRenderer` refuses a real-time session with `std::invalid_argument`, as a video replays a finished run.
- **Breaking:** `VisualizerOptions::show_info_label` is removed. It was never read.
- `SessionOptions::UNTIL_STOPPED` (Python too) as `end_time` runs a session until `requestStop()` or until its window closes. Without preloaded data, a real-time session would otherwise end at once.
- Factor hooks on `WNOA::Prior` (overridable from Python too): `unaryFactors`, `timeFactors`, `spaceFactors` and `nodeFactors`. Overriding one changes part of the prior without copying `extendState`. The defaults build the same factors as before. `nodeFactors` (empty by default) is where a custom node's extra variables get their factors.
- A batch solve ordered with METIS falls back to COLAMD, with an info message, when the graph has unlinked parts (e.g. a custom node's variables tied only to each other), which crashed METIS.
- Typed snapshot queries on grid priors:
  - `query(time, s, snapshot)` returns the prior's node values, or null outside the snapshot;
  - `queryCovariance(time, s, snapshot)` returns `{values, conditional, posterior}`.

  Both are in Python too, as overloads that take a snapshot.
- New `Visualization::Default::robotView(scene, prior)`, which finds the view drawn for a prior (e.g. to attach a mesh or a plot panel to it in a `build` function), and `Scene::modelView(model)`.
- New `Interface::Ros2::init(argc, argv)`, `shutdown()` and `ok()`, so a C++ program needs no rclcpp include of its own.
- New visualizer defaults:
  - Covariance ellipsoids are shown when the snapshot carries a posterior covariance (`EstimatorOptions::compute_covariance`), and hidden otherwise. C still toggles them, and after that the choice holds. New `ContinuumRobot::covarianceShown()`.
  - Without a configured camera, the window starts at `CameraOptions`' default viewpoint, now position (0.1, -1, 0.3) looking at (0, 0, 0.1), instead of VTK's view from above. R looks from that direction, backed off to fit the scene, as the video renderer already did.
  - `RobotOptions::spatial_interpolation_points` defaults to 3 (was 0).
- New in Python:
  - `addPlotWidget(prior, ground_truth_sensors)` and `addRuntimeWidget()` on `Visualizer` and `VideoRenderer`;
  - `Visualizer.sendMessage(message, duration_ms)` and `hideMessage()`, also `VisualizerHost::sendMessage`/`hideMessage` in C++. Both are safe from any thread.

## Dec 7, 2026

- The Python package ships type stubs (`.pyi`, with `py.typed`), so editors and type checkers resolve `spacetime.sensors`, `spacetime.continuum_robots.wnoa` and the other submodules, and show the bindings' signatures and docstrings. They are generated by `python/generate_stubs.py` (CMake target `python-stubs`, needs `pybind11-stubgen`) and checked in; `python/tests/test_stubs.py` checks they are current.
- Python's factories `sensors.PoseSensor`, `StrainSensor`, `GyroSensor`, `AccelerometerSensor`, `IMUSensor` and `actuators.KinematicTendon` are overloaded per prior type, so their result's class (e.g. `PoseSensorWNOA` for a `wnoa.Prior`) is known statically. Behaviour is unchanged: another prior still raises `TypeError`.
- Python signatures (in `help()` too) no longer show C++ type names for `types.StatefulModelBase.queryCovariance` (`PosteriorCovariance`) and `utilities.ConfigLoader.loadVisualizerOptions`/`loadGroundPlaneOptions` (the visualizer's options), whose classes are now bound before them.

## Dec 4, 2026

- `addMeasurement` on every sensor, actuator and `MeasurementQueue` also takes a measurement's constructor arguments: `addMeasurement(arclength, time, value, covariance = {})` and `addMeasurement(arclength, time, value, covariance, mask)`, so a `Measurement` no longer needs to be built first. Python has the same two, plus the keyword-only form of `Measurement`: `tendon.addMeasurement(time=0.0, value=1.1, covariance=1.0)`.
- Simpler set-up. The prompt's smallest program now runs: `from spacetime import *; estimator = Estimator(); session = Session(); window = Visualizer(estimator); session.start(estimator, window); session.join()`.
  - New visualizers built from an estimator draw every model they have a view for: robots (WNOA, WNOV and quasi-static priors), end effectors, joints and pose sensors. These are `VisualizerHost(estimator, ...)`, `VideoRenderer(estimator, ...)`, `Default::Visualizer(estimator, ...)` and `Scene::addModelViews(estimator)`, and in Python `Visualizer(estimator)` and `VideoRenderer(estimator, path)`. The host and renderer build their views when the session opens them, so models added after construction are drawn too.
  - The drawing is extensible through `Visualization::Default::ModelViewRegistry` (`ModelViews.hpp`): `add<ModelT>(pass, fn)` registers a builder for a model type, and `addRobot<PriorT>()` registers a robot view for another grid prior.
  - New `Estimator::models()` (Python too).
  - `Scene`, `Default::Visualizer` and `VisualizerHost` default their options. In Python, `Visualizer()` takes no arguments.
  - A session passes its period to its viewer before opening it (new `ViewerBase::setEstimationPeriod`, and `period()` on every interface's Session and in the `InterfaceType` concept). Viewers built from an estimator fill in `estimation_period` and `estimator_window` themselves. `VisualizerHost::open(estimator, ...)` now fills in `estimator_window` in C++ too.
  - **Breaking (custom interfaces only):** an interface's Session must provide `double period() const`.
- Top-level names: `#include <spacetime>` (`spacetime/Types.hpp`, the one alias file) adds `Spacetime::Visualizer` (`Visualization::Default::VisualizerHost`, with the standalone interface), `Spacetime::Renderer` (`VideoRenderer`) and `Spacetime::VisualizerOptions`, next to `Spacetime::Estimator`, `Session` and `SessionOptions`. Python adds `spacetime.Visualizer`, `Renderer` and `VisualizerOptions`, so `from spacetime import *` brings all of them in.
  - `Spacetime::Visualizer` names the host (the viewer a session runs), not `Visualization::Visualizer` (the window class).
- Every sensor optionally takes its measurement covariance R, as a trailing `covariance` argument: `PoseSensor`, `StrainSensor`, `GyroSensor`, `AccelerometerSensor` (3x3), and `IMUSensor` (6x6, whose diagonal blocks go to its gyroscope and accelerometer). In Python it is `covariance=None`.
  - With R, every factor is weighted by R⁻¹, and `Measurement::covariance` is optional and ignored. Without R, each measurement's own covariance is used, as before.
  - New `SensorBase::covariance()`, `measurementCovariance(measurement)` and `noiseModel(measurement, dim)`, for custom sensors too. A sensor built with neither covariance, or with one of the wrong size, throws `std::invalid_argument` (Python: `ValueError`) instead of failing inside GTSAM.
  - `Measurement(arclength, time, value)` needs no covariance (Python: `covariance` defaults to `None`).
  - Actuators take one too: `ActuatorBase(stateful, arclengths, input_dim, input_symbol, covariance)` and `KinematicTendon(..., covariance)`, where R (input_dim x input_dim, 1x1 for a tendon's length variance) ties every input to its measurement. In Python it is `covariance=None`, and a tendon also accepts a number. New `ActuatorBase::covariance()` and `measurementCovariance(measurement)`.
- **Breaking:** `prior_models/` is renamed `continuum_robot_models/` (with its aggregation header), the `Priors::` namespace `ContinuumRobots::`, and Python's `spacetime.priors` `spacetime.continuum_robots`. New short names: `ContinuumRobots::WNOAModel<N>`, `WNOVModel<N>` and `WNOAQuasiStaticModel<N>` (Python: `continuum_robots.WNOAModel`, etc.).
- **Breaking:** model base classes moved to their kind's folder and namespace:
  - `Types::SensorBase` → `Sensors::SensorBase` (`sensor_models/SensorBase.hpp`)
  - `Types::ActuatorBase` and `Types::ActuatorState` (with `InputKeys`, `InputNode`, `InputNodeValues`) → `Actuators::` (`actuation_models/`)
  - `Types::ContinuumRobotState` and `nodeIndexAt` → `ContinuumRobots::` (`continuum_robot_models/ContinuumRobotState.hpp`)
  - Python: `types.SensorBase` → `sensors.SensorBase`, `types.ActuatorBase` → `actuators.ActuatorBase`.
  - `Measurement`, `MeasurementQueue` and `InterpolatedKeys` stay in `Types`, since the core `StatefulModelBase` uses them.
- **Breaking:** the untyped stateful model base `Types::StatefulModelBase<>` (an explicit specialization of the template) is now its own class, `Types::StatefulBase`, which `StatefulModelBase<StateT>` derives from. Replace `StatefulModelBase<>` with `StatefulBase`; the template no longer has a default argument, so old uses fail to compile. Python's `types.StatefulModelBase` is unchanged. The documentation's inheritance graphs now connect `Model` to every prior, bias, end effector and actuator.
- **Breaking:** renamed so that a `Base` suffix means abstract:
  - `Types::MeasurementBase` → `Measurement`, `NodeBase` → `Node`, `NodeValuesBase` → `NodeValues`
  - `Types::StatefulModel` → `StatefulModelBase`, `ContinuumRobots::GridPrior` → `GridPriorBase`
  - `Interface::Clock` → `ClockBase`, `Interface::Viewer` → `ViewerBase`
  - `Standalone::PacingClock` → `PacingClockBase`, `Standalone::ThreadedDataloader` → `ThreadedDataloaderBase`
  - The headers are renamed to match. Python names follow, with no deprecated aliases.
- **Breaking:** `FBGSensor` → `StrainSensor` (`FBGSensorValuesType` → `StrainSensorValuesType`; Python `StrainSensorWNOA`, `StrainSensorQuasiStatic` and the `sensors.StrainSensor` factory). Config files may give the sensor type as `"strain"`, and `"fbgs"` still loads.
- **Breaking:** nothing under `spacetime/` is in the global namespace any more. `tests/NamespaceHygieneTests.cpp` enforces this.
  - `KeyManager` → `Types::KeyManager`.
  - `loadCsv`, `readNumericArray`, `loadArrayData`/`saveArrayData`, `stoX`, `CSVReader` and `safeRead` → `Spacetime::Utilities`.
  - The logger (`info()`, `warning()`, `error()`, `debug()`, `Logger`, `LogLevel`, ...), `ZERO`, `EYE`, `validate*`, `invert*`, `printSparsity` and `getFullRankProjection` → `Spacetime::internal`, which is not public API and not bound in Python. The `TOLERANCE` macro is now `Spacetime::TOLERANCE`, and `MDEG2RAD` is now `internal::MDEG2RAD`. The `COLOR_*` macros stay.
  - The helper namespaces `detail` and `Detail`, `RuntimeFormatting` and `BayesTreeCovariance` moved into `Spacetime::internal`. `WNOA::detail::tunedCovariances` → `internal::wnoaTunedCovariances`.
  - The sensors' value-type concepts are named concepts in `Sensors` (`PoseSensorValuesType`, `StrainSensorValuesType`, `GyroSensorValuesType`), no longer anonymous-namespace ones.
- **Breaking:** priors, interpolators and end effectors are templated on their node type, constrained by a concept in their namespace (`WNOA::NodeType`, `WNOV::NodeType`, `WNOAQuasiStatic::NodeType`, `Joints::EndEffectorNodeType`). A node derived from a prior's own may register more variables: interpolation leaves them out, and the new `Types::Node::initializeVariables` gives them their initial guesses. See "Custom node types" in the getting-started guide and `tests/CustomNodeTests.cpp`.
  - `WNOA::Prior<gtsam::Pose3>` becomes `WNOA::Prior<>` (or `WNOA::Prior<WNOA::Node<Pose>>`), and the same goes for `WNOV`, `WNOAQuasiStatic`, their `Interpolator`s, `Joints::EndEffector`, `EndEffectorPrior` and `EndEffectorInterpolator`.
  - Only `Prior<CustomNode>` is accepted, not `Prior<ContinuumRobotState<CustomNode>>`. Python binds the stock Pose3 nodes only.
  - New concepts `ContinuumRobots::GridPriorType` and `Pose3GridPriorType` constrain `Joint`, `KinematicTendon` and the accelerometer, replacing their `static_assert`s.
  - Interpolation corners now use a node's `interpolatedKeys()` rather than all of its `keys()`. This fixes a crash with nodes that hold extra variables.

- **Breaking:** the WNOA, WNOV and quasi-static priors build and own their grid state, as biases, actuators and end effectors already did. Each has two constructors, `Prior(length, nodes, options)` and `Prior(arclengths, options)` (Python: `wnoa.Prior(length, nodes, options)`, `wnoa.Prior(arclengths, options)`), and the state is reached through `prior->state()` (e.g. for locks, added before the first estimate). Constructing a `ContinuumRobotState` and passing it in is no longer possible for these priors; custom priors still pass their own state to `GridPrior` / `StatefulModel<StateT>`.
  - **Breaking:** every other constructor argument moved into the prior's options, now `PriorOptions<Pose>` (`Prior::Options`): WNOA's `base_start_point`, `Q0`..`Q4` and `overrides`; WNOV's `T0`, `epsilon0` (default: straight), `Q0`..`Q2` and `overrides`; the quasi-static prior's `base_start_point`, `Q0`, `Q2` and `overrides`, alongside the existing flags. The covariances default to the tuned values (identity for WNOV).
  - **Breaking:** `Prior::DefaultCovariances()` (and Python's `DefaultCovariances()`) is removed from these priors: a default `PriorOptions` holds the same values. `EndEffectorPrior::DefaultCovariances()` is unchanged.
  - **Breaking:** `ConfigLoader::loadWNOAPriorOptions<Pose>()`, `loadWNOVPriorOptions<Pose>()` and `loadWNOAQuasiStaticPriorOptions<Pose>()` return the complete options (initial condition, weights, overrides and flags), replacing `loadWNOAPrior`, `loadWNOVPrior`, `loadWNOAQuasiStaticPrior` and the three `load*CovarianceOverrides`. A weight missing from the config now keeps the tuned default rather than the value the caller passed in. The node spacing in time is read by the new `loadPriorTimePeriod(fallback)`.
  - `ContinuumRobotState`'s constructors throw `std::invalid_argument` (Python: `ValueError`) for fewer than 2 nodes, a non-positive length, or empty or not strictly ascending arclengths.

## Dec 3, 2026

- Documentation site on GitHub Pages (https://utiasasrl.github.io/space_time_continuum/): the README as its home page, the other Markdown files as pages, and the Doxygen API reference, rebuilt on every push to `main` (`.github/workflows/docs.yml`). The Doxygen settings moved from CMake to `docs/Doxyfile`; `docs/build_site.sh --serve` builds and previews the site locally. The CMake `docs` target still builds it into `build/html`.
- The README is now a landing page with a Python Quick Start. Building from source, the tests, the documentation and the CMake package moved to `INSTALL.md`, and the core concepts, minimal examples, interfaces, visualizer and demos moved to `docs/getting_started.md`. The TRO paper's entry links to its reproduction in `papers/`.
- The API reference documents every public namespace (`docs/namespaces.dox`), so the namespace list is complete, and the site centers the README's figures (`docs/site.css`).

## Dec 1, 2026

- The visualizer no longer uses Qt. It is built on VTK alone and always built: VTK (>= 9.3, `VTKMinimumVersion`; the wheels pin 9.7.2) is now a required dependency, and Qt is no longer one.
  - **Breaking:** the `Visualizer` CMake option is removed (the visualizer is always built), along with `QT_NO_KEYWORDS`. `spacetime_VISUALIZER` is always set.
  - **Breaking:** `Visualization::Default::Visualizer` is a `Scene` in a VTK render window with an interactor, no longer a `QVTKOpenGLNativeWidget`. `sendMessage` takes a `std::string`. `grabFrame()` returns a `vtkImageData`. There are new `tick()`, `show()`, `exec()`, `quit()`, `schedule(ms, fn)`, `addTickCallback(fn)`, `resize(w, h)`, `diagnostics()` and `timeline()`. `WindowMode::Offscreen` runs it without a window (e.g. in tests).
  - **Breaking:** `VisualizerHost(options, output_path, build[, mode, nice_delta, window])` no longer takes `argc`/`argv`.
  - **Breaking:** keys are `Visualization::Default::Key` values (e.g. `Key::B`) instead of `Qt::Key`, in `setToggleKey` and `bindShortcut`.
  - **Breaking:** the overlays (`InfoWidget`, `TimelineWidget`, `RuntimeWidget`, `PlotPanel`, `PlotWidget`) are drawn with VTK's 2D context (`Overlay`, `Canvas`). They are ordinary scene views, so a `VideoRenderer` can show them too. `Visualizer::addOverlayWidget` is replaced by `Scene::addOverlay`, `renderPlot` (a `QImage`) by `paintPlot` on a `Canvas`, and `getInteractor()` click observers by `Scene::addClickHandler`.
- New `Visualization::Default::Scene`: the 3D scene, its views, overlays, key bindings and playback, which the window and the video renderer share.
- New `Visualization::Default::VideoRenderer` (Python: `visualizer.VideoRenderer`), a viewer that renders a finished run to an mp4 with no window, one frame per estimation tick (e.g. in a notebook). The demos take `--video <file>`.
- Offline replays (the window and `VideoRenderer`) draw each time from the snapshot the estimator published then, not its latest one, so a fixed-lag run is drawn throughout instead of only in its last window. New `Scene::snapshotSource(estimator)` gives views that source (the Python scenes and the demos use it), and `Estimator::addSnapshotCallback` runs a callback on every published snapshot, for as long as the handle it returns is held.
- Opening a window or a `VideoRenderer` where VTK cannot create an OpenGL 3.2 context (e.g. Windows without a GPU driver) raises a `RuntimeError` instead of crashing.
- `VideoWriter` no longer uses Qt: it takes `VideoFrame`s (RGB or RGBA, either row order), saves them as PNGs, and encodes them with ffmpeg in `finish()`.
- Python: `visualizer.WindowMode` and `Visualizer(..., window_mode=...)`. `spacetime.visualizer` always exists.
- The prebuilt wheels include the visualizer, built against the pip `vtk` wheel (`vtk==9.7.2`), which they depend on. On Linux they are built with libstdc++'s old string ABI, as that `vtk` is.

## Nov 27, 2026

- `.github/workflows/wheels.yml` builds and tests the wheels for Linux x86_64, macOS arm64 and x86_64, and Windows AMD64 (Python 3.15 for now) when a release is published, and attaches them to the release. It can also be run by hand. To avoid running out of memory, each job builds one Python version on one platform. `ci/build_deps.py` sets how many files compile at once from the runner's available memory, and the Linux and Windows runners get extra swap or page file.
- `ci/build_deps.py` replaces `ci/cibw_before_all.sh`. It builds Eigen, jsoncpp and GTSAM (with its Python module) on Linux, macOS and Windows. The dependencies now go under `/opt/spacetime-deps` in the manylinux container, instead of `/usr/local` and `/opt/gtsam-build`.

- The code and CMake files support macOS and Windows (MSVC) as well as Linux. Neither has been tested yet, so no wheels are built for them.
  - CMake no longer overwrites `CMAKE_CXX_FLAGS`. Flags are added per compiler, MSVC's defaults (e.g. `/EHsc`) are kept, and `MarchNative` defaults to `OFF` with MSVC.
  - On MSVC, `estimator` publicly adds `_USE_MATH_DEFINES`, `NOMINMAX`, `WIN32_LEAN_AND_MEAN`, `/bigobj`, `/utf-8` and `/Zc:__cplusplus`.
  - On macOS, the deployment target defaults to 11.0, and CMake checks that `std::jthread` is available, falling back to `-fexperimental-library` if needed.
  - Executables and the Python extension are no longer put in per-configuration subfolders on multi-config generators.
  - `ConfigLoader` lists a data folder's CSV files with `std::filesystem` instead of `glob.h`, in the same order.
- Thread priority is per thread on every OS (`Interface::Standalone::ThreadPriority.hpp`):
  - `lowerCurrentThreadPriority` now returns whether it took effect.
  - New: `currentThreadPriority`, `ScopedLowerThreadPriority`, `prioritizeEstimatorThread`, `raiseCurrentThreadToRealTime` and `ScopedTimerResolution` (1 ms timers on Windows while a real-time run is going).
  - The standalone and ROS2 estimator threads raise themselves where the OS allows that without privileges (macOS, Windows), so the estimator stays the highest-priority thread.
- New `Interface::Viewer` and `Interface::ViewerSession`. Every `Spacetime::Session` can run a viewer: `session.start(estimator, viewer); session.join();` shows it until it is closed, and closing it stops the session. An online viewer plays while estimating; an offline one replays the run afterwards. `joinEstimation()` waits for estimation only, e.g. to report results before the replay. Python has the same API: `session.start(estimator, visualizer)`. `interface.Viewer` can be subclassed in Python.
- **Breaking:** `Visualization::Default::VisualizerThread` is now `VisualizerHost` (an `Interface::Viewer`), with the lifecycle `VisualizerHost(argc, argv, options, output_path, build[, mode])`, `open(on_closed)`, `beginPlayback(...)`, `run()`, `requestClose()`. These replace the constructor's `on_closed`, `waitReady()`, `join()` and `requestQuit()`. Its `HostMode` sets where Qt runs:
  - `WorkerThread` (the default on Linux) is today's behaviour.
  - `CallingThread` (the default on macOS, where it must be the main thread, and on Windows) runs the event loop in `run()`. The calling thread is lowered only while the window is shown.
- **Breaking (Python):** `visualizer.Visualizer.start/beginPlayback/join` are removed. Pass the visualizer to the session instead (`session.start(estimator, window); session.join()`). `Visualizer(options, output_path, host_mode=visualizer.defaultHostMode())`. In `CallingThread` mode, Ctrl-C closes the window and `join()` raises `KeyboardInterrupt`.
- Every session has `startTime()` (part of the `InterfaceType` concept), and in Python `joinEstimation()`, `viewerExitCode()` and `startTime()`.
- **Breaking:** the `LogLevel` values are now `Error`, `Warning`, `Debug` and `Info`, because `<windows.h>` defines `ERROR` as a macro.

## Nov 26, 2026

- Prebuilt Python wheels (Linux x86_64, e.g. for Google Colab), attached to GitHub releases: `pip install spacetime-continuum -f https://github.com/utiasASRL/space_time_continuum/releases/expanded_assets/<tag>`. The distribution is named `spacetime-continuum`, because `spacetime` on PyPI is an unrelated project; it is still imported as `spacetime`. A wheel bundles a `gtsam` module built from the same GTSAM 4.3.0 as the bindings, so don't also install `gtsam` from PyPI.
- `ci/build_wheels.sh` builds the wheels in Docker with cibuildwheel (`pyproject.toml`, `ci/cibw_before_all.sh`). `ci/test_fresh.sh` tests one in a fresh Colab-like container (`ci/Dockerfile.colab`): it runs `ci/colab_test.ipynb` and `python/tests` against the installed wheel.
- New top-level `pyproject.toml` (scikit-build-core): `pip install .` builds the bindings from source. The CMake option `BuildExamples` (default ON) turns off the demos, and the Python package has install rules (`COMPONENT python`).

## Nov 25, 2026

- **Breaking:** the default visualizer no longer draws a floor by itself, and `VisualizerOptions::show_floor` is removed (also in Python). A ground plane is now an object you add: `Visualization::Default::GroundPlane(GroundPlaneOptions)` or `GroundPlane(normal, position, size)`, where `position` is the centre and `size` the side length of the square [m]. Its edges follow world x projected onto the plane. P toggles it, or another key set with `setToggleKey`. A zero normal or a non-positive size throws `std::invalid_argument`. To keep the old floor, add `GroundPlane(Eigen::Vector3d::UnitZ(), Eigen::Vector3d::Zero(), 0.7071)`.
- `ConfigLoader::loadGroundPlaneOptions()` reads an optional `visualizer.ground_plane` entry (`{"normal", "position", "size"}`) and returns `std::nullopt` when the entry is absent. The paper's base configs set it to the old floor.
- In Python, `visualizer.GroundPlaneOptions`, `Visualizer.addGroundPlane(options)` and `ConfigLoader.loadGroundPlaneOptions()` (which returns `None` when absent).
- The joint demos (C++ and Python) draw a floor under the robots' bases at z = 0 (`JointDemo::groundPlaneUnder`).
- `VisualizerOptions::RobotOptions::spatial_interpolation_points` (0 to 10, default 0) sets how many extra backbone points each robot view draws between adjacent nodes at startup; `[`/`]` still adjust it at runtime. It is exposed in Python as `visualizer.RobotOptions.spatial_interpolation_points` and read from the config as `visualizer.robot.spatial_interpolation_points`. In C++, `Default::ContinuumRobot::setSpatialInterpolationPoints(n)` sets it directly.
- In Python, `Visualizer.addSTL(prior, stl_path, arclength, scale=1.0, offset=gtsam.Pose3(), color=None)` attaches an STL mesh to a robot added with `addPrior`, like `Default::ContinuumRobot::addSTL` in C++. Bad arguments, including a missing or unreadable mesh file, raise `ValueError` at the call.
- In Python, `Visualizer.addPrior` (and so `addSTL`) also takes a WNOA quasi-static prior.
- **Breaking (Python):** `joints.RobotJoint` and `joints.EndEffectorJoint` are replaced by a single `joints.Joint` class. `joints.Joint(prior_a, s_a, prior_b, s_b, offset_covariance, options)` takes a WNOA, WNOV or quasi-static robot on side A, and one of those or an end effector's prior on side B. An unsupported prior raises `TypeError`. `joins_velocity` is now a per-instance property: it is false whenever either robot is quasi-static (or WNOV), and then only poses or positions are joined. To migrate, construct `joints.Joint` and check `isinstance(j, joints.Joint)`.
- `joints.Joint` can be subclassed in Python. A subclass that calls `super().__init__(prior_a, s_a, prior_b, s_b, offset_covariance, options)` extends the built-in joint those arguments select: every method it doesn't override forwards to that joint, so e.g. `getNewFactors` can add factors to `super().getNewFactors(...)`. A subclass that calls `super().__init__()` defines a joint wholly in Python. It overrides `priorA`/`priorB`, `arclengthA`/`arclengthB`, `offset`, `options`, `offsetCovariance` and its own `getNewFactors`; `stateA`/`stateB`, `hasOffset` and `joinsVelocity` have defaults. C++ (the estimator, the visualizer and rviz) sees every override. `joints.Joint()` without arguments raises `TypeError` unless it is subclassed.
- In Python, `EndEffector.attach`, `Visualizer.addJoint`/`addEndEffector` and rviz `SnapshotPublisher.addJoint` take joints and robots of every built-in prior. `Visualizer.addJoint` raises `ValueError` for an end effector's joint, which `addEndEffector` draws.
- New `Joints::JointBase` (`joint_models/JointBase.hpp`): the non-template interface of every `Joint<PriorA, PriorB>`. It provides `priorModelA/B`, `stateA/B`, the arclengths, offset, options and covariance, `hasOffset` and `joinsVelocity`. `JointType` and `JointOptions` moved there; `Joint.hpp` still includes it. `EndEffector::joints()` returns `std::vector<std::shared_ptr<JointBase>>`. `Rviz::SnapshotPublisherNode::addJoint` takes a `const Joints::JointBase &` instead of being a template, so existing calls still compile.

## Nov 24, 2026

- Prior covariances can vary along the robot. Each prior takes an optional trailing `CovarianceOverrides` argument at construction: `WNOA::CovarianceOverrides` (Q1..Q4), `WNOV::CovarianceOverrides` (Q1, Q2) and `WNOAQuasiStatic::CovarianceOverrides` (Q2). Each override applies at every time step, and Q0 is not overridable.
  - Time-axis covariances (WNOA Q1/Q3, WNOV Q2) are keyed by a node's arclength. Arclength-axis ones (WNOA Q2/Q4, WNOV Q1, quasi-static Q2) are keyed by their segment's lower node: `overrideQ2(0.0, Q)` sets the segment between 0 and the next node. -1 means the tip, or the last segment.
  - Each override (`Priors::CovarianceOverride`) can `set(s, Q)` a value, `scale(s, k)` the value resolved so far, or `set(function)` every node or segment from `(arclength, nominal)`. They are applied in that order: nominal, then the function, then the point calls in call order.
  - Measurement interpolation follows the same values: a query in the cell [s_n, s_n+1] uses node n's time-axis and segment n's arclength-axis covariances.
  - The resolved table is `prior.covarianceProfiles()` (`Priors::CovarianceProfile`).
  - A key that is not a node arclength throws `std::invalid_argument`, as does an arclength-axis key on the last node.
  - Without overrides, priors behave exactly as before.
- `ConfigLoader::loadWNOACovarianceOverrides<Pose>()`, `loadWNOVCovarianceOverrides<Pose>()` and `loadWNOAQuasiStaticCovarianceOverrides<Pose>()` read an optional `prior.<type>.overrides` section, e.g. `{"Q2": [{"arclength": 0.0, "diagonal": [...]}, {"arclength": -1, "scale": 2}]}`. Diagonals are scaled by `weights.prior_factor`, like the nominal weights.
- In Python: `wnoa/wnov/wnoa_quasi_static.CovarianceOverrides`, `priors.CovarianceOverride` (whose `set` takes a callable too), `priors.CovarianceProfile`, `priors.CovarianceAxis`, the `overrides=` keyword on every prior constructor, `Prior.covarianceProfiles()`, and the three `ConfigLoader` loaders.
- `GridInterpolator`'s derived hooks may take a trailing `std::optional<double> cell_arclength`; hooks without it still work. `interpolateTime/Space` and `extrapolateTime/Space` take an optional `cell_arclength`, and so do the WNOA interpolator's `getLambdaPsi*` and `computeConditionalCov*`. The new `Types::nodeIndexAt(arclengths, s)` finds a node arclength within `TOLERANCE`.

## Nov 23, 2026

- **Breaking:** `Types::ActuatorBase` has a single method to override, `getFactors(measurement, input_key)`, which returns the input's inner factors (in Python too: `types.ActuatorBase.getFactors`, which may return `None`). Each factor references the interpolated keys at the actuator's points through new point-indexed overloads of every node type's interpolated keys, e.g. `WNOA::InterpolatedKeys::Pose(i)` for `arclengths()[i]` (`wnoa.InterpolatedKeys.Pose(i)` in Python; see `Types::InterpolatedKeyAt`). One factor per point acts at each point independently, a factor on several points acts on them jointly (interpolated together by the new `StatefulModel::getMultiPointOuterFactor`, which `GridPrior` implements with a `Priors::MultiInterpolationFactor`), and a factor on no point constrains the input alone. `getFactor(measurement, input_key, arclength)` and the overridable `inputFactors` are gone. To migrate, return one factor per point `i` built on `Keys::Strain(i)` (etc.) instead of `Keys::Strain()`. Python actuators can now span several arclengths.
- `Actuators::KinematicTendon` now only overrides `getFactors`; `diskKeyMap` and the `Node` alias are removed and `diskPoseKey(i)` is `Keys::Pose(i)`. Its joint interpolation now honours the prior's `cache_noise_model` option (on by default, as before).

## Nov 20, 2026

- The ROS2 session can feed more models: `Session::addGyro`, `addAccelerometer` and `addIMU` (each an `Interface::Ros2::ImuSensorNode` reading `sensor_msgs/Imu`, configured by `ImuSensorOptions`), and `addKinematicTendon` (a `KinematicTendonNode` reading one named joint of `sensor_msgs/JointState`, configured by `KinematicTendonOptions`). All of them derive from the new `Interface::Ros2::SensorNode`, which `PoseSensorNode` now derives from too; its behaviour is unchanged. The same methods, options and nodes are available in Python (`spacetime.interface.ros2`). The ROS2 interface now also needs `sensor_msgs`.
- New `Sensors::IMUSensor<PriorT>` (`spacetime/estimator/sensor_models/IMUSensor.hpp`, `sensors.IMUSensor` in Python): a gyroscope and an accelerometer sharing one sensor frame (`IMUOptions::offset`), fed from one queue of 6x1 `[angular velocity; specific force]` measurements. Both biases are estimated by default.
- `Sensors::GyroSensor` takes optional `GyroOptions`: a mounting offset (its rotation turns body angular velocity into the sensor frame), and `estimate_bias` (off by default, so existing code behaves as before), which estimates a random-walk gyroscope bias (`biasModel()`) like the accelerometer's. A biased measurement becomes a `GyroSensor::BiasedFactor`.
- In Python: `sensors.GyroOptions`, `sensors.AccelerometerSensor` (with `AccelerometerOptions` and the `AccelerometerSensor{WNOA,EndEffector}` classes), `sensors.IMUSensor` (`IMUOptions`, `IMUSensor{WNOA,EndEffector}`), the bias types `BiasOptions3`, `BiasModel3` and `BiasNodeValues3`, and `GyroBiasedFactor`. `sensors.GyroSensor(prior, options)` and `GyroFactor(..., R_bs)` take the new optional arguments.

- In Python, `Visualizer.beginPlayback(start_time, end_time, live_time_source)` takes the current estimation time as a callable (e.g. a ROS2 session's `now`), so the visualizer can run online (`VisualizerOptions.online`) next to a live session. Online playback without one now raises `ValueError` instead of staying at time 0.

## Nov 19, 2026

- Sessions no longer take the estimator on construction, and `addMeasurementQueues` has been removed. Build a session from its options alone (`Spacetime::Session session(options);`, or `spacetime.Session(options)` in Python) and pass the estimator to `start(estimator)`, which reads the estimator's measurement queues itself. Models and measurements added at any point before `start` are covered. The ROS2 session's `unfedQueues` now takes the estimator.
- Measurement observers (`MeasurementQueue::addMeasurementCallback`, e.g. a visualizer's measurement history) see each measurement exactly once, whether they subscribe before or after the standalone session withholds the queues for replay. `MeasurementQueue::withholdAll` and `redeliver` provide this, and `FileDataloader` uses them.
- **Breaking:** node values are renamed. `Types::NodeValues` is now `Types::NodeValuesBase`, and each node type's values are `NodeValues`: `Priors::WNOA::NodeValues`, `Priors::WNOV::NodeValues` and `Priors::WNOAQuasiStatic::NodeValues` (were `Values`), `Joints::EndEffectorNodeValues`, `BiasNodeValues` and `Types::InputNodeValues`. In Python, `types.NodeValuesBase`, `wnoa.NodeValues`, `wnov.NodeValues`, `wnoa_quasi_static.NodeValues` and `joints.EndEffectorNodeValues`. `Prior::ValuesType` is unchanged.
- **Breaking:** a default-constructed `WNOA::NodeValues` or `WNOAQuasiStatic::NodeValues` now has the straight strain `[0, 0, 0, 1, 0, 0]` (`Priors::straightStrain<Pose>()`) instead of zero strain. The library's tangent axis is body x, and the WNOA, WNOV and quasi-static priors now warn when their nominal strain has another tangent axis. The paper configuration in `papers/` uses a z tangent axis, so its runner logs this warning; its results are unchanged.
- Every prior has `DefaultCovariances()`, returning tuned covariances in its constructor's order (`wnoa.DefaultCovariances()` etc. in Python). For WNOA (and the quasi-static prior, which shares them), these are the experiment tuning of [1] (`papers/.../configs/experiment_base.json`, times its `prior_factor` 0.5), with Q0's rotational strain permuted from the paper's z tangent axis to the library's x. WNOV and the end effector have no tuned values yet and return identity (ones).
- **Breaking:** the prior constructors no longer default their covariances to identity. A prior constructed without covariances (`WNOA::Prior(state, reference[, options])`, `WNOV::Prior(state, T0, epsilon0[, options])`, `WNOAQuasiStatic::Prior(state, reference[, options])`, `EndEffectorPrior(state, initial_pose)`, and the same in Python) uses `DefaultCovariances()`; otherwise every covariance must be passed (e.g. all of WNOA's Q0..Q4). Code that relied on the identity defaults, by passing none or only some, now gets the tuned values or fails to compile: pass the identity explicitly to keep the old behaviour.
- New `Actuators::KinematicTendon` (`spacetime/estimator/actuation_models/`, `actuators.KinematicTendon` in Python): a single tendon routed through disks every `discretization` up to `termination`, `radius` from the backbone at `angle`, or through disks at a given list of arclengths (`KinematicTendon(prior, radius, angle, disk_arclengths)`, `arclengths=` in Python). Each measured tendon length becomes a variable, compared with the length of the straight-line path through the disks traced by the estimate. It builds one `Priors::MultiInterpolationFactor` over every disk, the N-node counterpart of `TwoSidedInterpolationFactor`. `Types::ActuatorBase::inputFactors` can be overridden for such multi-arclength factors.
- New `spacetime.actuators` Python submodule, with `KinematicTendon` (dispatching on the prior), the `KinematicTendon{WNOA,WNOV,QuasiStatic}` classes and `TendonLengthFactor`.
- `Estimator::addActuator` (and `Estimator.addActuator` in Python), the counterpart of `addSensor`.
- A lock without a value, `ContinuumRobotState::lock(type, s)` (or `lockInitial(type, s, t)`; `state.lock(type, s)` in Python), holds the variable at the initial guess the prior gives it when the node is first added.
- In Python, `types.MeasurementBase(time=..., value=..., covariance=...)` (keyword-only) accepts plain numbers for a 1 x 1 value and covariance, and its `arclength` defaults to 0.

## Nov 18, 2026

- The interface is now selected through one session type. In C++, include `<spacetime/Types.hpp>` and use `Spacetime::Session` (the default, standalone interface) or `Spacetime::Session<Spacetime::INTERFACE_ROS2>`, with `Spacetime::SessionOptions`. `Spacetime::INTERFACE_MUJOCO` is reserved and is a compile error for now.
- The `Spacetime::Interfaces` namespace has been removed, and the interface namespaces have moved: `Spacetime::Standalone` is now `Spacetime::Interface::Standalone` and `Spacetime::Ros2` is now `Spacetime::Interface::Ros2`.
- Downstream C++ code includes the whole library with one package-level header, `#include <spacetime>` (the counterpart of Python's `import spacetime`). Every folder also has an extensionless aggregation header named after it (e.g. `<spacetime/estimator/estimator>`), which includes its subfolders' ones; the examples now include only `<spacetime>`. Library headers no longer include `<spacetime/Types.hpp>`, which now defines `Spacetime::Session` for downstream code.
- In Python, `spacetime.Session` and `spacetime.SessionOptions` are top-level, and `spacetime.setInterface("default" | "ros2" | "mujoco")` selects the interface `spacetime.Session` runs on.

## Nov 17, 2026

This update marks a significant change to the project that is certain to break legacy code. The changes included aim to improve the project and move it into "practically useful" territory. This commit is consistent with the results published in "A Stochastic Framework for Continuous-Time State Estimation of Continuum Robots" at IEEE Transactions on Robotics. These changes include:

- The project has been switched to the GTSAM library to take advantage of established tools for factor-graph optimization. This results in an approximate 10x improvement in runtime across all applications.
- An interface abstraction has been introduced, providing options for both on and offline use. This includes a ROS2 interface online estimation of real robots.
- Several additional factors have been added, including joining, actuation, and accelerometer ones. Additionally, biases can now be estimated in the state.
- Python bindings have been added!
- A number of examples have been added for both the C++ and Python implementations

## February 19, 2026

- Initial commit of project code. Added core functionality and demos associated with [1] and [2].

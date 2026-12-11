# Tutorials

Fourteen short programs, one idea each, in C++ ([examples/tutorials on GitHub](https://github.com/utiasASRL/space_time_continuum/tree/main/examples/tutorials)) and Python ([python/examples/tutorials on GitHub](https://github.com/utiasASRL/space_time_continuum/tree/main/python/examples/tutorials)). The two versions of a tutorial do the same thing and print the same results. Each one makes its own synthetic data, runs it in the default session and shows it in the default visualizer. Read them in order: later tutorials reuse the robot from tutorial 1 and explain only what is new.

The C++ tutorials are built with the demos, into `build/examples/` (see [Installation](../INSTALL.md)). Tutorial 7 is built only with `-DInterfaceROS2=ON`. The Python tutorials need the `spacetime` package (see the [Python quick start](../README.md)). Every tutorial takes `--headless`, which runs the estimation without a window and prints the results:

```bash
./build/examples/tutorial1              # C++, with the visualizer
python python/examples/tutorials/tutorial1.py --headless
```

Tutorials 5 and 7 use the files in `assets/examples/`: an RViz configuration and two STL meshes.

## The tutorials

| # | Topic | What it shows |
|---|---|---|
| 1 | A minimal example | A WNOA prior with a fixed base and a free tip, a pose sensor, a tendon (the KinematicTendon actuation model), and a batch run. |
| 2 | Online estimation | A real-time session that runs until it is stopped (`SessionOptions::UNTIL_STOPPED`). Its tendon measurements come from a thread of the user's own (`drive(t)`), into a sliding-window estimator. |
| 3 | Querying the estimator | Snapshots; the state and its covariance at any (time, arclength); the variables themselves. Then an online run, where the robot keeps moving until the window is closed and another thread waits for each new estimate. |
| 4 | Options | Every field of `SessionOptions`, `EstimatorOptions` and `VisualizerOptions`, with when to change it. |
| 5 | Customizing the visualizer | Options, an STL mesh on a robot, an STL mesh in the scene, a ground plane, the plot panel, messages, keys, screenshots, and a video rendered without a window. |
| 6 | Joints and end effectors | A joint ties two points on two robots together. An end effector is a rigid body of its own, attached to the robots' tips. |
| 7 | ROS2 | The ROS2 interface. A pose sensor reads TF and a tendon reads `sensor_msgs/JointState`, the results are published for RViz (`assets/examples/spacetime.rviz`), and the test data comes from the `ros2` command line. |
| 8 | Covariance overrides | Different prior covariances at one node: a base with more inertia (Q1 and Q3), and `remove_unary`. |
| 9 | Changing a prior's factors | A WNOA prior that overrides one of its factor hooks (`spaceFactors`) to make the robot precurved. |
| 10 | Writing a sensor | A pose sensor derived from `SensorBase`: one factor on an interpolated key per measurement. |
| 11 | Writing an actuator | A tendon derived from `ActuatorBase`: factors on several points of the robot, interpolated jointly, plus an input variable. |
| 12 | A node type of your own | A node with an extra variable per node (a bias), its initial guess, and its factors (`nodeFactors`). This one is C++ only; the Python file explains the idea and points to the C++ one. |
| 13 | Estimating a constant with a ConstantBias | A fixed point's position, estimated as a `ConstantBias<gtsam::Point3>` (one variable for the whole run) from a relative-point sensor of our own on the robot's tip (`Sensors::RelativePointFactor`), in batch mode, with its posterior covariance. The same recipe calibrates a sensor's extrinsic. |
| 14 | Estimating an unknown with a BiasModel | An object's pose, estimated as a `BiasModel<gtsam::Pose3>` (a random walk in time) from a relative-pose sensor of our own on the robot's tip, in batch mode. The plot panel shows the estimate, its 3-sigma bounds and its ground truth (`PlotWidget` named states; Python: `addBiasPlot`). |

## Extension points used by the tutorials

The tutorials use a few hooks that the rest of the documentation only mentions. [Contributing](contributing.md) has more worked examples of sensors, actuators and priors of your own:

- **Factor hooks of the WNOA prior (tutorials 9 and 12).** `WNOA::Prior` builds its factors through four virtual functions. Override one to change part of the prior without copying the rest. Python can override them too.
  - `unaryFactors(base)`: the base node's unary factor. With `PriorOptions::remove_unary` it is used for the first row only.
  - `timeFactors(previous, node, n)`: between a node and the same node one row earlier.
  - `spaceFactors(previous, node, segment)`: between neighbouring nodes in a row.
  - `nodeFactors(node, previous, n)`: factors on one node's own extra variables (nothing by default). `previous` is the same node one row earlier, or null.

  Each returns a list of GTSAM factors. The defaults build the stock prior (`WNOA` and `Legacy` factor types).
- **Constants of their own (tutorial 13).** A `Biases::ConstantBias<T>` (Python: `sensors.ConstantBias3`, `sensors.ConstantBiasPose3`) added with `addModel` adds one variable, at the first estimate, and none after. A sensor puts `key()` into its factors. `query(values)` returns the value itself and `covariance(posterior)` its posterior covariance; neither takes a time or arclength. Each estimate restamps the key, so a fixed-lag smoother never marginalizes it.
- **Bias models of their own (tutorial 14).** A `Biases::BiasModel<T>` (Python: `sensors.BiasModel3`, `sensors.BiasModelPose3`) added with `addModel` adds a node per estimate. A sensor puts its nodes into its factors: `weights(time)` gives each node key around a time and its interpolation weight. A factor can mix the prior's placeholder keys with real keys like these; the real ones are passed through unchanged.
- **Typed queries (tutorial 3).**
  - `prior->query(time, s, snapshot)` returns the prior's node values (Python: `prior.query(time, s, snapshot)`), or null outside the snapshot's range.
  - `prior->queryCovariance(time, s, snapshot)` also returns the conditional and posterior covariances.
- **Finding a robot's view (tutorial 5).** `Visualization::Default::robotView(scene, *prior)` returns the view a visualizer drew for a prior. Call it in the `build` function, e.g. to attach an STL mesh or a plot panel. In Python, register the robot with `addPrior` before `addSTL` and `addPlotWidget`.
- **ROS2 lifetime (tutorial 7).** `Interface::Ros2::init(argc, argv)`, `shutdown()` and `ok()` wrap rclcpp's, so a C++ program needs no ROS2 include of its own (Python: `spacetime.interface.ros2.init`).

## Tests

`python/tests/test_tutorials.py` runs every tutorial with `--headless` in both languages. For the offline tutorials, whose results do not depend on timing, it also checks that both languages print the same final result. It skips tutorial 7 without the ROS2 interface, and the C++ tutorials that were not built.

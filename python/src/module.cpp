/**
 * @file module.cpp
 * @brief The _spacetime extension: one submodule per part of the library (see python/spacetime/__init__.py).
 */

#include "common.hpp"

PYBIND11_MODULE(_spacetime, m)
{
    // GTSAM's Python module registers every GTSAM type the bindings take or return.
    py::module_::import("gtsam");

    m.doc() = "Continuum robot state estimation in space and time, on GTSAM.";
    auto types = m.def_submodule("types", "Base classes of the library: models, stateful models, sensors, actuators, states, nodes, robots.");
    auto continuum_robots = m.def_submodule("continuum_robots", "Continuum robot models: the Gaussian-process priors over a robot's state.");
    auto wnoa = continuum_robots.def_submodule("wnoa", "The white-noise-on-acceleration prior, its nodes and grid states.");
    auto wnov = continuum_robots.def_submodule("wnov", "The white-noise-on-velocity prior, its nodes and grid states.");
    continuum_robots.def_submodule("wnoa_quasi_static", "The quasi-static prior (WNOA in arclength only), its nodes and grid states.");
    auto joints = m.def_submodule("joints", "Joints between robots, and end effectors.");
    auto sensors = m.def_submodule("sensors", "Built-in sensors and their factors.");
    auto actuators = m.def_submodule("actuators", "Built-in actuators (e.g. the kinematic tendon) and their factors.");
    // Not named `interface`, which Windows' <objbase.h> defines as a macro.
    auto interface_module = m.def_submodule("interface", "Running the estimator: the standalone session, its options, and the snapshot history.");
    auto utilities = m.def_submodule("utilities", "Configuration loading and result export.");

    // Each class is bound before the functions that take or return it, whose signatures (and so
    // help() and the stubs, python/generate_stubs.py) would otherwise show its C++ name.
    SpacetimePython::bindPosteriorCovariance(m);
    SpacetimePython::bindTypes(types);
    SpacetimePython::bindSensorBase(sensors);
    SpacetimePython::bindActuatorBase(actuators);
    SpacetimePython::bindContinuumRobots(continuum_robots);
    SpacetimePython::bindJoints(joints);
    SpacetimePython::bindSensors(sensors);
    SpacetimePython::bindActuators(actuators);
    SpacetimePython::bindEstimator(m);
    SpacetimePython::bindInterface(interface_module);
#ifdef SPACETIME_PYTHON_ROS2
    auto ros2 = interface_module.def_submodule("ros2", "Live (or rosbag) estimation on ROS2 nodes.");
    SpacetimePython::bindRos2(ros2);
#endif
    auto visualizer = m.def_submodule("visualizer", "Visualizing the estimate: the visualizer window, the video renderer and/or rviz2 publishing.");
    SpacetimePython::bindRenderer(visualizer);
    SpacetimePython::bindVisualizer(visualizer);
#ifdef SPACETIME_PYTHON_ROS2
    auto rviz = visualizer.def_submodule("rviz", "Publishing the estimator's snapshots for rviz2.");
    SpacetimePython::bindRviz(rviz);
#endif
    SpacetimePython::bindUtilities(utilities); // after the visualizer: ConfigLoader returns its options
}

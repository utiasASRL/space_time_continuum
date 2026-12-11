/**
 * @file Types.hpp
 * @brief For downstream code (usually through the package-level <spacetime> header): the estimator's core types (models, states,
 *        measurements) and, when linking an interface (spacetime::interfaces, spacetime::standalone
 *        or spacetime::ros2), the estimator and Spacetime::Session / Spacetime::SessionOptions:
 *        @code
 *        Spacetime::SessionOptions options;
 *        Spacetime::Session session(options);                                    // the default (standalone) interface
 *        Spacetime::Session<Spacetime::INTERFACE_ROS2> ros(options, ros_options); // the ROS2 interface
 *        session.start(estimator);
 *        @endcode
 *        With the visualizer linked, Spacetime::Visualizer (the window a session shows the results
 *        in, Visualization::Default::VisualizerHost; with an interface), Spacetime::Renderer (a
 *        video of the run, Visualization::Default::VideoRenderer) and Spacetime::VisualizerOptions:
 *        @code
 *        Spacetime::Estimator estimator;
 *        estimator.addModel(prior);
 *        Spacetime::Visualizer visualizer(estimator); // draws the estimator's models
 *        session.start(estimator, visualizer);
 *        session.join();
 *        @endcode
 *        Library headers include the estimator/types/ headers they need instead of this one.
 */

#ifndef SPACETIME_TYPES_HPP
#define SPACETIME_TYPES_HPP

#include "estimator/types/InterpolatedKeys.hpp"
#include "estimator/types/Measurement.hpp"
#include "estimator/types/MeasurementQueue.hpp"
#include "estimator/types/Model.hpp"
#include "estimator/types/StatefulModelBase.hpp"
#include "estimator/continuum_robot_models/ContinuumRobotState.hpp"
#include "estimator/types/Robot.hpp"
#include "estimator/sensor_models/SensorBase.hpp"
#include "estimator/actuation_models/ActuatorState.hpp"
#include "estimator/actuation_models/ActuatorBase.hpp"
#include "estimator/types/States.hpp"

#if (defined(SPACETIME_INTERFACE_STANDALONE) && SPACETIME_INTERFACE_STANDALONE) || (defined(SPACETIME_INTERFACE_ROS2) && SPACETIME_INTERFACE_ROS2)
#include "estimator/Estimator.hpp"
#include "interface/Interfaces.hpp"

namespace Spacetime
{
    using Interface::Session;
    using Interface::SessionOptions;
    using Interface::INTERFACE_MUJOCO;
    using Interface::INTERFACE_ROS2;
    using Interface::INTERFACE_STANDALONE;
} // namespace Spacetime
#endif

#if defined(VISUALIZER) && defined(SPACETIME_VISUALIZER_BACKEND_DEFAULT)
#include "visualizer/VisualizerOptions.hpp"
#include "visualizer/default/VideoRenderer.hpp"

namespace Spacetime
{
    using Visualization::VisualizerOptions;
    using Renderer = Visualization::Default::VideoRenderer; ///< Renders a run to a video (see VideoRenderer).
} // namespace Spacetime

#if (defined(SPACETIME_INTERFACE_STANDALONE) && SPACETIME_INTERFACE_STANDALONE)
#include "visualizer/default/VisualizerHost.hpp"

namespace Spacetime
{
    using Visualizer = Visualization::Default::VisualizerHost; ///< The visualizer window a session runs (see VisualizerHost).
} // namespace Spacetime
#endif
#endif

#endif // SPACETIME_TYPES_HPP

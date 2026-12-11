/**
 * @file scene_spec.hpp
 * @brief What Python draws in a scene: the robots (priors), joints, end effectors, meshes and
 *        ground planes registered with spacetime.visualizer.Visualizer or VideoRenderer, checked
 *        when added and built into a Default::Scene once it exists (see buildViews). Shared by
 *        both, so the window and the video draw the same views.
 */

#ifndef SPACETIME_PYTHON_SCENE_SPEC_HPP
#define SPACETIME_PYTHON_SCENE_SPEC_HPP

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <vtkActor.h>
#include <vtkProperty.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/bias_models/Bias.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Key.hpp>
#include <spacetime/visualizer/default/ModelViews.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/objects/ContinuumRobot.hpp>
#include <spacetime/visualizer/default/objects/EndEffector.hpp>
#include <spacetime/visualizer/default/objects/GroundPlane.hpp>
#include <spacetime/visualizer/default/objects/Joint.hpp>
#include <spacetime/visualizer/default/objects/PlotWidget.hpp>
#include <spacetime/visualizer/default/objects/RuntimeWidget.hpp>
#include <spacetime/visualizer/default/objects/SceneMesh.hpp>
#include <spacetime/visualizer/default/objects/SensorViews.hpp>
#include <spacetime/visualizer/default/utilities.hpp>

#include "common.hpp"

namespace SpacetimePython
{
    namespace Vis = Spacetime::Visualization;
    /// A 3-vector bias (bound as BiasModel3).
    using BiasModel3 = Spacetime::Biases::BiasModel<gtsam::Vector3>;
    /// A pose bias (bound as BiasModelPose3).
    using BiasModelPose3 = Spacetime::Biases::BiasModel<gtsam::Pose3>;

    /**
     * The views a Python scene draws (see the file comment): B toggles the robots' backbones, S
     * the estimator's pose sensors on them, N the joints, E the end effectors and P the ground
     * planes. `owner` names the Python class in error messages. Registration ends with lock()
     * (when the scene is opened).
     */
    class SceneSpec
    {
    public:
        SceneSpec(std::string owner, const Vis::VisualizerOptions &options) : m_owner(std::move(owner)), m_robot_options(options.robot)
        {
            constexpr unsigned int max_points = Vis::Default::ContinuumRobot<WnoaNode>::kMaxSpatialInterpolationPoints;
            if (m_robot_options.spatial_interpolation_points > max_points)
                throw py::value_error(m_owner + ": options.robot.spatial_interpolation_points must be at most " + std::to_string(max_points) + ".");
        }

        /// The robot of `prior` (any of RobotPriors).
        void addPrior(const pStateful &prior)
        {
            if (!visitPrior(RobotPriors{}, prior, [this](auto typed)
                            { addRobotView<typename decltype(typed)::element_type::NodeType>(typed); }))
                throw py::type_error(m_owner + ".addPrior: the prior must be a wnoa, wnov or wnoa_quasi_static Prior.");
        }

        /// A joint between two robots added already.
        void addJoint(const std::shared_ptr<JointBase> &joint)
        {
            requireNotLocked();
            if (std::dynamic_pointer_cast<EndEffectorPrior>(joint->priorModelB()))
                throw py::value_error(m_owner + ".addJoint: this joint is an end effector's; add the end effector (addEndEffector), which draws its joints.");
            requireRobot(joint->stateA().get());
            requireRobot(joint->stateB().get());
            m_joints.push_back(joint);
        }

        /// An end effector, whose joints' robots are added already.
        void addEndEffector(const std::shared_ptr<EndEffector> &end_effector)
        {
            requireNotLocked();
            for (const auto &joint : end_effector->joints())
                requireRobot(joint->stateA().get());
            m_end_effectors.push_back(end_effector);
        }

        /// An STL mesh drawn rigidly attached to the robot of `prior` (added already) at `arclength`; see Default::ContinuumRobot::addSTL.
        void addSTL(const pStateful &prior, const std::string &stl_path, double arclength, const Vis::MeshOptions &options)
        {
            requireNotLocked();
            const Spacetime::Types::State *state = nullptr;
            double length = 0.0;
            if (!visitPrior(RobotPriors{}, prior, [&](auto typed)
                            { state = typed->state().get(), length = typed->state()->length; }))
                throw py::type_error(m_owner + ".addSTL: the prior must be a wnoa, wnov or wnoa_quasi_static Prior.");
            if (std::find(m_robot_order.begin(), m_robot_order.end(), state) == m_robot_order.end())
                throw py::value_error(m_owner + ".addSTL: add the robot (addPrior) before its meshes.");
            // Checked here rather than when the view is built, so the error points at this call.
            if (!(arclength >= 0.0 && arclength <= length))
                throw py::value_error(m_owner + ".addSTL: arclength " + std::to_string(arclength) + " is outside the robot [0, " +
                                      std::to_string(length) + "].");
            checkMesh(stl_path, options);
            m_meshes[state].push_back({stl_path, arclength, options});
        }

        /// An STL mesh fixed in the world, independent of any robot; see Default::SceneMesh.
        void addSTL(const std::string &stl_path, const Vis::MeshOptions &options)
        {
            requireNotLocked();
            checkMesh(stl_path, options);
            m_scene_meshes.push_back({stl_path, 0.0, options});
        }

        /// The plot panel of the robot of `prior` (added already): its state against time or arclength (see Default::PlotWidget).
        void addPlotWidget(const pStateful &prior, const std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>> &ground_truth_sensors)
        {
            requireNotLocked();
            const Spacetime::Types::State *state = nullptr;
            if (!visitPrior(RobotPriors{}, prior, [&](auto typed)
                            { state = typed->state().get(); }))
                throw py::type_error(m_owner + ".addPlotWidget: the prior must be a wnoa, wnov or wnoa_quasi_static Prior.");
            if (std::find(m_robot_order.begin(), m_robot_order.end(), state) == m_robot_order.end())
                throw py::value_error(m_owner + ".addPlotWidget: add the robot (addPrior) before its plots.");
            if (m_plots.count(state))
                throw py::value_error(m_owner + ".addPlotWidget: this robot already has a plot panel.");
            for (const auto &sensor : ground_truth_sensors)
                if (!sensor)
                    throw py::value_error(m_owner + ".addPlotWidget: a ground-truth sensor is None.");
            m_plots[state] = ground_truth_sensors;
        }

        /// Plots `bias` against time, in the bias plot panel of its type shared by every call (see Default::PlotWidget's named states).
        template <typename T>
        void addBiasPlot(const std::shared_ptr<Spacetime::Biases::BiasModel<T>> &bias, const std::string &name,
                         const std::vector<std::pair<double, T>> &ground_truth)
        {
            requireNotLocked();
            if (!bias)
                throw py::value_error(m_owner + ".addBiasPlot: the bias model is None.");
            BiasPlotEntry<T> entry{name, bias, {}};
            for (std::size_t i = 0; i < ground_truth.size(); i++)
            {
                if (i > 0 && ground_truth[i].first < ground_truth[i - 1].first)
                    throw py::value_error(m_owner + ".addBiasPlot: the ground truth must be in time order.");
                entry.ground_truth.emplace_back(ground_truth[i].first, plottedComponents(ground_truth[i].second));
            }
            biasPlots<T>().push_back(std::move(entry));
        }

        /// The bar of the estimator's phase timings along the bottom of the window (see Default::RuntimeWidget).
        void addRuntimeWidget()
        {
            requireNotLocked();
            m_runtime_widget = true;
        }

        /// A ground plane (toggle P); see Default::GroundPlane.
        void addGroundPlane(const Vis::GroundPlaneOptions &options)
        {
            requireNotLocked();
            try
            {
                Vis::Default::GroundPlane check(options); // validates now, so the error points at this call
            }
            catch (const std::invalid_argument &error)
            {
                throw py::value_error(m_owner + ".addGroundPlane: " + error.what());
            }
            m_ground_planes.push_back(options);
        }

        std::size_t robotCount() const { return m_robot_order.size(); }

        /// Ends registration: adding afterwards raises.
        void lock() { m_locked = true; }

        /**
         * @brief Builds every registered view into `scene`, reading `estimator`'s snapshots
         *        (Scene::snapshotSource); with `draw_models`, then the views of the estimator's
         *        other models (see Default::ModelViewRegistry), attaching to the registered ones.
         *        Called on the scene's thread, once, before estimation starts.
         */
        void buildViews(Vis::Default::Scene &scene, Spacetime::Estimator &estimator, bool draw_models = false)
        {
            for (const auto &plane : m_ground_planes)
                scene.addVisualizable(std::make_shared<Vis::Default::GroundPlane>(plane));
            for (const auto &mesh : m_scene_meshes)
                scene.addVisualizable(std::make_shared<Vis::Default::SceneMesh>(mesh.path, mesh.options));
            if (m_runtime_widget)
                scene.addVisualizable(std::make_shared<Vis::Default::RuntimeWidget>([&estimator]()
                                                                                    { return estimator.getSnapshot(); }));
            for (const auto &builder : m_robot_builders)
                builder(scene, estimator);
            buildBiasPlot(scene, estimator, m_vector_bias_plots);
            buildBiasPlot(scene, estimator, m_pose_bias_plots);
            const auto add_joint = [&scene](Vis::Default::Joint::PointPoseFn point_a, Vis::Default::Joint::PointPoseFn point_b, bool has_offset)
            {
                auto view = std::make_shared<Vis::Default::Joint>(std::move(point_a), std::move(point_b), has_offset);
                view->setToggleKey(Vis::Default::Key::N);
                scene.addVisualizable(view);
            };
            const auto point_on = [this](const JointBase &joint)
            { return m_point_sources.at(joint.stateA().get())(joint.arclengthA()); };
            for (const auto &joint : m_joints)
                add_joint(point_on(*joint), m_point_sources.at(joint->stateB().get())(joint->arclengthB()), joint->hasOffset());
            for (const auto &end_effector : m_end_effectors)
            {
                auto frame = std::make_shared<Vis::Default::EndEffector<Pose>>(end_effector);
                frame->setToggleKey(Vis::Default::Key::E);
                frame->bindSnapshotSource(scene.snapshotSource(estimator));
                scene.addVisualizable(frame);
                for (const auto &joint : end_effector->joints())
                    add_joint(point_on(*joint), frame->pointPose(), joint->hasOffset());
            }
            if (draw_models)
                drawModels(scene, estimator);
        }

    private:
        /// The estimator's models not registered here (see buildViews), attached to those that are.
        void drawModels(Vis::Default::Scene &scene, Spacetime::Estimator &estimator)
        {
            Vis::Default::ModelViewContext context{scene, estimator, scene.options(), {}, {}, {}};
            context.point_sources = m_point_sources;
            for (const auto *model : m_robot_models)
                context.drawn.insert(model);
            for (const auto &joint : m_joints)
                context.drawn.insert(joint.get());
            for (const auto &end_effector : m_end_effectors)
                context.drawn.insert(end_effector.get());
            // The registered robots drew their sensors.
            for (const auto &model : estimator.models())
                if (const auto sensor = std::dynamic_pointer_cast<Spacetime::Sensors::SensorBase>(model);
                    sensor && std::find(m_robot_models.begin(), m_robot_models.end(), sensor->stateful().get()) != m_robot_models.end())
                    context.drawn.insert(sensor.get());
            Vis::Default::ModelViewRegistry::build(context);
        }

        std::string m_owner;
        Vis::VisualizerOptions::RobotOptions m_robot_options;
        bool m_locked = false;

        /// Builds each robot's view in the scene.
        std::vector<std::function<void(Vis::Default::Scene &, Spacetime::Estimator &)>> m_robot_builders;
        std::vector<const Spacetime::Types::State *> m_robot_order;
        std::vector<const Spacetime::Types::Model *> m_robot_models; ///< The registered robots' priors.
        std::vector<std::shared_ptr<JointBase>> m_joints;
        std::vector<std::shared_ptr<EndEffector>> m_end_effectors;
        std::vector<Vis::GroundPlaneOptions> m_ground_planes;
        /// Per robot (built with the views): the source of its drawn pose at an arclength, for its joints' views.
        std::map<const Spacetime::Types::State *, std::function<Vis::Default::Joint::PointPoseFn(double)>> m_point_sources;

        struct Mesh
        {
            std::string path;
            double arclength; ///< Unused for a scene mesh.
            Vis::MeshOptions options;
        };
        /// The meshes added with addSTL, per robot; attached when the robot's view is built.
        std::map<const Spacetime::Types::State *, std::vector<Mesh>> m_meshes;
        /// The meshes added with addSTL(stl_path, options), fixed in the world.
        std::vector<Mesh> m_scene_meshes;
        /// The robots given a plot panel (addPlotWidget), with its ground-truth sensors.
        std::map<const Spacetime::Types::State *, std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>>> m_plots;
        /// Whether addRuntimeWidget was called.
        bool m_runtime_widget = false;
        /// A bias plotted with addBiasPlot, its ground truth as plotted components.
        template <typename T>
        struct BiasPlotEntry
        {
            std::string name;
            std::shared_ptr<Spacetime::Biases::BiasModel<T>> bias;
            std::vector<std::pair<double, Eigen::VectorXd>> ground_truth;
        };
        /// The biases plotted with addBiasPlot, per bias type (one panel each).
        std::vector<BiasPlotEntry<gtsam::Vector3>> m_vector_bias_plots;
        std::vector<BiasPlotEntry<gtsam::Pose3>> m_pose_bias_plots;

        template <typename T>
        std::vector<BiasPlotEntry<T>> &biasPlots()
        {
            if constexpr (std::is_same_v<T, gtsam::Pose3>)
                return m_pose_bias_plots;
            else
                return m_vector_bias_plots;
        }

        /// The components a bias plot draws: a vector's entries, a pose's [x, y, z, roll, pitch, yaw] (see Visualization::poseComponents).
        static Eigen::VectorXd plottedComponents(const gtsam::Vector3 &value) { return value; }
        static Eigen::VectorXd plottedComponents(const gtsam::Pose3 &value)
        {
            const auto c = Vis::poseComponents(value);
            return Eigen::Map<const Eigen::VectorXd>(c.data(), static_cast<Eigen::Index>(c.size()));
        }

        /// The panel of the biases of one type, if any were added.
        template <typename T>
        static void buildBiasPlot(Vis::Default::Scene &scene, Spacetime::Estimator &estimator, const std::vector<BiasPlotEntry<T>> &plots)
        {
            if (plots.empty())
                return;
            using Plot = Vis::Default::PlotWidget<Spacetime::Biases::BiasNode<T>>;
            std::vector<typename Plot::NamedState> states;
            for (const auto &plot : plots)
                states.push_back({plot.name, plot.bias->state(), plot.ground_truth});
            scene.addVisualizable(std::make_shared<Plot>(states, scene.snapshotSource(estimator)));
        }

        /// Checks a mesh's options and reads its file once, so a bad mesh raises ValueError at the call adding it (a view that fails to build fails Session.start).
        void checkMesh(const std::string &stl_path, const Vis::MeshOptions &options) const
        {
            try
            {
                Vis::Default::Utilities::validateMeshOptions(options, m_owner + ".addSTL");
                Vis::Default::Utilities::loadSTLMesh(stl_path);
            }
            catch (const std::invalid_argument &error)
            {
                throw py::value_error(error.what());
            }
            catch (const std::runtime_error &error)
            {
                throw py::value_error(m_owner + ".addSTL: " + error.what());
            }
        }

        template <typename NodeT, typename PriorT>
        void addRobotView(const std::shared_ptr<PriorT> &prior)
        {
            requireNotLocked();
            m_robot_order.push_back(prior->state().get());
            m_robot_models.push_back(prior.get());
            m_robot_builders.push_back(
                [this, prior](Vis::Default::Scene &scene, Spacetime::Estimator &estimator)
                {
                    auto view = std::make_shared<Vis::Default::ContinuumRobot<NodeT>>(prior->state());
                    view->radius = m_robot_options.radius;
                    view->setToggleKey(Vis::Default::Key::B);
                    scene.addVisualizable(view);
                    view->bindPriorInterpolator(prior);
                    view->setSpatialInterpolationPoints(m_robot_options.spatial_interpolation_points); // after the interpolator, without which it is a no-op
                    view->bindSnapshotSource(scene.snapshotSource(estimator)); // offline: the snapshot of the drawn time
                    if (const auto meshes = m_meshes.find(prior->state().get()); meshes != m_meshes.end())
                        for (const auto &mesh : meshes->second)
                            view->addSTL(mesh.path, mesh.arclength, mesh.options);
                    if (const auto plot = m_plots.find(prior->state().get()); plot != m_plots.end())
                        scene.addVisualizable(std::make_shared<Vis::Default::PlotWidget<NodeT>>(view, plot->second));
                    for (const auto &queue : estimator.getMeasurementQueues())
                        if (const auto sensor = std::dynamic_pointer_cast<Spacetime::Sensors::SensorBase>(queue); sensor && sensor->stateful() == prior)
                        {
                            auto sensor_view = Vis::Default::makeSensorView<typename NodeT::ValuesType>(sensor);
                            sensor_view->setToggleKey(Vis::Default::Key::S);
                            scene.addVisualizable(sensor_view);
                        }
                    m_point_sources[prior->state().get()] = [view](double s)
                    { return Vis::Default::Joint::pointOn(view, s); };
                });
        }

        void requireRobot(const Spacetime::Types::State *state) const
        {
            if (std::find(m_robot_order.begin(), m_robot_order.end(), state) == m_robot_order.end())
                throw py::value_error(m_owner + ": add the joint's robots (addPrior) before the joint.");
        }

        void requireNotLocked() const
        {
            if (m_locked)
                throw std::runtime_error(m_owner + ": already opened (by Session.start); add everything before.");
        }
    };

    /// Binds SceneSpec's registration methods on `cls`, whose C++ class has a `SceneSpec &spec()`.
    template <typename Class>
    void defSceneMethods(Class &cls)
    {
        using T = typename Class::type;
        cls.def("addPrior", [](T &self, const pStateful &prior)
                { self.spec().addPrior(prior); }, py::arg("prior"), py::keep_alive<1, 2>(),
                "Draws the robot of `prior` (wnoa, wnov or wnoa_quasi_static; else TypeError), and its pose sensors.")
            .def("addJoint", [](T &self, const std::shared_ptr<JointBase> &joint)
                 { self.spec().addJoint(joint); }, py::arg("joint"), py::keep_alive<1, 2>(),
                 "Draws a joint between two robots added already (else ValueError). An end effector's joints are drawn by addEndEffector.")
            .def("addEndEffector", [](T &self, const std::shared_ptr<EndEffector> &end_effector)
                 { self.spec().addEndEffector(end_effector); }, py::arg("end_effector"), py::keep_alive<1, 2>(),
                 "Draws an end effector's frame and joints; its robots must be added already (else ValueError).")
            .def("addSTL", [](T &self, const pStateful &prior, const std::string &stl_path, double arclength, const Vis::MeshOptions &options)
                 { self.spec().addSTL(prior, stl_path, arclength, options); },
                 py::arg("prior"), py::arg("stl_path"), py::arg("arclength"), py::arg("options") = Vis::MeshOptions(),
                 "Draws the STL mesh at `stl_path` rigidly attached to the robot of `prior` (WNOA, WNOV or WNOA quasi-static, added already with addPrior) at "
                 "`arclength` [m], as `options` (a MeshOptions) say: at world_T_point * options.offset * Scale(options.scale), i.e. scaled in "
                 "its own frame (e.g. 0.001 for a mesh in millimetres), then placed by the offset (gtsam.Pose3, point_T_mesh) relative to the "
                 "robot's frame there, in its colour and opacity. It is shown with the robot's backbone (B); G toggles every mesh. ValueError "
                 "if the robot was not added, `arclength` is outside [0, length], the options are out of range, or the file is missing or "
                 "holds no STL geometry. Add meshes before Session.start.")
            .def("addSTL", [](T &self, const std::string &stl_path, const Vis::MeshOptions &options)
                 { self.spec().addSTL(stl_path, options); },
                 py::arg("stl_path"), py::arg("options") = Vis::MeshOptions(),
                 "Draws the STL mesh at `stl_path` fixed in the world, independent of any robot (e.g. a table or an obstacle), as `options` "
                 "(a MeshOptions) say: at options.offset * Scale(options.scale), the offset being its pose in the world (world_T_mesh), in its "
                 "colour and opacity. G toggles every mesh. ValueError if the options are out of range, or the file is missing or holds no "
                 "STL geometry. Add meshes before Session.start.")
            .def("addPlotWidget", [](T &self, const pStateful &prior, const std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>> &ground_truth_sensors)
                 { self.spec().addPlotWidget(prior, ground_truth_sensors); },
                 py::arg("prior"), py::arg("ground_truth_sensors") = std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>>(),
                 py::keep_alive<1, 3>(),
                 "Adds a plot panel of the robot of `prior` (added already with addPrior): its selected node's pose, strain and velocity "
                 "against time, or every node's against arclength. H shows it with the diagnostics panel; M switches between time and "
                 "arclength; J/K or a click on a node frame (A) selects the node. Pose sensors among `ground_truth_sensors` are drawn over "
                 "the pose plots. ValueError if the robot was not added or already has a panel.")
            .def("addBiasPlot", [](T &self, const std::shared_ptr<BiasModel3> &bias, const std::string &name,
                                   const std::vector<std::pair<double, gtsam::Vector3>> &ground_truth)
                 { self.spec().addBiasPlot(bias, name, ground_truth); },
                 py::arg("bias"), py::arg("name") = "bias", py::arg("ground_truth") = std::vector<std::pair<double, gtsam::Vector3>>(),
                 "Plots `bias` (a sensors.BiasModel3, e.g. one added to the estimator with addModel, or a sensor's biasModel()) against time, "
                 "with +/- 3 sigma bounds when the estimator computes covariances, in a plot panel shared by every addBiasPlot call on a "
                 "BiasModel3 (H shows it with the diagnostics panel). Its plots are headed `name`. `ground_truth`, a list of (time, 3-vector) "
                 "pairs in time order, is drawn over them. The panel takes the place of a robot's (addPlotWidget): use one or the other. "
                 "ValueError if `bias` is None or the ground truth is not in time order.")
            .def("addBiasPlot", [](T &self, const std::shared_ptr<BiasModelPose3> &bias, const std::string &name,
                                   const std::vector<std::pair<double, gtsam::Pose3>> &ground_truth)
                 { self.spec().addBiasPlot(bias, name, ground_truth); },
                 py::arg("bias"), py::arg("name") = "bias", py::arg("ground_truth") = std::vector<std::pair<double, gtsam::Pose3>>(),
                 "As above, for a sensors.BiasModelPose3: plots its x, y, z, roll, pitch and yaw; `ground_truth` is a list of "
                 "(time, gtsam.Pose3) pairs. Its panel is shared by every addBiasPlot call on a BiasModelPose3.")
            .def("addRuntimeWidget", [](T &self)
                 { self.spec().addRuntimeWidget(); },
                 "Adds the bar of the estimator's phase timings along the bottom of the window, shown with the diagnostics panel (H). "
                 "A Visualizer built from an estimator has one already.")
            .def("addGroundPlane", [](T &self, const Vis::GroundPlaneOptions &options)
                 { self.spec().addGroundPlane(options); }, py::arg("options") = Vis::GroundPlaneOptions(),
                 "Draws a square ground plane (P toggles it). Raises ValueError for a zero normal or a non-positive size.")
            .def("robotCount", [](const T &self)
                 { return self.spec().robotCount(); }, "The number of robots added.");
    }
} // namespace SpacetimePython

#endif // SPACETIME_PYTHON_SCENE_SPEC_HPP

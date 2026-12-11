/**
 * @file ModelViews.hpp
 * @brief Default::ModelViewRegistry: builds a scene's views from an estimator's models, so
 *        `Visualizer(estimator)` draws every model it has a view for: continuum robots (the
 *        WNOA, WNOV and quasi-static priors), end effectors, joints and pose sensors. It is
 *        extensible: register a builder for any model type (ModelViewRegistry::add), or a
 *        robot view for another grid prior (e.g. one with a custom node, addRobot<PriorT>()).
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_MODELVIEWS_HPP
#define SPACETIME_VISUALIZER_DEFAULT_MODELVIEWS_HPP

#include <functional>
#include <map>
#include <memory>
#include <set>

#include <stdexcept>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/GridPriorBase.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/types/Model.hpp>
#include <spacetime/estimator/types/StatefulModelBase.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Key.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/objects/ContinuumRobot.hpp>
#include <spacetime/visualizer/default/objects/Joint.hpp>
#include <spacetime/visualizer/default/objects/SensorViews.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief What the builders of one ModelViewRegistry::build share: the scene and estimator,
     *        and what earlier builders drew, so later ones can attach to it (a sensor to its
     *        robot's view, a joint to the views of its two ends).
     */
    struct ModelViewContext
    {
        Scene &scene;                     ///< The scene the views are added to.
        Estimator &estimator;             ///< The estimator whose models are drawn; views read its snapshots (Scene::snapshotSource).
        const VisualizerOptions &options; ///< The scene's options (e.g. VisualizerOptions::robot for robot views).

        /// Models drawn already, by a builder or by the caller: build() skips them.
        std::set<const Types::Model *> drawn;
        /// Per drawn state (a robot's or an end effector's): the source of its drawn pose at an arclength, for joint views.
        std::map<const Types::State *, std::function<Joint::PointPoseFn(double)>> point_sources;
        /// Per drawn stateful model (e.g. a prior): makes the view of a sensor measuring it (see makeSensorView).
        std::map<const Types::StatefulBase *, std::function<std::shared_ptr<Visualizable>(const std::shared_ptr<Sensors::SensorBase> &)>> sensor_views;
    };

    /**
     * @brief The process-wide builders of the views of an estimator's models (see the file
     *        comment). build() walks the estimator's models in three passes, Robots (robot and
     *        end-effector views), Sensors, then Joints, so a sensor or joint finds the views it
     *        attaches to whatever order the models were added in. In each pass every model not
     *        drawn yet is offered to the builders of that pass, the most recently added first;
     *        the first that draws it ends the search, so a builder added later overrides a
     *        built-in one. Models no builder draws (e.g. actuators) are skipped. Thread-safe.
     */
    class ModelViewRegistry
    {
    public:
        /// When a builder runs (see the class comment).
        enum class Pass
        {
            Robots,  ///< Views other views attach to: robots, end effectors.
            Sensors, ///< Sensor views, on a robot drawn in the Robots pass (ModelViewContext::sensor_views).
            Joints,  ///< Views between two drawn states (ModelViewContext::point_sources).
        };

        /// Draws `model` into `context.scene` and returns true, or returns false to leave it to another builder.
        using Builder = std::function<bool(ModelViewContext &context, const Types::pModelType &model)>;

        /// Adds `builder` to `pass` (see the class comment).
        static void add(Pass pass, Builder builder);

        /// Adds a builder of the models of type ModelT (or derived from it): `draw` is called with each, cast.
        template <typename ModelT>
        static void add(Pass pass, std::function<void(ModelViewContext &, const std::shared_ptr<ModelT> &)> draw)
        {
            add(pass, [draw = std::move(draw)](ModelViewContext &context, const Types::pModelType &model)
                {
                    auto typed = std::dynamic_pointer_cast<ModelT>(model);
                    if (!typed)
                        return false;
                    draw(context, typed);
                    return true; });
        }

        /**
         * @brief Draws the robots of prior type PriorT, a grid prior with a ContinuumRobot view
         *        (e.g. ContinuumRobots::WNOA::Prior<CustomNode>; the stock priors are built in):
         *        its backbone (toggle B), and the pose sensors measuring it (toggle S).
         */
        template <ContinuumRobots::GridPriorType PriorT>
        static void addRobot()
        {
            add<PriorT>(Pass::Robots, [](ModelViewContext &context, const std::shared_ptr<PriorT> &prior)
                        { drawRobot(context, prior); });
        }

        /**
         * @brief Draws the robot of `prior` (see addRobot) and records it in `context`. Public
         *        for builders and callers drawing a robot themselves (e.g. with options of their
         *        own); returns its view.
         */
        template <ContinuumRobots::GridPriorType PriorT>
        static std::shared_ptr<ContinuumRobot<typename PriorT::NodeType>> drawRobot(ModelViewContext &context, const std::shared_ptr<PriorT> &prior)
        {
            using NodeT = typename PriorT::NodeType;
            auto view = std::make_shared<ContinuumRobot<NodeT>>(prior->state());
            view->radius = context.options.robot.radius;
            view->setToggleKey(Key::B);
            context.scene.addVisualizable(view);
            view->bindPriorInterpolator(prior);
            view->setSpatialInterpolationPoints(context.options.robot.spatial_interpolation_points); // after the interpolator, without which it is a no-op
            view->bindSnapshotSource(context.scene.snapshotSource(context.estimator));           // offline: the snapshot of the drawn time
            context.drawn.insert(prior.get());
            context.scene.recordModelView(*prior, view);
            context.point_sources[prior->state().get()] = [view](double s)
            { return Joint::pointOn(view, s); };
            context.sensor_views[prior.get()] = [](const std::shared_ptr<Sensors::SensorBase> &sensor)
            { return makeSensorView<typename PriorT::ValuesType>(sensor); };
            return view;
        }

        /// Runs the builders over `context.estimator`'s models (see the class comment).
        static void build(ModelViewContext &context);

        /// As build(context), with a fresh context.
        static void build(Scene &scene, Estimator &estimator, const VisualizerOptions &options);

    private:
        struct Registry;
        static Registry &registry();
    };

    /**
     * @brief The view of `prior`'s robot in `scene`, drawn from an estimator's models (e.g. by
     *        Visualizer(estimator), VisualizerHost(estimator) before its build function runs, or
     *        Scene::addModelViews): e.g. to attach a mesh to it (ContinuumRobot::addSTL) or plot it
     *        (PlotWidget). E.g. `Default::robotView(vis, *prior)->addSTL(path, prior->state()->length)`.
     * @throws std::invalid_argument if `scene` has drawn no robot view of `prior` (ModelViewRegistry::drawRobot records it).
     */
    template <ContinuumRobots::GridPriorType PriorT>
    std::shared_ptr<ContinuumRobot<typename PriorT::NodeType>> robotView(const Scene &scene, const PriorT &prior)
    {
        auto view = std::dynamic_pointer_cast<ContinuumRobot<typename PriorT::NodeType>>(scene.modelView(prior));
        if (!view)
            throw std::invalid_argument("Default::robotView: the scene has drawn no robot view of this prior: draw the estimator's models first "
                                        "(Visualizer(estimator), or Scene::addModelViews once the prior is added).");
        return view;
    }
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_MODELVIEWS_HPP

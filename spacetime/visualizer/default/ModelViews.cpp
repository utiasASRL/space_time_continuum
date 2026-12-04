#include <spacetime/visualizer/default/ModelViews.hpp>

#include <array>
#include <mutex>
#include <utility>
#include <vector>

#include <gtsam/geometry/Pose3.h>

#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV.hpp>
#include <spacetime/estimator/joint_models/EndEffector.hpp>
#include <spacetime/estimator/joint_models/JointBase.hpp>
#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/visualizer/default/objects/EndEffector.hpp>

namespace Spacetime::Visualization::Default
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using EndEffectorModel = Joints::EndEffector<Joints::EndEffectorNode<Pose>>;

        /// The view of a joint between two drawn states, or false if either is not drawn.
        bool drawJoint(ModelViewContext &context, const Joints::JointBase &joint, Joint::PointPoseFn point_b)
        {
            const auto a = context.point_sources.find(joint.stateA().get());
            if (a == context.point_sources.end())
                return false;
            auto view = std::make_shared<Joint>(a->second(joint.arclengthA()), std::move(point_b), joint.hasOffset());
            view->setToggleKey(Key::N);
            context.scene.addVisualizable(view);
            return true;
        }

        /// An end effector's frame (toggle E): the point its joints attach to, and the pose sensors on it (toggle S).
        void drawEndEffector(ModelViewContext &context, const std::shared_ptr<EndEffectorModel> &end_effector)
        {
            auto frame = std::make_shared<EndEffector<Pose>>(end_effector);
            frame->setToggleKey(Key::E);
            frame->bindSnapshotSource(context.scene.snapshotSource(context.estimator));
            context.scene.addVisualizable(frame);
            context.drawn.insert(end_effector.get());
            context.point_sources[end_effector->state().get()] = [frame](double)
            { return frame->pointPose(); };
            const auto sensor_view = [](const std::shared_ptr<Sensors::SensorBase> &sensor)
            { return makeSensorView<Joints::EndEffectorNodeValues<Pose>>(sensor); };
            context.sensor_views[end_effector.get()] = sensor_view;
            context.sensor_views[end_effector->endEffectorPrior().get()] = sensor_view; // sensors measure its prior
        }
    } // namespace

    /// The registered builders, per pass, behind a mutex.
    struct ModelViewRegistry::Registry
    {
        std::mutex mutex;                             ///< Guards builders.
        std::array<std::vector<Builder>, 3> builders; ///< Per Pass, oldest first.

        /// The built-in builders (added here rather than by static initializers, whose order across libraries is unspecified).
        Registry()
        {
            const auto addTo = [this](Pass pass, Builder builder)
            { builders[static_cast<std::size_t>(pass)].push_back(std::move(builder)); };
            const auto robot = [&addTo](auto *tag)
            {
                using PriorT = std::remove_pointer_t<decltype(tag)>;
                addTo(Pass::Robots, [](ModelViewContext &context, const Types::pModelType &model)
                      {
                          auto prior = std::dynamic_pointer_cast<PriorT>(model);
                          if (!prior)
                              return false;
                          drawRobot(context, prior);
                          return true; });
            };
            robot(static_cast<ContinuumRobots::WNOA::Prior<> *>(nullptr));
            robot(static_cast<ContinuumRobots::WNOV::Prior<> *>(nullptr));
            robot(static_cast<ContinuumRobots::WNOAQuasiStatic::Prior<> *>(nullptr));
            addTo(Pass::Robots, [](ModelViewContext &context, const Types::pModelType &model)
                  {
                      auto end_effector = std::dynamic_pointer_cast<EndEffectorModel>(model);
                      if (!end_effector)
                          return false;
                      drawEndEffector(context, end_effector);
                      return true; });

            addTo(Pass::Sensors, [](ModelViewContext &context, const Types::pModelType &model)
                  {
                      auto sensor = std::dynamic_pointer_cast<Sensors::SensorBase>(model);
                      if (!sensor)
                          return false;
                      const auto make = context.sensor_views.find(sensor->stateful().get());
                      if (make == context.sensor_views.end())
                          return false; // its robot is not drawn
                      auto view = make->second(sensor);
                      view->setToggleKey(Key::S);
                      context.scene.addVisualizable(view);
                      return true; });

            addTo(Pass::Joints, [](ModelViewContext &context, const Types::pModelType &model)
                  {
                      auto joint = std::dynamic_pointer_cast<Joints::JointBase>(model);
                      if (!joint)
                          return false;
                      const auto b = context.point_sources.find(joint->stateB().get());
                      if (b == context.point_sources.end() || !drawJoint(context, *joint, b->second(joint->arclengthB())))
                      {
                          internal::warning() << "Visualizer: a joint's robots are not both drawn, so it is not drawn.";
                          return false;
                      }
                      return true; });
            addTo(Pass::Joints, [](ModelViewContext &context, const Types::pModelType &model)
                  {
                      auto end_effector = std::dynamic_pointer_cast<EndEffectorModel>(model);
                      if (!end_effector)
                          return false;
                      const auto frame = context.point_sources.find(end_effector->state().get());
                      if (frame == context.point_sources.end())
                          return false;
                      for (const auto &joint : end_effector->joints())
                          if (!drawJoint(context, *joint, frame->second(0.0)))
                              internal::warning() << "Visualizer: an end effector's robot is not drawn, so its joint is not drawn.";
                      return true; });
        }
    };

    ModelViewRegistry::Registry &ModelViewRegistry::registry()
    {
        static Registry instance; // thread-safe initialization
        return instance;
    }

    void ModelViewRegistry::add(Pass pass, Builder builder)
    {
        Registry &r = registry();
        std::lock_guard<std::mutex> lock(r.mutex);
        r.builders[static_cast<std::size_t>(pass)].push_back(std::move(builder));
    }

    void ModelViewRegistry::build(ModelViewContext &context)
    {
        std::array<std::vector<Builder>, 3> builders;
        {
            Registry &r = registry();
            std::lock_guard<std::mutex> lock(r.mutex);
            builders = r.builders;
        }
        // Drawn by the caller: skipped in every pass. A model drawn in one pass may still be
        // offered in a later one (e.g. an end effector's frame, then its joints).
        const std::set<const Types::Model *> drawn_before = context.drawn;
        const std::vector<Types::pModelType> models = context.estimator.models();
        for (const auto &pass_builders : builders)
            for (const auto &model : models)
            {
                if (drawn_before.count(model.get()))
                    continue;
                for (auto builder = pass_builders.rbegin(); builder != pass_builders.rend(); ++builder)
                    if ((*builder)(context, model))
                    {
                        context.drawn.insert(model.get());
                        break;
                    }
            }
    }

    void ModelViewRegistry::build(Scene &scene, Estimator &estimator, const VisualizerOptions &options)
    {
        ModelViewContext context{scene, estimator, options, {}, {}, {}};
        build(context);
    }
} // namespace Spacetime::Visualization::Default

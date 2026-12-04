#include <concepts>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/Types.hpp>
#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/joint_models/EndEffector.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using NodeType = ContinuumRobots::WNOA::Node<Pose>;
        using StateType = ContinuumRobots::ContinuumRobotState<NodeType>;
        using ValueType = ContinuumRobots::WNOA::NodeValues<Pose>;
        using PriorType = ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>;
        using Factors = Types::Model::Factors;

        std::shared_ptr<StateType> makeState() { return std::make_shared<StateType>(1.0, 3); }

        std::shared_ptr<PriorType> makePrior() { return std::make_shared<PriorType>(1.0, 3); }

        std::shared_ptr<Sensors::PoseSensor<ValueType>> makeSensor(const std::shared_ptr<PriorType> &prior)
        {
            return std::make_shared<Sensors::PoseSensor<ValueType>>(prior);
        }

        /// A stateful model extending its state by one row per call, relying on StatefulModelBase's default outer factors and queries.
        class RowModel : public Types::StatefulModelBase<StateType>
        {
        public:
            using Types::StatefulModelBase<StateType>::StatefulModelBase;

            Factors extendState(Spacetime::Types::KeyManager &km, double time, const gtsam::Values &, gtsam::Values &) override
            {
                state()->addStateAtTime(km, time);
                return {};
            }
        };

        /// A stateless model logging its extendState calls into `log`.
        class RecordingModel : public Types::Model
        {
        public:
            RecordingModel(std::string name, std::vector<std::string> &log) : m_name(std::move(name)), m_log(log) {}

            Factors extendState(Spacetime::Types::KeyManager &, double, const gtsam::Values &, gtsam::Values &) override
            {
                m_log.push_back(m_name);
                return {};
            }

        private:
            std::string m_name;
            std::vector<std::string> &m_log;
        };
    } // namespace

    TEST(StatefulModelBase, StoresItsTypedState)
    {
        auto state = makeState();
        RowModel model(state);
        static_assert(std::same_as<decltype(model.state()), std::shared_ptr<StateType>>);
        EXPECT_EQ(model.state(), state);

        // The same state, untyped, through the common base sensors hold.
        const Types::StatefulModelBase<> &base = model;
        EXPECT_EQ(base.state(), state);
    }

    TEST(StatefulModelBase, NullStateThrows)
    {
        EXPECT_THROW(RowModel(nullptr), std::invalid_argument);
    }

    TEST(StatefulModelBase, Hierarchy)
    {
        EXPECT_TRUE((std::derived_from<Types::StatefulModelBase<>, Types::Model>));
        EXPECT_TRUE((std::derived_from<Types::StatefulModelBase<StateType>, Types::StatefulModelBase<>>));
        EXPECT_TRUE((std::derived_from<PriorType, Types::StatefulModelBase<StateType>>));
        EXPECT_TRUE((std::derived_from<Joints::EndEffector<Joints::EndEffectorNode<Pose>>, Types::StatefulModelBase<>>));
        EXPECT_TRUE((std::derived_from<Sensors::SensorBase, Types::Model>));
        EXPECT_FALSE((std::derived_from<Sensors::SensorBase, Types::StatefulModelBase<>>));
        EXPECT_TRUE((std::derived_from<Actuators::ActuatorBase, Types::Model>));

        EXPECT_TRUE(Types::StatefulType<PriorType>);
        EXPECT_TRUE(Types::StatefulType<Joints::EndEffector<Joints::EndEffectorNode<Pose>>>);
        EXPECT_FALSE(Types::StatefulType<Sensors::SensorBase>);
    }

    TEST(StatefulModelBase, ItsLockedValuesAreItsStates)
    {
        auto state = makeState();
        state->lock("pose", 0.0, Pose());
        RowModel model(state);

        Spacetime::Types::KeyManager km;
        gtsam::Values new_values;
        model.extendState(km, 0.0, gtsam::Values(), new_values);
        EXPECT_EQ(model.lockedValues().size(), 1u);
        EXPECT_EQ(&model.lockedValues(), &state->lockedValues());
    }

    TEST(StatefulModelBase, SensorsGenerateTheirOuterFactorsWithIt)
    {
        auto prior = makePrior();
        auto sensor = makeSensor(prior);
        EXPECT_EQ(sensor->stateful(), prior);
        EXPECT_THROW(Sensors::PoseSensor<ValueType>(nullptr), std::runtime_error);
    }

    TEST(Robot, NullModelThrows)
    {
        Types::Robot robot;
        EXPECT_THROW(robot.addModel(nullptr), std::invalid_argument);
        EXPECT_TRUE(robot.models().empty());
    }

    TEST(EstimatorAddRobot, AddsTheRobotsModelsInOrder)
    {
        std::vector<std::string> log;
        auto prior = makePrior();
        auto sensor = makeSensor(prior);
        Types::Robot robot;
        robot.addModel(std::make_shared<RecordingModel>("a", log));
        robot.addModel(prior);
        robot.addModel(sensor);
        robot.addModel(std::make_shared<RecordingModel>("b", log));

        Estimator estimator(Testing::estimatorOptions(0.0));
        estimator.addModel(std::make_shared<RecordingModel>("first", log));
        estimator.addRobot(robot);
        ASSERT_EQ(estimator.getMeasurementQueues().size(), 1u);
        EXPECT_EQ(estimator.getMeasurementQueues()[0], sensor);

        estimator.estimate(0.0);
        EXPECT_EQ(log, (std::vector<std::string>{"first", "a", "b"}));
        EXPECT_FALSE(estimator.getCurrentValues().empty()); // the robot's prior was extended
    }

    TEST(EstimatorAddModel, SecondStatefulModelOnTheSameStateThrows)
    {
        auto prior = makePrior();
        auto state = prior->state();
        Estimator estimator(Testing::estimatorOptions(0.0));
        estimator.addPrior(prior);
        EXPECT_THROW(estimator.addModel(std::make_shared<RowModel>(state)), std::invalid_argument);
        EXPECT_THROW(estimator.addPrior(prior), std::invalid_argument); // the same prior twice

        std::vector<std::string> log;
        Types::Robot robot;
        robot.addModel(std::make_shared<RecordingModel>("valid", log));
        robot.addModel(std::make_shared<RowModel>(state));
        EXPECT_THROW(estimator.addRobot(robot), std::invalid_argument);

        // Nothing rejected was added, not even the robot's valid model: the state is extended once per step.
        estimator.estimate(0.0);
        EXPECT_EQ(state->estimation_nodes.size(), 3u);
        EXPECT_TRUE(log.empty());
    }

    // An end effector extends its state through its own prior, so the prior is not added separately.
    TEST(EstimatorAddModel, AnEndEffectorAndItsOwnPriorCannotBothBeAdded)
    {
        auto ee = std::make_shared<Joints::EndEffector<Joints::EndEffectorNode<Pose>>>(Pose());
        Estimator estimator(Testing::estimatorOptions(0.0));
        estimator.addModel(ee);
        EXPECT_THROW(estimator.addModel(ee->endEffectorPrior()), std::invalid_argument);
    }
} // namespace Spacetime

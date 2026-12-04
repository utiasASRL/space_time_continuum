/**
 * @file CustomNodeTests.cpp
 * @brief A node type derived from WNOA::Node with a variable of its own, used by a
 *        WNOA::Prior<CustomNode>: the node concepts, the extra variable's initial guess
 *        (Types::Node::initializeVariables) and factors, and interpolation and queries
 *        between such nodes, which never involve the extra variable.
 */

#include <memory>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotModels.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic.hpp>
#include <spacetime/estimator/continuum_robot_models/InterpolatedNode.hpp>
#include <spacetime/estimator/joint_models/EndEffector.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        namespace WNOA = ContinuumRobots::WNOA;
        namespace WNOV = ContinuumRobots::WNOV;
        namespace QuasiStatic = ContinuumRobots::WNOAQuasiStatic;

        constexpr double kInitialTemperature = 20.0;
        constexpr double kMeasuredTemperature = 25.0;

        /// A WNOA node with one more variable: a temperature, which the prior does not interpolate.
        struct CustomNode : public WNOA::Node<Pose>
        {
            CustomNode(Types::KeyManager &km, double arclength, double time) : WNOA::Node<Pose>(km, arclength, time)
            {
                temperatureKey_ = this->registerVariable<gtsam::Vector1>(km, "temperature", 'k');
            }

            gtsam::Key temperatureKey() const { return temperatureKey_; }

            void initializeVariables(gtsam::Values &new_values, const gtsam::Values &current_values) const override
            {
                (void)current_values;
                new_values.insert(temperatureKey_, gtsam::Vector1(kInitialTemperature));
            }

        private:
            gtsam::Key temperatureKey_;
        };

        // The concepts accept the derived node, and tell the priors' nodes apart.
        static_assert(WNOA::NodeType<CustomNode>);
        static_assert(WNOA::NodeType<WNOA::Node<Pose>>);
        static_assert(!WNOA::NodeType<WNOV::Node<Pose>>);
        static_assert(!WNOV::NodeType<WNOA::Node<Pose>>);
        static_assert(!QuasiStatic::NodeType<WNOA::Node<Pose>>);
        static_assert(Joints::EndEffectorNodeType<Joints::EndEffectorNode<Pose>>);
        static_assert(!Joints::EndEffectorNodeType<CustomNode>);
        static_assert(ContinuumRobots::GridPriorType<WNOA::Prior<CustomNode>>);
        static_assert(ContinuumRobots::Pose3GridPriorType<WNOV::Prior<>>);
        static_assert(!ContinuumRobots::GridPriorType<Joints::EndEffector<>>); // a stateful model owning a prior, not one
        static_assert(std::is_same_v<WNOA::Prior<>, WNOA::Prior<WNOA::Node<gtsam::Pose3>>>);
        static_assert(std::is_same_v<ContinuumRobots::WNOAModel<CustomNode>, WNOA::Prior<CustomNode>>);
        static_assert(std::is_same_v<ContinuumRobots::WNOVModel<>, WNOV::Prior<>>);
        static_assert(std::is_same_v<ContinuumRobots::WNOAQuasiStaticModel<>, QuasiStatic::Prior<>>);
        static_assert(std::is_same_v<WNOA::Prior<CustomNode>::StateType, ContinuumRobots::ContinuumRobotState<CustomNode>>);

        /// A WNOA prior that also measures every new node's temperature (as a model extending the prior would).
        class TemperaturePrior : public WNOA::Prior<CustomNode>
        {
        public:
            using WNOA::Prior<CustomNode>::Prior;

            Types::Model::Factors extendState(Types::KeyManager &km, double time, const gtsam::Values &current_values, gtsam::Values &new_values) override
            {
                const auto state = this->state();
                const size_t before = state->estimation_nodes.size();
                Types::Model::Factors factors = WNOA::Prior<CustomNode>::extendState(km, time, current_values, new_values);
                for (size_t i = before; i < state->estimation_nodes.size(); i++)
                    factors.push_back(std::make_shared<gtsam::PriorFactor<gtsam::Vector1>>(
                        state->estimation_nodes[i]->temperatureKey(), gtsam::Vector1(kMeasuredTemperature), gtsam::noiseModel::Isotropic::Sigma(1, 0.1)));
                return factors;
            }
        };

        std::shared_ptr<Types::Measurement> tipPose(double time, double arclength)
        {
            Eigen::Matrix4d value = Eigen::Matrix4d::Identity();
            value(0, 3) = arclength;
            return std::make_shared<Types::Measurement>(arclength, time, value, Eigen::MatrixXd::Identity(6, 6) * 1e-4, Eigen::MatrixXi::Ones(6, 1));
        }
    } // namespace

    TEST(CustomNode, PriorEstimatesTheExtraVariableAndInterpolatesBetweenNodes)
    {
        auto prior = std::make_shared<TemperaturePrior>(1.0, 3);
        auto sensor = std::make_shared<Sensors::PoseSensor<WNOA::NodeValues<Pose>>>(prior);
        // Between nodes (s = 0.75 lies in [0.5, 1]) and between rows (t = 0.05): the
        // interpolation factor must not depend on the temperature variables.
        sensor->addMeasurement(tipPose(0.0, 0.75));
        sensor->addMeasurement(tipPose(0.05, 0.75));
        sensor->addMeasurement(tipPose(0.1, 1.0));

        auto options = Testing::estimatorOptions(Estimator::BATCH_LAG);
        // The temperatures have only priors, so they are unlinked from the rest of the graph,
        // which METIS cannot order (see Types::Node::initializeVariables).
        options.lm_params.orderingType = gtsam::Ordering::COLAMD;
        Estimator estimator(options);
        estimator.addPrior(prior);
        estimator.addSensor(sensor);
        for (const double time : {0.0, 0.1})
            estimator.estimate(time);
        estimator.finalize();
        const gtsam::Values &values = estimator.getCurrentValues();

        const auto state = prior->state();
        ASSERT_EQ(state->estimation_nodes.size(), 6u); // 2 rows of 3 nodes
        for (const auto &node : state->estimation_nodes)
        {
            ASSERT_TRUE(values.exists(node->temperatureKey()));
            EXPECT_NEAR(values.at<gtsam::Vector1>(node->temperatureKey())(0), kMeasuredTemperature, 1e-6);
            EXPECT_EQ(node->interpolatedKeys().size(), 3u); // pose, strain and velocity only
        }

        // Queries between nodes interpolate the WNOA variables.
        auto queried = std::dynamic_pointer_cast<WNOA::NodeValues<Pose>>(prior->query(0.05, 0.75, values));
        ASSERT_NE(queried, nullptr);
        EXPECT_NEAR(queried->pose().translation().x(), 0.75, 1e-2);
        auto tip = std::dynamic_pointer_cast<WNOA::NodeValues<Pose>>(prior->query(0.1, 1.0, values));
        ASSERT_NE(tip, nullptr);
        EXPECT_NEAR(tip->pose().translation().x(), 1.0, 1e-2);
    }

    TEST(CustomNode, ExtraVariablesAreLeftOutOfInterpolatedNodes)
    {
        Types::KeyManager km;
        auto n0 = std::make_shared<CustomNode>(km, 0.0, 0.0);
        auto n1 = std::make_shared<CustomNode>(km, 1.0, 0.0);
        EXPECT_EQ(n0->keys().size(), 4u);
        WNOA::Prior<CustomNode> prior(1.0, 2);
        ContinuumRobots::InterpolatedNode<WNOA::Interpolator<CustomNode>> node(prior.interpolator(), 0.0, 0.5, n0, nullptr, n1, nullptr);
        EXPECT_EQ(node.cornerKeys().size(), 6u); // pose, strain and velocity of both nodes, no temperature
        for (const gtsam::Key key : node.cornerKeys())
            EXPECT_NE(gtsam::Symbol(key).chr(), 'k');
    }
} // namespace Spacetime

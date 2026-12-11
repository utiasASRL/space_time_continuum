/**
 * @file WNOAPriorHookTests.cpp
 * @brief WNOA::Prior's factor hooks (unaryFactors, timeFactors, spaceFactors, nodeFactors):
 *        the defaults build the prior's own factors, and a derived prior changes the prior's
 *        factors by overriding one, while extendState still sets every initial guess.
 */

#include <memory>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        namespace WNOA = ContinuumRobots::WNOA;
        using Prior = WNOA::Prior<>;
        using Node = Prior::NodeType;

        /// Counts the hooks' calls, and adds a strain prior per space segment.
        class CountingPrior : public Prior
        {
        public:
            using Prior::Prior;
            mutable int unary = 0, time = 0, space = 0, node = 0;

            Factors unaryFactors(const std::shared_ptr<Node> &base) const override
            {
                unary++;
                return Prior::unaryFactors(base);
            }
            Factors timeFactors(const std::shared_ptr<Node> &previous, const std::shared_ptr<Node> &current, unsigned int n) const override
            {
                time++;
                return Prior::timeFactors(previous, current, n);
            }
            Factors spaceFactors(const std::shared_ptr<Node> &previous, const std::shared_ptr<Node> &current, unsigned int segment) const override
            {
                space++;
                return Prior::spaceFactors(previous, current, segment);
            }
            Factors nodeFactors(const std::shared_ptr<Node> &current, const std::shared_ptr<Node> &previous, unsigned int n) const override
            {
                node++;
                return Prior::nodeFactors(current, previous, n);
            }
        };

        /// Replaces the WNOA space factors with a pull towards a constant curvature.
        class CurvedPrior : public Prior
        {
        public:
            using Prior::Prior;
            static constexpr double kCurvature = 2.0;

            Factors spaceFactors(const std::shared_ptr<Node> &previous, const std::shared_ptr<Node> &current, unsigned int segment) const override
            {
                Factors factors = Prior::spaceFactors(previous, current, segment);
                gtsam::Vector6 strain;
                strain << 0, kCurvature, 0, 1, 0, 0;
                factors.push_back(std::make_shared<gtsam::PriorFactor<gtsam::Vector6>>(current->strainKey(), strain, gtsam::noiseModel::Isotropic::Sigma(6, 1e-3)));
                return factors;
            }
        };

        /// A WNOA node with a bias of its own, which nodeFactors gives a prior and a random walk in time.
        struct BiasNode : public WNOA::Node<Pose>
        {
            BiasNode(Types::KeyManager &km, double arclength, double time) : WNOA::Node<Pose>(km, arclength, time)
            {
                biasKey_ = this->registerVariable<gtsam::Vector3>(km, "bias", 'c');
            }
            gtsam::Key biasKey() const { return biasKey_; }
            void initializeVariables(gtsam::Values &new_values, const gtsam::Values &) const override { new_values.insert(biasKey_, gtsam::Vector3::Zero().eval()); }

        private:
            gtsam::Key biasKey_;
        };

        class BiasPrior : public WNOA::Prior<BiasNode>
        {
        public:
            using WNOA::Prior<BiasNode>::Prior;
            bool random_walk = true; ///< Whether to link each bias to the previous row's (else it only has a prior).
            Factors nodeFactors(const std::shared_ptr<BiasNode> &node, const std::shared_ptr<BiasNode> &previous, unsigned int) const override
            {
                Factors factors{std::make_shared<gtsam::PriorFactor<gtsam::Vector3>>(node->biasKey(), gtsam::Vector3(0.1, 0.2, 0.3), gtsam::noiseModel::Isotropic::Sigma(3, 0.01))};
                if (previous && random_walk)
                    factors.push_back(std::make_shared<gtsam::BetweenFactor<gtsam::Vector3>>(previous->biasKey(), node->biasKey(), gtsam::Vector3::Zero(),
                                                                                             gtsam::noiseModel::Isotropic::Sigma(3, 0.01)));
                return factors;
            }
        };

        struct Row
        {
            Types::Model::Factors factors;
            gtsam::Values values;
        };

        /// Extends `prior` with rows at `times`, the values of each row added to the next's current values.
        std::vector<Row> extend(Prior &prior, const std::vector<double> &times)
        {
            Types::KeyManager km;
            gtsam::Values current;
            std::vector<Row> rows;
            for (const double time : times)
            {
                Row row;
                row.factors = prior.extendState(km, time, current, row.values);
                current.insert(row.values);
                rows.push_back(std::move(row));
            }
            return rows;
        }
    } // namespace

    // The hooks are called once per new node (time and node), segment (space) and row (unary).
    TEST(WNOAPriorHooks, EachHookIsCalledPerNodeSegmentOrRow)
    {
        CountingPrior prior(1.0, 4);
        const auto rows = extend(prior, {0.0, 0.1, 0.2});
        EXPECT_EQ(prior.unary, 3);
        EXPECT_EQ(prior.space, 3 * 3);
        EXPECT_EQ(prior.time, 2 * 4);
        EXPECT_EQ(prior.node, 3 * 4);

        Prior::Options options;
        options.remove_unary = true;
        CountingPrior first_row_only(1.0, 4, options);
        extend(first_row_only, {0.0, 0.1, 0.2});
        EXPECT_EQ(first_row_only.unary, 1);
    }

    // Overriding every hook with the base's own gives the stock prior's factors and initial guesses.
    TEST(WNOAPriorHooks, DefaultHooksBuildTheStockFactors)
    {
        for (const auto type : {WNOA::FactorType::WNOA, WNOA::FactorType::Legacy, WNOA::FactorType::Experimental})
        {
            Prior::Options options;
            options.factor_type = type;
            Prior stock(1.0, 3, options);
            CountingPrior counted(1.0, 3, options);
            const auto expected = extend(stock, {0.0, 0.1});
            const auto actual = extend(counted, {0.0, 0.1});
            ASSERT_EQ(expected.size(), actual.size());
            for (size_t r = 0; r < expected.size(); r++)
            {
                ASSERT_EQ(expected[r].factors.size(), actual[r].factors.size());
                EXPECT_TRUE(expected[r].values.equals(actual[r].values, 1e-12));
                gtsam::Values all = expected[0].values;
                if (r > 0)
                    all.insert(expected[r].values);
                for (size_t f = 0; f < expected[r].factors.size(); f++)
                {
                    EXPECT_EQ(expected[r].factors[f]->keys(), actual[r].factors[f]->keys());
                    EXPECT_NEAR(expected[r].factors[f]->error(all), actual[r].factors[f]->error(all), 1e-12);
                }
            }
        }
    }

    // A derived prior changes the robot's prior factors: here it pulls the strain towards a curvature.
    TEST(WNOAPriorHooks, OverridingSpaceFactorsChangesTheEstimate)
    {
        const auto solve = [](std::shared_ptr<Prior> prior)
        {
            prior->state()->lock("pose", 0.0, gtsam::Pose3());
            Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
            estimator.addPrior(prior);
            estimator.estimate(0.0);
            estimator.finalize();
            auto tip = std::dynamic_pointer_cast<Prior::ValuesType>(prior->query(0.0, 1.0, estimator.getCurrentValues()));
            return tip ? tip->epsilon() : gtsam::Vector6::Zero().eval();
        };
        const gtsam::Vector6 straight = solve(std::make_shared<Prior>(1.0, 3));
        const gtsam::Vector6 curved = solve(std::make_shared<CurvedPrior>(1.0, 3));
        EXPECT_NEAR(straight(1), 0.0, 1e-6);
        EXPECT_NEAR(curved(1), CurvedPrior::kCurvature, 1e-2);
    }

    // nodeFactors gives a custom node's own variables their factors; with the default (METIS)
    // ordering too, though those variables are linked only to each other, not to the poses.
    TEST(WNOAPriorHooks, NodeFactorsConstrainACustomNodesVariables)
    {
        for (const bool random_walk : {true, false}) // without it, each bias is a part of the graph of its own
        {
            auto prior = std::make_shared<BiasPrior>(1.0, 3);
            prior->random_walk = random_walk;
            prior->state()->lock("pose", 0.0, gtsam::Pose3());
            auto options = Testing::estimatorOptions(Estimator::BATCH_LAG);
            options.compute_covariance = true;
            Estimator estimator(options);
            estimator.addPrior(prior);
            for (const double time : {0.0, 0.1, 0.2})
                estimator.estimate(time);
            estimator.finalize();
            for (const auto &node : prior->state()->estimation_nodes)
                EXPECT_TRUE(estimator.getCurrentValues().at<gtsam::Vector3>(node->biasKey()).isApprox(gtsam::Vector3(0.1, 0.2, 0.3), 1e-6)) << random_walk;
        }
    }
} // namespace Spacetime

namespace Spacetime
{
    // GridPriorBase's snapshot queries give the same values and covariances as the pointer form,
    // typed as the prior's values.
    TEST(GridPriorSnapshotQuery, MatchesThePointerForm)
    {
        auto prior = std::make_shared<Prior>(1.0, 3);
        prior->state()->lock("pose", 0.0, gtsam::Pose3());
        auto sensor = std::make_shared<Sensors::PoseSensor<Prior::ValuesType>>(prior);
        Eigen::Matrix4d tip = Eigen::Matrix4d::Identity();
        tip(0, 3) = 0.9;
        for (const double time : {0.0, 0.1})
            sensor->addMeasurement(std::make_shared<Types::Measurement>(1.0, time, tip, Eigen::MatrixXd::Identity(6, 6) * 1e-4, Eigen::MatrixXi::Ones(6, 1)));
        auto options = Testing::estimatorOptions(Estimator::BATCH_LAG);
        options.compute_covariance = true;
        Estimator estimator(options);
        estimator.addPrior(prior);
        estimator.addSensor(sensor);
        estimator.estimate(0.0);
        estimator.estimate(0.1);
        estimator.finalize();
        const auto snapshot = estimator.getSnapshot();
        ASSERT_NE(snapshot, nullptr);

        Eigen::MatrixXd conditional, posterior;
        const auto expected = std::dynamic_pointer_cast<Prior::ValuesType>(
            prior->query(0.05, 0.75, snapshot->values, &conditional, snapshot->covariance.get(), &posterior));
        ASSERT_NE(expected, nullptr);

        const std::shared_ptr<Prior::ValuesType> values = prior->query(0.05, 0.75, *snapshot);
        ASSERT_NE(values, nullptr);
        EXPECT_TRUE(values->pose().equals(expected->pose(), 1e-12));

        const auto result = prior->queryCovariance(0.05, 0.75, *snapshot);
        ASSERT_TRUE(result);
        EXPECT_TRUE(result.values->pose().equals(expected->pose(), 1e-12));
        EXPECT_TRUE(result.conditional.isApprox(conditional));
        ASSERT_EQ(result.posterior.rows(), Prior::node_dim);
        EXPECT_TRUE(result.posterior.isApprox(posterior));

        // Before the first row nothing resolves.
        EXPECT_EQ(prior->query(-1.0, 0.5, *snapshot), nullptr);
        EXPECT_FALSE(prior->queryCovariance(-1.0, 0.5, *snapshot));
    }
} // namespace Spacetime

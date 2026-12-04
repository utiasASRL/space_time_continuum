#include <memory>
#include <set>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/WnoaFactor.h>
#include <gtest/gtest.h>

#include <spacetime/Types.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic.hpp>

namespace Spacetime::ContinuumRobots::WNOAQuasiStatic
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using TestNode = Node<Pose>;
        using ValuesType = NodeValues<Pose>;
        using PriorType = Prior<Node<Pose>>;
        using StateType = ContinuumRobots::ContinuumRobotState<TestNode>;
        using Matrix6 = Eigen::Matrix<double, 6, 6>;
        using Matrix12 = Eigen::Matrix<double, 12, 12>;
        using Vector6 = Eigen::Matrix<double, 6, 1>;
        using Vector12 = Eigen::Matrix<double, 12, 1>;
        using FactorVector = std::vector<std::shared_ptr<gtsam::NonlinearFactor>>;
        using StrainPrior = gtsam::PriorFactor<Vector6>;

        const Matrix12 Q0 = (Vector12() << 1e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6).finished().asDiagonal();
        const Matrix6 Q2 = Vector6(0.6, 0.5, 0.4, 0.3, 0.2, 0.1).asDiagonal();
        const Vector6 epsilon0 = (Vector6() << 0.0, 0.3, 0.0, 0.0, 0.0, 1.0).finished(); // bent in y, along z
        const Pose T0(gtsam::Rot3::Ry(0.2), gtsam::Point3(0.0, 0.0, 0.1));

        PriorType::Options priorOptions()
        {
            PriorType::Options options;
            options.base_start_point = ValuesType(T0, epsilon0);
            options.Q0 = Q0;
            options.Q2 = Q2;
            return options;
        }

        /// A 3-node, unit-length robot (ds = 0.5) under the quasi-static prior.
        struct Fixture
        {
            Spacetime::Types::KeyManager km;
            std::shared_ptr<PriorType> prior = std::make_shared<PriorType>(1.0, 3, priorOptions());
            std::shared_ptr<StateType> state = prior->state();
            gtsam::Values values;

            FactorVector extend(double time)
            {
                gtsam::Values new_values;
                FactorVector factors = prior->extendState(km, time, values, new_values);
                values.insert(new_values);
                return factors;
            }

            std::shared_ptr<TestNode> node(unsigned int row, unsigned int n) const { return state->estimation_nodes.at(row * 3 + n); }
        };

        gtsam::Matrix covarianceOf(const std::shared_ptr<gtsam::NonlinearFactor> &factor)
        {
            auto noise_factor = std::dynamic_pointer_cast<gtsam::NoiseModelFactor>(factor);
            return std::dynamic_pointer_cast<gtsam::noiseModel::Gaussian>(noise_factor->noiseModel())->covariance();
        }

        template <typename FactorT>
        std::vector<std::shared_ptr<FactorT>> factorsOfType(const FactorVector &factors)
        {
            std::vector<std::shared_ptr<FactorT>> out;
            for (const auto &factor : factors)
                if (auto typed = std::dynamic_pointer_cast<FactorT>(factor))
                    out.push_back(typed);
            return out;
        }
    }

    TEST(WNOAQuasiStaticPrior, EveryRowHasUnaryAndSpatialFactorsOnly)
    {
        Fixture f;
        for (const double t : {0.0, 0.1, 0.25})
        {
            const FactorVector factors = f.extend(t);
            ASSERT_EQ(factors.size(), 4u) << "t = " << t; // pose + strain unary, 2 spatial
            EXPECT_EQ(factorsOfType<gtsam::PriorFactor<Pose>>(factors).size(), 1u);
            EXPECT_EQ(factorsOfType<StrainPrior>(factors).size(), 1u);
            EXPECT_EQ(factorsOfType<gtsam::WnoaMotionFactor<Pose>>(factors).size(), 2u);
        }
        EXPECT_EQ(f.state->estimation_nodes.size(), 9u);
    }

    TEST(WNOAQuasiStaticPrior, NoFactorConnectsTwoRows)
    {
        Fixture f;
        f.extend(0.0);
        const FactorVector second = f.extend(0.1);

        std::set<gtsam::Key> second_row_keys;
        for (unsigned int n = 0; n < 3; n++)
            for (const gtsam::Key key : f.node(1, n)->keys())
                second_row_keys.insert(key);
        for (const auto &factor : second)
            for (const gtsam::Key key : factor->keys())
                EXPECT_TRUE(second_row_keys.count(key)) << "a second-row factor references a first-row key";
    }

    TEST(WNOAQuasiStaticPrior, UnaryFactorsHoldTheBaseNodeToTheReference)
    {
        Fixture f;
        const FactorVector factors = f.extend(0.0);

        const auto pose_prior = factorsOfType<gtsam::PriorFactor<Pose>>(factors).front();
        EXPECT_EQ(pose_prior->key(), f.node(0, 0)->poseKey());
        EXPECT_TRUE(pose_prior->prior().equals(T0));
        EXPECT_TRUE(covarianceOf(pose_prior).isApprox(Q0.topLeftCorner<6, 6>()));

        const auto strain_prior = factorsOfType<StrainPrior>(factors).front();
        EXPECT_EQ(strain_prior->key(), f.node(0, 0)->strainKey());
        EXPECT_TRUE(strain_prior->prior().isApprox(epsilon0));
        EXPECT_TRUE(covarianceOf(strain_prior).isApprox(Q0.bottomRightCorner<6, 6>()));
    }

    TEST(WNOAQuasiStaticPrior, SpatialFactorsMatchTheWNOAPriorsGtsamFactors)
    {
        // The quasi-static prior is the WNOA prior's arclength dimension alone: its spatial
        // factors are the "wnoa" factor type's (pose, strain) WnoaMotionFactor.
        Fixture f;
        const auto spatial = factorsOfType<gtsam::WnoaMotionFactor<Pose>>(f.extend(0.0));
        ASSERT_EQ(spatial.size(), 2u);

        for (unsigned int n = 0; n < 2; n++)
        {
            const gtsam::WnoaMotionFactor<Pose> expected(
                f.node(0, n)->poseKey(), f.node(0, n)->strainKey(),
                f.node(0, n + 1)->poseKey(), f.node(0, n + 1)->strainKey(), 0.5, Q2.diagonal());
            EXPECT_TRUE(spatial[n]->equals(expected, 1e-12)) << "factor " << n;
        }
    }

    TEST(WNOAQuasiStaticPrior, InitialGuessIsTheZeroErrorConstantStrainChain)
    {
        Fixture f;
        FactorVector factors = f.extend(0.0);
        const FactorVector second = f.extend(0.1);
        factors.insert(factors.end(), second.begin(), second.end());

        for (unsigned int row = 0; row < 2; row++)
            for (unsigned int n = 0; n < 3; n++)
            {
                const ValuesType v = f.node(row, n)->getValues(f.values);
                EXPECT_TRUE(v.pose().equals(T0 * Pose::Expmap((0.5 * n) * epsilon0), 1e-12)) << "row " << row << " node " << n;
                EXPECT_TRUE(v.epsilon().isApprox(epsilon0));
            }
        for (const auto &factor : factors)
            EXPECT_NEAR(factor->error(f.values), 0.0, 1e-18);
    }

    TEST(WNOAQuasiStaticPrior, ExtendingAtOrBeforeTheLastRowAddsNothing)
    {
        Fixture f;
        f.extend(0.1);
        EXPECT_TRUE(f.extend(0.1).empty());
        EXPECT_TRUE(f.extend(0.05).empty());
        EXPECT_EQ(f.state->estimation_nodes.size(), 3u);
    }

} // namespace Spacetime::ContinuumRobots::WNOAQuasiStatic

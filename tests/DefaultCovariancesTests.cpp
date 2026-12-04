#include <memory>
#include <string>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/joint_models/EndEffectorPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/StraightStrain.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA/WNOAPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/WNOAQuasiStaticPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV/WNOVPrior.hpp>
#include <spacetime/estimator/utilities/ConfigLoader.hpp>

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using Vector6 = gtsam::Vector6;
        using Matrix6 = Eigen::Matrix<double, 6, 6>;
        using WnoaPrior = ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>;
        using QuasiStaticPrior = ContinuumRobots::WNOAQuasiStatic::Prior<ContinuumRobots::WNOAQuasiStatic::Node<Pose>>;
        using WnovPrior = ContinuumRobots::WNOV::Prior<ContinuumRobots::WNOV::Node<Pose>>;

        const std::string kPaperConfig = std::string(PROJECT_SOURCE_DIR) +
                                         "/papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots/configs/experiment_base.json";

        /// Whether constructing with `make` logs the tangent-axis warning.
        template <typename F>
        bool warnsAboutTangent(F make)
        {
            testing::internal::CaptureStdout();
            make();
            return testing::internal::GetCapturedStdout().find("tangent axis") != std::string::npos;
        }
    } // namespace

    TEST(DefaultCovariances, WnoaOptionsMatchThePaperExperimentConfig)
    {
        Utilities::ConfigLoader loader;
        ASSERT_TRUE(loader.loadConfig(kPaperConfig));
        const ContinuumRobots::WNOA::PriorOptions<Pose> paper = loader.loadWNOAPriorOptions<Pose>();

        const ContinuumRobots::WNOA::PriorOptions<Pose> defaults;
        EXPECT_TRUE(defaults.Q1.isApprox(paper.Q1));
        EXPECT_TRUE(defaults.Q2.isApprox(paper.Q2));
        EXPECT_TRUE(defaults.Q3.isApprox(paper.Q3));
        EXPECT_TRUE(defaults.Q4.isApprox(paper.Q4));

        // The paper's tangent axis is z; the library's is x: the rotational-strain diagonal
        // (Q0 rows 6..8) is permuted z -> x, x -> y, y -> z. Everything else is the same.
        WnoaPrior::Matrix3N expected = paper.Q0;
        expected(6, 6) = paper.Q0(8, 8);
        expected(7, 7) = paper.Q0(6, 6);
        expected(8, 8) = paper.Q0(7, 7);
        EXPECT_TRUE(defaults.Q0.isApprox(expected));
        EXPECT_TRUE(defaults.Q0.isDiagonal());
        EXPECT_TRUE(defaults.overrides.empty());
    }

    TEST(DefaultCovariances, QuasiStaticOptionsShareTheWnoaTuning)
    {
        const ContinuumRobots::WNOA::PriorOptions<Pose> wnoa;
        const ContinuumRobots::WNOAQuasiStatic::PriorOptions<Pose> quasi_static;
        EXPECT_TRUE(quasi_static.Q0.isApprox(wnoa.Q0.topLeftCorner<12, 12>()));
        EXPECT_TRUE(quasi_static.Q2.isApprox(wnoa.Q2));
        EXPECT_TRUE(quasi_static.overrides.empty());
    }

    TEST(DefaultCovariances, WnovOptionsAndEndEffectorAreIdentity)
    {
        const ContinuumRobots::WNOV::PriorOptions<Pose> wnov;
        EXPECT_TRUE(wnov.Q0.isIdentity());
        EXPECT_TRUE(wnov.Q1.isIdentity());
        EXPECT_TRUE(wnov.Q2.isIdentity());
        EXPECT_TRUE(wnov.T0.equals(Pose()));
        EXPECT_TRUE(wnov.epsilon0.isApprox(ContinuumRobots::straightStrain<Pose>()));
        EXPECT_TRUE(wnov.overrides.empty());
        EXPECT_TRUE(Joints::EndEffectorPrior<Joints::EndEffectorNode<Pose>>::DefaultCovariances().isOnes());
    }

    TEST(DefaultCovariances, DefaultConstructedPriorsCarryThem)
    {
        const WnoaPrior::Options wnoa_defaults;
        const WnoaPrior wnoa(1.0, 3);
        EXPECT_TRUE(wnoa.options().Q0 == wnoa_defaults.Q0);
        EXPECT_TRUE(wnoa.options().Q1 == wnoa_defaults.Q1);
        EXPECT_TRUE(wnoa.options().Q2 == wnoa_defaults.Q2);
        EXPECT_TRUE(wnoa.options().Q3 == wnoa_defaults.Q3);
        EXPECT_TRUE(wnoa.options().Q4 == wnoa_defaults.Q4);
        EXPECT_EQ(wnoa.options().factor_type, wnoa_defaults.factor_type);
        EXPECT_TRUE(wnoa.covarianceProfiles().Q1.isConstant());
        EXPECT_TRUE(wnoa.covarianceProfiles().Q1.at(0) == wnoa_defaults.Q1);
        EXPECT_TRUE(wnoa.covarianceProfiles().Q2.at(0) == wnoa_defaults.Q2);
        EXPECT_TRUE(wnoa.covarianceProfiles().Q3.at(0) == wnoa_defaults.Q3);
        EXPECT_TRUE(wnoa.covarianceProfiles().Q4.at(0) == wnoa_defaults.Q4);

        const QuasiStaticPrior::Options qs_defaults;
        const QuasiStaticPrior quasi_static(1.0, 3);
        EXPECT_TRUE(quasi_static.options().Q0 == qs_defaults.Q0);
        EXPECT_TRUE(quasi_static.options().Q2 == qs_defaults.Q2);
        EXPECT_TRUE(quasi_static.covarianceProfiles().Q2.isConstant());
        EXPECT_TRUE(quasi_static.covarianceProfiles().Q2.at(0) == qs_defaults.Q2);

        const WnovPrior wnov(1.0, 3);
        EXPECT_TRUE(wnov.options().Q0.isIdentity());
        EXPECT_TRUE(wnov.options().epsilon0.isApprox(ContinuumRobots::straightStrain<Pose>()));
        EXPECT_TRUE(wnov.covarianceProfiles().Q1.at(0).isIdentity());
        EXPECT_TRUE(wnov.covarianceProfiles().Q2.at(0).isIdentity());

        WnoaPrior::Options options;
        options.remove_unary = true;
        EXPECT_TRUE(WnoaPrior(1.0, 3, options).options().remove_unary);
        EXPECT_NO_THROW(Joints::EndEffectorPrior<Joints::EndEffectorNode<Pose>>(std::make_shared<Joints::EndEffectorPrior<Joints::EndEffectorNode<Pose>>::StateType>(std::vector<double>{0.0}), Pose()));
    }

    TEST(StraightStrain, IsAUnitStrainAlongX)
    {
        EXPECT_TRUE(ContinuumRobots::straightStrain<Pose>().isApprox((Vector6() << 0, 0, 0, 1, 0, 0).finished()));
        EXPECT_TRUE(ContinuumRobots::straightStrain<gtsam::Pose2>().isApprox(gtsam::Vector3(1, 0, 0)));
        EXPECT_TRUE(ContinuumRobots::WNOA::NodeValues<Pose>().epsilon().isApprox(ContinuumRobots::straightStrain<Pose>()));
        EXPECT_TRUE(ContinuumRobots::WNOA::NodeValues<Pose>().varpi().isZero());
        EXPECT_TRUE(ContinuumRobots::WNOAQuasiStatic::NodeValues<Pose>().epsilon().isApprox(ContinuumRobots::straightStrain<Pose>()));
    }

    TEST(StraightStrain, TangentAxisCheck)
    {
        EXPECT_TRUE(ContinuumRobots::isTangentX<Pose>((Vector6() << 0, 0, 0, 1, 0, 0).finished()));
        EXPECT_TRUE(ContinuumRobots::isTangentX<Pose>((Vector6() << 2, -1, 3, 0.9, 0.1, -0.2).finished())); // bent and sheared
        EXPECT_FALSE(ContinuumRobots::isTangentX<Pose>((Vector6() << 0, 0, 0, 0, 0, 1).finished()));       // z tangent
        EXPECT_FALSE(ContinuumRobots::isTangentX<Pose>((Vector6() << 0, 0, 0, -1, 0, 0).finished()));      // backwards
        EXPECT_FALSE(ContinuumRobots::isTangentX<Pose>(Vector6::Zero()));
    }

    TEST(StraightStrain, PriorsWarnWhenTheTangentAxisIsNotX)
    {
        const Vector6 z_tangent = (Vector6() << 0, 0, 0, 0, 0, 1).finished();
        const Vector6 x_tangent = ContinuumRobots::straightStrain<Pose>();

        WnoaPrior::Options bad, good;
        bad.base_start_point.epsilon(z_tangent);
        EXPECT_TRUE(warnsAboutTangent([&] { WnoaPrior(1.0, 3, bad); }));
        EXPECT_FALSE(warnsAboutTangent([&] { WnoaPrior(1.0, 3, good); }));

        QuasiStaticPrior::Options qs_bad;
        qs_bad.base_start_point = QuasiStaticPrior::ValuesType(Pose(), z_tangent);
        EXPECT_TRUE(warnsAboutTangent([&] { QuasiStaticPrior(1.0, 3, qs_bad); }));
        EXPECT_FALSE(warnsAboutTangent([&] { QuasiStaticPrior(1.0, 3); }));

        WnovPrior::Options wnov_bad, wnov_good;
        wnov_bad.epsilon0 = Vector6::Zero();
        wnov_good.epsilon0 = x_tangent;
        EXPECT_TRUE(warnsAboutTangent([&] { WnovPrior(1.0, 3, wnov_bad); }));
        EXPECT_FALSE(warnsAboutTangent([&] { WnovPrior(1.0, 3, wnov_good); }));
    }
} // namespace Spacetime

#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/continuum_robot_models/WNOA/WNOAPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOAQuasiStatic/WNOAQuasiStaticPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV/WNOVPrior.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>

// The priors' two constructors, (length, nodes) and (arclengths): the grid state they build,
// the options they keep, and the grids they reject.
namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using Matrix6 = Eigen::Matrix<double, 6, 6>;
        using Vector6 = Eigen::Matrix<double, 6, 1>;
        using WnoaPrior = ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>;
        using WnovPrior = ContinuumRobots::WNOV::Prior<ContinuumRobots::WNOV::Node<Pose>>;
        using QuasiStaticPrior = ContinuumRobots::WNOAQuasiStatic::Prior<ContinuumRobots::WNOAQuasiStatic::Node<Pose>>;

        const std::vector<double> kArclengths = {0.0, 0.1, 0.45, 0.8};

        Matrix6 diag(double r, double t) { return (Vector6() << r, r, r, t, t, t).finished().asDiagonal(); }

        template <typename PriorT>
        void expectEvenlySpaced(const PriorT &prior, double length, unsigned int nodes)
        {
            ASSERT_NE(prior.state(), nullptr);
            const std::vector<double> &arclengths = prior.state()->arclengths;
            ASSERT_EQ(arclengths.size(), nodes);
            EXPECT_EQ(prior.state()->spatial_dim, nodes);
            EXPECT_DOUBLE_EQ(prior.state()->length, length);
            for (unsigned int n = 0; n < nodes; n++)
                EXPECT_NEAR(arclengths[n], length * n / (nodes - 1), 1e-12) << "node " << n;
        }

        template <typename PriorT>
        void expectArclengths(const PriorT &prior, const std::vector<double> &expected)
        {
            ASSERT_NE(prior.state(), nullptr);
            EXPECT_EQ(prior.state()->arclengths, expected);
            EXPECT_EQ(prior.state()->spatial_dim, expected.size());
            EXPECT_DOUBLE_EQ(prior.state()->length, expected.back());
        }

        /// Every invalid grid throws std::invalid_argument from both constructors.
        template <typename PriorT>
        void expectInvalidGridsThrow()
        {
            EXPECT_THROW(PriorT(1.0, 1), std::invalid_argument);
            EXPECT_THROW(PriorT(1.0, 0), std::invalid_argument);
            EXPECT_THROW(PriorT(0.0, 3), std::invalid_argument);
            EXPECT_THROW(PriorT(-1.0, 3), std::invalid_argument);
            EXPECT_THROW(PriorT(std::vector<double>{}), std::invalid_argument);
            EXPECT_THROW(PriorT(std::vector<double>{0.0, 0.5, 0.5}), std::invalid_argument);
            EXPECT_THROW(PriorT(std::vector<double>{0.0, 1.0, 0.5}), std::invalid_argument);
        }
    } // namespace

    // ---- WNOA ------------------------------------------------------------------------------

    TEST(PriorConstruction, WnoaLengthAndNodesGiveAnEvenGrid)
    {
        expectEvenlySpaced(WnoaPrior(1.0, 3), 1.0, 3);
        expectEvenlySpaced(WnoaPrior(0.6, 5), 0.6, 5);
    }

    TEST(PriorConstruction, WnoaArclengthsAreKept)
    {
        expectArclengths(WnoaPrior(kArclengths), kArclengths);
    }

    TEST(PriorConstruction, WnoaKeepsItsOptions)
    {
        WnoaPrior::Options options;
        options.Q1 = diag(2.0, 3.0);
        options.base_start_point.pose(Pose(gtsam::Rot3::Rz(0.2), gtsam::Point3(0.1, 0.2, 0.3)));
        options.factor_type = ContinuumRobots::WNOA::FactorType::Legacy;
        options.remove_unary = true;
        for (const auto &made : {std::make_shared<WnoaPrior>(1.0, 4, options), std::make_shared<WnoaPrior>(kArclengths, options)})
        {
            const WnoaPrior &prior = *made;
            EXPECT_TRUE(prior.options().Q1 == diag(2.0, 3.0));
            EXPECT_TRUE(prior.options().Q2 == WnoaPrior::Options().Q2);
            EXPECT_TRUE(prior.options().base_start_point.pose().equals(options.base_start_point.pose()));
            EXPECT_EQ(prior.options().factor_type, ContinuumRobots::WNOA::FactorType::Legacy);
            EXPECT_TRUE(prior.options().remove_unary);
            EXPECT_TRUE(prior.covarianceProfiles().Q1.isConstant());
            EXPECT_TRUE(prior.covarianceProfiles().Q1.at(0) == diag(2.0, 3.0));
        }
    }

    TEST(PriorConstruction, WnoaOverridesReachTheProfiles)
    {
        WnoaPrior::Options options;
        options.overrides.overrideQ1(0.45, diag(5.0, 6.0)).overrideQ4(-1, diag(7.0, 8.0));
        const WnoaPrior prior(kArclengths, options);
        EXPECT_TRUE(prior.covarianceProfiles().Q1.at(2) == diag(5.0, 6.0));
        EXPECT_TRUE(prior.covarianceProfiles().Q1.at(1) == options.Q1);
        EXPECT_TRUE(prior.covarianceProfiles().Q4.at(2) == diag(7.0, 8.0));

        WnoaPrior::Options even;
        even.overrides.overrideQ2(0.5, diag(1.0, 2.0));
        const WnoaPrior even_prior(1.0, 3, even);
        EXPECT_TRUE(even_prior.covarianceProfiles().Q2.at(1) == diag(1.0, 2.0));
        EXPECT_TRUE(even_prior.covarianceProfiles().Q2.at(0) == even.Q2);
    }

    TEST(PriorConstruction, WnoaRejectsInvalidGrids)
    {
        expectInvalidGridsThrow<WnoaPrior>();
    }

    // ---- WNOV ------------------------------------------------------------------------------

    TEST(PriorConstruction, WnovLengthAndNodesGiveAnEvenGrid)
    {
        expectEvenlySpaced(WnovPrior(1.0, 3), 1.0, 3);
        expectEvenlySpaced(WnovPrior(0.6, 5), 0.6, 5);
    }

    TEST(PriorConstruction, WnovArclengthsAreKept)
    {
        expectArclengths(WnovPrior(kArclengths), kArclengths);
    }

    TEST(PriorConstruction, WnovKeepsItsOptions)
    {
        WnovPrior::Options options;
        options.Q1 = diag(2.0, 3.0);
        options.T0 = Pose(gtsam::Rot3::Ry(0.1), gtsam::Point3(0.0, 0.0, 0.2));
        options.epsilon0 = (Vector6() << 0.0, 0.3, 0.0, 1.0, 0.0, 0.0).finished();
        options.fixed_noise_model = true;
        for (const auto &made : {std::make_shared<WnovPrior>(1.0, 4, options), std::make_shared<WnovPrior>(kArclengths, options)})
        {
            const WnovPrior &prior = *made;
            EXPECT_TRUE(prior.options().Q1 == diag(2.0, 3.0));
            EXPECT_TRUE(prior.options().Q0.isIdentity());
            EXPECT_TRUE(prior.options().T0.equals(options.T0));
            EXPECT_TRUE(prior.options().epsilon0 == options.epsilon0);
            EXPECT_TRUE(prior.options().fixed_noise_model);
            EXPECT_TRUE(prior.covarianceProfiles().Q1.at(0) == diag(2.0, 3.0));
        }
    }

    TEST(PriorConstruction, WnovOverridesReachTheProfiles)
    {
        WnovPrior::Options options;
        options.overrides.overrideQ1(0.1, diag(5.0, 6.0)).overrideQ2(0.8, diag(7.0, 8.0));
        const WnovPrior prior(kArclengths, options);
        EXPECT_TRUE(prior.covarianceProfiles().Q1.at(1) == diag(5.0, 6.0));
        EXPECT_TRUE(prior.covarianceProfiles().Q1.at(0).isIdentity());
        EXPECT_TRUE(prior.covarianceProfiles().Q2.at(3) == diag(7.0, 8.0));
    }

    TEST(PriorConstruction, WnovRejectsInvalidGrids)
    {
        expectInvalidGridsThrow<WnovPrior>();
    }

    // ---- Quasi-static -----------------------------------------------------------------------

    TEST(PriorConstruction, QuasiStaticLengthAndNodesGiveAnEvenGrid)
    {
        expectEvenlySpaced(QuasiStaticPrior(1.0, 3), 1.0, 3);
        expectEvenlySpaced(QuasiStaticPrior(0.6, 5), 0.6, 5);
    }

    TEST(PriorConstruction, QuasiStaticArclengthsAreKept)
    {
        expectArclengths(QuasiStaticPrior(kArclengths), kArclengths);
    }

    TEST(PriorConstruction, QuasiStaticKeepsItsOptions)
    {
        QuasiStaticPrior::Options options;
        options.Q2 = diag(2.0, 3.0);
        options.base_start_point = QuasiStaticPrior::ValuesType(Pose(gtsam::Rot3::Rz(0.2), gtsam::Point3(0.1, 0.0, 0.0)),
                                                                (Vector6() << 0.0, 0.1, 0.0, 1.0, 0.0, 0.0).finished());
        options.cache_noise_model = false;
        for (const auto &made : {std::make_shared<QuasiStaticPrior>(1.0, 4, options), std::make_shared<QuasiStaticPrior>(kArclengths, options)})
        {
            const QuasiStaticPrior &prior = *made;
            EXPECT_TRUE(prior.options().Q2 == diag(2.0, 3.0));
            EXPECT_TRUE(prior.options().Q0 == QuasiStaticPrior::Options().Q0);
            EXPECT_TRUE(prior.options().base_start_point.pose().equals(options.base_start_point.pose()));
            EXPECT_TRUE(prior.options().base_start_point.epsilon() == options.base_start_point.epsilon());
            EXPECT_FALSE(prior.options().cache_noise_model);
            EXPECT_TRUE(prior.covarianceProfiles().Q2.at(0) == diag(2.0, 3.0));
        }
    }

    TEST(PriorConstruction, QuasiStaticOverridesReachTheProfiles)
    {
        QuasiStaticPrior::Options options;
        options.overrides.overrideQ2(0.45, diag(5.0, 6.0));
        const QuasiStaticPrior prior(kArclengths, options);
        EXPECT_TRUE(prior.covarianceProfiles().Q2.at(2) == diag(5.0, 6.0));
        EXPECT_TRUE(prior.covarianceProfiles().Q2.at(0) == options.Q2);
    }

    TEST(PriorConstruction, QuasiStaticRejectsInvalidGrids)
    {
        expectInvalidGridsThrow<QuasiStaticPrior>();
    }

    // ---- The grid state ---------------------------------------------------------------------

    TEST(PriorConstruction, ContinuumRobotStateRejectsInvalidGrids)
    {
        using StateType = ContinuumRobots::ContinuumRobotState<ContinuumRobots::WNOA::Node<Pose>>;
        EXPECT_THROW(StateType(1.0, 1), std::invalid_argument);
        EXPECT_THROW(StateType(1.0, 0), std::invalid_argument);
        EXPECT_THROW(StateType(0.0, 3), std::invalid_argument);
        EXPECT_THROW(StateType(-1.0, 3), std::invalid_argument);
        EXPECT_THROW(StateType(std::vector<double>{}), std::invalid_argument);
        EXPECT_THROW(StateType(std::vector<double>{0.0, 0.5, 0.5}), std::invalid_argument);
        EXPECT_THROW(StateType(std::vector<double>{0.0, 1.0, 0.5}), std::invalid_argument);
        EXPECT_NO_THROW(StateType(1.0, 2));
        EXPECT_NO_THROW(StateType{kArclengths});
    }
} // namespace Spacetime

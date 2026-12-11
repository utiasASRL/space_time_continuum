#include <memory>
#include <optional>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/bias_models/Bias.hpp>
#include <spacetime/estimator/bias_models/ConstantBias.hpp>
#include <spacetime/estimator/sensor_models/RelativePointFactor.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include "NumericalDifferentiation.hpp"
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Vector3 = gtsam::Vector3;
        using Constant3 = Biases::ConstantBias<Vector3>;

        Biases::ConstantBiasOptions<Vector3> options3()
        {
            Biases::ConstantBiasOptions<Vector3> options;
            options.initial = Vector3(0.1, -0.2, 0.3);
            options.initial_covariance = Vector3(1e-2, 2e-2, 3e-2).asDiagonal();
            return options;
        }

        /// A sensor measuring a bias directly, at its placeholder key (resolved by the model's getOuterFactor).
        struct DirectBiasSensor : public Sensors::SensorBase
        {
            using Sensors::SensorBase::SensorBase;
            gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
            {
                return std::make_shared<gtsam::PriorFactor<Vector3>>(Biases::BiasKeys<Vector3>::Bias(), Vector3(measurement->value),
                                                                     gtsam::noiseModel::Gaussian::Covariance(measurement->covariance));
            }
        };
    } // namespace

    TEST(ConstantBias, TheFirstEstimateAddsTheOnlyKeyWithItsPrior)
    {
        Constant3 model(options3());
        EXPECT_FALSE(model.hasKey());
        EXPECT_THROW(model.key(), std::logic_error);

        Types::KeyManager km;
        gtsam::Values values, new_values;
        const auto factors = model.extendState(km, 0.0, values, new_values);
        ASSERT_TRUE(model.hasKey());
        ASSERT_EQ(factors.size(), 1u);
        const auto prior = std::dynamic_pointer_cast<gtsam::PriorFactor<Vector3>>(factors.front());
        ASSERT_NE(prior, nullptr);
        EXPECT_EQ(prior->key(), model.key());
        EXPECT_TRUE(gtsam::assert_equal(options3().initial, prior->prior()));
        EXPECT_TRUE(gtsam::assert_equal(options3().initial, new_values.at<Vector3>(model.key())));
        values.insert(new_values);

        const gtsam::Key key = model.key();
        km.drainPending();
        for (double t : {0.1, 0.2, 0.3})
        {
            gtsam::Values later;
            EXPECT_TRUE(model.extendState(km, t, values, later).empty());
            EXPECT_TRUE(later.empty());
            EXPECT_EQ(model.key(), key);
        }
        // Each later estimate moves the key to its time, so a smoother keeps it in its window.
        EXPECT_DOUBLE_EQ(km.timestampOf(key), 0.3);
        const auto pending = km.drainPending();
        ASSERT_EQ(pending.count(key), 1u);
        EXPECT_DOUBLE_EQ(pending.at(key), 0.3);
    }

    TEST(ConstantBias, QueriesIgnoreTimeAndArclength)
    {
        Constant3 model(options3());
        EXPECT_FALSE(model.query(gtsam::Values()).has_value());
        EXPECT_EQ(model.query(0.0, 0.0, gtsam::Values()), nullptr);

        Types::KeyManager km;
        gtsam::Values values;
        model.extendState(km, 1.0, gtsam::Values(), values);
        ASSERT_TRUE(model.query(values).has_value());
        EXPECT_TRUE(gtsam::assert_equal(options3().initial, *model.query(values)));
        for (const auto &[t, s] : {std::pair{-5.0, 0.0}, std::pair{1.0, 0.2}, std::pair{100.0, -3.0}})
        {
            Eigen::MatrixXd conditional, posterior_covariance;
            const auto node = std::dynamic_pointer_cast<Biases::BiasNodeValues<Vector3>>(
                model.query(t, s, values, &conditional, nullptr, &posterior_covariance));
            ASSERT_NE(node, nullptr);
            EXPECT_TRUE(gtsam::assert_equal(options3().initial, node->bias()));
            EXPECT_TRUE(conditional.isZero());
            EXPECT_EQ(conditional.rows(), 3);
            EXPECT_EQ(posterior_covariance.size(), 0);
        }
        EXPECT_EQ(model.covarianceKeyGroups(values), std::vector<gtsam::KeyVector>{{model.key()}});
    }

    TEST(ConstantBias, MeasurementsAtEveryTimeAddUpInASlidingWindow)
    {
        // Each measurement is the same bias plus a different error: averaged over the run, they
        // recover it, which only works if the key outlives the window.
        Biases::ConstantBiasOptions<Vector3> options;
        options.initial = Vector3::Zero();
        options.initial_covariance = Eigen::Matrix3d::Identity();
        for (const auto smoother : {EstimatorOptions::Smoother::Batch, EstimatorOptions::Smoother::Incremental})
        {
            auto model = std::make_shared<Constant3>(options);
            auto sensor = std::make_shared<DirectBiasSensor>(model);
            // A time-varying bias alongside, whose nodes the smoother does marginalize.
            auto walk = std::make_shared<Biases::BiasModel<Vector3>>();
            EstimatorOptions estimator_options = Testing::estimatorOptions(0.3);
            estimator_options.smoother = smoother;
            Estimator estimator(estimator_options);
            estimator.addModel(model);
            estimator.addModel(walk);
            estimator.addSensor(sensor);

            const Vector3 bias(0.2, -0.1, 0.05);
            const int n = 40;
            for (int k = 0; k < n; k++)
            {
                const Vector3 error = 0.01 * (k % 2 ? 1.0 : -1.0) * Vector3::Ones();
                sensor->addMeasurement(0.0, 0.1 * k, bias + error, 1e-4 * Eigen::Matrix3d::Identity());
            }
            for (int k = 0; k < n; k++)
                estimator.estimate(0.1 * k);

            const gtsam::Values values = estimator.getCurrentValues();
            EXPECT_FALSE(values.exists(walk->state()->estimation_nodes.front()->biasKey())); // marginalized
            const std::optional<Vector3> estimated = model->query(values);
            ASSERT_TRUE(estimated.has_value());
            EXPECT_TRUE(gtsam::assert_equal(bias, *estimated, 1e-3));
            EXPECT_DOUBLE_EQ(estimator.timestamps().at(model->key()), 0.1 * (n - 1));
        }
    }

    TEST(RelativePointFactor, ErrorAndJacobians)
    {
        const gtsam::Pose3 pose(gtsam::Rot3::RzRyRx(0.3, -0.2, 0.5), gtsam::Point3(0.1, 0.2, -0.3));
        const gtsam::Point3 point(0.4, -0.1, 0.25);
        const gtsam::Point3 measured = pose.transformTo(point) + gtsam::Point3(0.01, -0.02, 0.03);
        const gtsam::Key pose_key = gtsam::Symbol('x', 0), point_key = gtsam::Symbol('p', 0);
        Sensors::RelativePointFactor factor(pose_key, point_key, measured, gtsam::noiseModel::Isotropic::Sigma(3, 0.01));
        EXPECT_TRUE(gtsam::assert_equal(measured, factor.measured()));

        gtsam::Values values;
        values.insert(pose_key, pose);
        values.insert(point_key, point);
        EXPECT_TRUE(gtsam::assert_equal(gtsam::Vector3(-0.01, 0.02, -0.03), factor.unwhitenedError(values), 1e-12));

        std::vector<gtsam::Matrix> H(2);
        factor.unwhitenedError(values, H);
        const std::vector<gtsam::Matrix> numerical = Testing::numericalFactorJacobians(factor, values);
        ASSERT_EQ(H.size(), 2u);
        ASSERT_EQ(numerical.size(), 2u);
        for (size_t i = 0; i < H.size(); i++)
            EXPECT_TRUE(gtsam::assert_equal(numerical[i], H[i], 1e-6));
        EXPECT_NE(std::dynamic_pointer_cast<Sensors::RelativePointFactor>(factor.clone()), nullptr);
    }
} // namespace Spacetime

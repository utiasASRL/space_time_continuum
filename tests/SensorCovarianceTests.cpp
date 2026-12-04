/**
 * @file SensorCovarianceTests.cpp
 * @brief The covariance R a sensor or actuator may be built with: it weights every measurement
 *        in place of the measurement's own covariance, which is optional then
 *        (Sensors::SensorBase, Actuators::ActuatorBase).
 */

#include <memory>
#include <optional>
#include <stdexcept>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/actuation_models/KinematicTendon.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/sensor_models/GyroSensor.hpp>
#include <spacetime/estimator/sensor_models/IMUSensor.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/estimator/sensor_models/StrainSensor.hpp>
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using WnoaPrior = ContinuumRobots::WNOA::Prior<>;
        using Values = ContinuumRobots::WNOA::NodeValues<Pose>;

        Eigen::MatrixXd spd(int dim, double scale)
        {
            Eigen::MatrixXd A = Eigen::MatrixXd::Random(dim, dim);
            return scale * (A * A.transpose() + Eigen::MatrixXd::Identity(dim, dim));
        }

        std::shared_ptr<Types::Measurement> measurement(const Eigen::MatrixXd &value, const Eigen::MatrixXd &covariance = Eigen::MatrixXd())
        {
            return std::make_shared<Types::Measurement>(0.5, 0.0, value, covariance);
        }

        Eigen::MatrixXd covarianceOf(const gtsam::NoiseModelFactor::shared_ptr &factor)
        {
            auto gaussian = std::dynamic_pointer_cast<gtsam::noiseModel::Gaussian>(factor->noiseModel());
            EXPECT_NE(gaussian, nullptr);
            return gaussian->covariance();
        }

        /// Checks R against a measurement's own covariance for `make(R)` sensors measuring `value`.
        template <typename Make>
        void checkSensorCovariance(const Make &make, const Eigen::MatrixXd &value, int dim)
        {
            const Eigen::MatrixXd R = spd(dim, 0.01), other = spd(dim, 1.0);
            auto with_R = make(std::optional<Eigen::MatrixXd>(R));
            auto without_R = make(std::nullopt);
            ASSERT_TRUE(with_R->covariance().has_value());
            EXPECT_FALSE(without_R->covariance().has_value());

            // R weights like an equal measurement covariance.
            EXPECT_TRUE(covarianceOf(with_R->getFactor(measurement(value))).isApprox(R, 1e-9));
            EXPECT_TRUE(covarianceOf(without_R->getFactor(measurement(value, R))).isApprox(R, 1e-9));
            // R overrides the measurement's own covariance.
            EXPECT_TRUE(covarianceOf(with_R->getFactor(measurement(value, other))).isApprox(R, 1e-9));
            // Neither: no factor can be weighted.
            EXPECT_THROW(without_R->getFactor(measurement(value)), std::invalid_argument);
            // A measurement covariance of the wrong size.
            EXPECT_THROW(without_R->getFactor(measurement(value, spd(dim + 1, 1.0))), std::invalid_argument);
            // An R of the wrong size, or not square.
            EXPECT_THROW(make(std::optional<Eigen::MatrixXd>(spd(dim + 1, 1.0))), std::invalid_argument);
            EXPECT_THROW(make(std::optional<Eigen::MatrixXd>(Eigen::MatrixXd::Identity(dim, dim + 1))), std::invalid_argument);
        }
    } // namespace

    TEST(SensorCovariance, PoseSensor)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        checkSensorCovariance([&](std::optional<Eigen::MatrixXd> R)
                              { return std::make_shared<Sensors::PoseSensor<Values>>(prior, R); },
                              Eigen::Matrix4d::Identity(), 6);
    }

    TEST(SensorCovariance, StrainSensor)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        checkSensorCovariance([&](std::optional<Eigen::MatrixXd> R)
                              { return std::make_shared<Sensors::StrainSensor<Values>>(prior, R); },
                              Eigen::VectorXd::Zero(6), 6);
    }

    TEST(SensorCovariance, GyroSensor)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        checkSensorCovariance([&](std::optional<Eigen::MatrixXd> R)
                              { return std::make_shared<Sensors::GyroSensor<Values>>(prior, Sensors::GyroOptions(), R); },
                              Eigen::VectorXd::Zero(3), 3);
    }

    TEST(SensorCovariance, AccelerometerSensorChecksItsSize)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        auto accelerometer = std::make_shared<Sensors::AccelerometerSensor<WnoaPrior>>(prior, 0.5, Sensors::AccelerometerOptions(), Eigen::MatrixXd(spd(3, 1.0)));
        EXPECT_TRUE(accelerometer->covariance().has_value());
        EXPECT_THROW(Sensors::AccelerometerSensor<WnoaPrior>(prior, 0.5, Sensors::AccelerometerOptions(), Eigen::MatrixXd(spd(6, 1.0))), std::invalid_argument);
    }

    TEST(SensorCovariance, IMUSensorGivesItsWrappedSensorsTheBlocks)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        const Eigen::MatrixXd R = spd(6, 0.1);
        Sensors::IMUSensor<WnoaPrior> imu(prior, 0.5, Sensors::IMUOptions(), R);
        ASSERT_TRUE(imu.gyro()->covariance().has_value());
        ASSERT_TRUE(imu.accelerometer()->covariance().has_value());
        EXPECT_TRUE(imu.gyro()->covariance()->isApprox(R.topLeftCorner(3, 3)));
        EXPECT_TRUE(imu.accelerometer()->covariance()->isApprox(R.bottomRightCorner(3, 3)));
        EXPECT_THROW(Sensors::IMUSensor<WnoaPrior>(prior, 0.5, Sensors::IMUOptions(), Eigen::MatrixXd(spd(3, 1.0))), std::invalid_argument);

        Sensors::IMUSensor<WnoaPrior> without_R(prior, 0.5);
        EXPECT_FALSE(without_R.gyro()->covariance().has_value());
        EXPECT_FALSE(without_R.accelerometer()->covariance().has_value());
    }

    TEST(SensorCovariance, MeasurementsWithoutCovarianceAreEstimated)
    {
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        auto sensor = std::make_shared<Sensors::PoseSensor<Values>>(prior, Eigen::MatrixXd(Eigen::MatrixXd::Identity(6, 6) * 1e-4));
        Eigen::Matrix4d tip = Eigen::Matrix4d::Identity();
        tip(0, 3) = 1.2;
        for (const double time : {0.0, 0.1})
            sensor->addMeasurement(std::make_shared<Types::Measurement>(1.0, time, tip)); // no covariance

        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        estimator.addPrior(prior);
        estimator.addSensor(sensor);
        for (const double time : {0.0, 0.1})
            estimator.estimate(time);
        estimator.finalize();
        auto queried = std::dynamic_pointer_cast<Values>(prior->query(0.1, 1.0, estimator.getCurrentValues()));
        ASSERT_NE(queried, nullptr);
        EXPECT_NEAR(queried->pose().translation().x(), 1.2, 1e-2);
    }
} // namespace Spacetime

namespace Spacetime
{
    namespace
    {
        /// The covariance of the input prior factor an actuator adds for `measurement`.
        Eigen::MatrixXd inputCovariance(Actuators::ActuatorBase &actuator, std::shared_ptr<Types::Measurement> measurement)
        {
            actuator.addMeasurement(measurement);
            Types::KeyManager km;
            gtsam::Values new_values;
            const auto factors = actuator.extendState(km, measurement->time, gtsam::Values(), new_values);
            EXPECT_EQ(factors.size(), 1u);
            return covarianceOf(std::dynamic_pointer_cast<gtsam::NoiseModelFactor>(factors.at(0)));
        }

        std::shared_ptr<Types::Measurement> tendonLength(const Eigen::MatrixXd &covariance = Eigen::MatrixXd())
        {
            return std::make_shared<Types::Measurement>(0.0, 0.0, Eigen::MatrixXd::Constant(1, 1, 0.9), covariance);
        }
    } // namespace

    TEST(ActuatorCovariance, KinematicTendon)
    {
        using Tendon = Actuators::KinematicTendon<WnoaPrior>;
        auto prior = std::make_shared<WnoaPrior>(1.0, 3);
        const Eigen::MatrixXd R = Eigen::MatrixXd::Constant(1, 1, 1e-3), other = Eigen::MatrixXd::Constant(1, 1, 1.0);

        Tendon with_R(prior, 0.01, 0.0, 1.0, 0.5, R);
        ASSERT_TRUE(with_R.covariance().has_value());
        EXPECT_TRUE(inputCovariance(with_R, tendonLength()).isApprox(R));      // no measurement covariance
        EXPECT_TRUE(inputCovariance(with_R, tendonLength(other)).isApprox(R)); // R overrides it

        Tendon without_R(prior, 0.01, 0.0, std::vector<double>{0.0, 0.5, 1.0});
        EXPECT_FALSE(without_R.covariance().has_value());
        EXPECT_TRUE(inputCovariance(without_R, tendonLength(other)).isApprox(other));
        Tendon neither(prior, 0.01, 0.0, 1.0, 0.5);
        EXPECT_THROW(inputCovariance(neither, tendonLength()), std::invalid_argument);

        EXPECT_THROW(Tendon(prior, 0.01, 0.0, 1.0, 0.5, Eigen::MatrixXd::Identity(2, 2)), std::invalid_argument);
    }
} // namespace Spacetime

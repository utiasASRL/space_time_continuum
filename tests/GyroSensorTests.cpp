#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/factorTesting.h>
#include <gtest/gtest.h>

#include <spacetime/Types.hpp>
#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/utilities/ConfigLoader.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/sensor_models/GyroSensor.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include "TestEstimatorOptions.hpp"

namespace Spacetime
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using NodeType = ContinuumRobots::WNOA::Node<Pose>;
        using StateType = ContinuumRobots::ContinuumRobotState<NodeType>;
        using ValueType = ContinuumRobots::WNOA::NodeValues<Pose>;
        using Sensor = Sensors::GyroSensor<ValueType>;
        using Vector6 = Eigen::Matrix<double, 6, 1>;

        std::shared_ptr<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>> makePrior(std::shared_ptr<StateType> &state, unsigned int spatial_dim = 4)
        {
            ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>::Options options;
            options.base_start_point.epsilon((Vector6() << 0, 0, 0, 0, 0, 1.0).finished());
            // Identity weights, not the tuned defaults.
            options.Q0 = Eigen::Matrix<double, 18, 18>::Identity();
            options.Q1 = options.Q2 = options.Q3 = options.Q4 = Eigen::Matrix<double, 6, 6>::Identity();
            auto prior = std::make_shared<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>>(1.0, spatial_dim, options);
            state = prior->state();
            return prior;
        }

        std::shared_ptr<Types::Measurement> makeGyroMeasurement(double arclength, double time, const Eigen::Vector3d &omega,
                                                                    const Eigen::MatrixXi &mask = Eigen::MatrixXi::Ones(3, 1))
        {
            return std::make_shared<Types::Measurement>(arclength, time, omega, Eigen::Matrix3d::Identity() * 1e-2, mask);
        }

        Sensor::Factor makeFactor(const Eigen::Vector3d &omega, const Eigen::MatrixXi &mask = Eigen::MatrixXi::Ones(3, 1))
        {
            return Sensor::Factor(gtsam::noiseModel::Unit::Create(3), omega, mask);
        }

        std::string writeFile(const std::filesystem::path &path, const std::string &contents)
        {
            std::ofstream(path) << contents;
            return path.string();
        }
    } // namespace

    TEST(GyroSensor, ErrorIsMeasuredMinusAngularVelocity)
    {
        // GTSAM varpi layout is [rotational, translational]; only the rotational
        // block is observed, so the translational velocity must not enter the error.
        const Eigen::Vector3d omega(0.3, -0.2, 0.5);
        const Vector6 varpi = (Vector6() << 0.1, 0.4, -0.3, 7.0, -8.0, 9.0).finished();
        const gtsam::Vector e = makeFactor(omega).evaluateError(varpi);
        ASSERT_EQ(e.size(), 3);
        EXPECT_TRUE(e.isApprox(Eigen::Vector3d(0.2, -0.6, 0.8), 1e-12));
    }

    TEST(GyroSensor, JacobianMatchesNumerical)
    {
        const auto factor = makeFactor(Eigen::Vector3d(0.3, -0.2, 0.5));
        gtsam::Values values;
        values.insert(ValueType::InterpolatedKeys::Velocity(), Vector6((Vector6() << 0.1, 0.4, -0.3, 0.2, -0.5, 0.6).finished()));
        EXPECT_TRUE(gtsam::internal::testFactorJacobians("GyroFactor", factor, values, 1e-6, 1e-8));

        gtsam::Matrix H;
        factor.evaluateError(values.at<Vector6>(ValueType::InterpolatedKeys::Velocity()), &H);
        Eigen::Matrix<double, 3, 6> expected = Eigen::Matrix<double, 3, 6>::Zero();
        expected.leftCols<3>() = -Eigen::Matrix3d::Identity();
        EXPECT_TRUE(H.isApprox(expected));
    }

    TEST(GyroSensor, MaskZeroesErrorAndJacobianRows)
    {
        Eigen::MatrixXi mask = Eigen::MatrixXi::Ones(3, 1);
        mask(1, 0) = 0;
        const auto factor = makeFactor(Eigen::Vector3d(0.3, -0.2, 0.5), mask);
        const Vector6 varpi = (Vector6() << 0.1, 0.4, -0.3, 0.2, -0.5, 0.6).finished();

        gtsam::Matrix H;
        const gtsam::Vector e = factor.evaluateError(varpi, &H);
        EXPECT_DOUBLE_EQ(e(1), 0.0);
        EXPECT_NE(e(0), 0.0);
        EXPECT_NE(e(2), 0.0);
        EXPECT_TRUE(H.row(1).isZero());
        EXPECT_FALSE(H.row(0).isZero());
        EXPECT_FALSE(H.row(2).isZero());
    }

    TEST(GyroSensor, InterpolatedFactorJacobiansMatchNumerical)
    {
        // Two time rows, measurement off both the spatial and temporal grid, so the
        // velocity row range of every corner's interpolation Jacobian is exercised.
        std::shared_ptr<StateType> state;
        auto prior = makePrior(state);
        auto sensor = std::make_shared<Sensor>(prior);

        Spacetime::Types::KeyManager km;
        gtsam::Values values, new_values;
        for (double t : {0.0, 0.1})
        {
            prior->extendState(km, t, values, new_values);
            values.insert(new_values);
            new_values.clear();
        }
        // Perturb every node's velocity so the interpolated angular velocity is nontrivial.
        int i = 0;
        for (const gtsam::Key key : values.keys())
            if (gtsam::Symbol(key).chr() == 'v')
                values.update(key, Vector6((Vector6() << 0.1, -0.2, 0.3, 0.05, 0.02, -0.01).finished() * (1.0 + 0.1 * i++)));

        sensor->addMeasurement(makeGyroMeasurement(0.5, 0.05, Eigen::Vector3d(0.3, -0.2, 0.1)));
        auto factors = sensor->getNewFactors(0.1, new_values);
        ASSERT_EQ(factors.size(), 1u);
        auto factor = std::dynamic_pointer_cast<gtsam::NoiseModelFactor>(factors.front());
        ASSERT_NE(factor, nullptr);
        EXPECT_EQ(factor->keys().size(), 12u); // four corners x (pose, strain, velocity)

        // Rebuild with a fixed noise model: see WNOAInterpolationTests'
        // InterpolationFactorTimeOnlyJacobians for why testFactorJacobians needs it.
        using InterpolatorType = ContinuumRobots::WNOA::Interpolator<ContinuumRobots::WNOA::Node<Pose>>;
        std::shared_ptr<NodeType> node00, node01, node10, node11;
        node00 = state->getClosestShiftedNode(0.5, 0.05, -1, -1);
        ASSERT_NE(node00, nullptr);
        node01 = state->getNextTemporalNode(node00);
        node10 = state->getNextSpatialNode(node00);
        node11 = node01 ? state->getNextSpatialNode(node01) : nullptr;
        ASSERT_TRUE(node00 && node01 && node10 && node11);
        auto interpolator = InterpolatorType(Eigen::Matrix<double, 6, 6>::Identity(), Eigen::Matrix<double, 6, 6>::Identity(),
                                             Eigen::Matrix<double, 6, 6>::Identity(), Eigen::Matrix<double, 6, 6>::Identity());
        ContinuumRobots::InterpolationFactor<InterpolatorType> fixed_factor(
            sensor->getFactor(makeGyroMeasurement(0.5, 0.05, Eigen::Vector3d(0.3, -0.2, 0.1))),
            interpolator, 0.05, 0.5, node00, node01, node10, node11, true);
        // Tolerance: the gyro factor's own Jacobian is exact (see JacobianMatchesNumerical);
        // the residual (~2e-4, pose-key columns only) is the Interpolator's small-angle
        // cross-term approximation -- see WNOAInterpolationTests'
        // InterpolationFactorTimeOnlyJacobians, which uses 1e-2 for the same reason.
        EXPECT_TRUE(gtsam::internal::testFactorJacobians("GyroInterpolationFactor", fixed_factor, values, 1e-6, 1e-3));
    }

    TEST(GyroSensor, EstimatorTracksConstantAngularVelocity)
    {
        std::shared_ptr<StateType> state;
        auto prior = makePrior(state);
        auto sensor = std::make_shared<Sensor>(prior);

        Estimator estimator(Testing::estimatorOptions(0.0));
        estimator.addPrior(prior);
        estimator.addSensor(sensor);

        const Eigen::Vector3d omega(0.3, -0.2, 0.1);
        const std::vector<double> arclengths = {0.0, 0.5, 1.0};
        for (int k = 0; k <= 20; k++)
        {
            const double time = 0.1 * k;
            for (double s : arclengths)
            {
                sensor->addMeasurement(makeGyroMeasurement(s, time, omega));
                if (k < 20)
                    sensor->addMeasurement(makeGyroMeasurement(s, time + 0.05, omega));
            }
        }
        for (int k = 0; k <= 20; k++)
            estimator.estimate(0.1 * k);

        for (double s : arclengths)
        {
            auto queried = std::dynamic_pointer_cast<ValueType>(prior->query(2.0, s, estimator.getCurrentValues()));
            ASSERT_NE(queried, nullptr);
            EXPECT_TRUE(queried->varpi().head<3>().isApprox(omega, 5e-2))
                << "s=" << s << " estimated omega " << queried->varpi().head<3>().transpose();
        }
    }

    TEST(GyroSensor, ConfigLoaderLoadsGyroSensorsAndDiagonalCovariances)
    {
        const std::filesystem::path dir = std::filesystem::path(testing::TempDir()) / "gyro_sensor_demo_data";
        std::filesystem::create_directories(dir);
        writeFile(dir / "gyro_ee.csv",
                  "sensor type:,gyro\nground truth:,0\ntimestamp (s),arclength (m),data\n"
                  "0.0,1.0,0.1,0.2,0.3\n0.05,1.0,0.4,0.5,0.6\n2.0,1.0,0.7,0.8,0.9\n");
        writeFile(dir / "aurora1.csv",
                  "sensor type:,aurora\nground truth:,0\ntimestamp (s),arclength (m),data\n"
                  "0.0,1.0,0,0,1,0,0,0\n");

        auto loadWith = [&](bool include_gyro)
        {
            const std::string config = writeFile(dir / "config.json", std::string(R"({
                "demo_data": {
                    "weights": {
                        "R_pose": [1, 2, 3, 4, 5, 6],
                        "R_gyro": [1e-4, 2e-4, 3e-4],
                        "measurement_factor": 2
                    },
                    "folder_path": ")") + dir.string() + R"(",
                    "start_time": 0,
                    "end_time": 1,
                    "include_aurora": true,
                    "include_gyro": )" + (include_gyro ? "true" : "false") + R"(
                }
            })");
            Utilities::ConfigLoader loader;
            EXPECT_TRUE(loader.loadConfig(config));
            std::shared_ptr<StateType> state;
            auto prior = makePrior(state);
            std::vector<std::shared_ptr<Sensors::SensorBase>> sensors, gt_sensors;
            loader.loadDemoData(sensors, gt_sensors, prior);
            return sensors;
        };

        const auto with_gyro = loadWith(true);
        ASSERT_EQ(with_gyro.size(), 2u);
        int gyro_count = 0;
        for (const auto &sensor : with_gyro)
        {
            ASSERT_FALSE(sensor->empty());
            const auto measurement = sensor->peekAll().front();
            if (std::dynamic_pointer_cast<Sensor>(sensor))
            {
                gyro_count++;
                EXPECT_EQ(sensor->size(), 2u); // t=2.0 is past end_time
                const Eigen::Matrix3d expected = 2.0 * Eigen::Vector3d(1e-4, 2e-4, 3e-4).asDiagonal().toDenseMatrix();
                EXPECT_TRUE(measurement->covariance.isApprox(expected));
                EXPECT_TRUE(measurement->value.isApprox(Eigen::Vector3d(0.1, 0.2, 0.3)));
                EXPECT_DOUBLE_EQ(measurement->arclength, 1.0);
            }
            else
            {
                ASSERT_NE(std::dynamic_pointer_cast<Sensors::PoseSensor<ValueType>>(sensor), nullptr);
                const Eigen::Matrix<double, 6, 6> expected = 2.0 * (Vector6() << 1, 2, 3, 4, 5, 6).finished().asDiagonal().toDenseMatrix();
                EXPECT_TRUE(measurement->covariance.isApprox(expected));
            }
        }
        EXPECT_EQ(gyro_count, 1);

        const auto without_gyro = loadWith(false);
        ASSERT_EQ(without_gyro.size(), 1u);
        EXPECT_EQ(std::dynamic_pointer_cast<Sensor>(without_gyro.front()), nullptr);

        std::filesystem::remove_all(dir);
    }
    TEST(GyroSensor, DefaultOptionsEstimateNoBias)
    {
        std::shared_ptr<StateType> state;
        auto prior = makePrior(state);
        auto sensor = std::make_shared<Sensor>(prior);
        EXPECT_FALSE(sensor->options().estimate_bias);
        EXPECT_EQ(sensor->biasModel(), nullptr);

        Spacetime::Types::KeyManager km;
        gtsam::Values values, new_values;
        EXPECT_TRUE(sensor->extendState(km, 0.0, values, new_values).empty());
        EXPECT_TRUE(new_values.empty());
        auto factor = sensor->getFactor(makeGyroMeasurement(0.5, 0.0, Eigen::Vector3d(0.1, 0.2, 0.3)));
        ASSERT_NE(std::dynamic_pointer_cast<Sensor::Factor>(factor), nullptr);
        EXPECT_EQ(factor->keys().size(), 1u);
    }

    TEST(GyroSensor, OffsetRotatesTheMeasuredAngularVelocity)
    {
        // A sensor yawed 90 degrees reads the body's x rate on its -y axis.
        const gtsam::Rot3 R_bs = gtsam::Rot3::Rz(M_PI / 2);
        const Vector6 varpi = (Vector6() << 0.4, 0.0, 0.0, 1.0, 2.0, 3.0).finished();
        const Eigen::Vector3d omega_s = R_bs.matrix().transpose() * varpi.head<3>();
        EXPECT_TRUE(omega_s.isApprox(Eigen::Vector3d(0.0, -0.4, 0.0), 1e-12));
        const Sensor::Factor factor(gtsam::noiseModel::Unit::Create(3), omega_s, Eigen::MatrixXi::Ones(3, 1), R_bs);
        EXPECT_TRUE(factor.evaluateError(varpi).isZero(1e-12));

        gtsam::Values values;
        values.insert(ValueType::InterpolatedKeys::Velocity(), varpi);
        EXPECT_TRUE(gtsam::internal::testFactorJacobians("RotatedGyroFactor", factor, values, 1e-6, 1e-8));
    }

    TEST(GyroSensor, BiasedFactorJacobiansMatchNumerical)
    {
        const gtsam::Key b0 = gtsam::Symbol('b', 0), b1 = gtsam::Symbol('b', 1);
        Eigen::MatrixXi mask = Eigen::MatrixXi::Ones(3, 1);
        mask(2, 0) = 0;
        const Sensor::BiasedFactor factor(gtsam::noiseModel::Unit::Create(3), Eigen::Vector3d(0.3, -0.2, 0.5), mask,
                                          {{b0, 0.25}, {b1, 0.75}}, gtsam::Rot3::RzRyRx(0.1, -0.2, 0.3));
        ASSERT_EQ(factor.keys().size(), 3u);

        gtsam::Values values;
        values.insert(ValueType::InterpolatedKeys::Velocity(), Vector6((Vector6() << 0.1, 0.4, -0.3, 0.2, -0.5, 0.6).finished()));
        values.insert(b0, gtsam::Vector3(0.01, -0.02, 0.03));
        values.insert(b1, gtsam::Vector3(-0.04, 0.05, 0.02));
        EXPECT_TRUE(gtsam::internal::testFactorJacobians("GyroBiasedFactor", factor, values, 1e-6, 1e-8));
        EXPECT_DOUBLE_EQ(factor.unwhitenedError(values)(2), 0.0);

        // With zero bias and the identity rotation, it is the unbiased factor.
        const Sensor::BiasedFactor plain(gtsam::noiseModel::Unit::Create(3), Eigen::Vector3d(0.3, -0.2, 0.5), Eigen::MatrixXi::Ones(3, 1),
                                         {{b0, 1.0}});
        values.update(b0, gtsam::Vector3(gtsam::Vector3::Zero()));
        EXPECT_TRUE(plain.unwhitenedError(values).isApprox(
            makeFactor(Eigen::Vector3d(0.3, -0.2, 0.5)).evaluateError(values.at<Vector6>(ValueType::InterpolatedKeys::Velocity())), 1e-12));
    }

    TEST(GyroSensor, BiasedMeasurementBeforeTheFirstBiasNodeIsDropped)
    {
        std::shared_ptr<StateType> state;
        auto prior = makePrior(state);
        Sensors::GyroOptions options;
        options.estimate_bias = true;
        auto sensor = std::make_shared<Sensor>(prior, options);
        ASSERT_NE(sensor->biasModel(), nullptr);
        EXPECT_EQ(sensor->getFactor(makeGyroMeasurement(0.5, 0.0, Eigen::Vector3d::Zero())), nullptr);

        Spacetime::Types::KeyManager km;
        gtsam::Values values, new_values;
        EXPECT_EQ(sensor->extendState(km, 0.0, values, new_values).size(), 1u); // the bias prior
        EXPECT_EQ(new_values.size(), 1u);
        values.insert(new_values);
        new_values.clear();
        EXPECT_EQ(sensor->extendState(km, 0.1, values, new_values).size(), 1u); // the random walk
        values.insert(new_values);

        auto factor = std::dynamic_pointer_cast<Sensor::BiasedFactor>(sensor->getFactor(makeGyroMeasurement(0.5, 0.05, Eigen::Vector3d::Zero())));
        ASSERT_NE(factor, nullptr);
        EXPECT_EQ(factor->keys().size(), 3u); // the velocity and both bias nodes
        EXPECT_EQ(sensor->covarianceKeyGroups(values).size(), 2u);

        // Once the first bias node is marginalized, a measurement it borders is dropped.
        sensor->onMarginalization(0.1, values);
        EXPECT_EQ(sensor->getFactor(makeGyroMeasurement(0.5, 0.05, Eigen::Vector3d::Zero())), nullptr);
        EXPECT_NE(sensor->getFactor(makeGyroMeasurement(0.5, 0.1, Eigen::Vector3d::Zero())), nullptr);
    }

    TEST(GyroSensor, EstimatorRecoversAConstantBiasOnAStationaryRobot)
    {
        // A pose sensor holds the robot still (straight along z, as makePrior's reference
        // strain), so the gyro's constant reading is its bias.
        std::shared_ptr<StateType> state;
        auto prior = makePrior(state);
        Sensors::GyroOptions options;
        options.estimate_bias = true;
        options.bias.initial_covariance = 1e-2 * gtsam::Matrix3::Identity();
        auto gyro = std::make_shared<Sensor>(prior, options);
        auto pose_sensor = std::make_shared<Sensors::PoseSensor<ValueType>>(prior);

        Estimator estimator(Testing::estimatorOptions(0.5));
        estimator.addPrior(prior);
        estimator.addSensor(gyro);
        estimator.addSensor(pose_sensor);

        const Eigen::Vector3d bias(0.05, -0.03, 0.04);
        const std::vector<double> arclengths = {0.0, 0.5, 1.0};
        for (int k = 0; k <= 20; k++)
        {
            const double time = 0.1 * k;
            for (double s : arclengths)
            {
                pose_sensor->addMeasurement(std::make_shared<Types::Measurement>(
                    s, time, Pose(gtsam::Rot3(), gtsam::Point3(0, 0, s)).matrix(), Eigen::MatrixXd(Eigen::Matrix<double, 6, 6>::Identity() * 1e-6)));
                gyro->addMeasurement(makeGyroMeasurement(s, time, bias));
            }
        }
        for (int k = 0; k <= 20; k++)
            estimator.estimate(0.1 * k);

        auto queried = std::dynamic_pointer_cast<Biases::BiasNodeValues<gtsam::Vector3>>(
            gyro->biasModel()->query(2.0, 0.0, estimator.getCurrentValues()));
        ASSERT_NE(queried, nullptr);
        EXPECT_TRUE(queried->bias().isApprox(bias, 5e-2)) << "estimated bias " << queried->bias().transpose();
    }
} // namespace Spacetime

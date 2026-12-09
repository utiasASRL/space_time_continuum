"""Built-in sensors and their factories."""

import gtsam
import numpy as np
import pytest

import spacetime as st
from spacetime import sensors, types
from spacetime.continuum_robots import wnoa, wnoa_quasi_static, wnov

from conftest import STRAIGHT, estimator_options, make_wnoa_robot


def wnov_prior():
    prior = wnov.Prior(0.2, 3)  # base at the identity, straight nominal strain
    return prior.state(), prior


def quasi_static_prior():
    prior = wnoa_quasi_static.Prior(0.2, 3)  # base at the identity, straight strain
    return prior.state(), prior


def test_factories_pick_the_prior_values_type():
    _, prior = make_wnoa_robot()
    assert isinstance(sensors.PoseSensor(prior), sensors.PoseSensorWNOA)
    assert isinstance(sensors.StrainSensor(prior), sensors.StrainSensorWNOA)
    assert isinstance(sensors.GyroSensor(prior), sensors.GyroSensorWNOA)
    _, prior_v = wnov_prior()
    assert isinstance(sensors.PoseSensor(prior_v), sensors.PoseSensorWNOV)
    _, prior_q = quasi_static_prior()
    assert isinstance(sensors.PoseSensor(prior_q), sensors.PoseSensorQuasiStatic)
    assert isinstance(sensors.StrainSensor(prior_q), sensors.StrainSensorQuasiStatic)
    with pytest.raises(TypeError):
        sensors.GyroSensor(prior_q)  # no velocity in a quasi-static node


def test_sensors_are_models_and_queues():
    _, prior = make_wnoa_robot()
    sensor = sensors.PoseSensor(prior)
    assert isinstance(sensor, sensors.SensorBase)
    assert isinstance(sensor, types.Model)
    assert isinstance(sensor, types.MeasurementQueue)
    assert sensor.stateful() is prior


def test_null_prior_raises():
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        sensors.PoseSensor(None)


def test_unsupported_prior_raises():
    class OwnPrior(types.StatefulModelBase):
        def extendState(self, km, time, current_values, new_values):
            return []

    prior = OwnPrior(types.State())
    with pytest.raises(TypeError):
        sensors.PoseSensor(prior)


def test_pose_sensor_get_factor():
    _, prior = make_wnoa_robot()
    sensor = sensors.PoseSensor(prior)
    measurement = types.Measurement(0.1, 0.0, gtsam.Pose3().matrix(), np.eye(6), np.ones((6, 1), dtype=np.int32))
    factor = sensor.getFactor(measurement)
    assert isinstance(factor, gtsam.NoiseModelFactor)
    assert list(factor.keys()) == [wnoa.InterpolatedKeys.Pose()]


def test_pose_factor_is_constructible_directly():
    noise = gtsam.noiseModel.Gaussian.Covariance(np.eye(6))
    mask = np.ones((6, 1), dtype=np.int32)
    factor = sensors.PoseFactor(noise, gtsam.Pose3(), mask)
    values = gtsam.Values()
    values.insert(wnoa.InterpolatedKeys.Pose(), gtsam.Pose3())
    assert factor.error(values) == pytest.approx(0.0)


def test_gyro_options_default_to_no_bias():
    _, prior = make_wnoa_robot()
    gyro = sensors.GyroSensor(prior)
    assert not gyro.options().estimate_bias
    assert gyro.biasModel() is None

    options = sensors.GyroOptions()
    options.estimate_bias = True
    options.offset = gtsam.Pose3(gtsam.Rot3.Rz(0.3), np.zeros(3))
    biased = sensors.GyroSensor(prior, options)
    assert isinstance(biased, sensors.GyroSensorWNOA)
    assert biased.options().estimate_bias
    assert isinstance(biased.biasModel(), sensors.BiasModel3)
    np.testing.assert_allclose(biased.biasModel().options().initial_covariance, sensors.GyroOptions.defaultBias().initial_covariance)


def test_a_bias_model_of_its_own_adds_a_node_per_estimate():
    # A BiasModelPose3 added to the estimator as a model (here with a robot, so the estimator has a state to step).
    _, prior = make_wnoa_robot()
    options = sensors.BiasOptionsPose3()
    options.initial = gtsam.Pose3(gtsam.Rot3(), np.array([0.1, 0.2, 0.3]))
    bias = sensors.BiasModelPose3(options)
    assert bias.weights(0.0) == []  # no node yet
    estimator = st.Estimator(st.EstimatorOptions())
    estimator.addPrior(prior)
    estimator.addModel(bias)
    estimator.estimate(0.0)
    estimator.estimate(0.1)
    estimator.finalize()
    (key, weight), = bias.weights(0.0)
    assert weight == 1.0
    assert [w for _, w in bias.weights(0.05)] == pytest.approx([0.5, 0.5])
    estimated = bias.query(0.05, 0.0, estimator.getSnapshot().values)
    assert isinstance(estimated, sensors.BiasNodeValuesPose3)
    np.testing.assert_allclose(estimated.bias().translation(), [0.1, 0.2, 0.3], atol=1e-9)
    assert isinstance(sensors.BiasModel3(sensors.BiasOptions3()), sensors.BiasModel3)


def test_a_constant_bias_has_one_key_for_the_whole_run():
    _, prior = make_wnoa_robot()
    options = sensors.ConstantBiasOptionsPose3()
    options.initial = gtsam.Pose3(gtsam.Rot3(), np.array([0.1, 0.2, 0.3]))
    bias = sensors.ConstantBiasPose3(options)
    assert not bias.hasKey()
    with pytest.raises(RuntimeError):
        bias.key()
    assert bias.query(gtsam.Values()) is None
    estimator_options = st.EstimatorOptions()
    estimator_options.compute_covariance = True
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addModel(bias)
    estimator.estimate(0.0)
    key = bias.key()
    estimator.estimate(0.1)
    estimator.finalize()
    assert bias.key() == key
    snapshot = estimator.getSnapshot()
    np.testing.assert_allclose(bias.query(snapshot.values).translation(), [0.1, 0.2, 0.3], atol=1e-9)
    assert bias.covariance(snapshot.covariance).shape == (6, 6)
    point = sensors.ConstantBias3(sensors.ConstantBiasOptions3())
    assert isinstance(point, sensors.ConstantBias3)


def test_relative_point_factor_measures_the_point_in_the_pose_frame():
    x, p = gtsam.symbol("x", 0), gtsam.symbol("p", 0)
    pose = gtsam.Pose3(gtsam.Rot3.Rz(0.5), np.array([0.1, 0.0, 0.0]))
    point = np.array([0.3, 0.2, 0.1])
    factor = sensors.RelativePointFactor(x, p, pose.transformTo(point), gtsam.noiseModel.Unit.Create(3))
    values = gtsam.Values()
    values.insert(x, pose)
    values.insert(p, point)
    assert factor.error(values) == pytest.approx(0.0, abs=1e-20)
    np.testing.assert_allclose(factor.measured(), pose.transformTo(point))


def test_gyro_biased_factor_is_constructible_directly():
    b0, b1 = gtsam.symbol("b", 0), gtsam.symbol("b", 1)
    factor = sensors.GyroBiasedFactor(gtsam.noiseModel.Unit.Create(3), np.array([0.1, 0.2, 0.3]), np.ones((3, 1), dtype=np.int32),
                                      [(b0, 0.5), (b1, 0.5)])
    assert list(factor.keys())[1:] == [b0, b1]


def test_accelerometer_and_imu_factories():
    _, prior = make_wnoa_robot()
    accelerometer = sensors.AccelerometerSensor(prior, 0.1)
    assert isinstance(accelerometer, sensors.AccelerometerSensorWNOA)
    assert accelerometer.arclength() == pytest.approx(0.1)
    assert accelerometer.biasModel() is not None

    imu = sensors.IMUSensor(prior, 0.2)
    assert isinstance(imu, sensors.IMUSensorWNOA)
    assert isinstance(imu, sensors.SensorBase)
    # Both biases are estimated by default.
    assert imu.options().gyro.estimate_bias and imu.options().accelerometer.estimate_bias
    assert imu.gyro().biasModel() is not None and imu.accelerometer().biasModel() is not None

    with pytest.raises(ValueError):
        sensors.IMUSensor(prior, 1.0)  # past the robot
    _, prior_q = quasi_static_prior()
    with pytest.raises(TypeError):
        sensors.IMUSensor(prior_q, 0.1)
    with pytest.raises(TypeError):
        sensors.AccelerometerSensor(prior_q, 0.1)


def test_imu_estimates_a_robot_at_rest():
    _, prior = make_wnoa_robot()
    imu = sensors.IMUSensor(prior, 0.2)
    estimator = st.Estimator(estimator_options(0.5))
    estimator.addModel(prior)
    estimator.addSensor(imu)
    assert len(estimator.getMeasurementQueues()) == 1

    # The base is locked: at rest, the gyro reads zero and the accelerometer -g (along the robot's z).
    covariance = np.diag([1e-4] * 3 + [1e-2] * 3)
    for i in range(51):
        value = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 9.81]).reshape(6, 1)
        imu.addMeasurement(0.2, 0.01 * i, value, covariance, np.ones((6, 1), dtype=np.int32))
    for k in range(6):
        estimator.estimate(0.1 * k)
    bias = imu.gyro().biasModel().query(0.5, 0.0, estimator.getCurrentValues())
    assert isinstance(bias, sensors.BiasNodeValues3)
    assert np.linalg.norm(bias.bias()) < 1e-2


def test_sensor_covariance_overrides_the_measurements():
    _, prior = make_wnoa_robot()
    R = np.diag([1e-3] * 3 + [1e-4] * 3)
    sensor = sensors.PoseSensor(prior, covariance=R)
    np.testing.assert_allclose(sensor.covariance(), R)
    # No measurement covariance: R weights it. Another one: R still does.
    for measurement in (types.Measurement(0.1, 0.0, np.eye(4)), types.Measurement(time=0.0, value=np.eye(4), arclength=0.1),
                        types.Measurement(0.1, 0.0, np.eye(4), np.eye(6))):
        factor = sensor.getFactor(measurement)
        np.testing.assert_allclose(factor.noiseModel().covariance(), R, atol=1e-12)
    assert sensors.PoseSensor(prior).covariance() is None


def test_sensor_without_any_covariance_raises():
    _, prior = make_wnoa_robot()
    with pytest.raises(ValueError):
        sensors.PoseSensor(prior).getFactor(types.Measurement(0.1, 0.0, np.eye(4)))
    with pytest.raises(ValueError):
        sensors.PoseSensor(prior, covariance=np.eye(3))  # not 6x6


def test_every_sensor_takes_a_covariance():
    _, prior = make_wnoa_robot()
    assert sensors.StrainSensor(prior, covariance=np.eye(6)).covariance() is not None
    assert sensors.GyroSensor(prior, covariance=np.eye(3)).covariance() is not None
    assert sensors.AccelerometerSensor(prior, 0.1, covariance=np.eye(3)).covariance() is not None
    imu = sensors.IMUSensor(prior, 0.1, covariance=2 * np.eye(6))
    np.testing.assert_allclose(imu.gyro().covariance(), 2 * np.eye(3))
    np.testing.assert_allclose(imu.accelerometer().covariance(), 2 * np.eye(3))


def test_python_sensor_uses_the_base_noise_model():
    _, prior = make_wnoa_robot()

    class MySensor(sensors.SensorBase):
        def getFactor(self, measurement):
            return sensors.PoseFactor(self.noiseModel(measurement, 6), gtsam.Pose3(measurement.value), measurement.mask)

    sensor = MySensor(prior, covariance=0.5 * np.eye(6))
    factor = sensor.getFactor(types.Measurement(0.1, 0.0, np.eye(4)))
    np.testing.assert_allclose(factor.noiseModel().covariance(), 0.5 * np.eye(6))

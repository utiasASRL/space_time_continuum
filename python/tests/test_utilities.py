"""Configuration loading, window history and ground-truth export."""

import json

import gtsam
import numpy as np
import pytest

import spacetime as st
from spacetime import utilities
from spacetime.continuum_robots import wnoa, wnoa_quasi_static, wnov

from conftest import batch_estimator, make_wnoa_robot, run_session

IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
CONFIG = {
    "estimator": {"smootherLag": -1, "compute_covariance": True, "lm_params": {"maxIterations": 100}},
    "prior": {"type": "wnoa", "time_period": 0.05},
    "demo_data": {"robot_length": 0.2, "robot_N": 3, "start_time": 0.0, "end_time": 1.0,
                  "locks": [{"type": "pose", "s": 0.0, "value": IDENTITY}]},
}


@pytest.fixture
def loader(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(CONFIG))
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(path))
    return loader


def test_missing_config_returns_false():
    assert utilities.ConfigLoader().loadConfig("/nonexistent/config.json") is False


def test_estimator_options_from_config(loader):
    options = loader.loadEstimatorOptions()
    assert isinstance(options, st.EstimatorOptions)
    assert options.smootherLag >= 0.0 or options.smootherLag == st.Estimator.BATCH_LAG
    assert options.compute_covariance is True
    assert options.lm_params.getMaxIterations() == 100


def test_prior_loaders(loader):
    assert loader.loadPriorType().lower() in ("wnoa", "wnov")
    assert loader.loadPriorTimePeriod() == pytest.approx(0.05)
    # No prior.wnoa / prior.wnov section: every loader returns the default options.
    wnoa_options = loader.loadWNOAPriorOptions()
    assert isinstance(wnoa_options, wnoa.PriorOptions)
    np.testing.assert_array_equal(wnoa_options.Q1, wnoa.PriorOptions().Q1)
    wnov_options = loader.loadWNOVPriorOptions()
    assert isinstance(wnov_options, wnov.PriorOptions)
    assert isinstance(wnov_options.T0, gtsam.Pose3) and wnov_options.epsilon0.shape == (6,)
    qs_options = loader.loadWNOAQuasiStaticPriorOptions()
    assert isinstance(qs_options, wnoa_quasi_static.PriorOptions)
    assert qs_options.Q0.shape == (12, 12) and qs_options.Q2.shape == (6, 6)


def test_prior_time_period_fallback(tmp_path):
    path = tmp_path / "no_period.json"
    path.write_text('{ "prior": { "type": "wnoa" } }')
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(path))
    assert loader.loadPriorTimePeriod(0.25) == pytest.approx(0.25)


def test_wnoa_prior_options_read_weights_and_initial_condition(tmp_path):
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"prior": {"type": "wnoa", "wnoa": {
        "weights": {"prior_factor": 0.5, "Q1": [2, 2, 2, 4, 4, 4], "Q3": [6, 6, 6, 8, 8, 8]},
        "initial_condition": {"T0": [1, 0, 0, 0.1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]}}}}))
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(path))
    options = loader.loadWNOAPriorOptions()
    np.testing.assert_array_equal(np.diag(options.Q1), [1, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(options.Q4, options.Q3)  # a missing Q4 takes Q3's
    np.testing.assert_array_equal(options.Q2, wnoa.PriorOptions().Q2)  # missing: the tuned default
    np.testing.assert_allclose(options.base_start_point.pose().translation(), [0.1, 0, 0])
    prior = wnoa.Prior(0.2, 3, options)
    np.testing.assert_array_equal(prior.covarianceProfiles().Q1.nominal(), options.Q1)


def test_wnoa_factor_type_is_read(tmp_path):
    path = tmp_path / "factor_type.json"
    path.write_text('{ "prior": { "type": "wnoa", "wnoa": { "factor_type": "experimental" } } }')
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(path))
    assert loader.loadWNOAPriorOptions().factor_type == wnoa.FactorType.Experimental


def test_demo_metadata_and_window(loader):
    length, nodes = loader.loadDemoMetadata()
    assert length > 0 and nodes >= 2
    start, end = loader.loadDemoTimeWindow()
    assert isinstance(start, float) and isinstance(end, float)
    assert loader.loadExtraction() in (utilities.Extraction.Final, utilities.Extraction.Back)


def test_load_locks(loader):
    length, nodes = loader.loadDemoMetadata()
    loader.loadLocks(wnoa.ContinuumRobotState(length, nodes))
    loader.loadLocks(wnoa_quasi_static.ContinuumRobotState(length, nodes))


def test_visualizer_options_from_config(tmp_path):
    visualizer = pytest.importorskip("spacetime.visualizer", reason="built without the visualizer")
    config = tmp_path / "visualizer.json"
    config.write_text(
        json.dumps(
            {
                "visualizer": {
                    "robot": {"radius": 0.02, "spatial_interpolation_points": 4},
                    "cameras": [
                        {"position": [0, 1, 0.233], "look_at": [0, 0, 0.233], "up": [0, 0, -1]},
                        {"position": [1, 2, 3]},
                    ],
                }
            }
        )
    )
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(config))
    options = loader.loadVisualizerOptions()
    assert isinstance(options, visualizer.VisualizerOptions)
    assert options.robot.radius == pytest.approx(0.02)
    assert options.robot.spatial_interpolation_points == 4
    assert len(options.cameras) == 2
    np.testing.assert_allclose(options.cameras[0].position, [0, 1, 0.233])
    np.testing.assert_allclose(options.cameras[0].focal_point, [0, 0, 0.233])
    np.testing.assert_allclose(options.cameras[0].view_up, [0, 0, -1])
    np.testing.assert_allclose(options.cameras[1].position, [1, 2, 3])
    np.testing.assert_allclose(options.cameras[1].view_up, visualizer.CameraOptions().view_up)


def test_parse_extraction():
    assert utilities.parseExtraction("final") == utilities.Extraction.Final
    assert utilities.parseExtraction("back") == utilities.Extraction.Back
    with pytest.raises(ValueError):
        utilities.parseExtraction("middle")


def test_window_history():
    _, prior = make_wnoa_robot()
    estimator = batch_estimator(compute_covariance=True)
    estimator.addModel(prior)
    run_session(estimator, end_time=0.2)
    history = utilities.WindowHistory()
    assert history.posteriorAt(0.1) is None
    history.record(estimator)
    assert history.posteriorAt(0.2) is not None


def test_export_ground_truth_predictions_writes_logs(tmp_path):
    from spacetime import sensors
    length = 0.2
    _, prior = make_wnoa_robot(length=length)
    estimator = batch_estimator(compute_covariance=True)
    estimator.addModel(prior)
    gt = sensors.PoseSensor(prior)
    gt.addMeasurement(st.types.Measurement(length, 0.1, gtsam.Pose3().matrix(), np.eye(6)))
    run_session(estimator, end_time=0.2)
    count = utilities.exportGroundTruthPredictions(prior, estimator.getCurrentValues(),
                                                   estimator.getCurrentCovariance(), [gt], str(tmp_path))
    assert count == 1
    assert (tmp_path / "error_pred.txt").exists()
    assert (tmp_path / "error_pred_cov.txt").exists()


def test_ground_plane_options_from_config(tmp_path):
    visualizer = pytest.importorskip("spacetime.visualizer", reason="built without the visualizer")
    loader = utilities.ConfigLoader()
    absent = tmp_path / "absent.json"
    absent.write_text(json.dumps({"visualizer": {"robot": {"radius": 0.02}}}))
    assert loader.loadConfig(str(absent))
    assert loader.loadGroundPlaneOptions() is None

    config = tmp_path / "plane.json"
    config.write_text(json.dumps({"visualizer": {"ground_plane": {"normal": [0, 0, 1], "position": [0, 0, 0.1], "size": 0.7}}}))
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(config))
    plane = loader.loadGroundPlaneOptions()
    assert isinstance(plane, visualizer.GroundPlaneOptions)
    np.testing.assert_allclose(plane.normal, [0, 0, 1])
    np.testing.assert_allclose(plane.position, [0, 0, 0.1])
    assert plane.size == pytest.approx(0.7)

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"visualizer": {"ground_plane": {"size": -1}}}))
    loader = utilities.ConfigLoader()
    assert loader.loadConfig(str(bad))
    with pytest.raises(ValueError):
        loader.loadGroundPlaneOptions()

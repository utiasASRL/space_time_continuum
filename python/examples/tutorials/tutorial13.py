"""Tutorial 13: estimating a constant with a ConstantBias.

A ConstantBias estimates a quantity that is not part of any robot and that never changes: a
sensor's extrinsic transform, a fixed offset, or, here, the position of a point in the world. It is
a single variable for the whole run, with a prior: the first estimate adds it, and no later one adds
another. It has no time or arclength, so it is never interpolated. It gets no factors from data on
its own: a sensor puts its key into the factors it builds.

The problem: a point is fixed somewhere near the robot, and we do not know where. A sensor on the
robot's tip (a depth camera tracking a marker, say) measures the point's position in the tip's
frame. A pose sensor at the tip tells the estimator where the tip is. Together they place the point
in the world. Every measurement is of the same point, so they all add up, and the batch estimate
pins it down.

This is how a calibration works: run on a calibration dataset with the unknown as a ConstantBias
(e.g. a pose sensor's extrinsic, as a ConstantBiasPose3), read the estimate, and from then on use it
as a constant, without the model.

We write the sensor ourselves (as in tutorial 10), from spacetime's RelativePointFactor: its factor
is on two keys, the robot's interpolated tip pose and the point's key.

Usage: python tutorial13.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
PERIOD = 0.05  # time between estimates [s]
END_TIME = 4.0  # [s]
UPRIGHT = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))
POINT = np.array([0.05, 0.15, 0.1])  # the (true) point, fixed in the world


class RelativePointSensor(sensors.SensorBase):
    """A relative-point sensor on the robot: each measurement (a 3 x 1 p_robot) is the point's position in the
    robot's frame at its arclength.

    RelativePointSensor(prior, point_model, R): the robot carrying it, the point's ConstantBias3, and R (3 x 3).
    """

    def __init__(self, prior, point_model, covariance):
        super().__init__(prior, covariance)
        self.point_model = point_model

    def getFactor(self, measurement):
        # The factor between the robot's pose (the placeholder key, which the prior resolves by
        # interpolation, see tutorial 10) and the point: its error is T_robot^-1 p_world minus the
        # measurement. The point's key is a real key, passed through unchanged, so one factor can
        # mix interpolated and real keys. It is the same key at every time: the model has one, made
        # by the first estimate (sensors build their factors after it, in phase 2).
        return sensors.RelativePointFactor(wnoa.InterpolatedKeys.Pose(), self.point_model.key(),
                                           np.asarray(measurement.value).reshape(3), self.noiseModel(measurement, 3))


def strain_at(t):
    """A constant curvature whose direction turns once a second, and whose size breathes."""
    curvature = 3.0 + 1.5 * math.sin(2 * math.pi * 0.75 * t)
    direction = 2 * math.pi * t
    return np.array([0, curvature * math.cos(direction), curvature * math.sin(direction), 1, 0, 0])


def main(headless=False):
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(UPRIGHT)
    prior = wnoa.Prior(LENGTH, 6, prior_options)
    prior.state().lock("pose", 0.0)

    # The constant: the point's position.
    #
    # `initial` is our first guess of the point (here 3 cm off along each axis), and
    # `initial_covariance` how sure we are of it. There is no random walk: the point does not move,
    # so every measurement, at any time, is of the same variable.
    point_options = sensors.ConstantBiasOptions3()
    point_options.initial = POINT + np.array([0.03, -0.03, 0.03])
    point_options.initial_covariance = 0.0025 * np.eye(3)  # (5 cm)^2
    point_model = sensors.ConstantBias3(point_options)

    # The tip's pose, and the point's position relative to it, at every estimate time.
    pose_covariance = np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6])
    point_covariance = 1e-6 * np.eye(3)  # (1 mm)^2
    tip_sensor = sensors.PoseSensor(prior, pose_covariance)
    point_sensor = RelativePointSensor(prior, point_model, point_covariance)
    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        tip = UPRIGHT.compose(gtsam.Pose3.Expmap(LENGTH * strain_at(t)))
        tip_sensor.addMeasurement(LENGTH, t, tip.matrix())
        point_sensor.addMeasurement(LENGTH, t, tip.transformTo(POINT))

    # The constant is a model of its own: added to the estimator, it adds its one variable at the
    # first estimate. Batch mode (the default) solves the whole run at once, at the end; with
    # covariances, we can read how sure the estimate is. (In a fixed-lag smoother, the variable is
    # never marginalized: it stays in the window for the whole run.)
    estimator_options = st.EstimatorOptions()
    estimator_options.compute_covariance = True
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addModel(point_model)
    estimator.addSensor(tip_sensor)
    estimator.addSensor(point_sensor)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator))
    session.join()

    # The estimate. A constant's query takes no time or arclength: it returns the value itself (a
    # 3-vector here), and its covariance is the variable's own posterior covariance.
    snapshot = estimator.getSnapshot()
    estimated = point_model.query(snapshot.values)
    covariance = point_model.covariance(snapshot.covariance)
    print(f"Point: estimated {estimated}, true {POINT}")
    print(f"3-sigma bounds [mm]: {3e3 * np.sqrt(np.diag(covariance))}")
    print(f"Position error of the point: {np.linalg.norm(estimated - POINT) * 1e3:.6g} mm")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

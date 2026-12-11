"""Tutorial 10: writing a sensor.

A sensor turns each measurement into one factor. We write our own pose sensor, the same idea as
the built-in PoseSensor sensor model, by deriving from sensors.SensorBase and overriding a single
method, getFactor().

The key idea: interpolated keys. A measurement may be taken at any time and any arclength, not
only where the prior has nodes (here: between nodes, and between estimates). So the factor a
sensor returns, its "inner" factor, is not written on the graph's real variables. It is written on
placeholder keys, here wnoa.InterpolatedKeys.Pose(), which stand for "the robot's pose at this
measurement's (time, arclength)". The sensor's base class then hands the inner factor to the
prior (getOuterFactor), which wraps it in an interpolation factor: on every evaluation, the prior
interpolates the pose at (time, arclength) from the nodes around it (two arclengths by two times)
using its Gaussian process, evaluates the inner factor there, and passes the error and Jacobians
back to those nodes. The interpolation's own uncertainty is added to the measurement's noise.

The same sensor therefore works on any prior with a pose: only the placeholder key's module
(wnoa, wnov, wnoa_quasi_static, joints.EndEffectorKeys) changes.

A Python sensor builds its factor from existing C++ factors (GTSAM's, or the library's), so the
optimization itself stays in C++: Python only runs once per measurement, to build the factor.

Usage: python tutorial10.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
PERIOD = 0.1  # time between estimates [s]
END_TIME = 2.0  # [s]
SENSOR_ARCLENGTH = 0.25  # between the nodes at 0.2 and 0.3 m
UPRIGHT = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))


class MyPoseSensor(sensors.SensorBase):
    """A pose sensor: each measurement (a 4 x 4 T_ib) pulls the robot's pose at its (time, arclength) towards it.

    Constructed as SensorBase is: MyPoseSensor(prior, covariance=R), R being 6 x 6 ([rot, trans]).
    """

    def getFactor(self, measurement):
        # The noise model of this measurement: R if the sensor was given one, else the
        # measurement's own covariance. 6 is the error's dimension.
        noise = self.noiseModel(measurement, 6)
        # GTSAM's own prior factor, on the placeholder key: the error is the difference between the
        # interpolated pose and the measured one. Any GTSAM factor works here.
        return gtsam.PriorFactorPose3(wnoa.InterpolatedKeys.Pose(), gtsam.Pose3(measurement.value), noise)


def pose_at(s, t):
    """The robot bends to 4 rad/m and back."""
    curvature = 4.0 * math.sin(math.pi * t / END_TIME)
    return UPRIGHT.compose(gtsam.Pose3.Expmap(s * np.array([0, curvature, 0, 1, 0, 0])))


def main(headless=False):
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(UPRIGHT)
    prior = wnoa.Prior(LENGTH, 4, prior_options)  # nodes every 0.1 m
    prior.state().lock("pose", 0.0)

    # The sensor runs at 40 Hz, four times as fast as the estimates, and sits between two nodes.
    sensor = MyPoseSensor(prior, np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))
    for k in range(round(END_TIME / 0.025) + 1):
        t = k * 0.025
        sensor.addMeasurement(SENSOR_ARCLENGTH, t, pose_at(SENSOR_ARCLENGTH, t).matrix())

    estimator = st.Estimator(st.EstimatorOptions())
    estimator.addPrior(prior)
    estimator.addSensor(sensor)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        # The visualizer draws the built-in sensors; a sensor of our own is not drawn, but the robot is.
        session.start(estimator, st.Visualizer(estimator))
    session.join()

    # The estimate where the sensor is, between nodes and between estimates.
    t = 1.025
    estimated = prior.query(t, SENSOR_ARCLENGTH, estimator.getSnapshot())
    print(f"At s = {SENSOR_ARCLENGTH} m, t = {t} s: estimated {estimated.pose().translation()}, "
          f"measured {pose_at(SENSOR_ARCLENGTH, t).translation()}")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

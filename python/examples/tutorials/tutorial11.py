"""Tutorial 11: writing an actuator.

An actuator is an input acting on the robot, such as a tendon pulled to a length. We write our
own tendon, the same idea as the built-in KinematicTendon actuation model, by deriving from
actuators.ActuatorBase and overriding a single method, getFactors().

How it differs from a sensor (tutorial 10):
  - An actuator acts at several points at once (its arclengths(), here the tendon's routing disks),
    not at one. Its factors use point-indexed placeholder keys: wnoa.InterpolatedKeys.Pose(i)
    stands for the robot's pose at arclengths()[i], at the measurement's time. The base class asks
    the prior to resolve them all together (getMultiPointOuterFactor): the prior interpolates every
    point from the nodes around it, jointly, so a factor on several points sees their correlated
    uncertainty.
  - Each measured input becomes a variable of its own (input_key), with a prior factor tying it to
    the measurement, weighted by the actuator's covariance R. Our factor relates that variable to
    the robot's shape, so the estimate may trade a slightly different tendon length for a better
    fit of everything else.
  - A sensor's measurement has an arclength; an actuator's does not (it uses arclengths()).

A tendon's length alone cannot tell bending from compressing the backbone, nor where along it the
bending is, so the robot's tip pose is measured too, as in tutorial 1. We check that the estimated
shape agrees with the measured tendon length.

Usage: python tutorial11.py [--headless]
"""

import math
import sys

import gtsam
import numpy as np

import spacetime as st
from spacetime import actuators, sensors
from spacetime.continuum_robots import wnoa

LENGTH = 0.3  # [m]
PERIOD = 0.05  # [s]
END_TIME = 2.0  # [s]
UPRIGHT = gtsam.Pose3(gtsam.Rot3.Ry(-math.pi / 2), gtsam.Point3(0, 0, 0))


class MyKinematicTendon(actuators.ActuatorBase):
    """A tendon routed through disks along the robot; each input is the tendon's length [m]."""

    def __init__(self, prior, offset, disks, covariance):
        """offset: where the tendon passes through every disk, in the disk's (body) frame [m].
        disks: the disks' arclengths [m], base to tip: the points the actuator acts at.
        covariance: R (1 x 1), how well each measured length is known [m^2]."""
        super().__init__(prior, disks, input_dim=1, covariance=covariance)
        self.offset = np.asarray(offset, dtype=float)

    def getFactors(self, measurement, input_key):
        # The measurement's value is already the input variable's measurement (see above).
        # The routing disks' poses: one placeholder key per point, in the order of arclengths().
        disk_poses = [wnoa.InterpolatedKeys.Pose(i) for i in range(len(self.arclengths()))]
        # The library's tendon-length factor: the length of the path through the disks, minus the
        # input. Its noise says how exactly this kinematic model holds (a stiff tendon, no friction),
        # not how well the length was measured (that is R).
        model_noise = gtsam.noiseModel.Isotropic.Sigma(1, 1e-4)
        return [actuators.TendonLengthFactor(disk_poses, input_key, self.offset, model_noise)]


def strain_at(t):
    """A robot bending to 4 rad/m and back."""
    return np.array([0.0, 4.0 * math.sin(math.pi * t / END_TIME), 0.0, 1.0, 0.0, 0.0])


def main(headless=False):
    prior_options = wnoa.PriorOptions()
    prior_options.base_start_point.pose(UPRIGHT)
    prior = wnoa.Prior(LENGTH, 6, prior_options)
    prior.state().lock("pose", 0.0)

    # A tendon 1 cm from the backbone on body -z, through disks every 5 cm.
    disks = [0.05 * i for i in range(round(LENGTH / 0.05) + 1)]
    tendon = MyKinematicTendon(prior, [0.0, 0.0, -0.01], disks, covariance=np.array([[1e-8]]))
    sensor = sensors.PoseSensor(prior, covariance=np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6]))

    # The tip pose, and the tendon's length (computed with the factor's own path length).
    def tendon_length(poses):
        return actuators.TendonLengthFactor.pathLength(poses, tendon.offset)

    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        sensor.addMeasurement(LENGTH, t, UPRIGHT.compose(gtsam.Pose3.Expmap(LENGTH * strain_at(t))).matrix())
        tendon.addMeasurement(time=t, value=tendon_length([gtsam.Pose3.Expmap(s * strain_at(t)) for s in disks]))

    estimator = st.Estimator(st.EstimatorOptions())
    estimator.addPrior(prior)
    estimator.addSensor(sensor)
    estimator.addActuator(tendon)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)
    if headless:
        session.start(estimator)
    else:
        session.start(estimator, st.Visualizer(estimator))  # actuators are not drawn; the robot and its sensor are
    session.join()

    # The estimated shape's tendon path, against the measured length and the estimated input
    # variable (the length the estimate settled on, tied to the measurement by R).
    snapshot = estimator.getSnapshot()
    t = END_TIME / 2
    estimated = [prior.query(t, s, snapshot).pose() for s in disks]
    measured = tendon_length([gtsam.Pose3.Expmap(s * strain_at(t)) for s in disks])
    for time, key in tendon.inputKeys():
        if abs(time - t) < 1e-9:
            print(f"At t = {t:g} s: tendon path of the estimate {tendon_length(estimated):.6f} m, "
                  f"estimated input {snapshot.values.atVector(key)[0]:.6f} m, measured {measured:.6f} m")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

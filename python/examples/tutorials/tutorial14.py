"""Tutorial 14: estimating an unknown with a BiasModel.

Tutorial 13's ConstantBias estimated a quantity that never changes. A BiasModel estimates one that
changes slowly over time: a sensor's bias, a camera's extrinsic, or, here, the pose of an object in
the world. It is a random walk in time: one bias node per estimate, a prior on the first node, and a
factor between consecutive nodes saying how far the bias may drift in between (random_walk_psd). It
gets no factors from data on its own: a sensor puts its nodes into the factors it builds.

The problem: an object slides back and forth along a line, and we do not know its pose. A sensor on
the robot's tip (a camera tracking a marker on the object, say) measures the object's pose relative
to the tip, T_tip_object. A pose sensor at the tip tells the estimator where the tip is. Together
they place the object in the world, and the batch estimate recovers its whole path. The plot panel
shows the estimated pose against time, with its +/- 3 sigma bounds and its ground truth.

We write the relative-pose sensor ourselves (as in tutorial 10), from GTSAM's BetweenFactor: its
factor is on two keys, the robot's interpolated tip pose and the object's bias node.

Usage: python tutorial14.py [--headless]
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


class RelativePoseSensor(sensors.SensorBase):
    """A relative-pose sensor on the robot: each measurement (a 4 x 4 T_robot_object) is the object's pose in the
    robot's frame at its arclength.

    RelativePoseSensor(prior, object_model, R): the robot carrying it, the object's BiasModelPose3, and R (6 x 6, [rot, trans]).
    """

    def __init__(self, prior, object_model, covariance):
        super().__init__(prior, covariance)
        self.object_model = object_model

    def getFactor(self, measurement):
        # The object's bias nodes around the measurement's time, each with its weight in the
        # (interpolated) bias there. Our measurements are taken at the estimate times, so each lies
        # on a node: one key, weight 1. A measurement between nodes would have two, and need a
        # factor that interpolates between them (as the built-in gyroscope's GyroBiasedFactor).
        weights = self.object_model.weights(measurement.time)
        if len(weights) != 1:
            return None  # drop it
        key, _ = weights[0]
        # GTSAM's between factor, from the robot's pose (the placeholder key, which the prior
        # resolves by interpolation, see tutorial 10) to the object's node: its error is the
        # difference between T_robot^-1 T_object and the measurement. A real key is passed through
        # unchanged, so one factor can mix interpolated and real keys.
        return gtsam.BetweenFactorPose3(wnoa.InterpolatedKeys.Pose(), key, gtsam.Pose3(measurement.value),
                                        self.noiseModel(measurement, 6))


def object_at(t):
    """The (true) object: it slides 8 cm either way along world x, one cycle every END_TIME, turned 30 degrees about world z."""
    return gtsam.Pose3(gtsam.Rot3.Rz(math.pi / 6), gtsam.Point3(0.08 * math.sin(2 * math.pi * t / END_TIME), 0.15, 0.1))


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

    # The bias model: the object's pose.
    #
    # `initial` is our first guess of the object's pose (here 3 cm and 0.1 rad off), and
    # `initial_covariance` how sure we are of it. `random_walk_psd` says how fast the pose may
    # change: over dt seconds, by N(0, random_walk_psd * dt) in its tangent space ([rot, trans], as
    # GTSAM orders a Pose3's). Our object moves at up to 13 cm/s without turning, so its translation
    # may drift freely and its rotation hardly at all.
    object_options = sensors.BiasOptionsPose3()
    object_options.initial = object_at(0).compose(gtsam.Pose3(gtsam.Rot3.Rz(0.1), gtsam.Point3(0.03, -0.03, 0.03)))
    object_options.initial_covariance = np.diag([0.01, 0.01, 0.01, 0.0025, 0.0025, 0.0025])  # (0.1 rad, 5 cm)^2
    object_options.random_walk_psd = np.diag([1e-6, 1e-6, 1e-6, 1e-2, 1e-2, 1e-2])
    object_model = sensors.BiasModelPose3(object_options)

    # The tip's pose, and the object's pose relative to it, at every estimate time.
    pose_covariance = np.diag([1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6])
    tip_sensor = sensors.PoseSensor(prior, pose_covariance)
    object_sensor = RelativePoseSensor(prior, object_model, pose_covariance)
    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        tip = UPRIGHT.compose(gtsam.Pose3.Expmap(LENGTH * strain_at(t)))
        tip_sensor.addMeasurement(LENGTH, t, tip.matrix())
        object_sensor.addMeasurement(LENGTH, t, tip.between(object_at(t)).matrix())

    # The bias model is a model of its own: added to the estimator, it adds a node per estimate.
    # Batch mode (the default) solves the whole run at once, at the end; with covariances, the plots
    # get their 3-sigma bounds.
    estimator_options = st.EstimatorOptions()
    estimator_options.compute_covariance = True
    estimator = st.Estimator(estimator_options)
    estimator.addPrior(prior)
    estimator.addModel(object_model)
    estimator.addSensor(tip_sensor)
    estimator.addSensor(object_sensor)

    session_options = st.SessionOptions()
    session_options.end_time = END_TIME
    session_options.period = PERIOD
    session = st.Session(session_options)

    if headless:
        session.start(estimator)
    else:
        # The plot panel of the object: the pose's x, y, z, roll, pitch and yaw against time, headed
        # "object", with the true pose drawn over them. It shows with the diagnostics panel (H),
        # which we show at startup.
        options = st.VisualizerOptions()
        options.show_diagnostics_label = True
        visualizer = st.Visualizer(estimator, options)
        truth = [(k * 0.01, object_at(k * 0.01)) for k in range(round(END_TIME / 0.01) + 1)]
        visualizer.addBiasPlot(object_model, "object", truth)
        session.start(estimator, visualizer)
    session.join()

    # The object's estimate at every node, against the truth. A bias model's query returns its node
    # values (a BiasNodeValuesPose3), interpolated between nodes.
    snapshot = estimator.getSnapshot()
    errors = []
    for k in range(round(END_TIME / PERIOD) + 1):
        t = k * PERIOD
        estimated = object_model.query(t, 0.0, snapshot.values).bias()
        errors.append(np.linalg.norm(estimated.translation() - object_at(t).translation()))
    t = END_TIME / 4  # the object at its far end
    estimated = object_model.query(t, 0.0, snapshot.values).bias()
    print(f"Object at t = {t:g} s: estimated {estimated.translation()}, true {object_at(t).translation()}")
    print(f"RMS position error of the object over the run: {math.sqrt(np.mean(np.square(errors))) * 1e3:.6g} mm")


if __name__ == "__main__":
    main(headless="--headless" in sys.argv[1:])

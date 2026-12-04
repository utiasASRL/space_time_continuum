"""A robot with a pose sensor and a kinematic tendon.

A 1 m WNOA robot, its base pose and tip strain locked at their initial guesses, with the default
tuned prior covariances (those of wnoa.PriorOptions()). A pose sensor measures the tip, and a tendon
routed 1 cm from the backbone through disks every 0.2 m (actuators.KinematicTendon) measures its
own length: each tendon length becomes a variable compared with the straight-line path through
the disks traced by the estimate. The estimate is solved once, at t = 0, and printed.

Usage: python kinematic_tendon.py [--window]
    --window  Shows the estimate in the visualizer window (Visualizer(estimator) draws the robot and
              its pose sensor) until it is closed.
"""

import sys

import numpy as np

from spacetime import *  # noqa: F403  -- Estimator, Session, Visualizer, continuum_robots, sensors, actuators, types


def main(window=False):
    estimator = Estimator()  # batch

    # Model construction goes here
    Model = continuum_robots.wnoa

    ### Prior construction: the prior builds and owns the robot's grid state
    prior_options = Model.PriorOptions()  # identity base pose, straight strain, tuned Q values
    prior = Model.Prior(length=1.0, nodes=5, options=prior_options)
    prior.state().lock("pose", 0.0)  # the base pose, at its initial guess (the boundary pose)
    prior.state().lock("strain", 1.0)  # the tip strain, at its initial guess (straight)
    estimator.addPrior(prior)

    ### Sensor construction: its covariance R weights every measurement
    sensor = sensors.PoseSensor(prior, covariance=np.eye(6))
    estimator.addSensor(sensor)

    ### Sensor data filling (possibly asynchronous)
    data = np.eye(4)
    data[1, 3] = 0.2
    sensor.addMeasurement(types.Measurement(arclength=1.0, time=0.0, value=data))  # no covariance: the sensor's

    ### Actuator construction
    actuator = actuators.KinematicTendon(prior, radius=0.01, angle=0.0, termination=1.0, discretization=0.2)
    estimator.addActuator(actuator)

    ### Actuator data filling (possibly asynchronous)
    data = 1.1  # Tendon length
    actuator.addMeasurement(types.Measurement(time=0.0, value=data, covariance=1.0))

    session = Session()
    if window:
        visualizer = Visualizer(estimator)  # draws the estimator's models
        session.start(estimator, visualizer)  # Begins estimation
    else:
        session.start(estimator)
    session.join()  # Ends estimation (and, with a window, shows it until it is closed)

    estimator.print()
    return estimator, prior, actuator


if __name__ == "__main__":
    main(window="--window" in sys.argv[1:])

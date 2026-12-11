/**
 * @file tutorial10.cpp
 * @brief Tutorial 10: writing a sensor.
 *
 * A sensor turns each measurement into one factor. We write our own pose sensor, the same
 * idea as the built-in PoseSensor sensor model, by deriving from Sensors::SensorBase and
 * overriding a single function, getFactor().
 *
 * The key idea: interpolated keys. A measurement may be taken at any time and any arclength,
 * not only where the prior has nodes (here: between nodes, and between estimates). So the
 * factor a sensor returns, its "inner" factor, is not written on the graph's real variables.
 * It is written on placeholder keys, here WNOA::InterpolatedKeys::Pose(), which stand for
 * "the robot's pose at this measurement's (time, arclength)". The sensor's base class then
 * hands the inner factor to the prior (StatefulBase::getOuterFactor), which wraps it in an
 * interpolation factor: on every evaluation, the prior interpolates the pose at
 * (time, arclength) from the nodes around it (two arclengths by two times) using its
 * Gaussian process, evaluates the inner factor there, and passes the error and Jacobians back
 * to those nodes. The interpolation's own uncertainty is added to the measurement's noise.
 *
 * The same sensor therefore works on any prior with a pose: only the placeholder key's type
 * (WNOA, WNOV, quasi-static, end effector) changes.
 *
 * Usage: tutorial10 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/PriorFactor.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>; // the WNOA prior's placeholder keys

/// A pose sensor: each measurement (a 4 x 4 T_ib) pulls the robot's pose at its (time, arclength) towards it.
class MyPoseSensor : public Spacetime::Sensors::SensorBase
{
public:
    /// `prior`: the robot measured. `covariance`: R (6 x 6, [rot, trans]), used for every measurement.
    MyPoseSensor(std::shared_ptr<Prior> prior, std::optional<Eigen::MatrixXd> covariance = std::nullopt)
        : Spacetime::Sensors::SensorBase(std::move(prior), std::move(covariance)) {}

    gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
    {
        // The noise model of this measurement: R if the sensor was given one, else the
        // measurement's own covariance. 6 is the error's dimension.
        const gtsam::SharedNoiseModel noise = noiseModel(measurement, 6);
        // GTSAM's own prior factor, on the placeholder key: the error is the difference
        // between the interpolated pose and the measured one. Any GTSAM factor works here.
        return std::make_shared<gtsam::PriorFactor<gtsam::Pose3>>(Keys::Pose(), gtsam::Pose3(measurement->value), noise);
    }
};

constexpr double kLength = 0.3;   // [m]
constexpr double kPeriod = 0.1;   // time between estimates [s]
constexpr double kEndTime = 2.0;  // [s]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, 4, prior_options); // nodes every 0.1 m
    prior->state()->lock("pose", 0.0);

    // The robot bends to 4 rad/m and back. The sensor runs at 40 Hz, four times as fast as the
    // estimates, and sits at 0.25 m, between the nodes at 0.2 and 0.3 m.
    const auto poseAt = [&](double s, double t)
    {
        const double curvature = 4.0 * std::sin(M_PI * t / kEndTime);
        return upright * gtsam::Pose3::Expmap(s * (gtsam::Vector6() << 0, curvature, 0, 1, 0, 0).finished());
    };
    constexpr double kSensorArclength = 0.25;
    auto sensor = std::make_shared<MyPoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
    for (int k = 0; k * 0.025 <= kEndTime + 1e-9; k++)
    {
        const double t = k * 0.025;
        sensor->addMeasurement(kSensorArclength, t, poseAt(kSensorArclength, t).matrix());
    }

    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);
    // The visualizer draws the built-in sensors; a sensor of our own is not drawn, but the robot is.
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // The estimate where the sensor is, between nodes and between estimates.
    const double t = 1.025;
    const auto snapshot = estimator.getSnapshot();
    const auto estimated = prior->query(t, kSensorArclength, *snapshot);
    std::cout << "At s = " << kSensorArclength << " m, t = " << t << " s: estimated " << estimated->pose().translation().transpose()
              << ", measured " << poseAt(kSensorArclength, t).translation().transpose() << std::endl;
    return 0;
}

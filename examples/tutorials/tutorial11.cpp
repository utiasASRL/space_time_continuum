/**
 * @file tutorial11.cpp
 * @brief Tutorial 11: writing an actuator.
 *
 * An actuator is an input acting on the robot, such as a tendon pulled to a length. We write
 * our own tendon, the same idea as the built-in KinematicTendon actuation model, by deriving
 * from Actuators::ActuatorBase and overriding a single function, getFactors().
 *
 * How it differs from a sensor (tutorial 10):
 *   - An actuator acts at several points at once (its arclengths(), here the tendon's routing
 *     disks), not at one. Its factors use point-indexed placeholder keys: Keys::Pose(i) stands
 *     for the robot's pose at arclengths()[i], at the measurement's time. The base class asks
 *     the prior to resolve them all together (StatefulBase::getMultiPointOuterFactor): the
 *     prior interpolates every point from the nodes around it, jointly, so a factor on several
 *     points sees their correlated uncertainty.
 *   - Each measured input becomes a variable of its own (input_key), with a prior factor tying
 *     it to the measurement, weighted by the actuator's covariance R. Our factor relates that
 *     variable to the robot's shape, so the estimate may trade a slightly different tendon
 *     length for a better fit of everything else.
 *   - A sensor's measurement has an arclength; an actuator's does not (it uses arclengths()).
 *
 * A tendon's length alone cannot tell bending from compressing the backbone, nor where along
 * it the bending is, so the robot's tip pose is measured too, as in tutorial 1. We check that
 * the estimated shape agrees with the measured tendon length.
 *
 * Usage: tutorial11 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>;
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;

/// A tendon routed through disks along the robot; each input is the tendon's length [m].
class MyKinematicTendon : public Spacetime::Actuators::ActuatorBase
{
public:
    /**
     * @param prior The robot.
     * @param offset Where the tendon passes through every disk, in the disk's (body) frame [m].
     * @param disks The disks' arclengths [m], base to tip: the points the actuator acts at.
     * @param covariance R (1 x 1): how well each measured length is known [m^2].
     */
    MyKinematicTendon(std::shared_ptr<Prior> prior, const gtsam::Point3 &offset, std::vector<double> disks, const Eigen::MatrixXd &covariance)
        : Spacetime::Actuators::ActuatorBase(std::move(prior), std::move(disks), /*input_dim=*/1, /*input_symbol=*/'u', covariance),
          m_offset(offset) {}

    const gtsam::Point3 &offset() const { return m_offset; }

    InnerFactors getFactors(const Spacetime::Types::Measurement &measurement, gtsam::Key input_key) const override
    {
        (void)measurement; // its value is already the input variable's measurement (see the class comment)
        // The routing disks' poses: one placeholder key per point, in the order of arclengths().
        gtsam::KeyVector disk_poses;
        for (size_t i = 0; i < arclengths().size(); i++)
            disk_poses.push_back(Keys::Pose(i));
        // The library's tendon-length factor: the length of the path through the disks, minus
        // the input. Its noise says how exactly this kinematic model holds (a stiff tendon, no
        // friction), not how well the length was measured (that is R).
        const auto model_noise = gtsam::noiseModel::Isotropic::Sigma(1, 1e-4);
        return {std::make_shared<Spacetime::Actuators::TendonLengthFactor>(disk_poses, input_key, m_offset, model_noise)};
    }

private:
    gtsam::Point3 m_offset;
};

constexpr double kLength = 0.3;  // [m]
constexpr double kPeriod = 0.05; // [s]
constexpr double kEndTime = 2.0; // [s]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, 6, prior_options);
    prior->state()->lock("pose", 0.0);

    // A tendon 1 cm from the backbone on body -z, through disks every 5 cm.
    std::vector<double> disks;
    for (int i = 0; i * 0.05 <= kLength + 1e-9; i++)
        disks.push_back(i * 0.05);
    auto tendon = std::make_shared<MyKinematicTendon>(prior, gtsam::Point3(0, 0, -0.01), disks, Eigen::MatrixXd::Constant(1, 1, 1e-8));

    auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));

    // A robot bending to 4 rad/m and back: its tip pose, and its tendon's length (computed with
    // the factor's own path length).
    const auto strainAt = [](double t)
    { return (gtsam::Vector6() << 0, 4.0 * std::sin(M_PI * t / kEndTime), 0, 1, 0, 0).finished(); };
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        sensor->addMeasurement(kLength, t, (upright * gtsam::Pose3::Expmap(kLength * strainAt(t))).matrix());
        std::vector<gtsam::Pose3> disk_poses;
        for (const double s : disks)
            disk_poses.push_back(gtsam::Pose3::Expmap(s * strainAt(t)));
        const double length = Spacetime::Actuators::TendonLengthFactor::pathLength(disk_poses, tendon->offset());
        tendon->addMeasurement(0.0, t, Eigen::MatrixXd::Constant(1, 1, length));
    }

    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);
    estimator.addActuator(tendon);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);
    Spacetime::Visualizer visualizer(estimator); // actuators are not drawn; the robot and its sensor are
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // The estimated shape's tendon path, against the measured length and the estimated input
    // variable (the length the estimate settled on, tied to the measurement by R).
    const auto snapshot = estimator.getSnapshot();
    const double t = kEndTime / 2;
    std::vector<gtsam::Pose3> estimated, truth;
    for (const double s : disks)
    {
        estimated.push_back(prior->query(t, s, *snapshot)->pose());
        truth.push_back(gtsam::Pose3::Expmap(s * strainAt(t)));
    }
    using Spacetime::Actuators::TendonLengthFactor;
    for (const auto &[time, key] : tendon->inputKeys())
        if (std::abs(time - t) < 1e-9)
            std::cout << "At t = " << t << " s: tendon path of the estimate " << TendonLengthFactor::pathLength(estimated, tendon->offset())
                      << " m, estimated input " << snapshot->values.at<gtsam::Vector>(key)(0) << " m, measured "
                      << TendonLengthFactor::pathLength(truth, tendon->offset()) << " m" << std::endl;
    return 0;
}

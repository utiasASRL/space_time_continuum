/**
 * @file tutorial13.cpp
 * @brief Tutorial 13: estimating a constant with a ConstantBias.
 *
 * A ConstantBias estimates a quantity that is not part of any robot and that never changes:
 * a sensor's extrinsic transform, a fixed offset, or, here, the position of a point in the
 * world. It is a single variable for the whole run, with a prior: the first estimate adds
 * it, and no later one adds another. It has no time or arclength, so it is never
 * interpolated. It gets no factors from data on its own: a sensor puts its key into the
 * factors it builds.
 *
 * The problem: a point is fixed somewhere near the robot, and we do not know where. A sensor
 * on the robot's tip (a depth camera tracking a marker, say) measures the point's position
 * in the tip's frame. A pose sensor at the tip tells the estimator where the tip is.
 * Together they place the point in the world. Every measurement is of the same point, so
 * they all add up, and the batch estimate pins it down.
 *
 * This is how a calibration works: run on a calibration dataset with the unknown as a
 * ConstantBias (e.g. a pose sensor's extrinsic, as a ConstantBias<gtsam::Pose3>), read the
 * estimate, and from then on use it as a constant, without the model.
 *
 * We write the sensor ourselves (as in tutorial 10), from spacetime's RelativePointFactor:
 * its factor is on two keys, the robot's interpolated tip pose and the point's key.
 *
 * Usage: tutorial13 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>; // the WNOA prior's placeholder keys
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;
using PointModel = Spacetime::Biases::ConstantBias<gtsam::Point3>; // a constant that is a point: its position in the world, p_world

/// A relative-point sensor on the robot: each measurement (a 3 x 1 p_robot) is the point's position in the robot's frame at its arclength.
class RelativePointSensor : public Spacetime::Sensors::SensorBase
{
public:
    /// `prior`: the robot carrying the sensor. `point`: the point's constant bias. `covariance`: R (3 x 3).
    RelativePointSensor(std::shared_ptr<Prior> prior, std::shared_ptr<PointModel> point, std::optional<Eigen::MatrixXd> covariance)
        : Spacetime::Sensors::SensorBase(std::move(prior), std::move(covariance)), m_point(std::move(point)) {}

    gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
    {
        // The factor between the robot's pose (the placeholder key, which the prior resolves by
        // interpolation, see tutorial 10) and the point: its error is T_robot^-1 p_world minus the
        // measurement. The point's key is a real key, passed through unchanged, so one factor
        // can mix interpolated and real keys. It is the same key at every time: the model has
        // one, made by the first estimate (sensors build their factors after it, in phase 2).
        return std::make_shared<Spacetime::Sensors::RelativePointFactor>(Keys::Pose(), m_point->key(), gtsam::Point3(measurement->value),
                                                                         noiseModel(measurement, 3));
    }

private:
    std::shared_ptr<PointModel> m_point;
};

constexpr double kLength = 0.3;  // [m]
constexpr double kPeriod = 0.05; // time between estimates [s]
constexpr double kEndTime = 4.0; // [s]

/// The (true) point, fixed in the world.
const gtsam::Point3 kPoint(0.05, 0.15, 0.1);

/// The robot's strain at time t: a constant curvature whose direction turns once a second, and whose size breathes.
gtsam::Vector6 strainAt(double t)
{
    const double curvature = 3.0 + 1.5 * std::sin(2 * M_PI * 0.75 * t);
    const double direction = 2 * M_PI * t;
    return (gtsam::Vector6() << 0, curvature * std::cos(direction), curvature * std::sin(direction), 1, 0, 0).finished();
}

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    const gtsam::Pose3 upright(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0));
    Prior::Options prior_options;
    prior_options.base_start_point.pose(upright);
    auto prior = std::make_shared<Prior>(kLength, 6, prior_options);
    prior->state()->lock("pose", 0.0);

    // ---------------------------------------------------------------------------------------
    // The constant: the point's position.
    //
    // `initial` is our first guess of the point (here 3 cm off along each axis), and
    // `initial_covariance` how sure we are of it. There is no random walk: the point does not
    // move, so every measurement, at any time, is of the same variable.
    // ---------------------------------------------------------------------------------------
    PointModel::Options point_options;
    point_options.initial = kPoint + gtsam::Point3(0.03, -0.03, 0.03);
    point_options.initial_covariance = 0.0025 * Eigen::Matrix3d::Identity(); // (5 cm)^2
    auto point = std::make_shared<PointModel>(point_options);

    // The tip's pose, and the point's position relative to it, at every estimate time.
    const Eigen::MatrixXd pose_covariance = (Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal();
    const Eigen::MatrixXd point_covariance = 1e-6 * Eigen::Matrix3d::Identity(); // (1 mm)^2
    auto tip_sensor = std::make_shared<PoseSensor>(prior, pose_covariance);
    auto point_sensor = std::make_shared<RelativePointSensor>(prior, point, point_covariance);
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const gtsam::Pose3 tip = upright * gtsam::Pose3::Expmap(kLength * strainAt(t));
        tip_sensor->addMeasurement(kLength, t, tip.matrix());
        point_sensor->addMeasurement(kLength, t, tip.transformTo(kPoint));
    }

    // The constant is a model of its own: added to the estimator, it adds its one variable at the
    // first estimate. Batch mode (the default) solves the whole run at once, at the end; with
    // covariances, we can read how sure the estimate is. (In a fixed-lag smoother, the variable is
    // never marginalized: it stays in the window for the whole run.)
    Spacetime::EstimatorOptions estimator_options;
    estimator_options.compute_covariance = true;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addModel(point);
    estimator.addSensor(tip_sensor);
    estimator.addSensor(point_sensor);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // The estimate. A constant's query takes no time or arclength: it returns the value itself
    // (a gtsam::Point3 here), and its covariance is the variable's own posterior covariance.
    const auto snapshot = estimator.getSnapshot();
    const gtsam::Point3 estimated = *point->query(snapshot->values);
    const Eigen::MatrixXd covariance = point->covariance(*snapshot->covariance);
    std::cout << "Point: estimated " << estimated.transpose() << ", true " << kPoint.transpose() << std::endl;
    std::cout << "3-sigma bounds [mm]: " << (3e3 * covariance.diagonal().cwiseSqrt()).transpose() << std::endl;
    std::cout << "Position error of the point: " << (estimated - kPoint).norm() * 1e3 << " mm" << std::endl;
    return 0;
}

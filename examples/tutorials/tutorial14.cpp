/**
 * @file tutorial14.cpp
 * @brief Tutorial 14: estimating an unknown with a BiasModel.
 *
 * Tutorial 13's ConstantBias estimated a quantity that never changes. A BiasModel estimates
 * one that changes slowly over time: a sensor's bias, a camera's extrinsic, or, here, the
 * pose of an object in the world. It is a random walk in time: one bias node per estimate, a prior on the first node,
 * and a factor between consecutive nodes saying how far the bias may drift in between
 * (BiasOptions::random_walk_psd). It gets no factors from data on its own: a sensor puts its
 * nodes into the factors it builds.
 *
 * The problem: an object slides back and forth along a line, and we do not know its pose.
 * A sensor on the robot's tip (a camera tracking a marker on the object, say) measures the
 * object's pose relative to the tip, T_tip_object. A pose sensor at the tip tells the
 * estimator where the tip is. Together they place the object in the world, and the batch
 * estimate recovers its whole path. The plot panel shows the estimated pose against time,
 * with its +/- 3 sigma bounds and its ground truth.
 *
 * We write the relative-pose sensor ourselves (as in tutorial 10), from GTSAM's BetweenFactor:
 * its factor is on two keys, the robot's interpolated tip pose and the object's bias node.
 *
 * Usage: tutorial14 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using Keys = Spacetime::ContinuumRobots::WNOA::InterpolatedKeys<gtsam::Pose3>; // the WNOA prior's placeholder keys
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;
using ObjectModel = Spacetime::Biases::BiasModel<gtsam::Pose3>; // a bias that is a pose: the object's, T_world_object
namespace Vis = Spacetime::Visualization;

/// A relative-pose sensor on the robot: each measurement (a 4 x 4 T_robot_object) is the object's pose in the robot's frame at its arclength.
class RelativePoseSensor : public Spacetime::Sensors::SensorBase
{
public:
    /// `prior`: the robot carrying the sensor. `object`: the object's bias model. `covariance`: R (6 x 6, [rot, trans]).
    RelativePoseSensor(std::shared_ptr<Prior> prior, std::shared_ptr<ObjectModel> object, std::optional<Eigen::MatrixXd> covariance)
        : Spacetime::Sensors::SensorBase(std::move(prior), std::move(covariance)), m_object(std::move(object)) {}

    gtsam::NoiseModelFactor::shared_ptr getFactor(const pMeasurementType measurement) const override
    {
        // The object's bias nodes around the measurement's time, each with its weight in the
        // (interpolated) bias there. Our measurements are taken at the estimate times, so each
        // lies on a node: one key, weight 1. A measurement between nodes would have two, and need
        // a factor that interpolates between them (as the built-in GyroSensor's BiasedFactor).
        const ObjectModel::Weights weights = m_object->weights(measurement->time);
        if (weights.size() != 1)
            return nullptr; // drop it
        // GTSAM's between factor, from the robot's pose (the placeholder key, which the prior
        // resolves by interpolation, see tutorial 10) to the object's node: its error is the
        // difference between T_robot^-1 T_object and the measurement. A real key is passed
        // through unchanged, so one factor can mix interpolated and real keys.
        return std::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
            Keys::Pose(), weights.front().first, gtsam::Pose3(measurement->value), noiseModel(measurement, 6));
    }

private:
    std::shared_ptr<ObjectModel> m_object;
};

constexpr double kLength = 0.3;  // [m]
constexpr double kPeriod = 0.05; // time between estimates [s]
constexpr double kEndTime = 4.0; // [s]

/// The (true) object: it slides 8 cm either way along world x, one cycle every kEndTime, turned 30 degrees about world z.
gtsam::Pose3 objectAt(double t)
{
    return gtsam::Pose3(gtsam::Rot3::Rz(M_PI / 6), gtsam::Point3(0.08 * std::sin(2 * M_PI * t / kEndTime), 0.15, 0.1));
}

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
    // The bias model: the object's pose.
    //
    // `initial` is our first guess of the object's pose (here 3 cm and 0.1 rad off), and
    // `initial_covariance` how sure we are of it. `random_walk_psd` says how fast the pose may
    // change: over dt seconds, by N(0, random_walk_psd * dt) in its tangent space ([rot, trans],
    // as GTSAM orders a Pose3's). Our object moves at up to 13 cm/s without turning, so its
    // translation may drift freely and its rotation hardly at all.
    // ---------------------------------------------------------------------------------------
    ObjectModel::Options object_options;
    object_options.initial = objectAt(0) * gtsam::Pose3(gtsam::Rot3::Rz(0.1), gtsam::Point3(0.03, -0.03, 0.03));
    object_options.initial_covariance = (gtsam::Vector6() << 0.01, 0.01, 0.01, 0.0025, 0.0025, 0.0025).finished().asDiagonal(); // (0.1 rad, 5 cm)^2
    object_options.random_walk_psd = (gtsam::Vector6() << 1e-6, 1e-6, 1e-6, 1e-2, 1e-2, 1e-2).finished().asDiagonal();
    auto object = std::make_shared<ObjectModel>(object_options);

    // The tip's pose, and the object's pose relative to it, at every estimate time.
    const Eigen::MatrixXd pose_covariance = (Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal();
    auto tip_sensor = std::make_shared<PoseSensor>(prior, pose_covariance);
    auto object_sensor = std::make_shared<RelativePoseSensor>(prior, object, pose_covariance);
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const gtsam::Pose3 tip = upright * gtsam::Pose3::Expmap(kLength * strainAt(t));
        tip_sensor->addMeasurement(kLength, t, tip.matrix());
        object_sensor->addMeasurement(kLength, t, tip.between(objectAt(t)).matrix());
    }

    // The bias model is a model of its own: added to the estimator, it adds a node per estimate.
    // Batch mode (the default) solves the whole run at once, at the end; with covariances, the
    // plots get their 3-sigma bounds.
    Spacetime::EstimatorOptions estimator_options;
    estimator_options.compute_covariance = true;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addModel(object);
    estimator.addSensor(tip_sensor);
    estimator.addSensor(object_sensor);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime;
    session_options.period = kPeriod;
    Spacetime::Session session(session_options);

    // ---------------------------------------------------------------------------------------
    // The plot panel of the object.
    //
    // Built from named states rather than a robot view, a PlotWidget plots each state's
    // variables against time. A BiasModel's state is its nodes; the panel plots the pose's
    // x, y, z, roll, pitch and yaw, headed "object", with the true pose drawn over them (given
    // as those same components, Visualization::poseComponents). The panel shows with the
    // diagnostics panel (H), which we show at startup.
    // ---------------------------------------------------------------------------------------
    std::vector<std::pair<double, Eigen::VectorXd>> truth;
    for (int k = 0; k * 0.01 <= kEndTime + 1e-9; k++)
    {
        const auto components = Vis::poseComponents(objectAt(k * 0.01));
        truth.emplace_back(k * 0.01, Eigen::Map<const Eigen::VectorXd>(components.data(), components.size()));
    }
    Vis::VisualizerOptions options;
    options.show_diagnostics_label = true;
    const auto build = [&](Vis::Default::Scene &scene)
    {
        using ObjectPlot = Vis::Default::PlotWidget<ObjectModel::NodeType>;
        scene.addVisualizable(std::make_shared<ObjectPlot>(std::vector<ObjectPlot::NamedState>{{"object", object->state(), truth}},
                                                           scene.snapshotSource(estimator)));
    };
    Spacetime::Visualizer visualizer(estimator, options, /*output_path=*/"", build);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    // The object's estimate at every node, against the truth. A bias model's query returns its
    // node values (a BiasNodeValues), interpolated between nodes.
    const auto snapshot = estimator.getSnapshot();
    double squared = 0.0;
    int count = 0;
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const auto estimated = std::dynamic_pointer_cast<ObjectModel::ValuesType>(object->query(t, 0.0, snapshot->values));
        squared += (estimated->bias().translation() - objectAt(t).translation()).squaredNorm();
        count++;
    }
    const double t = kEndTime / 4; // the object at its far end
    const auto estimated = std::dynamic_pointer_cast<ObjectModel::ValuesType>(object->query(t, 0.0, snapshot->values));
    std::cout << "Object at t = " << t << " s: estimated " << estimated->bias().translation().transpose() << ", true "
              << objectAt(t).translation().transpose() << std::endl;
    std::cout << "RMS position error of the object over the run: " << std::sqrt(squared / count) * 1e3 << " mm" << std::endl;
    return 0;
}

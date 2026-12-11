/**
 * @file tutorial8.cpp
 * @brief Tutorial 8: covariance overrides.
 *
 * A prior's covariances need not be the same along the whole robot: PriorOptions::overrides
 * replaces them at chosen nodes (or segments). Here we give a robot a base with higher inertia.
 *
 * In the WNOA prior, Q1 is the power spectral density of the white noise driving the pose's
 * acceleration in time, and Q3 that of the strain's change in time. The smaller they are at a
 * node, the more confident the prior is that the node keeps moving as it was: the node behaves
 * as if it were heavier. We shrink both at the base node (arclength 0).
 *
 * The base here is not clamped: it rests on a compliant mount, so nothing locks its pose, and
 * only the tip is measured. Two robots, side by side, receive the same tip motion: a stock one,
 * whose base is as light as the rest of it, and one with a heavy base. The light base is
 * dragged along by the tip; the heavy base barely moves, so the robot bends instead.
 *
 * Usage: tutorial8 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;
using PoseSensor = Spacetime::Sensors::PoseSensor<Prior::ValuesType>;

constexpr double kLength = 0.3;  // [m]
constexpr double kPeriod = 0.05; // [s]
constexpr double kEndTime = 3.0; // [s]
constexpr double kHeavy = 1e-4;  // how much more confident the heavy base is (Q1 and Q3 scale)

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;
    const gtsam::Rot3 upright = gtsam::Rot3::Ry(-M_PI / 2); // body x (the backbone) along world z

    const auto makeRobot = [&](double x, bool heavy_base)
    {
        Prior::Options options;
        options.base_start_point.pose(gtsam::Pose3(upright, gtsam::Point3(x, 0, 0)));

        // remove_unary: the prior's unary factor pulls a row's base node towards
        // base_start_point. By default every row gets one, which would pin the base in place at
        // every time and hide the effect of its inertia. With remove_unary only the first row's
        // base has it: it says where the robot starts, and from then on the time factors (Q1,
        // Q3) alone govern how the base moves.
        options.remove_unary = true;

        if (heavy_base)
        {
            // Point overrides of the time-axis covariances are keyed by a node's arclength: 0.0
            // is the base node. Every other node keeps the nominal (tuned) Q1 and Q3.
            options.overrides.overrideQ1(0.0, kHeavy * options.Q1);
            options.overrides.overrideQ3(0.0, kHeavy * options.Q3);
        }
        auto prior = std::make_shared<Prior>(kLength, 6, options);
        // The robot starts at rest: lock the base's velocity to zero in the first row only (the
        // last argument, t = 0). A heavy base keeps the velocity it has; without this, its
        // starting velocity would be barely constrained, and it would drift at whatever pace fit.
        prior->state()->lock("velocity", 0.0, gtsam::Vector6::Zero().eval(), 0.0);
        return prior;
    };
    auto stock = makeRobot(-0.15, false);
    auto heavy = makeRobot(0.15, true);

    // The overrides are resolved per node when the prior is built; covarianceProfiles() shows them.
    const auto &Q1 = heavy->covarianceProfiles().Q1;
    std::cout << "Heavy-base robot, diagonal of Q1 per node:" << std::endl;
    for (size_t n = 0; n < Q1.size(); n++)
        std::cout << "  node " << n << " (s = " << heavy->state()->arclengths[n] << "): " << Q1.at(n).diagonal().transpose() << std::endl;

    // The same tip motion for both, relative to each robot's start: 8 cm sideways (world x, across
    // the default view) and back, then the other way.
    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    for (const auto &[prior, x] : {std::pair{stock, -0.15}, std::pair{heavy, 0.15}})
    {
        auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
        for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
        {
            const double t = k * kPeriod;
            const gtsam::Pose3 tip(upright, gtsam::Point3(x + 0.08 * std::sin(2 * M_PI * t / kEndTime), 0, kLength));
            sensor->addMeasurement(kLength, t, tip.matrix());
        }
        estimator.addPrior(prior);
        estimator.addSensor(sensor);
    }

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

    // How far each base moved sideways (from its start) at the widest swing.
    const auto snapshot = estimator.getSnapshot();
    const double t = kEndTime / 4;
    std::cout << "Base displacement at t = " << t << " s: stock " << (stock->query(t, 0.0, *snapshot)->pose().x() + 0.15) * 1e3 << " mm, heavy "
              << (heavy->query(t, 0.0, *snapshot)->pose().x() - 0.15) * 1e3 << " mm" << std::endl;
    return 0;
}

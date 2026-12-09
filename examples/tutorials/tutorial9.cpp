/**
 * @file tutorial9.cpp
 * @brief Tutorial 9: changing a prior's factors.
 *
 * A prior is a model like any other: it adds factors to the graph each estimate. The WNOA prior
 * builds its factors in four hooks, each a virtual function that a derived prior can override:
 *   - unaryFactors(base): on a row's base node, towards PriorOptions::base_start_point (Q0);
 *   - timeFactors(previous, node, n): between a node and the same node one row earlier (Q1, Q3);
 *   - spaceFactors(previous, node, segment): between neighbouring nodes of a row (Q2, Q4);
 *   - nodeFactors(node, previous, n): anything else per new node (none by default; tutorial 12).
 * The prior still sets every node's initial guess itself, so a hook only adds factors, on
 * variables that already exist. Call the base class's hook to keep its factors.
 *
 * Here we model a pre-curved tube (e.g. a shape-set nitinol tube): at rest it is not straight
 * but curved at 3 rad/m. We keep the WNOA space factors and add, on each segment's far node, a
 * soft pull of its strain towards that curvature. Nothing is measured: a stock robot next to it
 * stands straight, while the pre-curved one takes its resting shape.
 *
 * Usage: tutorial9 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>

#include <spacetime>

using Prior = Spacetime::ContinuumRobots::WNOA::Prior<>;

/// A WNOA prior whose resting shape is a constant curvature instead of straight.
class PrecurvedPrior : public Prior
{
public:
    PrecurvedPrior(double length, unsigned nodes, const Options &options, double curvature)
        : Prior(length, nodes, options), m_curvature(curvature) {}

    Factors spaceFactors(const std::shared_ptr<NodeType> &previous, const std::shared_ptr<NodeType> &node, unsigned segment) const override
    {
        Factors factors = Prior::spaceFactors(previous, node, segment); // keep the WNOA space factors
        // The tube's resting strain [rot, trans]: bending about body y, unit stretch along x.
        const gtsam::Vector6 rest = (gtsam::Vector6() << 0, m_curvature, 0, 1, 0, 0).finished();
        // GTSAM's prior factor on the node's strain variable (its real key: a prior's factors are
        // on the graph's variables, not on interpolated placeholders as a sensor's are).
        factors.push_back(std::make_shared<gtsam::PriorFactor<gtsam::Vector6>>(node->strainKey(), rest, gtsam::noiseModel::Isotropic::Sigma(6, 0.05)));
        return factors;
    }

private:
    double m_curvature;
};

constexpr double kLength = 0.3;  // [m]
constexpr double kEndTime = 1.0; // [s]

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;

    const auto optionsAt = [](double x)
    {
        Prior::Options options;
        options.base_start_point.pose(gtsam::Pose3(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(x, 0, 0))); // upright
        return options;
    };
    auto stock = std::make_shared<Prior>(kLength, 6, optionsAt(-0.1));
    auto precurved = std::make_shared<PrecurvedPrior>(kLength, 6, optionsAt(0.1), 3.0);
    for (const auto &prior : {stock, std::static_pointer_cast<Prior>(precurved)})
        prior->state()->lock("pose", 0.0);

    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(stock);
    estimator.addPrior(precurved);

    Spacetime::SessionOptions session_options;
    session_options.end_time = kEndTime; // with no data, the end time must be given
    session_options.period = 0.1;
    Spacetime::Session session(session_options);
    Spacetime::Visualizer visualizer(estimator);
    if (headless)
        session.start(estimator);
    else
        session.start(estimator, visualizer);
    session.join();

    const auto snapshot = estimator.getSnapshot();
    std::cout << "Mid-robot curvature: stock " << stock->query(kEndTime, kLength / 2, *snapshot)->epsilon()(1) << " rad/m, pre-curved "
              << precurved->query(kEndTime, kLength / 2, *snapshot)->epsilon()(1) << " rad/m" << std::endl;
    return 0;
}

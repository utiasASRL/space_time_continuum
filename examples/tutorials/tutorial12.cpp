/**
 * @file tutorial12.cpp
 * @brief Tutorial 12: a node type of your own.
 *
 * Each node of a robot's state holds the variables its prior estimates: for the WNOA prior a
 * pose, a strain and a velocity. A node type derived from the prior's own may add variables,
 * estimated at every node alongside them: a sensor bias, a temperature, a tendon tension...
 * Here each node gets a (dummy) bias, a 6-vector.
 *
 * Three things make a new variable part of the problem:
 *   1. Registering it: the node's constructor calls registerVariable, which gives it a key.
 *   2. An initial guess: the prior calls the node's initializeVariables once per new node,
 *      after setting the WNOA variables' guesses.
 *   3. Factors. The prior knows nothing about the new variable, so it adds none on it. We
 *      add them in a prior derived from the WNOA one, in its nodeFactors hook (tutorial 9):
 *      a prior on the first row's biases and a random walk from each bias to the one an
 *      estimate later. A variable is observable only if its factors determine it: with no
 *      factor at all the solve is singular, and with only a random walk its level is free.
 *      In a real system a sensor would also measure it; here the prior alone determines it.
 *      The biases are then linked only to each other, not to the poses: the batch solve says
 *      it orders such a graph with COLAMD.
 *
 * The interpolation between nodes, and so sensors and queries, only use the WNOA variables
 * (Node::interpolatedKeys): the WNOA prior and its sensors work on this node unchanged.
 *
 * Usage: tutorial12 [--headless]
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>

#include <spacetime>

namespace WNOA = Spacetime::ContinuumRobots::WNOA;

/// A WNOA node with a bias of its own.
struct BiasNode : public WNOA::Node<gtsam::Pose3>
{
    BiasNode(Spacetime::Types::KeyManager &km, double arclength, double time) : WNOA::Node<gtsam::Pose3>(km, arclength, time)
    {
        // 1. Register: the variable's name, its type and its key's symbol ('c'; the WNOA
        //    variables use 'p', 's' and 'v'). The key manager makes the key unique per node.
        bias_key = registerVariable<gtsam::Vector6>(km, "bias", 'c');
    }

    /// 2. The initial guess of the new variable (zero; `current_values` holds the estimate so far, e.g. to start from an earlier node's).
    void initializeVariables(gtsam::Values &new_values, const gtsam::Values &current_values) const override
    {
        (void)current_values;
        new_values.insert(bias_key, gtsam::Vector6::Zero().eval());
    }

    gtsam::Key bias_key;
};

/// 3. The WNOA prior on BiasNode, adding the biases' factors.
class BiasPrior : public WNOA::Prior<BiasNode>
{
public:
    using WNOA::Prior<BiasNode>::Prior;

    /// Called for every new node; `previous` is the node at its arclength one estimate earlier (null in the first row).
    Factors nodeFactors(const std::shared_ptr<BiasNode> &node, const std::shared_ptr<BiasNode> &previous, unsigned n) const override
    {
        Factors factors = WNOA::Prior<BiasNode>::nodeFactors(node, previous, n);
        if (!previous) // the first row: where the biases start (a calibration, say)
            factors.push_back(std::make_shared<gtsam::PriorFactor<gtsam::Vector6>>(node->bias_key, gtsam::Vector6::Constant(0.01),
                                                                                   gtsam::noiseModel::Isotropic::Sigma(6, 1e-3)));
        else // then a slow random walk in time
            factors.push_back(std::make_shared<gtsam::BetweenFactor<gtsam::Vector6>>(previous->bias_key, node->bias_key, gtsam::Vector6::Zero(),
                                                                                     gtsam::noiseModel::Isotropic::Sigma(6, 1e-4)));
        return factors;
    }
};

using PoseSensor = Spacetime::Sensors::PoseSensor<BiasPrior::ValuesType>; // the WNOA values: the sensor is unchanged

int main(int argc, char *argv[])
{
    const bool headless = argc > 1 && std::strcmp(argv[1], "--headless") == 0;
    constexpr double kLength = 0.3, kEndTime = 2.0, kPeriod = 0.1;

    BiasPrior::Options options;
    options.base_start_point.pose(gtsam::Pose3(gtsam::Rot3::Ry(-M_PI / 2), gtsam::Point3(0, 0, 0)));
    auto prior = std::make_shared<BiasPrior>(kLength, 4, options);
    prior->state()->lock("pose", 0.0);

    // The tip, measured as the robot bends.
    auto sensor = std::make_shared<PoseSensor>(prior, Eigen::MatrixXd((Eigen::VectorXd(6) << 1e-4, 1e-4, 1e-4, 1e-6, 1e-6, 1e-6).finished().asDiagonal()));
    for (int k = 0; k * kPeriod <= kEndTime + 1e-9; k++)
    {
        const double t = k * kPeriod;
        const gtsam::Vector6 strain = (gtsam::Vector6() << 0, 3.0 * std::sin(M_PI * t / kEndTime), 0, 1, 0, 0).finished();
        sensor->addMeasurement(kLength, t, (options.base_start_point.pose() * gtsam::Pose3::Expmap(kLength * strain)).matrix());
    }

    Spacetime::EstimatorOptions estimator_options;
    Spacetime::Estimator estimator(estimator_options);
    estimator.addPrior(prior);
    estimator.addSensor(sensor);

    // The visualizer draws the stock priors' robots; a prior on another node type is registered once.
    Spacetime::Visualization::Default::ModelViewRegistry::addRobot<WNOA::Prior<BiasNode>>();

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

    // The biases are estimated with everything else, at every node.
    const auto snapshot = estimator.getSnapshot();
    const auto tip_nodes = prior->state()->snapshotEstimationNodes();
    const auto &last = tip_nodes.back();
    std::cout << "Bias of the last node (s = " << last->arclength << " m, t = " << last->time << " s): "
              << snapshot->values.at<gtsam::Vector6>(last->bias_key).transpose() << std::endl;
    return 0;
}

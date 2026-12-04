#ifndef WNOVSTATE_HPP
#define WNOVSTATE_HPP

#include <memory>
#include <concepts>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtsam/nonlinear/Values.h>

#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/estimator/actuation_models/ActuatorBase.hpp>
#include <spacetime/estimator/continuum_robot_models/ContinuumRobotState.hpp>
#include <spacetime/estimator/types/InterpolatedKeys.hpp>
#include <spacetime/estimator/types/Robot.hpp>
#include <spacetime/estimator/sensor_models/SensorBase.hpp>

namespace Spacetime::ContinuumRobots::WNOV
{
    // Forward declaration: the concrete key layout lives in WNOV/InterpolatedKeys.hpp;
    // NodeValues<Pose> only needs to name it here, not use it, so this avoids a cycle.
    template <typename Pose>
    struct InterpolatedKeys;

    /**
     * @brief Values of a WNOV node: its pose alone. Under the white-noise-on-velocity
     *        prior the pose is a random walk in arclength and time, so no strain or
     *        velocity is part of the state.
     * @tparam Pose The pose Lie group (e.g. gtsam::Pose3).
     */
    template <typename Pose>
    struct NodeValues : public Types::NodeValues
    {
        using Base = Types::NodeValues;
        using TangentVector = typename gtsam::traits<Pose>::TangentVector;
        using PoseType = Pose;
        using InterpolatedKeys = WNOV::InterpolatedKeys<Pose>; ///< This node type's interpolated-key layout.
        /// Tangent dimension (the pose's).
        static constexpr unsigned int dim = gtsam::traits<Pose>::dimension;

        /// Identity pose.
        NodeValues()
        {
            values.resize(1);
            pose(Pose());
        }

        /// Values holding pose `value` (T_ib).
        explicit NodeValues(const Pose &value)
        {
            values.resize(1);
            pose(value);
        }

        /// Copy constructor.
        NodeValues(const NodeValues &other) = default;

        /// Pose T_ib.
        Pose pose() const
        {
            return Pose(values.at(0));
        }

        /// Set the pose T_ib.
        void pose(const Pose &value)
        {
            values[0] = value.matrix();
        }

        /// Random pose (Exp of a random tangent).
        void setRandom() override
        {
            pose(gtsam::traits<Pose>::Expmap(TangentVector::Random()));
        }

        /// Copy from another WNOV::NodeValues; throws std::runtime_error for any other NodeValues type.
        NodeValues &operator=(const Base &other) override
        {
            const auto *typed_other = dynamic_cast<const NodeValues *>(&other);
            if (!typed_other)
                throw std::runtime_error("WNOV::NodeValues::operator= received incompatible node values type.");

            Base::operator=(other);
            return *this;
        }
        /// Copy assignment.
        NodeValues &operator=(const NodeValues &other)
        {
            return static_cast<NodeValues &>(Base::operator=(other));
        }
    };

    /**
     * @brief A WNOV node: a single pose variable at (arclength, time).
     * @tparam Pose The pose Lie group (e.g. gtsam::Pose3).
     */
    template <typename Pose>
    struct Node : public Types::Node
    {
        /// Tangent dimension (the pose's).
        static constexpr unsigned int dim = gtsam::traits<Pose>::dimension;
        using ValuesType = NodeValues<Pose>; ///< This node's values.

        /// Register this node's pose variable ('p') with `km`.
        Node(Types::KeyManager &km, double arclength, double time) : Types::Node(km, arclength, time)
        {
            poseKey_ = this->registerVariable<Pose>(km, "pose", 'p');
        }
        /// Key of the pose variable.
        gtsam::Key poseKey() const { return poseKey_; }

        /// The single (interpolated pose key, this node's pose key) pair (see WNOV::InterpolatedKeys).
        std::vector<std::pair<gtsam::Key, gtsam::Key>> interpolatedKeys() const override
        {
            // InterpolatedKeys is included at the end of this file (see there).
            return {{InterpolatedKeys<Pose>::Pose(), poseKey_}};
        }

        /// This node's values read from `values` (throws if the pose is absent).
        std::shared_ptr<Types::NodeValues> getValuesBase(const gtsam::Values &values) const override
        {
            return std::make_shared<ValuesType>(values.at<Pose>(poseKey_));
        }

        /// Typed counterpart of getValuesBase.
        ValuesType getValues(const gtsam::Values &values) const
        {
            return ValuesType(values.at<Pose>(poseKey_));
        }
        /// Insert `node_values` into `values` at this node's pose key.
        void setValues(gtsam::Values &values, const ValuesType &node_values) const
        {
            this->insert("pose", node_values.pose(), values);
        }

    private:
        gtsam::Key poseKey_;
    };

    /**
     * @brief A node WNOV::Prior and WNOV::Interpolator can build on: a Types::Node with
     *        WNOV's pose variable and WNOV::NodeValues. WNOV::Node<Pose> is one; so is a class derived from
     *        it that registers more variables (see Types::Node::initializeVariables), e.g. for
     *        WNOV::Prior<WNOV::Node<CustomNode>>.
     */
    template <typename N>
    concept NodeType = Types::NodeType<N> &&
                       requires { typename N::ValuesType::PoseType; } &&
                       std::same_as<typename N::ValuesType, NodeValues<typename N::ValuesType::PoseType>> &&
                       std::constructible_from<N, Types::KeyManager &, double, double> &&
                       requires(const N &node, const gtsam::Values &values, gtsam::Values &out, const typename N::ValuesType &node_values) {
                           { N::dim } -> std::convertible_to<unsigned int>;
                           { node.poseKey() } -> std::convertible_to<gtsam::Key>;
                           { node.getValues(values) } -> std::convertible_to<typename N::ValuesType>;
                           node.setValues(out, node_values);
                       };

    /// The pose type of WNOV node type `N` (e.g. gtsam::Pose3 for WNOV::Node<gtsam::Pose3>).
    template <NodeType N>
    using PoseOf = typename N::ValuesType::PoseType;
} // namespace Spacetime::ContinuumRobots::WNOV

// Node::interpolatedKeys needs InterpolatedKeys complete. It includes this file, so it can
// only come after Node is defined; its include guard breaks the cycle.
#include <spacetime/estimator/continuum_robot_models/WNOV/InterpolatedKeys.hpp>

#endif // WNOVSTATE_HPP

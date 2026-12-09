#ifndef RELATIVE_POINT_FACTOR_HPP
#define RELATIVE_POINT_FACTOR_HPP

#include <gtsam/geometry/Point3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>

namespace Spacetime::Sensors
{
    /**
     * @brief A point seen from a pose: the factor between a pose T_wf (a frame, e.g. a robot's
     *        interpolated pose, WNOA::InterpolatedKeys::Pose()) and a point p_w (e.g. a
     *        Biases::ConstantBias<gtsam::Point3>'s key), measuring the point in the frame,
     *        p_f. Its error is T_wf^-1 p_w - p_f (3 x 1, in the frame). A building block for
     *        a sensor of one's own, e.g. a camera with depth tracking a marker.
     */
    class RelativePointFactor : public gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Point3>
    {
    public:
        using Base = gtsam::NoiseModelFactorN<gtsam::Pose3, gtsam::Point3>; ///< gtsam base class.

        /// The factor between the pose at `pose_key` and the point at `point_key`, measured at `measured` (in the pose's frame).
        RelativePointFactor(gtsam::Key pose_key, gtsam::Key point_key, const gtsam::Point3 &measured, const gtsam::SharedNoiseModel &noise_model)
            : Base(noise_model, pose_key, point_key), m_measured(measured) {}

        /// The measured point, in the pose's frame.
        const gtsam::Point3 &measured() const { return m_measured; }

        /// T^-1 p - measured, with its Jacobians in the pose and the point.
        gtsam::Vector evaluateError(const gtsam::Pose3 &pose, const gtsam::Point3 &point, gtsam::OptionalMatrixType H_pose = nullptr,
                                    gtsam::OptionalMatrixType H_point = nullptr) const override
        {
            return pose.transformTo(point, H_pose, H_point) - m_measured;
        }

        /// A copy of this factor.
        gtsam::NonlinearFactor::shared_ptr clone() const override { return std::make_shared<RelativePointFactor>(*this); }

    private:
        gtsam::Point3 m_measured;
    };
} // namespace Spacetime::Sensors

#endif // RELATIVE_POINT_FACTOR_HPP

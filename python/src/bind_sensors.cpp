/**
 * @file bind_sensors.cpp
 * @brief spacetime.sensors: the built-in sensors, for each node values type they support, and
 *        their factors (for Python sensors to reuse).
 */

#include <spacetime/estimator/bias_models/Bias.hpp>
#include <spacetime/estimator/bias_models/ConstantBias.hpp>
#include <spacetime/estimator/sensor_models/AccelerometerSensor.hpp>
#include <spacetime/estimator/sensor_models/StrainSensor.hpp>
#include <spacetime/estimator/sensor_models/GyroSensor.hpp>
#include <spacetime/estimator/sensor_models/IMUSensor.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/estimator/sensor_models/RelativePointFactor.hpp>

#include "common.hpp"

namespace SpacetimePython
{
    namespace
    {
        using Spacetime::Sensors::SensorBase;
        using pPrior = pStateful;

        template <typename ValuesT>
        using PoseSensor = Spacetime::Sensors::PoseSensor<ValuesT>;
        template <typename ValuesT>
        using StrainSensor = Spacetime::Sensors::StrainSensor<ValuesT>;
        template <typename ValuesT>
        using GyroSensor = Spacetime::Sensors::GyroSensor<ValuesT>;
        template <typename PriorT>
        using AccelerometerSensor = Spacetime::Sensors::AccelerometerSensor<PriorT>;
        template <typename PriorT>
        using IMUSensor = Spacetime::Sensors::IMUSensor<PriorT>;
        using Spacetime::Sensors::AccelerometerOptions;
        using Spacetime::Sensors::GyroOptions;
        using Spacetime::Sensors::IMUOptions;
        using Covariance = std::optional<Eigen::MatrixXd>; ///< A sensor's covariance R; None uses each measurement's own.

        /// Binds sensor class SensorT, subclassable in Python, constructed from `CtorArgs...`.
        template <typename SensorT, typename... CtorArgs, typename... Names>
        void bindSensor(py::module_ &m, const char *name, const char *doc, Names... names)
        {
            py::classh<SensorT, PySensor<SensorT>, SensorBase>(m, name, doc).def(py::init<CtorArgs...>(), names...);
        }

        /// Binds a sensor's factor (on its interpolated key), measuring a `Measured`.
        template <typename FactorT, typename Measured>
        void bindFactor(py::module_ &m, const char *name, const char *doc)
        {
            py::class_<FactorT, gtsam::NoiseModelFactor, std::shared_ptr<FactorT>>(m, name, doc)
                .def(py::init<const gtsam::SharedNoiseModel &, const Measured &, const Eigen::MatrixXi &>(), py::arg("noise_model"), py::arg("measured"),
                     py::arg("mask"));
        }

        /// Binds a sensor's biasModel() accessor (None without a bias).
        template <typename Class>
        Class &defBiasModel(Class &cls)
        {
            using SensorT = typename Class::type;
            return cls.def("biasModel", [](const SensorT &self)
                           { return self.biasModel(); }, "The estimated bias (a BiasModel3), or None if it is not estimated.");
        }

        /// Binds AccelerometerSensor<PriorT> and IMUSensor<PriorT> as AccelerometerSensor<suffix> and IMUSensor<suffix>.
        template <typename PriorT>
        void bindAccelerometerAndIMU(py::module_ &m, const std::string &suffix, const std::string &on)
        {
            using Accel = AccelerometerSensor<PriorT>;
            using Imu = IMUSensor<PriorT>;
            auto accel = py::classh<Accel, PySensor<Accel>, SensorBase>(
                             m, ("AccelerometerSensor" + suffix).c_str(),
                             ("A 3-axis accelerometer at a fixed arclength of " + on + ": 3x1 specific-force samples [m/s^2] in its frame, "
                                                                                     "preintegrated between consecutive node rows.").c_str())
                             .def(py::init<std::shared_ptr<PriorT>, double, const AccelerometerOptions &, Covariance>(), py::arg("prior_model"), py::arg("arclength"),
                                  py::arg("options") = AccelerometerOptions(), py::arg("covariance") = py::none())
                             .def("arclength", &Accel::arclength, "The sensor's arclength [m].")
                             .def("options", &Accel::options, "The sensor's AccelerometerOptions.");
            defBiasModel(accel);
            py::classh<Imu, PySensor<Imu>, SensorBase>(
                m, ("IMUSensor" + suffix).c_str(),
                ("A 6-axis IMU at a fixed arclength of " + on + ": a gyroscope and an accelerometer sharing one frame. Measurements are "
                                                               "6x1 [angular velocity; specific force] with a 6x6 covariance (its diagonal 3x3 blocks are used).").c_str())
                .def(py::init<std::shared_ptr<PriorT>, double, const IMUOptions &, Covariance>(), py::arg("prior_model"), py::arg("arclength"), py::arg("options") = IMUOptions(),
                     py::arg("covariance") = py::none())
                .def("arclength", &Imu::arclength, "The sensor's arclength [m].")
                .def("options", &Imu::options, "The sensor's IMUOptions.")
                .def("gyro", &Imu::gyro, "The wrapped gyroscope sensor (e.g. for its biasModel()).")
                .def("accelerometer", &Imu::accelerometer, "The wrapped accelerometer sensor (e.g. for its biasModel()).");
        }

        /// Binds BiasOptions<T>, BiasNodeValues<T> and BiasModel<T> as BiasOptions<suffix>, BiasNodeValues<suffix> and BiasModel<suffix>.
        template <typename T>
        void bindBias(py::module_ &m, const std::string &suffix, const std::string &what, const std::string &tangent)
        {
            using Options = Spacetime::Biases::BiasOptions<T>;
            using Values = Spacetime::Biases::BiasNodeValues<T>;
            using Model = Spacetime::Biases::BiasModel<T>;
            const std::string options_name = "BiasOptions" + suffix, values_name = "BiasNodeValues" + suffix, model_name = "BiasModel" + suffix;
            py::class_<Options>(m, options_name.c_str(), ("A " + what + " bias's prior and random walk (see " + model_name + ").").c_str())
                .def(py::init<>())
                .def_readwrite("initial", &Options::initial, "Prior mean of the first bias node, and the initial guess until one is estimated.")
                .def_readwrite("initial_covariance", &Options::initial_covariance, (tangent + " prior covariance of the first bias node.").c_str())
                .def_readwrite("random_walk_psd", &Options::random_walk_psd,
                               (tangent + " power spectral density Q_c of the random walk: nodes dt apart differ by N(0, Q_c dt).").c_str());

            py::classh<Values, Spacetime::Types::NodeValues>(m, values_name.c_str(), ("A " + what + " bias node's value.").c_str())
                .def(py::init<>())
                .def(py::init<const T &>(), py::arg("bias"))
                .def("bias", py::overload_cast<>(&Values::bias, py::const_), "The bias.");

            py::classh<Model, StatefulModelBase>(
                m, model_name.c_str(),
                ("A slowly varying " + what + " bias, estimated as a random walk in time: one bias node per estimation time. query(time, "
                 "arclength, values) returns its " + values_name + ", interpolated between nodes. A sensor's own bias (biasModel()) is owned "
                 "by the sensor: do not add it to the estimator. One built here is a model of its own: add it with Estimator.addModel, and "
                 "use its node keys (weights) in a sensor's factors.").c_str())
                .def(py::init<const Options &, double>(), py::arg("options") = Options(), py::arg("arclength") = 0.0,
                     ("A bias with `options`' prior and random walk (an " + options_name + "), whose nodes lie at `arclength` (where queries are resolved).").c_str())
                .def("options", &Model::options, ("The model's " + options_name + ".").c_str())
                .def("weights", &Model::weights, py::arg("time"),
                     "The (key, weight) of each bias node in the bias at `time`, interpolated between nodes: one pair (weight 1) on a node or "
                     "past the last one, two between nodes, none before the first node.");
        }

        /// Binds ConstantBiasOptions<T> and ConstantBias<T> as ConstantBiasOptions<suffix> and ConstantBias<suffix>.
        template <typename T>
        void bindConstantBias(py::module_ &m, const std::string &suffix, const std::string &what, const std::string &tangent)
        {
            using Options = Spacetime::Biases::ConstantBiasOptions<T>;
            using Model = Spacetime::Biases::ConstantBias<T>;
            const std::string options_name = "ConstantBiasOptions" + suffix, model_name = "ConstantBias" + suffix;
            py::class_<Options>(m, options_name.c_str(), ("A constant " + what + " bias's prior (see " + model_name + ").").c_str())
                .def(py::init<>())
                .def_readwrite("initial", &Options::initial, "Prior mean of the bias, and its initial guess.")
                .def_readwrite("initial_covariance", &Options::initial_covariance, (tangent + " prior covariance of the bias.").c_str());

            py::classh<Model, StatefulModelBase>(
                m, model_name.c_str(),
                ("A " + what + " bias that does not change (e.g. a sensor's extrinsic, found by calibration): one variable for the "
                 "whole run, with a prior, added by the first estimate. It has no time or arclength: query(values) returns the bias. "
                 "Add it with Estimator.addModel, and use key() in a sensor's factors. A fixed-lag smoother never marginalizes it.").c_str())
                .def(py::init<const Options &>(), py::arg("options") = Options(),
                     ("A constant bias with `options`' prior (a " + options_name + ").").c_str())
                .def("options", &Model::options, ("The model's " + options_name + ".").c_str())
                .def("hasKey", &Model::hasKey, "Whether the variable exists yet (it is added by the first estimate).")
                .def("key", &Model::key, "The bias's key. Raises before the first estimate.")
                .def(
                    "query", [](const Model &self, const gtsam::Values &values) { return self.query(values); }, py::arg("values"),
                    "The bias in `values` (e.g. a snapshot's), or None before the first estimate or if `values` lacks it.")
                .def("covariance", &Model::covariance, py::arg("posterior"),
                     ("The bias's " + tangent + " posterior covariance in `posterior` (e.g. a snapshot's covariance); empty if it lacks it.").c_str());
        }

        void bindBiases(py::module_ &m)
        {
            bindBias<gtsam::Vector3>(m, "3", "3-vector (e.g. a gyroscope's or an accelerometer's)", "3x3");
            bindBias<gtsam::Pose3>(m, "Pose3", "gtsam.Pose3 (e.g. a sensor's extrinsic, or an object's pose)", "6x6 ([rot, trans] tangent)");
            bindConstantBias<gtsam::Vector3>(m, "3", "3-vector (e.g. a point's position)", "3x3");
            bindConstantBias<gtsam::Pose3>(m, "Pose3", "gtsam.Pose3 (e.g. a sensor's extrinsic)", "6x6 ([rot, trans] tangent)");

            using Spacetime::Sensors::RelativePointFactor;
            py::class_<RelativePointFactor, gtsam::NoiseModelFactor, std::shared_ptr<RelativePointFactor>>(
                m, "RelativePointFactor",
                "A point seen from a pose: the factor between a pose T_wf (e.g. wnoa.InterpolatedKeys.Pose()) and a point p_w (e.g. a "
                "ConstantBias3's key), measuring the point in the pose's frame. Its error is T_wf^-1 p_w - measured.")
                .def(py::init<gtsam::Key, gtsam::Key, const gtsam::Point3 &, const gtsam::SharedNoiseModel &>(), py::arg("pose_key"),
                     py::arg("point_key"), py::arg("measured"), py::arg("noise_model"))
                .def("measured", &RelativePointFactor::measured, "The measured point, in the pose's frame.");
        }
    } // namespace

    void bindSensors(py::module_ &m)
    {
        bindBiases(m);

        py::class_<GyroOptions>(m, "GyroOptions", "Parameters of a gyroscope sensor.")
            .def(py::init<>())
            .def_readwrite("offset", &GyroOptions::offset, "T_bs: the gyroscope in the robot's body frame (only its rotation is used); readings are in the sensor frame.")
            .def_readwrite("estimate_bias", &GyroOptions::estimate_bias, "Estimate a gyroscope bias (off by default).")
            .def_readwrite("bias", &GyroOptions::bias, "The bias's BiasOptions3, used with estimate_bias.")
            .def_static("defaultBias", &GyroOptions::defaultBias, "Zero initial bias, 0.01 rad/s prior std, 1e-4 rad/s/sqrt(s) random walk.");

        py::class_<AccelerometerOptions>(m, "AccelerometerOptions", "Parameters of an accelerometer sensor.")
            .def(py::init<>())
            .def_readwrite("offset", &AccelerometerOptions::offset, "T_bs: the accelerometer in the robot's body frame at its arclength.")
            .def_readwrite("use_slerp", &AccelerometerOptions::use_slerp, "Rotate each sample by SLERP between the interval's node rotations, instead of holding the first's.")
            .def_readwrite("gravity", &AccelerometerOptions::gravity, "Gravity in the inertial frame [m/s^2]; the accelerometer reads specific force.")
            .def_readwrite("estimate_bias", &AccelerometerOptions::estimate_bias, "Estimate an accelerometer bias (on by default).")
            .def_readwrite("bias", &AccelerometerOptions::bias, "The bias's BiasOptions3, used with estimate_bias.")
            .def_static("defaultBias", &AccelerometerOptions::defaultBias, "Zero initial bias, 0.1 m/s^2 prior std, 1e-3 m/s^2/sqrt(s) random walk.");

        py::class_<IMUOptions>(m, "IMUOptions", "Parameters of an IMU sensor: a gyroscope and an accelerometer sharing one frame.")
            .def(py::init<>())
            .def_readwrite("offset", &IMUOptions::offset, "T_bs: the IMU in the robot's body frame at its arclength (replaces gyro.offset and accelerometer.offset).")
            .def_readwrite("gyro", &IMUOptions::gyro, "The gyroscope's GyroOptions (estimates a bias by default).")
            .def_readwrite("accelerometer", &IMUOptions::accelerometer, "The accelerometer's AccelerometerOptions (estimates a bias by default).");

        bindSensor<PoseSensor<WnoaValues>, pPrior, Covariance>(m, "PoseSensorWNOA", "A 6-DoF pose sensor (T_ib) on a WNOA robot.", py::arg("prior_model"), py::arg("covariance") = py::none());
        bindSensor<PoseSensor<WnovValues>, pPrior, Covariance>(m, "PoseSensorWNOV", "A 6-DoF pose sensor (T_ib) on a WNOV robot.", py::arg("prior_model"), py::arg("covariance") = py::none());
        bindSensor<PoseSensor<QuasiStaticValues>, pPrior, Covariance>(m, "PoseSensorQuasiStatic", "A 6-DoF pose sensor (T_ib) on a quasi-static robot.", py::arg("prior_model"), py::arg("covariance") = py::none());
        bindSensor<PoseSensor<EndEffectorNodeValues>, pPrior, Covariance>(m, "PoseSensorEndEffector", "A 6-DoF pose sensor (T_ib) on an end effector.", py::arg("prior_model"), py::arg("covariance") = py::none());
        bindSensor<StrainSensor<WnoaValues>, pPrior, Covariance>(m, "StrainSensorWNOA", "A strain sensor (e.g. FBGs) on a WNOA robot.", py::arg("prior_model"), py::arg("covariance") = py::none());
        bindSensor<StrainSensor<QuasiStaticValues>, pPrior, Covariance>(m, "StrainSensorQuasiStatic", "A strain sensor (e.g. FBGs) on a quasi-static robot.", py::arg("prior_model"), py::arg("covariance") = py::none());
        {
            auto wnoa = py::classh<GyroSensor<WnoaValues>, PySensor<GyroSensor<WnoaValues>>, SensorBase>(m, "GyroSensorWNOA", "An angular velocity sensor on a WNOA robot.")
                            .def(py::init<pPrior, const GyroOptions &, Covariance>(), py::arg("prior_model"), py::arg("options") = GyroOptions(), py::arg("covariance") = py::none())
                            .def("options", &GyroSensor<WnoaValues>::options, "The sensor's GyroOptions.");
            defBiasModel(wnoa);
            auto ee = py::classh<GyroSensor<EndEffectorNodeValues>, PySensor<GyroSensor<EndEffectorNodeValues>>, SensorBase>(m, "GyroSensorEndEffector",
                                                                                                                             "An angular velocity sensor on an end effector.")
                          .def(py::init<pPrior, const GyroOptions &, Covariance>(), py::arg("prior_model"), py::arg("options") = GyroOptions(), py::arg("covariance") = py::none())
                          .def("options", &GyroSensor<EndEffectorNodeValues>::options, "The sensor's GyroOptions.");
            defBiasModel(ee);
        }
        bindAccelerometerAndIMU<WnoaPrior>(m, "WNOA", "a WNOA robot");
        bindAccelerometerAndIMU<EndEffectorPrior>(m, "EndEffector", "an end effector");

        // The factors, on the interpolated keys (shared by WNOA, WNOV and end effectors for the pose).
        bindFactor<PoseSensor<WnoaValues>::Factor, Pose>(m, "PoseFactor", "The masked error Log(T^-1 T_meas) on the interpolated pose; `measured` is T_ib, `mask` 6 x 1 (0 ignores a component).");
        bindFactor<StrainSensor<WnoaValues>::Factor, Vector6>(m, "StrainFactor", "The masked error epsilon - epsilon_meas on a WNOA interpolated strain ([rot, trans]); `mask` 6 x 1.");
        py::class_<GyroSensor<WnoaValues>::Factor, gtsam::NoiseModelFactor, std::shared_ptr<GyroSensor<WnoaValues>::Factor>>(
            m, "GyroFactor", "The masked error w_meas - R_bs^T varpi[:3] on a WNOA interpolated velocity; `measured` is the sensor-frame angular velocity [rad/s], `mask` 3 x 1.")
            .def(py::init<const gtsam::SharedNoiseModel &, const Eigen::Vector3d &, const Eigen::MatrixXi &, const gtsam::Rot3 &>(), py::arg("noise_model"),
                 py::arg("measured"), py::arg("mask"), py::arg("R_bs") = gtsam::Rot3());
        py::class_<GyroSensor<WnoaValues>::BiasedFactor, gtsam::NoiseModelFactor, std::shared_ptr<GyroSensor<WnoaValues>::BiasedFactor>>(
            m, "GyroBiasedFactor",
            "The masked error w_meas - R_bs^T varpi[:3] - sum_i w_i b_i on a WNOA interpolated velocity and the bias keys of `bias_weights`, a list of "
            "(key, weight) pairs (each bias a 3-vector).")
            .def(py::init<const gtsam::SharedNoiseModel &, const Eigen::Vector3d &, const Eigen::MatrixXi &, const GyroSensor<WnoaValues>::BiasWeights &,
                          const gtsam::Rot3 &>(),
                 py::arg("noise_model"), py::arg("measured"), py::arg("mask"), py::arg("bias_weights"), py::arg("R_bs") = gtsam::Rot3());

        // The factories: the sensor class for the prior (its node values), one overload per prior.
        constexpr const char *unsupported = "no built-in sensor for this prior (write a Python SensorBase subclass instead).";
        defPriorFactory<SensorBase>(
            m, "PoseSensor", PriorList<WnoaPrior, WnovPrior, QuasiStaticPrior, EndEffectorPrior>{}, FactoryArgs<const Covariance &>{},
            []<typename P>(const std::shared_ptr<P> &prior, const Covariance &covariance)
            { return std::make_shared<PoseSensor<typename P::ValuesType>>(prior, covariance); },
            "A pose sensor (6x6 covariance R in GTSAM [rot, trans] order weighting every measurement, or None for each measurement's own) on the robot (WNOA, WNOV, quasi-static) or end effector of `prior_model`; TypeError for another prior.",
            unsupported, py::arg("prior_model"), py::arg("covariance") = py::none());
        defPriorFactory<SensorBase>(
            m, "StrainSensor", PriorList<WnoaPrior, QuasiStaticPrior>{}, FactoryArgs<const Covariance &>{},
            []<typename P>(const std::shared_ptr<P> &prior, const Covariance &covariance)
            { return std::make_shared<StrainSensor<typename P::ValuesType>>(prior, covariance); },
            "A strain sensor (6x6 covariance R weighting every measurement, or None for each measurement's own) on the WNOA or quasi-static robot of `prior_model`; TypeError for another prior.",
            unsupported, py::arg("prior_model"), py::arg("covariance") = py::none());
        defPriorFactory<SensorBase>(
            m, "GyroSensor", PriorList<WnoaPrior, EndEffectorPrior>{}, FactoryArgs<const GyroOptions &, const Covariance &>{},
            []<typename P>(const std::shared_ptr<P> &prior, const GyroOptions &options, const Covariance &covariance)
            { return std::make_shared<GyroSensor<typename P::ValuesType>>(prior, options, covariance); },
            "An angular velocity sensor (3x1 measurements [rad/s], sensor frame; 3x3 covariance R, or None for each measurement's own) on the WNOA robot or end effector of `prior_model`, estimating a bias "
            "if options.estimate_bias; TypeError for another prior.",
            unsupported, py::arg("prior_model"), py::arg("options") = GyroOptions(), py::arg("covariance") = py::none());
        defPriorFactory<SensorBase>(
            m, "AccelerometerSensor", PriorList<WnoaPrior, EndEffectorPrior>{}, FactoryArgs<double, const AccelerometerOptions &, const Covariance &>{},
            []<typename P>(const std::shared_ptr<P> &prior, double arclength, const AccelerometerOptions &options, const Covariance &covariance)
            { return std::make_shared<AccelerometerSensor<P>>(prior, arclength, options, covariance); },
            "An accelerometer (3x1 specific-force samples [m/s^2], sensor frame; 3x3 covariance R, or None for each sample's own) at `arclength` on the WNOA robot or end effector of `prior_model`; "
            "TypeError for another prior, ValueError for an arclength outside the robot.",
            unsupported, py::arg("prior_model"), py::arg("arclength"), py::arg("options") = AccelerometerOptions(), py::arg("covariance") = py::none());
        defPriorFactory<SensorBase>(
            m, "IMUSensor", PriorList<WnoaPrior, EndEffectorPrior>{}, FactoryArgs<double, const IMUOptions &, const Covariance &>{},
            []<typename P>(const std::shared_ptr<P> &prior, double arclength, const IMUOptions &options, const Covariance &covariance)
            { return std::make_shared<IMUSensor<P>>(prior, arclength, options, covariance); },
            "An IMU (6x1 [angular velocity; specific force] measurements, sensor frame; 6x6 covariance R, or None for each measurement's own) at `arclength` on the WNOA robot or end effector of "
            "`prior_model`, wrapping a gyroscope and an accelerometer (both estimating a bias by default); TypeError for another prior, "
            "ValueError for an arclength outside the robot.",
            unsupported, py::arg("prior_model"), py::arg("arclength"), py::arg("options") = IMUOptions(), py::arg("covariance") = py::none());
    }
} // namespace SpacetimePython

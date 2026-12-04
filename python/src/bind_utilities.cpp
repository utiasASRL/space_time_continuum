/**
 * @file bind_utilities.cpp
 * @brief spacetime.utilities: configuration loading (the JSON configs of the offline demo),
 *        the window history and the ground-truth prediction export.
 */

#include <spacetime/estimator/utilities/ConfigLoader.hpp>
#include <spacetime/estimator/utilities/GroundTruthExport.hpp>
#include <spacetime/estimator/utilities/WindowHistory.hpp>

#include "common.hpp"

namespace SpacetimePython
{
    void bindUtilities(py::module_ &m)
    {
        using Spacetime::Utilities::ConfigLoader;
        using Spacetime::Utilities::Extraction;
        using Spacetime::Utilities::WindowHistory;
        using SensorList = std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>>;

        py::enum_<Extraction>(m, "Extraction", "Which estimate is exported once a run ends (config key \"estimator.extraction\").")
            .value("Final", Extraction::Final, "The last window only (\"final\").")
            .value("Back", Extraction::Back, "Every row as last estimated before leaving the window (\"back\").");
        m.def("parseExtraction", &Spacetime::Utilities::parseExtraction, py::arg("name"), "Parses \"final\" or \"back\"; raises ValueError otherwise.");

        py::class_<ConfigLoader>(m, "ConfigLoader", "Loads estimator, prior, lock and data settings from JSON configuration files.")
            .def(py::init<>())
            .def("loadConfig", &ConfigLoader::loadConfig, py::arg("filename"), "Merges a JSON file's top-level sections into the configuration; False if it cannot be parsed. "
                 "Raises RuntimeError if a top-level section is already loaded.")
            .def("loadEstimatorOptions", &ConfigLoader::loadEstimatorOptions,
                 "EstimatorOptions from the \"estimator\" section (missing entries keep the defaults); raises ValueError on an unknown "
                 "smoother or lm_params.orderingType.")
            .def("loadExtraction", &ConfigLoader::loadExtraction, "Extraction from \"estimator.extraction\" (default Final); raises ValueError on another value.")
            .def("loadVisualizerOptions", &ConfigLoader::loadVisualizerOptions,
                 "visualizer.VisualizerOptions from the \"visualizer\" section: \"cameras\" ({position, look_at, up}), \"robot.radius\" and \"robot.spatial_interpolation_points\".")
            .def("loadGroundPlaneOptions", &ConfigLoader::loadGroundPlaneOptions,
                 "visualizer.GroundPlaneOptions from \"visualizer.ground_plane\" ({normal, position, size}), or None if there is none; "
                 "raises ValueError on a malformed entry.")
            .def("loadPriorType", &ConfigLoader::loadPriorType,
                 "\"prior.type\": \"wnoa\", \"wnov\" or \"wnoa_quasi_static\" (\"wnoa\", with a warning, if missing); raises ValueError on another.")
            .def("loadPriorTimePeriod", &ConfigLoader::loadPriorTimePeriod, py::arg("fallback") = 0.1,
                 "The node spacing in time, \"prior.time_period\" [s]; `fallback` if it is missing.")
            .def("loadWNOAPriorOptions", &ConfigLoader::loadWNOAPriorOptions<Pose>,
                 "wnoa.PriorOptions from \"prior.wnoa\": \"weights\" (diagonals Q0 (18) and Q1..Q4, a missing Q4 taking the config's Q3 if given, scaled by "
                 "an optional prior_factor), \"initial_condition\" (base_start_point's T0, a row-major 4x4, epsilon0 and varpi0), "
                 "\"overrides\" (per Q, entries {\"arclength\", \"diagonal\"} scaled by weights.prior_factor, or {\"arclength\", "
                 "\"scale\"}), \"factor_type\", \"fixed_noise_model\", \"cache_noise_model\" and \"remove_unary\". Missing entries "
                 "keep the defaults (the tuned covariances). Raises ValueError on a malformed entry or an unknown factor_type.")
            .def("loadWNOVPriorOptions", &ConfigLoader::loadWNOVPriorOptions<Pose>,
                 "wnov.PriorOptions from \"prior.wnov\": \"weights\" (diagonals Q0..Q2, scaled by an optional prior_factor), "
                 "\"initial_condition\" (T0, a row-major 4x4, and epsilon0), \"overrides\" (Q1, Q2; format as loadWNOAPriorOptions), "
                 "\"fixed_noise_model\", \"cache_noise_model\" and \"remove_unary\". Missing entries keep the defaults. Raises "
                 "ValueError on a malformed entry.")
            .def("loadWNOAQuasiStaticPriorOptions", &ConfigLoader::loadWNOAQuasiStaticPriorOptions<Pose>,
                 "wnoa_quasi_static.PriorOptions from the arclength part of \"prior.wnoa\" (see loadWNOAPriorOptions): Q0's [pose, "
                 "strain] block, Q2, T0 and epsilon0, the Q2 overrides, \"fixed_noise_model\" and \"cache_noise_model\". Missing "
                 "entries keep the defaults. Raises ValueError on a malformed entry.")
            .def("loadLocks", &ConfigLoader::loadLocks<WnoaNode>, py::arg("state"),
                 "Applies the locks of \"demo_data.locks\" to `state` (see ContinuumRobotState.lock); raises ValueError on a malformed "
                 "entry or a variable the node type lacks.")
            .def("loadLocks", &ConfigLoader::loadLocks<WnovNode>, py::arg("state"))
            .def("loadLocks", &ConfigLoader::loadLocks<QuasiStaticNode>, py::arg("state"))
            .def(
                "loadDemoTimeWindow",
                [](const ConfigLoader &self, double start_time, double end_time)
                {
                    self.loadDemoTimeWindow(start_time, end_time);
                    return py::make_tuple(start_time, end_time);
                },
                py::arg("start_time") = 0.0, py::arg("end_time") = -1.0, "(start_time, end_time) from \"demo_data\", defaulting to the arguments.")
            .def(
                "loadDemoMetadata",
                [](const ConfigLoader &self)
                {
                    double length = 0.0;
                    unsigned int nodes = 0;
                    self.loadDemoMetadata(length, nodes);
                    return py::make_tuple(length, nodes);
                },
                "(length [m], number of nodes) of the demo robot (\"demo_data.robot_length\", \"robot_N\"), to build its state and prior before loadDemoData.")
            .def(
                "loadDemoData",
                [](const ConfigLoader &self, const pStateful &prior)
                {
                    SensorList sensors, ground_truth;
                    if (auto wnoa = std::dynamic_pointer_cast<WnoaPrior>(prior))
                        self.loadDemoData(sensors, ground_truth, wnoa);
                    else if (auto wnov = std::dynamic_pointer_cast<WnovPrior>(prior))
                        self.loadDemoData(sensors, ground_truth, wnov);
                    else if (auto quasi_static = std::dynamic_pointer_cast<QuasiStaticPrior>(prior))
                        self.loadDemoData(sensors, ground_truth, quasi_static);
                    else
                        throw py::type_error("loadDemoData: the prior must be a wnoa.Prior, a wnov.Prior or a wnoa_quasi_static.Prior.");
                    return py::make_tuple(sensors, ground_truth);
                },
                py::arg("prior"),
                "(sensors, ground-truth sensors) built from the CSV files of \"demo_data\", on `prior`, with their measurements queued. "
                "Sensors the node type cannot support (e.g. a gyroscope under WNOV) are skipped with a warning.");

        py::class_<WindowHistory>(m, "WindowHistory",
                                  "The estimate of each row at the last estimate() it was part of, and the posterior covariance recorded with it "
                                  "(Python exposes only the posterior, for exportGroundTruthPredictions).")
            .def(py::init<>())
            .def("record", &WindowHistory::record, py::arg("estimator"), "Stores the estimator's current window: call after each estimate() (and finalize()).")
            .def("posteriorAt", &WindowHistory::posteriorAt, py::arg("time"), py::return_value_policy::reference_internal,
                 "The posterior recorded with the latest row at or before `time` (the one to query between it and the next row); "
                 "None before the first row or if that estimate had no covariance.");

        const auto exportPredictions = [](const pStateful &prior, const gtsam::Values &values,
                                          const Spacetime::PosteriorCovariance *posterior, const SensorList &ground_truth, const std::string &logs_dir)
        {
            if (auto wnoa = std::dynamic_pointer_cast<WnoaPrior>(prior))
                return Spacetime::Utilities::exportGroundTruthPredictions(*wnoa, values, posterior, ground_truth, logs_dir);
            if (auto wnov = std::dynamic_pointer_cast<WnovPrior>(prior))
                return Spacetime::Utilities::exportGroundTruthPredictions(*wnov, values, posterior, ground_truth, logs_dir);
            if (auto quasi_static = std::dynamic_pointer_cast<QuasiStaticPrior>(prior))
                return Spacetime::Utilities::exportGroundTruthPredictions(*quasi_static, values, posterior, ground_truth, logs_dir);
            throw py::type_error("exportGroundTruthPredictions: the prior must be a wnoa.Prior, a wnov.Prior or a wnoa_quasi_static.Prior.");
        };
        m.def("exportGroundTruthPredictions", exportPredictions, py::arg("prior"), py::arg("values"), py::arg("posterior"), py::arg("ground_truth_sensors"),
              py::arg("logs_dir"),
              "Writes the predictions at the ground-truth sensors' queued (time, arclength) samples (not drained) to logs_dir/error_pred.txt "
              "and error_pred_cov.txt (logs_dir is created if missing); returns how many. `posterior` may be None. "
              "Raises RuntimeError if the files cannot be opened.");
    }
} // namespace SpacetimePython

/**
 * @file bind_interface.cpp
 * @brief spacetime.interface: the standalone session that runs an estimator over recorded (or
 *        synthetic) measurements, and the snapshot history.
 */

#include <functional>
#include <memory>
#include <optional>

#include <spacetime/interface/InterfaceConcept.hpp>
#include <spacetime/interface/Interfaces.hpp>
#include <spacetime/interface/SnapshotHistory.hpp>
#include <spacetime/interface/ViewerBase.hpp>

#include "common.hpp"
#include "session.hpp"

namespace SpacetimePython
{
    namespace
    {
        using Spacetime::Interface::ViewerBase;

        /// Lets a Python class be a ViewerBase (e.g. a custom window, or a test's fake): every hook takes the GIL.
        struct PyViewer : ViewerBase, py::trampoline_self_life_support
        {
            void open(Spacetime::Estimator &estimator, ClosedCallback on_closed) override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE_PURE(void, ViewerBase, open, estimator, std::move(on_closed));
            }
            void setRunInfo(const Spacetime::Interface::RunInfo &run) override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE(void, ViewerBase, setRunInfo, run);
            }
            bool isOnline() const override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE_PURE(bool, ViewerBase, isOnline);
            }
            void beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source) override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE_PURE(void, ViewerBase, beginPlayback, start_time, end_time, std::move(live_time_source));
            }
            int run() override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE_PURE(int, ViewerBase, run);
            }
            void requestClose() override
            {
                py::gil_scoped_acquire gil;
                PYBIND11_OVERRIDE_PURE(void, ViewerBase, requestClose);
            }
        };

        using Session = PySession<Spacetime::Interface::INTERFACE_STANDALONE>;
    } // namespace

    void bindInterface(py::module_ &m)
    {
        using Spacetime::Interface::SessionOptions;

        py::class_<SessionOptions>(m, "SessionOptions", "What every interface's Session is constructed with.")
            .def(py::init<>())
            // `clock` is optional: pybind11's std::function caster refuses a None default.
            .def(py::init([](double start_time, double end_time, double period, bool real_time, std::optional<std::function<double()>> clock)
                          { return SessionOptions{start_time, end_time, period, real_time, clock ? std::move(*clock) : std::function<double()>{}}; }),
                 py::kw_only(), py::arg("start_time") = 0.0, py::arg("end_time") = -1.0, py::arg("period") = 1.0 / 30.0,
                 py::arg("real_time") = false, py::arg("clock") = py::none(),
                 "Every option by keyword, e.g. SessionOptions(end_time=10.0, period=0.05, clock=sim.time).")
            .def_readwrite("start_time", &SessionOptions::start_time, "Time of the first estimate [s].")
            .def_readonly_static("UNTIL_STOPPED", &SessionOptions::UNTIL_STOPPED,
                                 "An end_time that never comes (infinity): estimate until the session is stopped (requestStop(), or "
                                 "closing its viewer), e.g. while another thread feeds live measurements.")
            .def_readwrite("end_time", &SessionOptions::end_time,
                           "Time to stop estimating at [s]. Negative: until the data ends (unbounded for live data). UNTIL_STOPPED: until stopped.")
            .def_readwrite("real_time", &SessionOptions::real_time,
                           "Paced by the wall clock, or as fast as possible (deterministic). The one place a run's mode is set: the "
                           "session's viewer follows it, playing back live in real time and replaying the finished run otherwise.")
            .def_readwrite("period", &SessionOptions::period, "Between estimates, and so between node rows [s].")
            .def_readwrite("clock", &SessionOptions::clock,
                           "An external clock to follow, e.g. a simulator's time: a callable returning the current time [s], or None "
                           "(the default: real_time decides). When set, the session estimates as it passes each period and waits while "
                           "it stands still, so a paused simulator pauses estimation. The run is live, as in real time (the viewer plays "
                           "back live; batch estimators are rejected), and real_time is ignored. Called from the session's threads, so it "
                           "should be cheap. Default interface only: a ROS2 session follows /clock, and raises ValueError.");

        using Spacetime::Interface::RunInfo;
        py::class_<RunInfo>(m, "RunInfo",
                            "What a session tells its viewer about the run before opening it (ViewerBase.setRunInfo), derived from "
                            "the session's options and the estimator, so nothing here is set on the viewer by hand.")
            .def(py::init<>())
            .def(py::init([](double period, bool real_time, double estimator_window)
                          { return RunInfo{period, real_time, estimator_window}; }),
                 py::arg("period") = -1.0, py::arg("real_time") = false, py::arg("estimator_window") = -1.0)
            .def_readwrite("period", &RunInfo::period,
                           "Time between estimates [s] (SessionOptions.period): offline, the viewer steps between ticks and records one "
                           "video frame per tick. <= 0: unknown.")
            .def_readwrite("real_time", &RunInfo::real_time,
                           "Whether the session runs in real time (SessionOptions.real_time; always for ROS2): live playback, else a replay.")
            .def_readwrite("estimator_window", &RunInfo::estimator_window,
                           "A sliding-window estimator's lag [s]: the viewer's display delay is clamped to it. <= 0: unknown or batch.");

        py::classh<ViewerBase, PyViewer>(m, "ViewerBase",
                                     "Shows an estimator's results while or after a session runs it: Session.start(estimator, viewer) opens "
                                     "it, and Session.join() shows it until it is closed (see visualizer.Visualizer). Subclass it to write "
                                     "your own; the session calls every method from the thread calling start() and join().")
            .def(py::init<>())
            .def("open", &ViewerBase::open, py::arg("estimator"), py::arg("on_closed"),
                 "Sets up to show `estimator`, before estimation starts. Call `on_closed()` once closed, for whatever reason: the session then stops.")
            .def("setRunInfo", &ViewerBase::setRunInfo, py::arg("run"),
                 "Called by Session.start just before open() with what the session runs (a RunInfo: its period, whether it runs in "
                 "real time, and the estimator's window). The session is the one place these are declared: a viewer plays back live "
                 "in real time, and replays the finished run otherwise. Ignored by default.")
            .def("isOnline", &ViewerBase::isOnline, "Whether playback follows the live estimate (True) or replays it once estimation has ended (False).")
            .def("beginPlayback", &ViewerBase::beginPlayback, py::arg("start_time"), py::arg("end_time"), py::arg("live_time_source") = nullptr,
                 "What to play: [start_time, end_time] [s]; online, `live_time_source()` is the current estimation time.")
            .def("run", &ViewerBase::run, py::call_guard<py::gil_scoped_release>(),
                 "Shows the results until closed; returns an exit code. Returns at once if requestClose() came first.")
            .def("requestClose", &ViewerBase::requestClose, py::call_guard<py::gil_scoped_release>(),
                 "Asks the viewer to close as soon as possible; safe from any thread.");

        py::class_<Session> session(m, "Session",
                                    "Runs an estimator, given to start(), on its own estimator and dataloader threads, delivering the "
                                    "measurements loaded into its queues as if live: as fast as possible, waiting for every dataloader, or in real "
                                    "time. Optionally shows it in a viewer: session.start(estimator, visualizer); session.join(). Dropping the "
                                    "session stops and joins it.");
        session.def(py::init<const SessionOptions &>(), py::arg("options") = SessionOptions())
            .def(
                "setTickCallback", [](Session &self, std::function<void(double)> callback) { self->setTickCallback(std::move(callback)); },
                py::arg("callback"), "Calls `callback(time)` on the estimator thread after every estimate.");
        bindSessionRun(session,
                       "Starts estimating with `estimator` (kept alive by the session): replays what is loaded into its measurement queues "
                       "on a dataloader thread, and starts the estimator thread. Raises ValueError for invalid options (e.g. a non-positive "
                       "period, or a batch-mode estimator in real time), RuntimeError if already started.");

        using Spacetime::Interface::SnapshotHistory;
        py::classh<SnapshotHistory>(m, "SnapshotHistory",
                                     "Estimator snapshots by time, e.g. recorded from a session's tick callback, to look up the estimate as "
                                     "of any past time. Thread-safe; keeps every snapshot recorded.")
            .def(py::init<>())
            .def(
                "record", [](SnapshotHistory &self, std::shared_ptr<Spacetime::EstimatorSnapshot> snapshot) { self.record(snapshot); },
                py::arg("snapshot"), "Appends `snapshot` (None is ignored); record in non-decreasing time order (not checked).")
            .def(
                "at", [](const SnapshotHistory &self, double time) { return std::const_pointer_cast<Spacetime::EstimatorSnapshot>(self.at(time)); },
                py::arg("time"), "The latest snapshot stamped at or before `time`, or None.")
            .def(
                "latest", [](const SnapshotHistory &self) { return std::const_pointer_cast<Spacetime::EstimatorSnapshot>(self.latest()); },
                "The most recently recorded snapshot, or None.")
            .def("size", &SnapshotHistory::size, "The number of recorded snapshots.");
    }
} // namespace SpacetimePython

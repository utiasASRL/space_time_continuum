/**
 * @file bind_visualizer.cpp
 * @brief spacetime.visualizer.Visualizer: the visualizer window, a ViewerBase a session runs
 *        (session.start(estimator, visualizer); session.join()). Python registers the robots'
 *        priors, joints and end effectors to draw (see scene_spec.hpp); their views are built in
 *        C++ (as in examples/JointDemo.hpp) once the window exists, on its GUI thread (see
 *        VisualizerHost). The options are bound with the renderer (bind_renderer.cpp).
 */

#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <utility>


#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/interface/ViewerBase.hpp>
#include <spacetime/visualizer/default/Visualizer.hpp>
#include <spacetime/visualizer/default/VisualizerHost.hpp>

#include "common.hpp"
#include "scene_spec.hpp"

namespace SpacetimePython
{
    namespace
    {
        /**
         * The visualizer window of a set of robots (see SceneSpec), replaying the estimator's
         * snapshots. A ViewerBase: a session opens it (start(estimator, visualizer)) and runs it
         * (join()), through a VisualizerHost.
         */
        class Visualizer : public Spacetime::Interface::ViewerBase
        {
        public:
            Visualizer(Vis::VisualizerOptions options, std::string output_path, Vis::Default::HostMode mode, Vis::Default::WindowMode window,
                       Spacetime::Estimator *estimator = nullptr)
                : m_options(std::move(options)), m_output_path(std::move(output_path)), m_mode(mode), m_window(window), m_spec("Visualizer", m_options),
                  mp_estimator(estimator) {}

            ~Visualizer() override
            {
                if (!m_host)
                    return;
                py::gil_scoped_release release;
                m_host.reset(); // closes the window and, in WorkerThread mode, joins its thread
            }

            /// ViewerBase: builds the window on its GUI thread (see VisualizerHost::open). Called by Session.start, without the GIL.
            void open(Spacetime::Estimator &estimator, ClosedCallback on_closed) override
            {
                requireNotStarted();
                if (mp_estimator && mp_estimator != &estimator)
                    throw py::value_error("Visualizer: opened on another estimator than the one it was built from.");
                m_spec.lock();
                m_options = Vis::Default::withEstimatorWindow(std::move(m_options), estimator);
                auto build = [this, &estimator](Vis::Default::Visualizer &vis)
                {
                    m_spec.buildViews(vis, estimator, mp_estimator != nullptr);
                    if (m_mode == Vis::Default::HostMode::CallingThread)
                        watchForInterrupts(vis);
                };
                m_host = std::make_unique<Vis::Default::VisualizerHost>(m_options, m_output_path, build, m_mode, 10, m_window);
                m_host->open(std::move(on_closed));
            }

            /// ViewerBase: the session's period, if options.estimation_period is unset.
            void setEstimationPeriod(double period) override
            {
                if (!m_host && !(m_options.estimation_period > 0.0))
                    m_options.estimation_period = period;
            }

            bool isOnline() const override { return m_options.online; }

            void beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source) override
            {
                requireStarted();
                if (m_options.online && !live_time_source)
                    throw py::value_error("Visualizer.beginPlayback: online mode needs a live_time_source (e.g. a session's now).");
                m_host->beginPlayback(start_time, end_time, std::move(live_time_source));
            }

            /// ViewerBase: shows the window until it is closed (see VisualizerHost::run). Called by Session.join, without the GIL.
            int run() override
            {
                requireStarted();
                const int code = m_host->run();
                if (m_interrupt)
                {
                    py::gil_scoped_acquire gil; // the KeyboardInterrupt holds Python objects
                    std::rethrow_exception(std::exchange(m_interrupt, nullptr));
                }
                return code;
            }

            void requestClose() override
            {
                if (m_host)
                    m_host->requestClose();
            }

            Vis::Default::HostMode mode() const { return m_mode; }

            SceneSpec &spec() { return m_spec; }
            const SceneSpec &spec() const { return m_spec; }

        private:
            Vis::VisualizerOptions m_options;
            std::string m_output_path;
            Vis::Default::HostMode m_mode;
            Vis::Default::WindowMode m_window;
            SceneSpec m_spec;
            Spacetime::Estimator *mp_estimator; ///< Whose models are drawn, if built from an estimator.
            std::unique_ptr<Vis::Default::VisualizerHost> m_host;
            /// The KeyboardInterrupt (Ctrl-C) that closed the window, rethrown by run().
            std::exception_ptr m_interrupt;

            /// CallingThread mode: the event loop runs on Python's main thread, whose signals (Ctrl-C) are only
            /// handled by Python code; so check for them now and then, and close the window on one.
            void watchForInterrupts(Vis::Default::Visualizer &vis)
            {
                vis.addTickCallback([this, &vis, last = std::chrono::steady_clock::time_point()]() mutable
                                    {
                    const auto now = std::chrono::steady_clock::now();
                    if (m_interrupt || now - last < std::chrono::milliseconds(100))
                        return; // checked every 100 ms
                    last = now;
                    py::gil_scoped_acquire gil;
                    if (PyErr_CheckSignals() == 0)
                        return;
                    m_interrupt = std::make_exception_ptr(py::error_already_set());
                    vis.quit(); });
            }

            void requireNotStarted() const
            {
                if (m_host)
                    throw std::runtime_error("Visualizer: already opened (by Session.start); add everything before.");
            }

            void requireStarted() const
            {
                if (!m_host)
                    throw std::runtime_error("Visualizer: not opened; give it to Session.start(estimator, visualizer).");
            }
        };
    } // namespace

    void bindVisualizer(py::module_ &m)
    {
        py::enum_<Vis::Default::HostMode>(m, "HostMode", "Where the visualizer runs its window (see Visualizer).")
            .value("WorkerThread", Vis::Default::HostMode::WorkerThread, "A thread of its own, lowered in priority (Linux's default).")
            .value("CallingThread", Vis::Default::HostMode::CallingThread,
                   "The thread calling Session.start and join (macOS and Windows' default; on macOS the main thread).");
        m.def("defaultHostMode", &Vis::Default::defaultHostMode, "This platform's default HostMode.");
        py::enum_<Vis::Default::WindowMode>(m, "WindowMode", "Where the visualizer draws (see Visualizer).")
            .value("OnScreen", Vis::Default::WindowMode::OnScreen, "A window on the screen (the default).")
            .value("Offscreen", Vis::Default::WindowMode::Offscreen, "An offscreen render window, with no window events (e.g. tests without a display).");

        auto visualizer = py::classh<Visualizer, Spacetime::Interface::ViewerBase>(
            m, "Visualizer",
            "The visualizer window, a ViewerBase: Visualizer(estimator) draws the estimator's models (robots, end effectors, joints and "
            "pose sensors, those added before session.start); Visualizer(options) draws what is added to it. Then "
            "session.start(estimator, visualizer) and session.join(), which shows it until it is closed (closing it stops the session). "
            "Keys B, S, N and E toggle "
            "the robots, pose sensors, joints and end effectors. On macOS, start and join the session from the main thread. "
            "Dropping it closes the window. To write a video without a window, use VideoRenderer.");
        visualizer
            .def(py::init([](Spacetime::Estimator &estimator, Vis::VisualizerOptions options, std::string output_path, Vis::Default::HostMode mode,
                             Vis::Default::WindowMode window)
                          { return std::make_shared<Visualizer>(std::move(options), std::move(output_path), mode, window, &estimator); }),
                 py::arg("estimator"), py::arg("options") = Vis::VisualizerOptions(), py::arg("output_path") = "",
                 py::arg("host_mode") = Vis::Default::defaultHostMode(), py::arg("window_mode") = Vis::Default::WindowMode::OnScreen,
                 py::keep_alive<1, 2>(),
                 "Draws `estimator`'s models: those it has when Session.start opens the window, attached to anything added to "
                 "the visualizer too (e.g. addPrior with addSTL meshes, or addGroundPlane). Its session must start it on this estimator. "
                 "The other arguments as for Visualizer(options).")
            .def(py::init<Vis::VisualizerOptions, std::string, Vis::Default::HostMode, Vis::Default::WindowMode>(), py::arg("options") = Vis::VisualizerOptions(),
                 py::arg("output_path") = "", py::arg("host_mode") = Vis::Default::defaultHostMode(),
                 py::arg("window_mode") = Vis::Default::WindowMode::OnScreen,
                 "Screenshots and videos go to <output_path>/screenshots and <output_path>/videos (empty: the working directory). "
                 "`host_mode`: where the window runs (see HostMode); the platform's default unless testing. `window_mode`: "
                 "on the screen, or offscreen (see WindowMode).")
            .def("hostMode", &Visualizer::mode, "Where the window runs (see HostMode).");
        defSceneMethods(visualizer);
    }
} // namespace SpacetimePython

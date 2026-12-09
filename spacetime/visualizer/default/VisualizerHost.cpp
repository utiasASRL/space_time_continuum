#include <stdexcept>
#include <utility>

#if defined(__APPLE__)
#include <pthread.h>
#endif

#include "VisualizerHost.hpp"
#include "Visualizer.hpp"
#include <spacetime/visualizer/default/ModelViews.hpp>
#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/interface/standalone/ThreadPriority.hpp>

namespace Spacetime::Visualization::Default
{
    HostMode defaultHostMode()
    {
#if defined(__APPLE__) || defined(_WIN32)
        return HostMode::CallingThread;
#else
        return HostMode::WorkerThread;
#endif
    }

    VisualizerHost::VisualizerHost(VisualizerOptions options, std::string output_path, BuildFn build, HostMode mode, int nice_delta,
                                   WindowMode window)
        : m_options(std::move(options)), m_output_path(std::move(output_path)), m_build(std::move(build)),
          m_mode(mode), m_nice_delta(nice_delta), m_window(window) {}

    VisualizerHost::VisualizerHost(Estimator &estimator, VisualizerOptions options, std::string output_path, BuildFn build, HostMode mode,
                                   int nice_delta, WindowMode window)
        : VisualizerHost(std::move(options), std::move(output_path), std::move(build), mode, nice_delta, window)
    {
        mp_estimator = &estimator;
    }

    VisualizerHost::~VisualizerHost()
    {
        requestClose();
        if (m_thread.joinable())
            m_thread.join();
        if (m_mode == HostMode::CallingThread)
            teardown(); // no-op unless opened and never run
    }

    void VisualizerHost::open(ClosedCallback on_closed)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_opened)
                throw std::logic_error("VisualizerHost::open: already opened.");
#if defined(__APPLE__)
            // AppKit only runs on the process's main thread.
            if (m_mode == HostMode::WorkerThread)
                throw std::logic_error("VisualizerHost::open: macOS only allows a GUI on the main thread: use HostMode::CallingThread.");
            if (pthread_main_np() == 0)
                throw std::logic_error("VisualizerHost::open: on macOS the visualizer must run on the main thread "
                                       "(start the session with the visualizer, and join it, from the main thread).");
#endif
            m_opened = true;
            m_on_closed = std::move(on_closed);
        }

        if (m_mode == HostMode::WorkerThread)
        {
            m_thread = std::thread([this]()
                                   { workerMain(); });
            std::exception_ptr error;
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_changed.wait(lock, [this]()
                               { return m_ready; });
                error = m_build_error;
            }
            if (error)
            {
                m_thread.join(); // it tears itself down
                std::rethrow_exception(error);
            }
            return;
        }

        construct();
        std::exception_ptr error;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            error = m_build_error;
        }
        if (error)
        {
            teardown();
            std::rethrow_exception(error);
        }
    }

    void VisualizerHost::open(Estimator &estimator, ClosedCallback on_closed)
    {
        if (mp_estimator && mp_estimator != &estimator)
            throw std::invalid_argument("VisualizerHost::open: opened on another estimator than the one it was built from.");
        open(std::move(on_closed));
    }

    void VisualizerHost::setRunInfo(const Interface::RunInfo &run)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        if (m_opened)
            throw std::logic_error("VisualizerHost::setRunInfo: already opened; the run is set before open().");
        m_run = run;
    }

    bool VisualizerHost::isOnline() const
    {
        return m_run.real_time;
    }

    void VisualizerHost::beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_playback = Playback{start_time, end_time, std::move(live_time_source)};
        }
        m_changed.notify_all();
    }

    void VisualizerHost::sendMessage(const std::string &message, int duration_ms)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_message_request = MessageRequest{message, duration_ms};
    }

    void VisualizerHost::hideMessage()
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_message_request = MessageRequest{std::nullopt, 0};
    }

    void VisualizerHost::requestClose()
    {
        {
            // Picked up on the GUI thread by the window's next tick (see construct), or by run().
            std::lock_guard<std::mutex> lock(m_mutex);
            m_quit_requested = true;
        }
        m_changed.notify_all();
    }

    int VisualizerHost::run()
    {
        if (m_mode == HostMode::WorkerThread)
        {
            if (m_thread.joinable())
                m_thread.join();
            std::lock_guard<std::mutex> lock(m_mutex);
            return m_exit_code;
        }

        std::optional<Playback> playback;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (!m_opened)
                throw std::logic_error("VisualizerHost::run: call open() first.");
            if (m_done)
                return m_exit_code;
            if (!m_quit_requested)
            {
                if (!m_playback)
                    throw std::logic_error("VisualizerHost::run: call beginPlayback() (or requestClose()) first.");
                playback = m_playback;
            }
        }

        int exit_code = 0;
        if (playback)
        {
            // Lowered only while the window runs: the session's estimator thread exists by now.
            Interface::Standalone::ScopedLowerThreadPriority lowered(m_nice_delta);
            exit_code = runEventLoop(std::move(*playback));
            if (!lowered.restore())
                internal::warning() << "VisualizerHost: could not restore this thread's priority after the window closed (on Linux that "
                             "needs CAP_SYS_NICE or RLIMIT_NICE), so threads it creates from now on (e.g. a later session's "
                             "estimator) start lowered too. HostMode::WorkerThread, Linux's default, avoids this.";
        }
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_exit_code = exit_code;
        }
        teardown();
        return exit_code;
    }

    void VisualizerHost::construct()
    {
        try
        {
            mp_visualizer = std::make_unique<Visualizer>(m_options, m_output_path, m_window, m_run);
            // requestClose() from any thread: quit on the GUI thread's next tick.
            mp_visualizer->addTickCallback([this]()
                                           {
                bool quit;
                std::optional<MessageRequest> message;
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    quit = m_quit_requested;
                    message = std::exchange(m_message_request, std::nullopt);
                }
                if (message)
                {
                    if (!message->message)
                        mp_visualizer->hideMessage();
                    else if (message->duration_ms > 0)
                        mp_visualizer->sendMessage(*message->message, message->duration_ms);
                    else
                        mp_visualizer->sendMessage(*message->message);
                }
                if (quit)
                    mp_visualizer->quit(); });
            if (mp_estimator)
                mp_visualizer->addEstimatorViews(*mp_estimator);
            if (m_build)
                m_build(*mp_visualizer);

            std::lock_guard<std::mutex> lock(m_mutex);
            m_ready = true;
        }
        catch (...)
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_build_error = std::current_exception();
            m_ready = true;
        }
        m_changed.notify_all();
    }

    int VisualizerHost::runEventLoop(Playback playback)
    {
        mp_visualizer->setTimeRange(playback.start_time, playback.end_time);
        if (playback.live_time_source)
            mp_visualizer->setLiveTimeSource(std::move(playback.live_time_source));
        mp_visualizer->show();
        return mp_visualizer->exec();
    }

    void VisualizerHost::teardown()
    {
        ClosedCallback on_closed;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (!m_opened || m_done)
                return;
            m_done = true;
            on_closed = std::move(m_on_closed);
        }
        m_changed.notify_all();
        mp_visualizer.reset();
        if (on_closed)
            on_closed();
    }

    void VisualizerHost::workerMain()
    {
        Interface::Standalone::lowerCurrentThreadPriority(m_nice_delta);
        construct();

        std::optional<Playback> playback;
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            if (!m_build_error)
            {
                m_changed.wait(lock, [this]()
                               { return m_quit_requested || m_playback; });
                if (!m_quit_requested)
                    playback = m_playback;
            }
        }

        if (playback)
        {
            const int exit_code = runEventLoop(std::move(*playback));
            std::lock_guard<std::mutex> lock(m_mutex);
            m_exit_code = exit_code;
        }
        teardown();
    }
} // namespace Spacetime::Visualization::Default

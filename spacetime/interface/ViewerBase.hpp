/**
 * @file ViewerBase.hpp
 * @brief Interface::ViewerBase: something that shows an estimator's results while or after a
 *        session runs it, e.g. the default visualizer's window
 *        (Visualization::Default::VisualizerHost). A session runs it with
 *        `session.start(estimator, viewer); session.join();` (see ViewerSession), which calls
 *        every hook below from the thread calling start() and join(): on macOS that must be
 *        the process's main thread, the only one a GUI may run on.
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_INTERFACE_VIEWER_HPP
#define SPACETIME_INTERFACE_VIEWER_HPP

#include <functional>

#include <spacetime/estimator/Estimator.hpp>

namespace Spacetime::Interface
{
    template <typename Base>
    class ViewerSession;

    /**
     * @brief What a session tells its viewer about the run, before opening it (see
     *        ViewerBase::setRunInfo). Nothing here is set by the user on the viewer: the session
     *        derives it from its options and the estimator, so each is declared once.
     */
    struct RunInfo
    {
        /// Time between estimates [s] (SessionOptions::period): offline, the viewer steps between ticks and records one video frame per tick, at 1 / period fps. <= 0: unknown.
        double period = -1.0;
        /// Whether the session runs in real time (SessionOptions::real_time, always for ROS2): the viewer then plays back live, and otherwise replays the run once it has ended.
        bool real_time = false;
        /// A sliding-window estimator's lag [s] (EstimatorOptions::smootherLag): the viewer's display delay is clamped to it and its timeline highlights it. <= 0: unknown or batch.
        double estimator_window = -1.0;
    };

    /// The RunInfo of a session with this `period` and `real_time` flag running `estimator`.
    inline RunInfo runInfo(const Estimator &estimator, double period, bool real_time)
    {
        return RunInfo{period, real_time, estimator.isBatch() ? -1.0 : estimator.smootherLag()};
    }

    /**
     * @brief Shows an estimator's results; run by a session (see ViewerSession, and the file
     *        comment). Its lifecycle, driven by the session: open() (before estimation starts),
     *        beginPlayback() (right after it starts if isOnline(), else once it has ended), then
     *        run() until closed. requestClose() may come at any point, from any thread.
     */
    class ViewerBase
    {
    public:
        /// Called once the viewer closes, for whatever reason (e.g. the user closed its window): the session then stops.
        using ClosedCallback = std::function<void()>;
        /// The current estimation time (the session's now()), for online playback.
        using LiveTimeSource = std::function<double()>;

        ViewerBase() = default;
        ViewerBase(const ViewerBase &) = delete;
        ViewerBase &operator=(const ViewerBase &) = delete;
        /// Detaches the viewer from the session running it, if any (see ViewerSession).
        virtual ~ViewerBase()
        {
            if (m_detach)
                m_detach();
        }

        /**
         * @brief Sets the viewer up to show `estimator`, which outlives it, e.g. builds its views.
         *        Called before estimation starts.
         * @param on_closed See ClosedCallback; may be called from any thread.
         * @throws Whatever setting up threw; the session then does not start.
         */
        virtual void open(Estimator &estimator, ClosedCallback on_closed) = 0;

        /**
         * @brief What the session runs (see RunInfo): its period, whether it runs in real time,
         *        and the estimator's window, given by the session just before open(). The session
         *        is the only place these are declared: a viewer follows them, e.g. playing back
         *        live (isOnline()) in real time and replaying the run once it has ended otherwise.
         *        Ignored by default.
         * @throws std::invalid_argument if the viewer cannot show such a run (e.g. a video
         *         renderer, which replays a finished run, in real time).
         */
        virtual void setRunInfo(const RunInfo &run) { (void)run; }

        /// Whether playback follows the live estimate (beginPlayback right after estimation starts) or replays it once it has ended.
        virtual bool isOnline() const = 0;

        /**
         * @brief Sets what to play: [start_time, end_time] [s].
         * @param live_time_source Online only: the current estimation time; empty when replaying.
         */
        virtual void beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source) = 0;

        /// Shows the results and blocks until the viewer is closed; returns its exit code. Returns at once if requestClose() came first.
        virtual int run() = 0;

        /// Asks the viewer to close (so run() returns) as soon as possible. Safe from any thread, at any time.
        virtual void requestClose() = 0;

    private:
        template <typename Base>
        friend class ViewerSession;
        /// Set by the session running this viewer, to forget it if the viewer is destroyed first.
        std::function<void()> m_detach;
    };
} // namespace Spacetime::Interface

#endif // SPACETIME_INTERFACE_VIEWER_HPP

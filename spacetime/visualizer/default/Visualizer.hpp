#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <vtkImageData.h>
#include <vtkPNGWriter.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkSmartPointer.h>

#include <spacetime/visualizer/PlaybackController.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Key.hpp>
#include <spacetime/visualizer/default/Overlay.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/VideoWriter.hpp>
#include <spacetime/visualizer/default/Visualizable.hpp>
#include <spacetime/visualizer/default/objects/InfoWidget.hpp>
#include <spacetime/visualizer/default/objects/TimelineWidget.hpp>
// The state plot panel is a Visualizable of its own: see objects/PlotWidget.hpp.

namespace Spacetime::Visualization::Default
{
    /// Where a Visualizer draws: a window on the screen, or an offscreen render window (e.g. for tests without a display).
    enum class WindowMode
    {
        OnScreen,
        Offscreen,
    };

    /**
     * @brief The default backend's visualizer window: a Scene in a VTK render window that, on
     *        a ~30 FPS timer, advances its PlaybackController and updates every added
     *        Visualizable, plus the playback/camera/screenshot/video keys, the diagnostics
     *        panel, the timeline and a message label (overlays, see Overlay). Starts playing.
     *
     *        Built-in keys: Space play/pause, Up/Down playback speed * 1.5 and / 1.5, Left/Right step
     *        one estimation tick (offline), , / . phase delay -/+ 0.01 s, R reset camera,
     *        = / - zoom in/out, O orbit, X screenshot, V record video (offline), L loop
     *        (offline), H diagnostics panel, Y timeline, Q quit. Offline, dragging or
     *        clicking the timeline seeks. Views add their own keys (see bindShortcut). The
     *        mouse turns (left), pans (middle) and zooms (right, wheel) the camera, except over
     *        an overlay that takes it.
     *
     *        Construct, use and destroy it on one thread, the GUI thread (see VisualizerHost);
     *        no method is thread-safe. Data sources bound to its views (snapshot sources, live
     *        time source) are called on that thread every frame, so they must be safe to call
     *        concurrently with the estimator.
     */
    class Visualizer : public Scene
    {
    public:
        /**
         * @param options     Display options.
         * @param output_path Root folder for recorded screenshots and videos (written under `<output_path>/screenshots/` and `<output_path>/videos/`); empty means the working directory.
         * @param window      Whether the window is on the screen (shown by show()) or offscreen.
         * @param run         The run shown (see Scene's constructor): its playback mode, period and
         *                    estimator window. VisualizerHost passes the session's (see
         *                    Interface::ViewerBase::setRunInfo).
         */
        Visualizer(VisualizerOptions options = VisualizerOptions(), std::string output_path = "", WindowMode window = WindowMode::OnScreen,
                   RunInfo run = RunInfo());

        /**
         * @brief As Visualizer(options, output_path, window), drawing `estimator`'s models (see
         *        addEstimatorViews): those added before this call. For the run shown, see
         *        Interface::runInfo(estimator, period, real_time).
         */
        explicit Visualizer(Estimator &estimator, VisualizerOptions options = VisualizerOptions(), std::string output_path = "",
                            WindowMode window = WindowMode::OnScreen, RunInfo run = RunInfo());
        ~Visualizer() override;

        /**
         * @brief Adds the views of `estimator`'s models (Scene::addModelViews) and the runtime bar
         *        of its phase timings (Default::RuntimeWidget, toggled with the diagnostics, H): what
         *        a window built from an estimator draws.
         */
        void addEstimatorViews(Estimator &estimator);

        /// Shows `message` in the top-centre label until replaced or hideMessage() is called.
        void sendMessage(const std::string &message);
        /// Shows `message` in the top-centre label for `duration` ms.
        void sendMessage(const std::string &message, int duration);
        /// Hides the label shown by sendMessage().
        void hideMessage();
        /// Whether a message is shown, and which.
        bool messageShown() const { return m_message.isVisible(); }
        const std::string &message() const { return m_message.text; }

        /// Starts a new screenshot subfolder (`sample_<index>`) for subsequent recorded frames.
        void incrementSampleIndex() { m_sample_index++; }

        /// Scene::setTimeRange, plus the range the timeline displays.
        void setTimeRange(double start_time, double end_time) override;

        /// Adds a line to the diagnostics panel. A label already added is not repeated, so every instance of a view can describe the controls they share.
        void addControlInfo(const std::string &label) override
        {
            if (m_control_infos.insert(label).second)
                m_diagnostics.addLabel(label);
        }

        /// Rate the camera orbits at while orbiting is on (toggle O), per second of playback time (see tick).
        static constexpr double kOrbitDegreesPerSecond = 20.0;

        /// Whether the diagnostics panel is shown (toggled with H).
        bool diagnosticsVisible() const override { return m_diagnostics.isVisible(); }
        /// The diagnostics panel and the timeline (e.g. for tests).
        const InfoWidget &diagnostics() const { return m_diagnostics; }
        const TimelineWidget &timeline() const { return m_timeline; }
        TimelineWidget &timeline() { return m_timeline; }

        /// The window's interactor (offscreen, one with no platform window, which only takes events sent to it).
        vtkRenderWindowInteractor *getInteractor() { return mp_interactor; }
        WindowMode windowMode() const { return m_window_mode; }

        /// The window's current frame (RGB, bottom row first, as VTK images are) as screenshots and videos export it: without the message (see sendMessage), which stays on screen.
        vtkSmartPointer<vtkImageData> grabFrame();

        /// Whether a video export (V, see startVideoExport) is in progress.
        bool exportingVideo() const { return m_video_exporting; }

        /**
         * @brief Updates every Visualizable at `time - delay` (estimate time `time`),
         *        refreshes the diagnostics panel and timeline, and renders.
         * @param time Playback (displayed) time, before the phase delay.
         */
        void update(double time);

        /// One timer tick: runs due scheduled calls and tick callbacks, then advances playback by the elapsed wall time, orbits the camera by the playback time advanced (if orbiting), and calls update(); while exporting a video, renders and encodes its next frames instead.
        void tick();
        /// tick(), if two frames (66 ms) have passed since the last one: the window runs it after every mouse event, in case a stream of them holds the timer up. Normally the timer ticks first, so frames stay evenly spaced.
        void tickIfDue();

        /// Resizes the window to `width` x `height` pixels (the overlays are laid out again on the next render).
        void resize(int width, int height) { mp_renWin->SetSize(width, height); }

        /// Shows the window (maps it on the screen; nothing offscreen) and renders it.
        void show();
        /// Runs the event loop (ticking every 33 ms) until quit(); returns 0.
        int exec();
        /// Ends exec() (at once, or as soon as it starts).
        void quit();
        /// Runs `fn` on the first tick at least `delay_ms` after now.
        void schedule(int delay_ms, std::function<void()> fn);
        /// Runs `fn` on every tick (e.g. to poll for something from another thread).
        void addTickCallback(std::function<void()> fn) { m_tick_callbacks.push_back(std::move(fn)); }

    protected:
        /// Adds the toggle's diagnostics-panel row (see Scene::bindToggleShortcut).
        void addToggleRow(Key key, const std::string &label) override;

    private:
        /// Saves the current view to `<screenshotsFolder()>/sample_<index>/<frame>.png`, then one frame per extra camera (cameras[1..]).
        void screenshot();
        /// Temporarily moves the camera to `camera_config`, saves `<screenshotsFolder()>/<subfolder_name>/<frame>.png`, then restores the camera.
        void screenshotFromCamera(const VisualizerOptions::CameraOptions &camera_config, const std::string &subfolder_name);
        /// `<output_path>/screenshots`, or `./screenshots` (the working directory) when no output path was given.
        std::filesystem::path screenshotsFolder() const;
        /// `<output_path>/videos`, or `./videos` when no output path was given (see screenshotsFolder).
        std::filesystem::path videosFolder() const;
        /// Writes grabFrame() as a PNG to `file_path`, creating its parent folders if needed.
        void writeFrame(const std::filesystem::path &file_path);
        /// Left/right arrows (offline only): steps to the adjacent estimation tick in `direction` (see PlaybackController::stepTick), or by max(0.01 s, 1% of the range) if the run's period (RunInfo::period) is unknown, then renders. Ignored while exporting a video.
        void stepTime(int direction);
        /// X: saves one screenshot (see screenshot()); a failure is logged and shown instead of thrown.
        void takeScreenshot();

        /**
         * @brief V (offline only): pauses playback and renders every estimation tick (range
         *        start + k * period, up to the range end) into
         *        `<videosFolder()>/video_<index>.mp4` at 1 / period fps, so it plays
         *        in real time, a few frames per timer tick. Shows a message, and records
         *        nothing, if the period is unknown or the encoder cannot start.
         */
        void startVideoExport();
        /// Renders and encodes the next tick (see startVideoExport), finishing the video after the last.
        void exportNextVideoFrame();
        /// Ends the export: finishes the file and reports it (`cancelled` if stopped early with V).
        void finishVideoExport(bool cancelled);
        /// Ends the export after `what` went wrong, logging and showing it.
        void abortVideoExport(const std::string &what);
        /// Encodes `frame` (a grabFrame()), scaled to the video's size if the window was resized.
        void writeVideoFrame(vtkImageData *frame);

        /// Height for the diagnostics panel: bounded by the window so content that overflows scrolls.
        static int diagnosticsLabelHeight(Size window);

        /// Amount one delay hotkey press changes the phase delay by: a fixed 0.01 s.
        double delayStep() const;

        /// Binds the built-in keys (see the class comment).
        void bindBuiltInKeys();

        WindowMode m_window_mode;
        vtkSmartPointer<vtkRenderWindowInteractor> mp_interactor;
        /// Wall time of the last tick, to advance playback by the elapsed wall time.
        std::chrono::steady_clock::time_point m_last_tick_time;
        /// See exec / quit.
        bool m_running = false, m_quit = false;
        struct Scheduled
        {
            std::chrono::steady_clock::time_point due;
            std::function<void()> fn;
        };
        std::vector<Scheduled> m_scheduled;
        std::vector<std::function<void()>> m_tick_callbacks;

        /// Writes screenshots (see writeFrame).
        vtkNew<vtkPNGWriter> m_screenshot_writer;
        /// The video being exported (created with its first frame, see startVideoExport), or nullptr.
        std::unique_ptr<VideoWriter> m_video;
        bool m_video_exporting = false;
        std::filesystem::path m_video_path;
        /// Index of the next tick to export.
        std::size_t m_video_tick = 0;
        /// Numbers the exported videos (video_<index>.mp4).
        unsigned int m_video_index = 0;
        /// Whether the camera orbits its focal point as playback advances (toggle O; see kOrbitDegreesPerSecond).
        bool m_orbiting = false;

        /// See the constructor.
        std::string m_output_path;

        /// The top-centre message label (see sendMessage).
        struct MessageLabel : Overlay
        {
            std::string text;
            void paint(Canvas &canvas) const override
            {
                canvas.fillRect(geometry(), Color{255, 255, 255, 255});
                TextStyle style;
                style.size = 16;
                style.bold = true;
                canvas.text(geometry(), text, style);
            }
            bool takesMouseAt(int, int) const override { return false; }
        };
        MessageLabel m_message;
        /// When a timed message hides, if it is timed.
        std::optional<std::chrono::steady_clock::time_point> m_message_until;
        /// The diagnostics panel (toggle H): playback state, timings, camera and the controls list.
        InfoWidget m_diagnostics;
        /// Labels added by addControlInfo, so each is listed once.
        std::set<std::string> m_control_infos;
        /// The timeline overlay (toggle Y).
        TimelineWidget m_timeline;

        /// Whether saved screenshots and videos are logged.
        bool m_verbose = true;
        /// Screenshot subfolder index (see incrementSampleIndex).
        int m_sample_index = 0;
        /// File number of the next screenshot.
        unsigned int m_screenshot_frame_idx = 0;
    };
} // namespace Spacetime::Visualization::Default

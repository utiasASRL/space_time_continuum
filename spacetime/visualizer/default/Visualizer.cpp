#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <sstream>
#include <thread>

#include <vtkCamera.h>
#include <vtkCommand.h>
#include <vtkGenericRenderWindowInteractor.h>
#include <vtkImageData.h>
#include <vtkImageResize.h>
#include <vtkInteractorStyleTrackballCamera.h>
#include <vtkNew.h>
#include <vtkObjectFactory.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkWindowToImageFilter.h>

#include "Visualizer.hpp"
#include "utilities.hpp"
#include <spacetime/visualizer/default/objects/RuntimeWidget.hpp>
#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/visualizer/BackendConcept.hpp>

namespace Spacetime::Visualization::Default
{
    namespace
    {
        constexpr int kTickMilliseconds = 33; // ~30 FPS
        /// How late the timer must be before a mouse event ticks instead (see Visualizer::tickIfDue).
        constexpr int kStarvedTimerMilliseconds = 2 * kTickMilliseconds;

        /// The Key of the key just pressed on `interactor`, if it is one the visualizer binds.
        std::optional<Key> pressedKey(vtkRenderWindowInteractor *interactor)
        {
            const std::string sym = interactor->GetKeySym() ? interactor->GetKeySym() : "";
            if (sym == "Left")
                return Key::Left;
            if (sym == "Right")
                return Key::Right;
            if (sym == "Up")
                return Key::Up;
            if (sym == "Down")
                return Key::Down;
            if (sym == "space")
                return Key::Space;
            if (sym == "bracketleft")
                return Key::BracketLeft;
            if (sym == "bracketright")
                return Key::BracketRight;
            if (sym == "comma")
                return Key::Comma;
            if (sym == "period")
                return Key::Period;
            if (sym == "minus")
                return Key::Minus;
            if (sym == "equal")
                return Key::Equal;
            // Letters (either case) and the same punctuation by character, for platforms naming them otherwise.
            char code = interactor->GetKeyCode();
            if (code == 0 && sym.size() == 1)
                code = sym[0];
            if (std::isalpha(static_cast<unsigned char>(code)))
                return static_cast<Key>(std::toupper(static_cast<unsigned char>(code)));
            switch (code)
            {
            case ' ':
                return Key::Space;
            case '[':
                return Key::BracketLeft;
            case ']':
                return Key::BracketRight;
            case ',':
                return Key::Comma;
            case '.':
                return Key::Period;
            case '-':
                return Key::Minus;
            case '=':
                return Key::Equal;
            default:
                return std::nullopt;
            }
        }
    } // namespace

    /**
     * The window's interaction: keys go to the scene's bindings (never to VTK's own key
     * shortcuts, which would clash with them); the mouse goes to the overlays first (see
     * Scene::mousePress), and only then turns the camera (trackball). A left click that did not
     * drag also runs the scene's click handlers. The window ticks through here too: on every
     * timer event (on_timer; while the camera is being dragged, the style takes the
     * interactor's timer events, so an observer of them on the interactor would stop ticking),
     * and on mouse events if the timer is well overdue (on_input, a fallback). The interactor's
     * own renders are off (see the Visualizer constructor): mouse events only move the camera,
     * and the next tick draws it with the animation.
     */
    class SceneInteractorStyle : public vtkInteractorStyleTrackballCamera
    {
    public:
        static SceneInteractorStyle *New();
        vtkTypeMacro(SceneInteractorStyle, vtkInteractorStyleTrackballCamera);
        Scene *scene = nullptr;
        /// Run on every timer event (Visualizer::tick).
        std::function<void()> on_timer;
        /// Run after every mouse event (Visualizer::tickIfDue: ticks only if the timer is overdue).
        std::function<void()> on_input;

        /// Ticks the window. Not VTK's own OnTimer: it only serves timer-driven interaction, which is
        /// off (UseTimers), and mid-drag would apply the last camera step again on every tick.
        void OnTimer() override
        {
            if (on_timer)
                on_timer();
        }

        void OnKeyPress() override
        {
            if (const auto key = pressedKey(this->Interactor); key && scene)
                scene->pressKey(*key);
        }
        void OnChar() override {}       // no VTK key shortcuts (q, e, w, s, p, j, t, 3, f, r, u)
        void OnKeyRelease() override {} // nothing on release

        void OnLeftButtonDown() override
        {
            const auto [x, y] = position();
            if (scene && scene->mousePress(x, y))
            {
                m_overlay_press = true;
                return;
            }
            m_press_position[0] = this->Interactor->GetEventPosition()[0];
            m_press_position[1] = this->Interactor->GetEventPosition()[1];
            m_pressed = true;
            vtkInteractorStyleTrackballCamera::OnLeftButtonDown();
        }
        void OnLeftButtonUp() override
        {
            if (m_overlay_press)
            {
                const auto [x, y] = position();
                if (scene)
                    scene->mouseRelease(x, y);
                m_overlay_press = false;
                return;
            }
            vtkInteractorStyleTrackballCamera::OnLeftButtonUp();
            if (!m_pressed)
                return;
            m_pressed = false;
            const int *at = this->Interactor->GetEventPosition();
            if (scene && std::abs(at[0] - m_press_position[0]) <= 3 && std::abs(at[1] - m_press_position[1]) <= 3)
                scene->sceneClick(at[0], at[1]);
        }
        void OnMouseMove() override
        {
            const auto [x, y] = position();
            if (m_overlay_press)
            {
                if (scene)
                    scene->mouseMove(x, y);
                input();
                return;
            }
            vtkInteractorStyleTrackballCamera::OnMouseMove();
            input();
        }
        void OnMouseWheelForward() override
        {
            const auto [x, y] = position();
            if (!scene || !scene->mouseWheel(x, y, 1.0))
                vtkInteractorStyleTrackballCamera::OnMouseWheelForward();
            input();
        }
        void OnMouseWheelBackward() override
        {
            const auto [x, y] = position();
            if (!scene || !scene->mouseWheel(x, y, -1.0))
                vtkInteractorStyleTrackballCamera::OnMouseWheelBackward();
            input();
        }
        void OnRightButtonDown() override
        {
            if (!overOverlay())
                vtkInteractorStyleTrackballCamera::OnRightButtonDown();
        }
        void OnMiddleButtonDown() override
        {
            if (!overOverlay())
                vtkInteractorStyleTrackballCamera::OnMiddleButtonDown();
        }

    private:
        void input()
        {
            if (on_input)
                on_input();
        }

        bool m_overlay_press = false;
        bool m_pressed = false;
        int m_press_position[2] = {0, 0};

        /// The event position in window pixels with the origin at the top left (overlays' coordinates).
        std::pair<int, int> position() const
        {
            const int *at = this->Interactor->GetEventPosition();
            const int *size = this->Interactor->GetRenderWindow()->GetSize();
            return {at[0], size[1] - 1 - at[1]};
        }
        bool overOverlay() const
        {
            const auto [x, y] = position();
            return scene && scene->takesMouseAt(x, y);
        }
    };
    vtkStandardNewMacro(SceneInteractorStyle);

    Visualizer::Visualizer(Estimator &estimator, VisualizerOptions options, std::string output_path, WindowMode window, RunInfo run)
        : Visualizer(std::move(options), std::move(output_path), window, run)
    {
        addEstimatorViews(estimator);
    }

    void Visualizer::addEstimatorViews(Estimator &estimator)
    {
        addModelViews(estimator);
        addVisualizable(std::make_shared<RuntimeWidget>([&estimator]()
                                                        { return estimator.getSnapshot(); }));
    }

    Visualizer::Visualizer(VisualizerOptions options, std::string output_path, WindowMode window, RunInfo run)
        : Scene(std::move(options), run), m_window_mode(window), m_output_path(std::move(output_path))
    {
        vtkSmartPointer<vtkRenderWindow> render_window = vtkSmartPointer<vtkRenderWindow>::New();
        render_window->SetSize(1280, 720);
        render_window->SetWindowName("Spacetime Continuum");
        if (m_window_mode == WindowMode::Offscreen)
            render_window->SetOffScreenRendering(1);
        attachRenderWindow(render_window);
        // Offscreen, an interactor with no platform window behind it: exec() runs a loop of its
        // own, and events can still be sent to it (e.g. by tests).
        if (m_window_mode == WindowMode::OnScreen)
            mp_interactor = vtkSmartPointer<vtkRenderWindowInteractor>::New();
        else
            mp_interactor = vtkSmartPointer<vtkGenericRenderWindowInteractor>::New();
        mp_interactor->SetRenderWindow(render_window);
        // Only the tick renders. Otherwise the camera style renders on every mouse and wheel event,
        // and X11's event loop (VTK's) dispatches every queued event before it fires a timer: a
        // render per event backs the queue up (zooming goes on long after the wheel stops) and
        // holds the timer up, drawing the camera and the animation out of step (jitter). Mouse
        // events now only move the camera, and the tick (every 33 ms) draws both in one frame.
        mp_interactor->EnableRenderOff();
        vtkNew<SceneInteractorStyle> style;
        style->scene = this;
        // The interactor's timer events tick the window (on the screen, the timer exec() starts;
        // offscreen, exec() ticks itself and nothing sends them).
        style->on_timer = [this]()
        { tick(); };
        style->on_input = [this]()
        { tickIfDue(); };
        mp_interactor->SetInteractorStyle(style);

        m_message.setVisible(false);
        addOverlay(&m_message, [](Size window)
                   { return Rect{window.width / 2 - 150, 10, 300, 50}; });

        m_timeline.setVisible(m_options.show_timeline_widget);
        if (!m_run.real_time) // a live stream has nothing to seek through
            m_timeline.setSeekCallback([this](double time)
                                       {
                                           if (!exportingVideo())
                                               m_playback.seek(time); });
        addOverlay(&m_timeline, [](Size window)
                   { return Rect{150, window.height - bottomBarHeight() - 50, window.width - 300, 50}; });

        m_diagnostics.addHeader("Information");
        m_diagnostics.addLabel("Mode", [this]()
                               { return std::string(m_run.real_time ? "online" : "offline"); });
        m_diagnostics.addLabel("Time", [this]()
                               { std::ostringstream oss; oss << m_playback.displayedTime(); return oss.str(); });
        m_diagnostics.addLabel("Delay [,, .]", [this]()
                               { std::ostringstream oss; oss << m_playback.delay(); return oss.str(); });
        m_diagnostics.addLabel("Shown time", [this]()
                               { std::ostringstream oss; oss << m_playback.queryTime(); return oss.str(); });
        m_diagnostics.addLabel("Speed [Up, Down]", [this]()
                               { std::ostringstream oss; oss << m_playback.speed(); return oss.str(); });
        m_diagnostics.addLabel("Playing [Space]", [this]()
                               { return std::string(m_playback.state() == PlaybackState::Playing ? "1" : "0"); });
        m_diagnostics.addLabel("Update [ms]", [this]()
                               { std::ostringstream oss; oss << std::fixed << std::setprecision(1) << m_update_seconds * 1e3; return oss.str(); });
        m_diagnostics.addLabel("Render [ms]", [this]()
                               { std::ostringstream oss; oss << std::fixed << std::setprecision(1) << m_render_seconds * 1e3; return oss.str(); });
        m_diagnostics.addLabel("Camera position", [this]()
                               {
            double pos[3];
            this->mp_ren->GetActiveCamera()->GetPosition(pos);
            std::ostringstream oss;
            oss << "<br>  " << pos[0] << ",<br>  " << pos[1] << ",<br>  " << pos[2];
            return oss.str(); });
        m_diagnostics.addLabel("Camera focal", [this]()
                               {
            double fp[3];
            this->mp_ren->GetActiveCamera()->GetFocalPoint(fp);
            std::ostringstream oss;
            oss << "<br>  " << fp[0] << ",<br>  " << fp[1] << ",<br>  " << fp[2];
            return oss.str(); });
        m_diagnostics.addHeader("Controls");
        m_diagnostics.addLabel("Quit [q]");
        m_diagnostics.addLabel("Screenshot [x]");
        m_diagnostics.addLabel("Reset camera [r]");
        m_diagnostics.addLabel("Toggle diagnostics [h]");
        m_diagnostics.addLabel("Toggle timeline [y]", [this]()
                               { return std::string(m_timeline.isVisible() ? "1" : "0"); });
        m_diagnostics.setVisible(m_options.show_diagnostics_label);
        // A window-bounded panel: content that grows past it (e.g. as more views register
        // their keys) scrolls instead of being cropped or endlessly growing the panel.
        addOverlay(&m_diagnostics, [](Size window)
                   { return Rect{10, 10, 340, diagnosticsLabelHeight(window)}; });

        bindBuiltInKeys();

        m_last_tick_time = std::chrono::steady_clock::now(); // otherwise the first tick's wall_dt is measured against the epoch, blowing displayedTime() far past any valid range
        m_playback.play(); // default to playing in both modes

        initScene();
    }

    static_assert(VisualizerBackend<Visualizer>);

    Visualizer::~Visualizer()
    {
        if (mp_renWin)
            mp_renWin->Finalize();
    }

    void Visualizer::bindBuiltInKeys()
    {
        // Playback controls
        bindShortcut(Key::Space, [this]()
                     {
            if (exportingVideo()) return; // the export steps through the ticks itself
            if (m_playback.state() == PlaybackState::Playing) m_playback.pause();
            else m_playback.play(); });
        bindShortcut(Key::Up, [this]()
                     { m_playback.setSpeed(m_playback.speed() * 1.5); });
        bindShortcut(Key::Down, [this]()
                     { m_playback.setSpeed(m_playback.speed() / 1.5); });

        // Stepping through a replay (a live stream has nothing to step through).
        if (!m_run.real_time)
        {
            bindShortcut(Key::Left, [this]()
                         { stepTime(-1); });
            bindShortcut(Key::Right, [this]()
                         { stepTime(+1); });
        }

        // Phase delay (bounded by the estimator window, see Scene): draw objects at (playback time - delay) to inspect earlier points in the estimator window.
        bindShortcut(Key::Comma, [this]()
                     {
            m_playback.setDelay(m_playback.delay() - delayStep());
            update(m_playback.displayedTime()); });
        bindShortcut(Key::Period, [this]()
                     {
            m_playback.setDelay(m_playback.delay() + delayStep());
            update(m_playback.displayedTime()); });

        bindShortcut(Key::R, [this]()
                     { resetCameraView(); });
        bindShortcut(Key::X, [this]()
                     { takeScreenshot(); });
        bindShortcut(Key::Q, [this]()
                     { quit(); });

        // Through the key-binding registry, so other objects (e.g. PlotWidget) can share H.
        bindShortcut(Key::H, [this]()
                     { m_diagnostics.setVisible(m_diagnostics.isHidden()); });
        bindShortcut(Key::Y, [this]()
                     { m_timeline.setVisible(m_timeline.isHidden()); });

        // Replaying from the start once the end is reached (a live stream has no end).
        if (!m_run.real_time)
            bindToggleShortcut(Key::L, [this]()
                               { m_playback.setLooping(!m_playback.looping()); }, [this]()
                               { return m_playback.looping(); }, "Loop replay");

        // Exporting every estimation tick to a video, then cancelling it (a live stream has no end).
        if (!m_run.real_time)
            bindToggleShortcut(Key::V, [this]()
                               { exportingVideo() ? finishVideoExport(true) : startVideoExport(); }, [this]()
                               { return exportingVideo(); }, "Record video");

        bindToggleShortcut(Key::O, [this]()
                           { m_orbiting = !m_orbiting; }, [this]()
                           { return m_orbiting; }, "Orbit camera");

        bindShortcut(Key::Equal, [this]()
                     { mp_ren->GetActiveCamera()->Zoom(1.1); });
        bindShortcut(Key::Minus, [this]()
                     { mp_ren->GetActiveCamera()->Zoom(0.9); });
    }

    void Visualizer::setTimeRange(double start_time, double end_time)
    {
        Scene::setTimeRange(start_time, end_time);
        m_timeline.setRange(0, 1000, start_time, end_time, m_run.estimator_window > 0 ? m_run.estimator_window : -1.0);
    }

    void Visualizer::addToggleRow(Key key, const std::string &label)
    {
        m_diagnostics.addLabel(label + " [" + keyName(key) + "]", [this, key]()
                               { return std::string(m_key_bindings.allOn(key) ? "1" : "0"); });
    }

    void Visualizer::sendMessage(const std::string &message)
    {
        m_message_until.reset();
        m_message.text = message;
        m_message.setVisible(true);
    }

    void Visualizer::sendMessage(const std::string &message, int duration)
    {
        sendMessage(message);
        m_message_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(duration);
    }

    void Visualizer::hideMessage()
    {
        m_message_until.reset();
        m_message.setVisible(false);
    }

    void Visualizer::update(double time)
    {
        updateViews(time);
        m_diagnostics.refresh();
        if (m_time_range_end > m_time_range_start && !m_timeline.isDragging())
        {
            const double fraction = std::clamp((time - m_time_range_start) / (m_time_range_end - m_time_range_start), 0.0, 1.0);
            m_timeline.setValue(static_cast<int>(fraction * 1000));
        }
        renderScene();
    }

    void Visualizer::tick()
    {
        const auto now = std::chrono::steady_clock::now();
        const double wall_dt = std::chrono::duration<double>(now - m_last_tick_time).count();
        m_last_tick_time = now;

        // Scheduled calls that are due (they may schedule more).
        std::vector<Scheduled> due;
        for (auto it = m_scheduled.begin(); it != m_scheduled.end();)
            if (it->due <= now)
            {
                due.push_back(std::move(*it));
                it = m_scheduled.erase(it);
            }
            else
                ++it;
        for (auto &call : due)
            call.fn();
        for (const auto &fn : m_tick_callbacks)
            fn();
        if (m_quit)
            return;
        if (m_message_until && now >= *m_message_until)
            hideMessage();

        if (exportingVideo())
        {
            // A few frames per tick, while keeping the window responsive.
            const auto budget = now + std::chrono::milliseconds(kTickMilliseconds);
            while (exportingVideo() && std::chrono::steady_clock::now() < budget)
                exportNextVideoFrame();
            return;
        }

        const double previous_time = m_playback.displayedTime();
        const double displayed_time = m_playback.tick(wall_dt);
        if (m_orbiting) // follows playback: still while paused or at the end
            Utilities::orbitAboutVertical(mp_ren->GetActiveCamera(), kOrbitDegreesPerSecond * M_PI / 180.0 * std::max(0.0, displayed_time - previous_time));
        update(displayed_time);
    }

    void Visualizer::tickIfDue()
    {
        if (std::chrono::steady_clock::now() - m_last_tick_time >= std::chrono::milliseconds(kStarvedTimerMilliseconds))
            tick();
    }

    void Visualizer::show()
    {
        mp_interactor->Initialize();
        m_last_tick_time = std::chrono::steady_clock::now();
        renderScene();
    }

    int Visualizer::exec()
    {
        if (m_quit)
            return 0;
        m_running = true;
        if (m_window_mode == WindowMode::OnScreen)
        {
            // Ticks through the interactor style (see SceneInteractorStyle::OnTimer), during camera drags too.
            const int timer = mp_interactor->CreateRepeatingTimer(kTickMilliseconds);
            mp_interactor->Start(); // until quit() (or the window is closed)
            mp_interactor->DestroyTimer(timer);
        }
        else
        {
            // Offscreen: no window events, only the timer.
            while (!m_quit)
            {
                const auto next = std::chrono::steady_clock::now() + std::chrono::milliseconds(kTickMilliseconds);
                tick();
                std::this_thread::sleep_until(next);
            }
        }
        m_running = false;
        return 0;
    }

    void Visualizer::quit()
    {
        m_quit = true;
        if (m_running && m_window_mode == WindowMode::OnScreen)
            mp_interactor->TerminateApp();
    }

    void Visualizer::schedule(int delay_ms, std::function<void()> fn)
    {
        m_scheduled.push_back({std::chrono::steady_clock::now() + std::chrono::milliseconds(delay_ms), std::move(fn)});
    }

    int Visualizer::diagnosticsLabelHeight(Size window)
    {
        return std::max(100, std::min(500, window.height - 20));
    }

    double Visualizer::delayStep() const
    {
        return 0.01;
    }

    void Visualizer::screenshot()
    {
        const std::filesystem::path file_path = screenshotsFolder() / ("sample_" + std::to_string(m_sample_index)) /
                                                (std::to_string(m_screenshot_frame_idx) + ".png");
        writeFrame(file_path);

        if (m_verbose)
            internal::info() << "Screenshot saved for current view at " << file_path;

        for (size_t i = 1; i < m_options.cameras.size(); i++)
            screenshotFromCamera(m_options.cameras[i], "camera_" + std::to_string(i));

        m_screenshot_frame_idx++;
    }

    void Visualizer::screenshotFromCamera(const VisualizerOptions::CameraOptions &camera_config, const std::string &subfolder_name)
    {
        double current_pos[3], current_focal[3], current_up[3];
        mp_ren->GetActiveCamera()->GetPosition(current_pos);
        mp_ren->GetActiveCamera()->GetFocalPoint(current_focal);
        mp_ren->GetActiveCamera()->GetViewUp(current_up);

        mp_ren->GetActiveCamera()->SetPosition(camera_config.position(0), camera_config.position(1), camera_config.position(2));
        mp_ren->GetActiveCamera()->SetFocalPoint(camera_config.focal_point(0), camera_config.focal_point(1), camera_config.focal_point(2));
        mp_ren->GetActiveCamera()->SetViewUp(camera_config.view_up(0), camera_config.view_up(1), camera_config.view_up(2));
        mp_ren->ResetCameraClippingRange();

        const std::filesystem::path file_path = screenshotsFolder() / subfolder_name / (std::to_string(m_screenshot_frame_idx) + ".png");
        writeFrame(file_path);

        mp_ren->GetActiveCamera()->SetPosition(current_pos);
        mp_ren->GetActiveCamera()->SetFocalPoint(current_focal);
        mp_ren->GetActiveCamera()->SetViewUp(current_up);
        mp_ren->ResetCameraClippingRange();
        renderScene();

        if (m_verbose)
            internal::info() << "Screenshot saved for camera: " << subfolder_name << " at " << file_path;
    }

    std::filesystem::path Visualizer::screenshotsFolder() const
    {
        // No output path (the demos' default) means the working directory, not the filesystem root.
        return (m_output_path.empty() ? std::filesystem::path(".") : std::filesystem::path(m_output_path)) / "screenshots";
    }

    std::filesystem::path Visualizer::videosFolder() const
    {
        return screenshotsFolder().parent_path() / "videos";
    }

    vtkSmartPointer<vtkImageData> Visualizer::grabFrame()
    {
        // The message (e.g. "Recording video...") is for the viewer, not the exported frame.
        const bool message_shown = m_message.isVisible();
        m_message.setVisible(false);
        renderScene();
        vtkNew<vtkWindowToImageFilter> grab;
        grab->SetInput(mp_renWin);
        grab->SetInputBufferTypeToRGB();
        grab->ReadFrontBufferOff();
        grab->ShouldRerenderOff(); // just rendered
        grab->Update();
        auto frame = vtkSmartPointer<vtkImageData>::New();
        frame->DeepCopy(grab->GetOutput());
        m_message.setVisible(message_shown);
        return frame;
    }

    void Visualizer::writeFrame(const std::filesystem::path &file_path)
    {
        std::filesystem::create_directories(file_path.parent_path());
        vtkSmartPointer<vtkImageData> frame = grabFrame();
        m_screenshot_writer->SetInputData(frame);
        m_screenshot_writer->SetFileName(file_path.string().c_str());
        m_screenshot_writer->Write();
        if (m_screenshot_writer->GetErrorCode() != 0 || !std::filesystem::exists(file_path))
            throw std::runtime_error("could not write " + file_path.string());
    }

    void Visualizer::stepTime(int direction)
    {
        if (exportingVideo())
            return; // the export steps through the ticks itself
        if (m_run.period > 0.0)
            m_playback.stepTick(m_run.period, direction);
        else // ticks unknown: 1% of the range
            m_playback.seek(m_playback.displayedTime() + direction * std::max(0.01, (m_time_range_end - m_time_range_start) * 0.01));
        update(m_playback.displayedTime());
    }

    void Visualizer::takeScreenshot()
    {
        try
        {
            screenshot();
            sendMessage("Screenshot saved", 1000);
        }
        catch (const std::exception &e)
        {
            internal::error() << "Screenshot failed: " << e.what();
            sendMessage("Screenshot failed: could not write the file", 3000);
        }
    }

    void Visualizer::startVideoExport()
    {
        const double period = m_run.period;
        if (!(period > 0.0) || !(m_time_range_end >= m_time_range_start))
        {
            internal::warning() << "Video export needs the estimation period (the session's, see Interface::RunInfo::period) and a time range.";
            sendMessage("Video export unavailable: the estimation period is unknown", 3000);
            return;
        }
        if (!findExecutable("ffmpeg"))
        {
            internal::error() << "Video export failed: could not find ffmpeg on PATH.";
            sendMessage("Video export failed: is ffmpeg installed?", 3000);
            return;
        }
        m_video_path = videosFolder() / ("video_" + std::to_string(m_video_index) + ".mp4");
        m_video.reset(); // created with the first frame, at its size
        m_video_exporting = true;
        m_video_index++;
        m_video_tick = 0;
        m_playback.pause();
        sendMessage("Recording video...");
        if (m_verbose)
            internal::info() << "Exporting the estimation ticks to " << m_video_path;
    }

    void Visualizer::exportNextVideoFrame()
    {
        if (!m_video_exporting)
            return;
        const std::optional<double> time = tickTime(m_time_range_start, m_time_range_end, m_run.period, m_video_tick);
        if (!time)
        {
            finishVideoExport(false);
            return;
        }
        m_playback.seek(*time);
        updateViews(m_playback.displayedTime());
        m_diagnostics.refresh();
        m_timeline.setValue(static_cast<int>(std::clamp((*time - m_time_range_start) / std::max(1e-12, m_time_range_end - m_time_range_start), 0.0, 1.0) * 1000));
        try
        {
            vtkSmartPointer<vtkImageData> frame = grabFrame();
            if (!m_video)
            {
                int dimensions[3];
                frame->GetDimensions(dimensions);
                m_video = std::make_unique<VideoWriter>(m_video_path, dimensions[0], dimensions[1], 1.0 / m_run.period);
            }
            writeVideoFrame(frame);
        }
        catch (const std::exception &e)
        {
            abortVideoExport(e.what());
            return;
        }
        m_video_tick++;
    }

    void Visualizer::writeVideoFrame(vtkImageData *frame)
    {
        int dimensions[3];
        frame->GetDimensions(dimensions);
        vtkSmartPointer<vtkImageData> image = frame;
        if (dimensions[0] < m_video->width() || dimensions[1] < m_video->height() ||
            dimensions[0] > m_video->width() + 1 || dimensions[1] > m_video->height() + 1)
        {
            // The window was resized mid-export: scale to the video's size.
            vtkNew<vtkImageResize> resize;
            resize->SetInputData(frame);
            resize->SetOutputDimensions(m_video->width(), m_video->height(), 1);
            resize->Update();
            image = resize->GetOutput();
            image->GetDimensions(dimensions);
        }
        m_video->write(VideoFrame{dimensions[0], dimensions[1], 3, static_cast<std::size_t>(dimensions[0]) * 3,
                                  static_cast<const std::uint8_t *>(image->GetScalarPointer()), true});
    }

    void Visualizer::finishVideoExport(bool cancelled)
    {
        if (!m_video_exporting)
            return;
        m_video_exporting = false;
        hideMessage();
        // Released first, so the export is over even if finishing throws.
        const std::unique_ptr<VideoWriter> video = std::move(m_video);
        if (!video)
            return;
        try
        {
            video->finish();
        }
        catch (const std::exception &e)
        {
            internal::error() << "Video export failed: " << e.what();
            sendMessage("Video export failed", 3000);
            return;
        }
        const std::string summary = video->path().string() + " (" + std::to_string(video->frames()) + " frames)";
        if (m_verbose)
            internal::info() << (cancelled ? "Video export cancelled; saved " : "Video saved: ") << summary;
        sendMessage((cancelled ? "Video cancelled, saved: " : "Video saved: ") + summary, 4000);
    }

    void Visualizer::abortVideoExport(const std::string &what)
    {
        m_video_exporting = false;
        m_video.reset(); // finishes the partial file, logging any error
        internal::error() << "Video export failed: " << what;
        sendMessage("Video export failed", 3000);
    }
} // namespace Spacetime::Visualization::Default

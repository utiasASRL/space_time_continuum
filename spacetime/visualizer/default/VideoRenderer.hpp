/**
 * @file VideoRenderer.hpp
 * @brief Default::VideoRenderer: renders a finished run's Scene to an mp4, with no
 *        window, e.g. in a notebook. An Interface::Viewer, so a session runs it like the visualizer
 *        window: `session.start(estimator, renderer); session.join();` estimates, then writes
 *        one video frame per estimation tick of the run.
 *
 *        The scene is drawn into an offscreen VTK render window. VTK 9.4 and later pick its
 *        OpenGL backend when it is created: X if a display is available, else EGL, else OSMesa
 *        (e.g. `apt-get install libosmesa6` on a machine with no GPU or display). An older VTK
 *        built for X only needs a display (open() throws without one).
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_VIDEORENDERER_HPP
#define SPACETIME_VISUALIZER_DEFAULT_VIDEORENDERER_HPP

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/interface/Viewer.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Scene.hpp>

namespace Spacetime::Visualization::Default
{
    /// Where and how large VideoRenderer writes its video.
    struct VideoOptions
    {
        std::filesystem::path path = "video.mp4"; ///< Output mp4; its parent folders are created and an existing file is overwritten.
        int width = 1280;                         ///< Frame width [pixels]; rounded down to an even number.
        int height = 720;                         ///< Frame height [pixels]; rounded down to an even number.
    };

    /**
     * @brief Renders a run to a video (see the file comment). Lifecycle, driven by a session:
     *        open() builds the views, beginPlayback() sets the range, run() renders it;
     *        requestClose() at any time. Offline only. Use it from one thread (the session's
     *        control thread); only requestClose() is safe from any thread.
     */
    class VideoRenderer : public Scene, public Interface::Viewer
    {
    public:
        /// Adds the views to the scene and binds their data sources. Run once by open().
        using BuildFn = std::function<void(Scene &)>;

        /**
         * @param options Display options: the first camera (if any) is the video's viewpoint (without
         *        one, the camera looks from CameraOptions' default direction and is fitted to
         *        everything the run shows), and
         *        the video has one frame per `estimation_period` of the run, played at
         *        1 / estimation_period fps (real time).
         * @param video Output file and frame size.
         * @param build See BuildFn.
         * @throws std::invalid_argument if `options.online`, `options.estimation_period` is not
         *         positive, or the frame size is under 2 x 2 pixels.
         */
        VideoRenderer(VisualizerOptions options, VideoOptions video, BuildFn build);

        /**
         * @brief Creates the offscreen render window and runs `build`.
         * @param on_closed Called once rendering ends, for whatever reason (see run()).
         * @throws std::logic_error if already opened; std::runtime_error if VTK cannot render
         *         here (an X-only VTK without a display); whatever `build` throws.
         */
        void open(ClosedCallback on_closed = nullptr);

        /// Interface::Viewer: as open(on_closed); `build` reads the estimator itself.
        void open(Estimator &estimator, ClosedCallback on_closed) override;

        /// Interface::Viewer: always false (a video replays a finished run).
        bool isOnline() const override { return false; }

        /// Interface::Viewer: the range [start_time, end_time] run() renders.
        void beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source) override;

        /**
         * @brief Renders every estimation tick of the range (start + k * period, up to the end)
         *        and writes the video; returns 0. Stops early, keeping the frames rendered so
         *        far, after requestClose(); renders nothing if it came first. Calls `on_closed`.
         * @throws std::logic_error before open(), or without beginPlayback() or requestClose();
         *         std::runtime_error if the video cannot be written (e.g. no ffmpeg on PATH).
         */
        int run() override;

        /// Interface::Viewer: stops run() after the current frame. Safe from any thread.
        void requestClose() override { m_close_requested = true; }

        /// Frames written by run().
        std::size_t framesWritten() const { return m_frames_written; }
        /// The output file.
        const std::filesystem::path &path() const { return m_video.path; }
        /// The video's (even) frame width and height [pixels].
        int width() const { return m_video.width; }
        int height() const { return m_video.height; }

    private:
        VideoOptions m_video;
        BuildFn m_build;
        ClosedCallback m_on_closed;
        bool m_opened = false;
        bool m_closed = false;
        std::optional<std::pair<double, double>> m_range;
        std::atomic<bool> m_close_requested{false};
        std::size_t m_frames_written = 0;

        /// Calls on_closed, once.
        void close();
        /// Without a configured camera: looks from CameraOptions' default direction, backed off to fit what every tick of [start, end] shows.
        void fitCameraToRun(double start, double end);
    };
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_VIDEORENDERER_HPP

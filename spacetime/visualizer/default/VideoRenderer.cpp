#include <spacetime/visualizer/default/VideoRenderer.hpp>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <utility>

#include <vtkAutoInit.h>
#include <vtkCamera.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkRenderWindow.h>
#include <vtkRenderingOpenGLConfigure.h>
#include <vtkWindowToImageFilter.h>
VTK_MODULE_INIT(vtkRenderingOpenGL2); // vtkRenderWindow::New() returns its OpenGL window

#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/visualizer/default/VideoWriter.hpp>

namespace Spacetime::Visualization::Default
{
    namespace
    {
        /// Throws if VTK can only render through X and there is no display.
        void requireRenderingBackend()
        {
#if defined(VTK_USE_X) && !defined(VTK_OPENGL_HAS_EGL) && !defined(VTK_OPENGL_HAS_OSMESA)
            const char *display = std::getenv("DISPLAY");
            if (!display || !*display)
                throw std::runtime_error("VideoRenderer: this VTK renders through X only, and DISPLAY is not set. Use a VTK with EGL or "
                                         "OSMesa (e.g. VTK >= 9.4's pip wheel), or a virtual display (Xvfb).");
#endif
        }
    } // namespace

    VideoRenderer::VideoRenderer(VisualizerOptions options, VideoOptions video, BuildFn build)
        : Scene(std::move(options)), m_video(std::move(video)), m_build(std::move(build))
    {
        if (m_options.online)
            throw std::invalid_argument("VideoRenderer: a video replays a finished run; options.online must be false.");
        if (!(m_options.estimation_period > 0.0))
            throw std::invalid_argument("VideoRenderer: options.estimation_period (the estimator's tick period) must be positive.");
        m_video.width &= ~1;
        m_video.height &= ~1;
        if (m_video.width <= 0 || m_video.height <= 0)
            throw std::invalid_argument("VideoRenderer: the frame size must be at least 2 x 2 pixels.");
        m_playback.pause(); // run() seeks to each tick itself
    }

    VideoRenderer::VideoRenderer(Estimator &estimator, VisualizerOptions options, VideoOptions video, BuildFn build)
        : Scene(withEstimatorWindow(std::move(options), estimator)), mp_estimator(&estimator), m_video(std::move(video)), m_build(std::move(build))
    {
        if (m_options.online)
            throw std::invalid_argument("VideoRenderer: a video replays a finished run; options.online must be false.");
        m_video.width &= ~1;
        m_video.height &= ~1;
        if (m_video.width <= 0 || m_video.height <= 0)
            throw std::invalid_argument("VideoRenderer: the frame size must be at least 2 x 2 pixels.");
        m_playback.pause(); // run() seeks to each tick itself
    }

    void VideoRenderer::setEstimationPeriod(double period)
    {
        if (!m_opened && !(m_options.estimation_period > 0.0))
            m_options.estimation_period = period;
    }

    void VideoRenderer::open(ClosedCallback on_closed)
    {
        if (m_opened)
            throw std::logic_error("VideoRenderer::open: already opened.");
        if (!(m_options.estimation_period > 0.0))
            throw std::invalid_argument("VideoRenderer: options.estimation_period (the estimator's tick period) must be positive; "
                                        "a session sets it from its period.");
        m_opened = true;
        m_on_closed = std::move(on_closed);
        try
        {
            requireRenderingBackend();
            vtkSmartPointer<vtkRenderWindow> window = vtkSmartPointer<vtkRenderWindow>::New();
            window->SetOffScreenRendering(1);
            window->SetSize(m_video.width, m_video.height);
            window->SetWindowName("spacetime video");
            attachRenderWindow(window);
            initScene();
            if (mp_estimator)
                addModelViews(*mp_estimator);
            if (m_build)
                m_build(*this);
            renderScene(); // surfaces an OpenGL failure now, in Session.start
        }
        catch (...)
        {
            close();
            throw;
        }
    }

    void VideoRenderer::open(Estimator &estimator, ClosedCallback on_closed)
    {
        if (mp_estimator && mp_estimator != &estimator)
            throw std::invalid_argument("VideoRenderer::open: opened on another estimator than the one it was built from.");
        if (!m_opened && m_options.estimator_window == -1.0 && !estimator.isBatch())
            m_options.estimator_window = estimator.smootherLag();
        open(std::move(on_closed));
    }

    void VideoRenderer::beginPlayback(double start_time, double end_time, LiveTimeSource)
    {
        m_range = std::make_pair(start_time, end_time);
        setTimeRange(start_time, end_time);
    }

    int VideoRenderer::run()
    {
        if (!m_opened)
            throw std::logic_error("VideoRenderer::run: call open() first.");
        if (m_closed)
            return 0;
        if (m_close_requested)
        {
            close();
            return 0;
        }
        if (!m_range)
            throw std::logic_error("VideoRenderer::run: call beginPlayback() (or requestClose()) first.");

        try
        {
            const auto [start, end] = *m_range;
            VideoWriter writer(m_video.path, m_video.width, m_video.height, 1.0 / m_options.estimation_period); // first: fails at once without ffmpeg
            if (m_options.cameras.empty())
                fitCameraToRun(start, end);
            vtkNew<vtkWindowToImageFilter> grab;
            grab->SetInput(mp_renWin);
            grab->SetInputBufferTypeToRGB(); // the background's alpha is not wanted in the video
            grab->ReadFrontBufferOff();      // offscreen: read the buffer just rendered
            grab->ShouldRerenderOff();
            for (std::size_t k = 0; !m_close_requested; k++)
            {
                const std::optional<double> time = tickTime(start, end, m_options.estimation_period, k);
                if (!time)
                    break;
                m_playback.seek(*time);
                updateViews(m_playback.displayedTime());
                renderScene();
                grab->Modified();
                grab->Update();
                vtkImageData *image = grab->GetOutput();
                int dimensions[3];
                image->GetDimensions(dimensions);
                writer.write(VideoFrame{dimensions[0], dimensions[1], 3, static_cast<std::size_t>(dimensions[0]) * 3,
                                        static_cast<const std::uint8_t *>(image->GetScalarPointer()), true});
                m_frames_written++;
            }
            writer.finish();
            internal::info() << "Video saved: " << m_video.path << " (" << m_frames_written << " frames)";
        }
        catch (...)
        {
            close();
            throw;
        }
        close();
        return 0;
    }

    void VideoRenderer::fitCameraToRun(double start, double end)
    {
        // Everything any tick shows, so the camera need not move.
        double bounds[6] = {1, -1, 1, -1, 1, -1};
        for (std::size_t k = 0;; k++)
        {
            const std::optional<double> time = tickTime(start, end, m_options.estimation_period, k);
            if (!time)
                break;
            m_playback.seek(*time);
            updateViews(m_playback.displayedTime());
            double tick_bounds[6];
            mp_ren->ComputeVisiblePropBounds(tick_bounds);
            if (tick_bounds[0] > tick_bounds[1])
                continue; // nothing visible
            for (int axis = 0; axis < 3; axis++)
                if (bounds[2 * axis] > bounds[2 * axis + 1])
                    bounds[2 * axis] = tick_bounds[2 * axis], bounds[2 * axis + 1] = tick_bounds[2 * axis + 1];
                else
                    bounds[2 * axis] = std::min(bounds[2 * axis], tick_bounds[2 * axis]),
                    bounds[2 * axis + 1] = std::max(bounds[2 * axis + 1], tick_bounds[2 * axis + 1]);
        }
        if (bounds[0] > bounds[1])
            return;
        // From CameraOptions' default direction (front, slightly above, z up), backed off to fit.
        const VisualizerOptions::CameraOptions view;
        vtkCamera *camera = mp_ren->GetActiveCamera();
        camera->SetFocalPoint(view.focal_point.data());
        camera->SetPosition(view.position.data());
        camera->SetViewUp(view.view_up.data());
        mp_ren->ResetCamera(bounds);
    }

    void VideoRenderer::close()
    {
        if (m_closed)
            return;
        m_closed = true;
        if (auto on_closed = std::move(m_on_closed))
            on_closed();
    }
} // namespace Spacetime::Visualization::Default

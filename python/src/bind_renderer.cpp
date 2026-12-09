/**
 * @file bind_renderer.cpp
 * @brief spacetime.visualizer, the windowless part: the display options and VideoRenderer, a ViewerBase
 *        a session runs (session.start(estimator, renderer); session.join()) that writes the run
 *        to an mp4 without a window, e.g. in a notebook. Its views are those the Visualizer window
 *        draws (see scene_spec.hpp), built in C++ once the renderer is opened.
 */

#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/interface/ViewerBase.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/VideoRenderer.hpp>

#include "common.hpp"
#include "scene_spec.hpp"

namespace SpacetimePython
{
    namespace
    {
        /**
         * Renders a finished run to a video, with no window: add what to draw (as for the
         * Visualizer), then session.start(estimator, renderer) and session.join(). A ViewerBase,
         * through a C++ Default::VideoRenderer created when the session opens it.
         */
        class VideoRenderer : public Spacetime::Interface::ViewerBase
        {
        public:
            VideoRenderer(Vis::VisualizerOptions options, std::string path, int width, int height, Spacetime::Estimator *estimator = nullptr)
                : m_options(std::move(options)), m_video{std::filesystem::path(path), width, height}, m_spec("VideoRenderer", m_options),
                  mp_estimator(estimator)
            {
                try
                {
                    // Validates now, so the error points at this call (the period comes from the session).
                    if (estimator)
                        Vis::Default::VideoRenderer check(*estimator, m_options, m_video, nullptr);
                    else
                        Vis::Default::VideoRenderer check(m_options, m_video, nullptr);
                }
                catch (const std::invalid_argument &error)
                {
                    throw py::value_error(error.what());
                }
            }

            /// ViewerBase: builds the views. Called by Session.start, without the GIL.
            void open(Spacetime::Estimator &estimator, ClosedCallback on_closed) override
            {
                if (m_renderer)
                    throw std::runtime_error("VideoRenderer: already opened (by Session.start); a renderer renders one run.");
                if (mp_estimator && mp_estimator != &estimator)
                    throw py::value_error("VideoRenderer: opened on another estimator than the one it was built from.");
                if (!(m_run.period > 0.0))
                    throw py::value_error("VideoRenderer: the run's period must be positive (a session sets it from its period).");
                m_spec.lock();
                m_renderer = std::make_unique<Vis::Default::VideoRenderer>(m_options, m_video, [this, &estimator](Vis::Default::Scene &scene)
                                                                           { m_spec.buildViews(scene, estimator, mp_estimator != nullptr); });
                m_renderer->setRunInfo(m_run);
                m_renderer->open(std::move(on_closed));
            }

            /// ViewerBase: the run rendered (its period and estimator window), given by the session. A video replays a finished run, so a real-time session cannot be rendered.
            void setRunInfo(const Spacetime::Interface::RunInfo &run) override
            {
                if (run.real_time)
                    throw py::value_error("VideoRenderer: a video replays a finished run; it cannot render a real-time session "
                                          "(SessionOptions.real_time must be False).");
                if (m_renderer)
                    throw std::runtime_error("VideoRenderer: already opened (by Session.start).");
                m_run = run;
            }

            bool isOnline() const override { return false; }

            void beginPlayback(double start_time, double end_time, LiveTimeSource live_time_source) override
            {
                requireOpened();
                m_renderer->beginPlayback(start_time, end_time, std::move(live_time_source));
            }

            /// ViewerBase: renders the video. Called by Session.join, without the GIL.
            int run() override
            {
                requireOpened();
                return m_renderer->run();
            }

            void requestClose() override
            {
                if (m_renderer)
                    m_renderer->requestClose();
            }

            SceneSpec &spec() { return m_spec; }
            const SceneSpec &spec() const { return m_spec; }

            std::size_t framesWritten() const { return m_renderer ? m_renderer->framesWritten() : 0; }
            std::string path() const { return m_video.path.string(); }
            int width() const { return m_video.width & ~1; }
            int height() const { return m_video.height & ~1; }

        private:
            Vis::VisualizerOptions m_options;
            Vis::Default::VideoOptions m_video;
            Spacetime::Interface::RunInfo m_run; ///< See setRunInfo.
            SceneSpec m_spec;
            Spacetime::Estimator *mp_estimator; ///< Whose models are drawn, if built from an estimator.
            std::unique_ptr<Vis::Default::VideoRenderer> m_renderer;

            void requireOpened() const
            {
                if (!m_renderer)
                    throw std::runtime_error("VideoRenderer: not opened; give it to Session.start(estimator, renderer).");
            }
        };
    } // namespace

    void bindRenderer(py::module_ &m)
    {
        using Vis::VisualizerOptions;
        using CameraOptions = VisualizerOptions::CameraOptions;
        using RobotOptions = VisualizerOptions::RobotOptions;

        py::class_<CameraOptions>(m, "CameraOptions", "A camera viewpoint, in the world frame.")
            .def(py::init<>())
            .def_readwrite("position", &CameraOptions::position, "Camera position [m].")
            .def_readwrite("focal_point", &CameraOptions::focal_point, "The point looked at [m].")
            .def_readwrite("view_up", &CameraOptions::view_up, "The up direction.");

        py::class_<RobotOptions>(m, "RobotOptions", "How the robot views are drawn.")
            .def(py::init<>())
            .def_readwrite("radius", &RobotOptions::radius, "Backbone tube radius [m]; also scales the node frames.")
            .def_readwrite("spatial_interpolation_points", &RobotOptions::spatial_interpolation_points,
                           "Extra backbone points drawn between each pair of adjacent nodes at startup (0 to 10; [ and ] adjust it at runtime). "
                           "Visualizer() and VideoRenderer() raise ValueError above 10.");

        using GroundPlaneOptions = Vis::GroundPlaneOptions;
        py::class_<GroundPlaneOptions>(m, "GroundPlaneOptions",
                                       "A square ground plane, drawn only when added (addGroundPlane; "
                                       "see utilities.ConfigLoader.loadGroundPlaneOptions).")
            .def(py::init<>())
            .def(py::init([](const Eigen::Vector3d &normal, const Eigen::Vector3d &position, double size)
                          { return GroundPlaneOptions{normal, position, size}; }),
                 py::arg("normal") = Eigen::Vector3d::UnitZ().eval(), py::arg("position") = Eigen::Vector3d::Zero().eval(), py::arg("size") = 1.0)
            .def_readwrite("normal", &GroundPlaneOptions::normal, "Plane normal (world frame); nonzero, need not be unit length.")
            .def_readwrite("position", &GroundPlaneOptions::position, "Centre of the plane [m].")
            .def_readwrite("size", &GroundPlaneOptions::size, "Side length of the square [m]; positive.");

        using MeshOptions = Vis::MeshOptions;
        py::class_<MeshOptions>(m, "MeshOptions",
                                "How an STL mesh is drawn (addSTL), attached to a robot or fixed in the scene: scaled in its own frame, then "
                                "placed by `offset`, in `color` and `opacity`.")
            .def(py::init<>())
            .def(py::init([](double scale, const gtsam::Pose3 &offset, std::optional<Eigen::Vector3d> color, double opacity)
                          { return MeshOptions{scale, offset, std::move(color), opacity}; }),
                 py::arg("scale") = 1.0, py::arg("offset") = gtsam::Pose3(), py::arg("color") = py::none(), py::arg("opacity") = 1.0)
            .def_readwrite("scale", &MeshOptions::scale, "Uniform scale of the mesh in its own frame (e.g. 0.001 for a mesh in millimetres); positive.")
            .def_readwrite("offset", &MeshOptions::offset,
                           "Where the mesh's frame sits (gtsam.Pose3): relative to the robot's frame at its arclength (point_T_mesh), or in "
                           "the world (world_T_mesh) for a scene mesh.")
            .def_readwrite("color", &MeshOptions::color, "RGB, each in [0, 1], or None for VTK's default (white).")
            .def_readwrite("opacity", &MeshOptions::opacity, "In (0, 1]: 1 is opaque.");

        py::class_<VisualizerOptions>(m, "VisualizerOptions", "Display options of the visualizer and the video renderer (see utilities.ConfigLoader.loadVisualizerOptions).")
            .def(py::init<>())
            .def_readwrite("cameras", &VisualizerOptions::cameras,
                           "The first is the interactive view (and the video's viewpoint), the rest only extra recorded screenshots; empty: "
                           "the window starts at CameraOptions' default viewpoint, and R and the video fit its direction to the scene. A copy: assign the whole list.")
            .def_readwrite("robot", &VisualizerOptions::robot, "Applied to every robot added with addPrior.")
            .def_readwrite("show_world_frame", &VisualizerOptions::show_world_frame, "Draw the world coordinate frame.")
            .def_readwrite("show_diagnostics_label", &VisualizerOptions::show_diagnostics_label, "Show the diagnostics overlay at startup (H toggles it).")
            .def_readwrite("show_timeline_widget", &VisualizerOptions::show_timeline_widget, "Show the timeline at startup (Y toggles it).")
            .def_readwrite("stale_timeout", &VisualizerOptions::stale_timeout, "Seconds after its last data before a non-static view is hidden.");

        auto renderer = py::classh<VideoRenderer, Spacetime::Interface::ViewerBase>(
            m, "VideoRenderer",
            "Renders a finished run to an mp4 with no window (e.g. in a notebook), a ViewerBase: add what to draw (as for the Visualizer), "
            "then session.start(estimator, renderer) and session.join(), which estimates and then writes one frame per estimation "
            "tick, at 1 / the session's period fps (real time), from the first configured camera (or one fitted to the scene). "
            "Needs ffmpeg on PATH. Without a display VTK renders through EGL or, failing that, OSMesa (e.g. `apt-get install "
            "libosmesa6`). Renders one run.");
        renderer
            .def(py::init([](Spacetime::Estimator &estimator, std::string path, Vis::VisualizerOptions options, int width, int height)
                          { return std::make_shared<VideoRenderer>(std::move(options), std::move(path), width, height, &estimator); }),
                 py::arg("estimator"), py::arg("path") = "video.mp4", py::arg("options") = Vis::VisualizerOptions(), py::arg("width") = 1280,
                 py::arg("height") = 720, py::keep_alive<1, 2>(),
                 "Draws `estimator`'s models (those it has when Session.start opens the renderer), attached to anything added to the "
                 "renderer too. The session gives it its period (one frame per tick). ValueError if "
                 "the size is under 2 x 2; a real-time session raises ValueError at Session.start (a video replays a finished run).")
            .def(py::init<Vis::VisualizerOptions, std::string, int, int>(), py::arg("options"), py::arg("path"), py::arg("width") = 1280,
                 py::arg("height") = 720,
                 "`path`: the mp4 to write (its folders are created). `width` x `height`: the frame size [pixels], rounded down to even "
                 "numbers. ValueError unless the size is at least 2 x 2. The session gives it its period (one frame per tick).")
            .def_property_readonly("path", &VideoRenderer::path, "The mp4 written.")
            .def_property_readonly("width", &VideoRenderer::width, "Frame width [pixels].")
            .def_property_readonly("height", &VideoRenderer::height, "Frame height [pixels].")
            .def("framesWritten", &VideoRenderer::framesWritten, "Frames written by the run (0 before it).");
        defSceneMethods(renderer);
    }
} // namespace SpacetimePython

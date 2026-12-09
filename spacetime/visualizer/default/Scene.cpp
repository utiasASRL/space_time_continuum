#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <vtkAutoInit.h>
#include <vtkCamera.h>
#include <vtkContext2D.h>
#include <vtkContextItem.h>
#include <vtkLightKit.h>
#include <vtkObjectFactory.h>
VTK_MODULE_INIT(vtkRenderingOpenGL2);
VTK_MODULE_INIT(vtkRenderingContextOpenGL2); // the 2D context the overlays are drawn with
VTK_MODULE_INIT(vtkRenderingFreeType);       // its text
VTK_MODULE_INIT(vtkInteractionStyle);

#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/ModelViews.hpp>
#include <spacetime/visualizer/default/utilities.hpp>

namespace Spacetime::Visualization::Default
{
    /// The 2D context item that paints a Scene's overlays.
    class OverlayLayer : public vtkContextItem
    {
    public:
        static OverlayLayer *New();
        vtkTypeMacro(OverlayLayer, vtkContextItem);
        Default::Scene *owner = nullptr; // (vtkAbstractContextItem has a member named Scene)

        bool Paint(vtkContext2D *painter) override
        {
            if (owner)
                owner->paintOverlays(painter);
            return true;
        }
    };
    vtkStandardNewMacro(OverlayLayer);

    namespace
    {
        /// Folds the wall time since `start` into the running `average` (see Scene::kFrameTimeSmoothing).
        void smooth(double &average, std::chrono::steady_clock::time_point start, double weight)
        {
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            average += weight * (seconds - average);
        }
    } // namespace

    Scene::Scene(VisualizerOptions options, RunInfo run)
        : m_options(std::move(options)), m_run(run), mp_ren(vtkSmartPointer<vtkRenderer>::New()), m_playback(run.real_time)
    {
        mp_context_scene = vtkSmartPointer<vtkContextScene>::New();
        vtkNew<OverlayLayer> layer;
        layer->owner = this;
        mp_context_scene->AddItem(layer);
        mp_context_actor = vtkSmartPointer<vtkContextActor>::New();
        mp_context_actor->SetScene(mp_context_scene);
        mp_ren->AddActor(mp_context_actor);

        // Phase delay: draw objects at (playback time - delay) to inspect earlier points in the estimator window.
        if (m_run.estimator_window > 0)
            m_playback.setMaxDelay(m_run.estimator_window);
    }

    void Scene::setRunInfo(const RunInfo &run)
    {
        if (run.real_time != m_run.real_time)
            throw std::invalid_argument("Scene::setRunInfo: the playback mode (real_time) is fixed when the scene is built.");
        m_run = run;
        if (m_run.estimator_window > 0)
            m_playback.setMaxDelay(m_run.estimator_window);
    }

    void Scene::bindShortcut(Key key, std::function<void()> fn)
    {
        m_key_bindings.addHandler(key, std::move(fn));
    }

    void Scene::bindToggleShortcut(Key key, std::function<void()> toggleFn, std::function<bool()> stateFn, const std::string &label)
    {
        bindShortcut(key, std::move(toggleFn));
        if (m_key_bindings.addToggleState(key, std::move(stateFn)))
            addToggleRow(key, label);
    }

    vtkSmartPointer<vtkPolyDataMapper> Scene::unitSphereMapper()
    {
        if (!mp_unit_sphere_mapper)
            mp_unit_sphere_mapper = Utilities::createUnitSphereMapper();
        return mp_unit_sphere_mapper;
    }

    vtkSmartPointer<vtkPolyDataMapper> Scene::unitCylinderMapper()
    {
        if (!mp_unit_cylinder_mapper)
            mp_unit_cylinder_mapper = Utilities::createUnitCylinderMapper();
        return mp_unit_cylinder_mapper;
    }

    vtkSmartPointer<vtkPolyDataMapper> Scene::frameMapper(double cylinderRadius, double totalLength)
    {
        auto &mapper = m_frame_mappers[{cylinderRadius, totalLength}];
        if (!mapper)
            mapper = Utilities::createFrameMapper(cylinderRadius, totalLength);
        return mapper;
    }

    void Scene::setTimeRange(double start_time, double end_time)
    {
        m_time_range_start = start_time;
        m_time_range_end = end_time;
        m_playback.setTimeBounds(start_time, end_time); // offline only; harmless in online mode, whose tick() never checks these bounds
        m_playback.seek(start_time);                    // offline only; ignored in online mode
    }

    void Scene::updateViews(double time)
    {
        const auto start = std::chrono::steady_clock::now();
        const double query_time = time - m_playback.delay();
        for (const auto &fn : m_visualizables)
            fn(query_time, time);
        smooth(m_update_seconds, start, kFrameTimeSmoothing);
    }

    Scene::SnapshotSource Scene::snapshotSource(Estimator &estimator)
    {
        if (m_run.real_time)
            return [&estimator](double)
            { return estimator.getSnapshot(); };
        if (!mp_recorded_estimator)
        {
            mp_snapshot_history = std::make_shared<Interface::SnapshotHistory>();
            // The callback keeps the history alive itself: it runs on the estimator's thread.
            mp_snapshot_subscription = estimator.addSnapshotCallback([history = mp_snapshot_history](const std::shared_ptr<const EstimatorSnapshot> &snapshot)
                                                                   { history->record(snapshot); });
            mp_recorded_estimator = &estimator;
        }
        else if (mp_recorded_estimator != &estimator)
            throw std::logic_error("Scene::snapshotSource: the scene already records another estimator's snapshots.");
        return [history = mp_snapshot_history, &estimator](double estimate_time) -> std::shared_ptr<const EstimatorSnapshot>
        {
            const auto latest = estimator.getSnapshot();
            if (!latest || latest->batch || history->size() == 0)
                return latest; // batch: its one snapshot holds the whole run; nothing recorded: as online
            // A frame's time and the estimate stamped at it come from separate sums of the period: allow for rounding.
            constexpr double kTimeTolerance = 1e-9; // [s]
            return history->at(estimate_time + kTimeTolerance);
        };
    }

    void Scene::renderScene()
    {
        const Size size = windowSize();
        if (size != m_overlay_layout_size)
            layoutOverlays(size);
        const auto start = std::chrono::steady_clock::now();
        mp_ren->ResetCameraClippingRange();
        mp_renWin->Render();
        smooth(m_render_seconds, start, kFrameTimeSmoothing);
    }

    std::optional<double> Scene::tickTime(double start, double end, double period, std::size_t k)
    {
        const double time = start + static_cast<double>(k) * period;
        if (time > end + 1e-9 * std::max(1.0, std::abs(end)))
            return std::nullopt;
        return time;
    }

    void Scene::attachRenderWindow(vtkSmartPointer<vtkRenderWindow> window)
    {
        // VTK needs OpenGL 3.2. Without it (e.g. Windows with no GPU driver, whose own OpenGL is
        // 1.1), rendering crashes rather than fails: check now, with a test context.
        if (!window->SupportsOpenGL())
            throw std::runtime_error("Scene: VTK cannot create an OpenGL 3.2 context here. Install a GPU driver, or a software OpenGL: on "
                                     "Windows, Mesa's llvmpipe opengl32.dll (e.g. from mesa-dist-win); on Linux, OSMesa or EGL "
                                     "(e.g. apt-get install libosmesa6).");
        mp_renWin = std::move(window);
        mp_renWin->AddRenderer(mp_ren);
    }

    void Scene::initScene()
    {
        internal::info() << "Scene::initScene()";
        mp_ren->SetBackground(1., 1., 1.);

        initLights();
        if (m_options.show_world_frame)
            initWorldFrame();

        resetCameraView(/*fit=*/false); // nothing to fit yet: the views are added after
    }

    void Scene::initLights()
    {
        // Key, fill, back and head lights, all moving with the camera: whichever side of the
        // scene the camera looks at is lit, and the headlight keeps nearer surfaces readable.
        vtkNew<vtkLightKit> light_kit;
        light_kit->AddLightsToRenderer(mp_ren);
    }

    void Scene::initWorldFrame()
    {
        mp_ren->AddActor(Utilities::createFrameActor(0.05, 0.01));
    }

    void Scene::resetCameraView(bool fit)
    {
        // Without a configured camera: CameraOptions' default viewpoint, or (fit) its direction backed off to fit the scene.
        const VisualizerOptions::CameraOptions camera = m_options.cameras.empty() ? VisualizerOptions::CameraOptions() : m_options.cameras[0];
        mp_ren->GetActiveCamera()->SetPosition(camera.position(0), camera.position(1), camera.position(2));
        mp_ren->GetActiveCamera()->SetFocalPoint(camera.focal_point(0), camera.focal_point(1), camera.focal_point(2));
        mp_ren->GetActiveCamera()->SetViewUp(camera.view_up(0), camera.view_up(1), camera.view_up(2));
        if (fit && m_options.cameras.empty())
            mp_ren->ResetCamera();
        else
            mp_ren->ResetCameraClippingRange();
    }

    void Scene::addOverlay(Overlay *overlay, std::function<Rect(Size)> layout)
    {
        m_overlays.push_back({overlay, std::move(layout)});
        const Size size = windowSize();
        if (m_overlays.back().layout)
            overlay->setGeometry(m_overlays.back().layout(size));
    }

    void Scene::removeOverlay(const Overlay *overlay)
    {
        m_overlays.erase(std::remove_if(m_overlays.begin(), m_overlays.end(), [overlay](const OverlayEntry &entry)
                                        { return entry.overlay == overlay; }),
                         m_overlays.end());
        if (mp_mouse_grabber == overlay)
            mp_mouse_grabber = nullptr;
    }

    Size Scene::windowSize() const
    {
        if (!mp_renWin)
            return {};
        const int *size = mp_renWin->GetSize();
        return {size[0], size[1]};
    }

    void Scene::layoutOverlays(Size size)
    {
        m_overlay_layout_size = size;
        for (const auto &entry : m_overlays)
            if (entry.layout)
                entry.overlay->setGeometry(entry.layout(size));
    }

    void Scene::paintOverlays(vtkContext2D *painter)
    {
        const Size size = windowSize();
        for (const auto &entry : m_overlays)
            if (entry.overlay->isVisible())
            {
                Canvas canvas(painter, size);
                entry.overlay->paint(canvas);
            }
    }

    bool Scene::mousePress(int x, int y)
    {
        for (auto it = m_overlays.rbegin(); it != m_overlays.rend(); ++it) // topmost first
            if (it->overlay->takesMouseAt(x, y))
            {
                if (it->overlay->mousePress(x, y))
                    mp_mouse_grabber = it->overlay;
                return true;
            }
        return false;
    }

    bool Scene::mouseMove(int x, int y)
    {
        if (!mp_mouse_grabber)
            return false;
        mp_mouse_grabber->mouseMove(x, y);
        return true;
    }

    bool Scene::mouseRelease(int x, int y)
    {
        if (!mp_mouse_grabber)
            return false;
        Overlay *grabber = std::exchange(mp_mouse_grabber, nullptr);
        grabber->mouseRelease(x, y);
        return true;
    }

    bool Scene::mouseWheel(int x, int y, double notches)
    {
        for (auto it = m_overlays.rbegin(); it != m_overlays.rend(); ++it)
            if (it->overlay->takesMouseAt(x, y))
            {
                it->overlay->wheel(x, y, notches);
                return true;
            }
        return false;
    }

    bool Scene::takesMouseAt(int x, int y) const
    {
        return std::any_of(m_overlays.begin(), m_overlays.end(), [x, y](const OverlayEntry &entry)
                           { return entry.overlay->takesMouseAt(x, y); });
    }

    void Scene::sceneClick(int x, int y)
    {
        for (const auto &handler : m_click_handlers)
            handler(x, y);
    }
    void Scene::addModelViews(Estimator &estimator)
    {
        ModelViewRegistry::build(*this, estimator, m_options);
    }
} // namespace Spacetime::Visualization::Default

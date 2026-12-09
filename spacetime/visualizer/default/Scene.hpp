/**
 * @file Scene.hpp
 * @brief Default::Scene: the default backend's scene: a VTK renderer in a render
 *        window, the views drawn in it (3D, and 2D overlays), their key bindings and the playback
 *        state driving them. The window (Default::Visualizer) and the headless
 *        Default::VideoRenderer are each a Scene with a render window of their own.
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_SCENE_HPP
#define SPACETIME_VISUALIZER_DEFAULT_SCENE_HPP

#include <concepts>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <vtkContextActor.h>
#include <vtkContextScene.h>
#include <vtkPolyDataMapper.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkSmartPointer.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/EstimatorSnapshot.hpp>
#include <spacetime/interface/SnapshotHistory.hpp>
#include <spacetime/interface/ViewerBase.hpp>
#include <spacetime/visualizer/PlaybackController.hpp>
#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Key.hpp>
#include <spacetime/visualizer/default/KeyBindingRegistry.hpp>
#include <spacetime/visualizer/default/Overlay.hpp>
#include <spacetime/visualizer/default/Visualizable.hpp>

namespace Spacetime::Visualization::Default
{
    class Scene;

    /// A view Scene::addVisualizable accepts: drawn once into the scene by visualize(), then updated every frame.
    template <typename T>
    concept IsSceneVisualizable = requires(T a, Scene &scene, double time) {
        { a.visualize(scene) } -> std::same_as<void>;
        { a.updateVisualization(time, time) } -> std::same_as<void>;
    };

    /// What a Visualizer (a Scene) accepts: the same as IsSceneVisualizable.
    template <typename T>
    concept IsVisualizable = IsSceneVisualizable<T>;

    /// An IsVisualizable that also reports a name and can toggle its own visibility.
    template <typename T>
    concept IsVisualizableWithToggle = IsVisualizable<T> && requires(T a) {
        { a.info(true) } -> std::same_as<std::string>;
        { a.toggleVisibility() } -> std::same_as<void>;
    };

    /// What the scene shows of a run (its period, real-time mode and estimator window), which a session gives its viewer.
    using RunInfo = Interface::RunInfo;

    /**
     * @brief The 3D scene every default-backend view is drawn into (see the file comment). A
     *        derived class gives it a render window (attachRenderWindow), then calls initScene().
     *        Not thread-safe: use it on one thread.
     *
     *        Key bindings: views bind keys with bindShortcut / bindToggleShortcut. The scene
     *        records them (pressKey runs a key's handlers, as the window's key presses do); the
     *        window also lists the controls in its diagnostics panel, through the virtual hooks.
     */
    class Scene
    {
    public:
        /**
         * @param options Display options.
         * @param run The run shown (see Interface::RunInfo), which a session gives its viewer
         *        (Interface::ViewerBase::setRunInfo). `run.real_time` fixes the playback mode for
         *        the scene's lifetime: true follows the live estimate (online), false replays a
         *        finished run (offline). `run.estimator_window` bounds the display delay, and
         *        `run.period` is the step between ticks (offline: arrow keys, video frames).
         */
        explicit Scene(VisualizerOptions options = VisualizerOptions(), RunInfo run = RunInfo());
        virtual ~Scene() = default;

        Scene(const Scene &) = delete;
        Scene &operator=(const Scene &) = delete;

        /// Applies the configured stale timeout (for Visualization::Visualizable subclasses), calls `visualizable->visualize(*this)` and registers it for per-frame updates. Keeps it alive for the scene's lifetime.
        template <IsSceneVisualizable T>
        void addVisualizable(std::shared_ptr<T> visualizable)
        {
            if constexpr (std::derived_from<T, Visualization::Visualizable>)
                visualizable->setStaleTimeout(m_options.stale_timeout);
            visualizable->visualize(*this);
            registerUpdate(visualizable);
        }

        /// Adds a line to the controls list (the window's diagnostics panel); a no-op without one. A label already added is not repeated.
        virtual void addControlInfo(const std::string &label) {}

        /**
         * @brief Binds `fn` to `key`. Binding the same key more than once runs every bound fn on
         *        each press (see KeyBindingRegistry). Meant for a view's own visualize().
         */
        virtual void bindShortcut(Key key, std::function<void()> fn);

        /**
         * @brief Binds `toggleFn` to `key` plus a controls-list row showing the live value as 1/0.
         *        Toggles sharing a key (e.g. several sensors of one type) share that key's single
         *        row, labelled by the first binding, which reads 1 only while every one of them is on.
         */
        void bindToggleShortcut(Key key, std::function<void()> toggleFn, std::function<bool()> stateFn, const std::string &label);

        /// Runs every handler bound to `key`, as a key press would.
        void pressKey(Key key) const { m_key_bindings.dispatch(key); }
        /// Whether `key` has a handler bound.
        bool isBound(Key key) const { return m_key_bindings.isBound(key); }

        /// The snapshot a view draws for an estimate time (see ContinuumRobot::bindSnapshotSource).
        using SnapshotSource = std::function<std::shared_ptr<const EstimatorSnapshot>(double)>;

        /**
         * @brief The snapshot source views of `estimator` should bind (e.g.
         *        ContinuumRobot::bindSnapshotSource). Online: the estimator's latest snapshot.
         *        Offline: the snapshot published at or before the estimate time, so a replay
         *        draws what the estimator had then, even once a fixed-lag smoother has
         *        marginalized it (its latest snapshot only holds the last window). The scene
         *        records every snapshot `estimator` publishes from the first call on, so call it
         *        before estimation starts (e.g. in a viewer's open(), where views are built);
         *        until any is recorded, and in batch mode (whose one snapshot holds the whole
         *        run), it gives the latest. The returned source reads `estimator`, so call it
         *        only while `estimator` exists (recording stops with the scene, whichever goes
         *        first). One estimator per scene (std::logic_error for another).
         */
        SnapshotSource snapshotSource(Estimator &estimator);

        /**
         * @brief Adds the views of every model of `estimator` that has one (robots, end
         *        effectors, joints, pose sensors, and whatever else is registered; see
         *        ModelViewRegistry), reading its snapshots. Call it once the models are added.
         */
        void addModelViews(Estimator &estimator);

        /// Records `view` as the view drawn for `model` (ModelViewRegistry's robot builders do), so
        /// that code adding views later can attach to it (see Default::robotView).
        void recordModelView(const Types::Model &model, std::shared_ptr<Visualizable> view) { m_model_views[&model] = std::move(view); }
        /// The view recorded for `model` (see recordModelView), or null.
        std::shared_ptr<Visualizable> modelView(const Types::Model &model) const
        {
            const auto it = m_model_views.find(&model);
            return it == m_model_views.end() ? nullptr : it->second;
        }

        /// Whether the scene tracks live estimator state (true) or replays a finished run (false).
        bool isOnline() const { return m_run.real_time; }
        /// The display options.
        const VisualizerOptions &options() const { return m_options; }
        /// The run shown (see the constructor).
        const RunInfo &runInfo() const { return m_run; }

        /// Adds a VTK actor (any type vtkRenderer::AddActor accepts) to the scene.
        template <typename T>
        void addActor(const T &actor)
        {
            mp_ren->AddActor(actor);
        }
        /// The scene's renderer.
        vtkRenderer *getRenderer() { return mp_ren; }
        /// The render window, or nullptr before attachRenderWindow.
        vtkRenderWindow *getRenderWindow() { return mp_renWin; }

        /// One unit-sphere mapper (Utilities::createUnitSphereMapper) for every view to share, created on first use, so many spheres don't each upload their own copy of it.
        vtkSmartPointer<vtkPolyDataMapper> unitSphereMapper();
        /// One unit-cylinder mapper (Utilities::createUnitCylinderMapper) for every view to share, created on first use.
        vtkSmartPointer<vtkPolyDataMapper> unitCylinderMapper();
        /// One frame mapper (Utilities::createFrameMapper) per size for every view to share, created on first use.
        vtkSmartPointer<vtkPolyDataMapper> frameMapper(double cylinderRadius, double totalLength);

        /// The play/pause/seek/speed/delay state driving each frame.
        PlaybackController &playback() { return m_playback; }

        /// Establishes the range playback and seeking clamp to (offline), and seeks to `start_time` (offline).
        virtual void setTimeRange(double start_time, double end_time);
        /// Online only: the time PlaybackController tracks while playing (see PlaybackController::setLiveTimeSource).
        void setLiveTimeSource(std::function<double()> now_fn) { m_playback.setLiveTimeSource(std::move(now_fn)); }

        /// Moves the camera to the first configured camera. Without one: to CameraOptions' default viewpoint, or, with
        /// `fit`, to its direction backed off to fit everything shown (R). Does not render.
        void resetCameraView(bool fit = true);

        /**
         * @brief Draws `overlay` over the 3D view, after (on top of) those added before; it is laid
         *        out by `layout` (its geometry for the window's size) now and whenever the window's
         *        size changes. Not owned: it must outlive the scene, or be removed first.
         */
        void addOverlay(Overlay *overlay, std::function<Rect(Size)> layout);
        /// Stops drawing `overlay` (a no-op if it was not added).
        void removeOverlay(const Overlay *overlay);
        /// The render window's size [px] (0 x 0 before one is attached).
        Size windowSize() const;

        /**
         * @brief Mouse events in window pixels (origin top left), as the window delivers them.
         *        Each returns whether an overlay took it, in which case the camera must not see
         *        it. A press an overlay accepts captures the moves and the release that follow.
         */
        bool mousePress(int x, int y);
        bool mouseMove(int x, int y);
        bool mouseRelease(int x, int y);
        bool mouseWheel(int x, int y, double notches);
        /// Whether an overlay takes mouse events at (x, y) (see Overlay::takesMouseAt).
        bool takesMouseAt(int x, int y) const;
        /// Runs the click handlers for a left click at (x, y) no overlay took (see addClickHandler).
        void sceneClick(int x, int y);
        /// Runs `handler` with the window position [px, origin bottom left, as VTK's pickers take it] of every left click on the 3D view (not on an overlay).
        void addClickHandler(std::function<void(int x, int y)> handler) { m_click_handlers.push_back(std::move(handler)); }

        /// Whether the diagnostics panel (H) is shown, so an overlay toggled by the same key starts in sync with it. False without one (e.g. in a video).
        virtual bool diagnosticsVisible() const { return false; }
        /// Height [px] reserved along the bottom edge for the runtime bar (see RuntimeWidget); the timeline sits directly above it.
        static constexpr int bottomBarHeight() { return 25; }

        /**
         * @brief Updates every view at `time - delay` (estimate time `time`), without rendering.
         * @param time Playback (displayed) time, before the phase delay.
         */
        void updateViews(double time);
        /// Lays the overlays out for the window's size (if it changed) and renders the scene into the render window.
        void renderScene();

        /**
         * @brief The k-th estimation tick of [start, end] at `period`: start + k * period (computed,
         *        not accumulated, so rounding does not drift), or nullopt once it is past `end`
         *        (beyond a rounding error, so the last tick may sit just past it).
         */
        static std::optional<double> tickTime(double start, double end, double period, std::size_t k);

    protected:
        /// Sets the render window the scene is drawn into (once, before initScene). Throws std::runtime_error if VTK cannot create an OpenGL 3.2 context here (rendering would crash).
        void attachRenderWindow(vtkSmartPointer<vtkRenderWindow> window);
        /// Sets the background, lights, optional world frame, and the initial camera (does not render). (A floor is a GroundPlane the program adds.)
        void initScene();
        /// Registers `visualizable` for per-frame updates and keeps it alive.
        template <typename T>
        void registerUpdate(std::shared_ptr<T> visualizable)
        {
            m_visualizables.push_back([visualizable](double time, double estimate_time)
                                      { visualizable->updateVisualization(time, estimate_time); });
        }
        /// Called by bindToggleShortcut for a key's first toggle, to add its controls row. No-op by default.
        virtual void addToggleRow(Key key, const std::string &label) {}

        /**
         * @brief Replaces the run's period and estimator window (e.g. once a session gives them,
         *        to a scene built before it). The playback mode is fixed at construction.
         * @throws std::invalid_argument if `run.real_time` differs from the scene's mode.
         */
        void setRunInfo(const RunInfo &run);

        VisualizerOptions m_options;
        RunInfo m_run; ///< See the constructor.
        /// The render window (see attachRenderWindow) and the scene's single renderer.
        vtkSmartPointer<vtkRenderWindow> mp_renWin;
        vtkSmartPointer<vtkRenderer> mp_ren;
        PlaybackController m_playback;
        /// Handlers of keys bound through bindShortcut / bindToggleShortcut.
        KeyBindingRegistry m_key_bindings;
        /// See setTimeRange.
        double m_time_range_start = 0.0, m_time_range_end = 1.0;
        /// Running averages (see kFrameTimeSmoothing) of updateViews' and renderScene's wall times [s].
        double m_update_seconds = 0.0, m_render_seconds = 0.0;
        /// Weight of the newest frame in m_update_seconds / m_render_seconds.
        static constexpr double kFrameTimeSmoothing = 0.1;

    private:
        friend class OverlayLayer;
        /// Paints every shown overlay (called while the scene renders).
        void paintOverlays(vtkContext2D *painter);
        /// Lays out every overlay for `size`.
        void layoutOverlays(Size size);

        struct OverlayEntry
        {
            Overlay *overlay;
            std::function<Rect(Size)> layout;
        };
        std::vector<OverlayEntry> m_overlays;
        /// The window size the overlays were last laid out for.
        Size m_overlay_layout_size;
        /// The overlay that accepted the current press, if any.
        Overlay *mp_mouse_grabber = nullptr;
        std::vector<std::function<void(int, int)>> m_click_handlers;
        /// Draws the overlays (OverlayLayer) in the renderer.
        vtkSmartPointer<vtkContextScene> mp_context_scene;
        vtkSmartPointer<vtkContextActor> mp_context_actor;

        /// Offline: what snapshotSource records from mp_recorded_estimator (only compared, never dereferenced: it may be gone), while the subscription is held.
        std::shared_ptr<Interface::SnapshotHistory> mp_snapshot_history;
        const Estimator *mp_recorded_estimator = nullptr;
        std::shared_ptr<void> mp_snapshot_subscription;

        /// See recordModelView: each model's view.
        std::map<const Types::Model *, std::shared_ptr<Visualizable>> m_model_views;
        /// Per-frame update callbacks of the added views, called as (query time, estimate time).
        std::vector<std::function<void(double, double)>> m_visualizables;
        /// See unitSphereMapper / unitCylinderMapper.
        vtkSmartPointer<vtkPolyDataMapper> mp_unit_sphere_mapper, mp_unit_cylinder_mapper;
        /// See frameMapper; keyed by (cylinderRadius, totalLength).
        std::map<std::pair<double, double>, vtkSmartPointer<vtkPolyDataMapper>> m_frame_mappers;

        /// Lights the scene with a vtkLightKit (key, fill, back and head lights, following the camera).
        void initLights();
        /// Adds axes at the world origin.
        void initWorldFrame();
    };
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_SCENE_HPP

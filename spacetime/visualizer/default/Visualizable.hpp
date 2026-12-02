#ifndef DEFAULT_VISUALIZABLE_HPP
#define DEFAULT_VISUALIZABLE_HPP

#include <optional>
#include <string>

#include <spacetime/visualizer/Visualizable.hpp>
#include <spacetime/visualizer/default/Key.hpp>

namespace Spacetime::Visualization::Default
{
    class Scene;

    /**
     * @brief What every view of the default backend shares, whatever it is drawn into: the
     *        backend-agnostic Visualization::Visualizable plus which key toggles it. Derive
     *        views from Visualizable (drawn into a Scene: the window's or a video's).
     */
    struct VisualizableBase : public Visualization::Visualizable
    {
        using Visualization::Visualizable::Visualizable;

        /**
         * @brief Sets the key a subclass's visualize() binds (via
         *        bindVisibilityToggle) to toggle this object's visibility, so
         *        instances of one type can use different keys (e.g. a regular
         *        vs. a ground-truth sensor). Must be called before
         *        addVisualizable, which calls visualize() synchronously.
         */
        void setToggleKey(Key key) { toggle_key_ = key; }

        /// Sets whether this object starts shown (true by default); its toggle key flips it from there. Call before addVisualizable.
        void setVisible(bool visible) { visible_ = visible; }

    protected:
        /**
         * @brief If setToggleKey() was called, binds that key to toggleVisibility()
         *        plus a diagnostics-panel row showing the live 1/0 state, via
         *        bindToggleShortcut (see Scene). A no-op otherwise. Call it from a
         *        subclass's visualize() override.
         *
         *        Templated on the scene type only to avoid a circular include
         *        (Scene.hpp includes this header).
         * @param name Object name used in the row's label ("Toggle <name> visibility").
         */
        template <typename SceneT>
        void bindVisibilityToggle(SceneT &scene, const std::string &name) const
        {
            if (!toggle_key_)
                return;
            scene.bindToggleShortcut(*toggle_key_, [this]()
                                     { toggleVisibility(); }, [this]()
                                     { return visible_; }, "Toggle " + name + " visibility");
        }

        /// See setToggleKey.
        std::optional<Key> toggle_key_;
    };

    /**
     * @brief Base for every view of the default backend (3D, or a 2D overlay, see Overlay): drawn
     *        into a Scene, so it is shown both by the window (Visualizer) and by the headless
     *        VideoRenderer.
     *        Designed to structurally satisfy IsSceneVisualizable (Scene.hpp).
     */
    struct Visualizable : public VisualizableBase
    {
        using VisualizableBase::VisualizableBase;

        /// Creates this object's actors in `scene` and binds its controls. Called once, synchronously, by addVisualizable. No-op by default.
        virtual void visualize(Scene &scene) const {}
    };
} // namespace Spacetime::Visualization::Default

#endif // DEFAULT_VISUALIZABLE_HPP

/**
 * @file SceneMesh.hpp
 * @brief Default::SceneMesh: an STL mesh placed in the scene on its own, independent of any
 *        robot (e.g. a table, an obstacle or an environment scan).
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_OBJECTS_SCENEMESH_HPP
#define SPACETIME_VISUALIZER_DEFAULT_OBJECTS_SCENEMESH_HPP

#include <string>

#include <vtkActor.h>
#include <vtkSmartPointer.h>

#include <spacetime/visualizer/VisualizerOptions.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/Visualizable.hpp>
#include <spacetime/visualizer/default/utilities.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief An STL mesh fixed in the world, drawn only when a program adds it
     *        (Scene::addVisualizable). It takes the same MeshOptions as a mesh attached to a
     *        robot (Default::ContinuumRobot::addSTL), with `offset` as its pose in the world
     *        (world_T_mesh): it is drawn at offset * Scale(scale). Static (never stale); G
     *        toggles it together with the robots' meshes, unless setToggleKey picks another key.
     */
    class SceneMesh : public Visualizable
    {
    public:
        /**
         * @brief Reads the mesh at `stl_path` now, so a bad file or options fail here.
         * @throws std::invalid_argument if the options are invalid (see Utilities::validateMeshOptions).
         * @throws std::runtime_error if the mesh cannot be read (see Utilities::loadSTLMesh).
         */
        explicit SceneMesh(std::string stl_path, const MeshOptions &options = MeshOptions())
            : Visualizable(/*is_static=*/true), m_path(std::move(stl_path)), m_options(options),
              mp_actor(Utilities::createMeshActor(m_path, m_options, "Default::SceneMesh"))
        {
            toggle_key_ = Key::G;
        }

        /// "SceneMesh <path>", or "SceneMesh" if `brief`.
        std::string info(bool brief = true) const override { return brief ? "SceneMesh" : "SceneMesh " + m_path; }

        /// The mesh file it was read from.
        const std::string &path() const { return m_path; }
        /// The options it was built with.
        const MeshOptions &options() const { return m_options; }

        /// The mesh's actor (scaled and offset into the world), shown or hidden as set by setVisible. Needs no Scene, so it can be tested without a window.
        vtkActor *createActor() const
        {
            mp_actor->SetVisibility(visible_);
            return mp_actor;
        }

        /// The actor (built with the view).
        vtkActor *actor() const { return mp_actor; }

        /// Adds the mesh's actor to `scene` and binds its visibility toggle (G by default, shared with the robots' meshes). Nothing is updated per frame.
        void visualize(Scene &scene) const override
        {
            scene.addActor(createActor());
            if (toggle_key_ == Key::G)
                scene.bindToggleShortcut(Key::G, [this]()
                                         { toggleVisibility(); }, [this]()
                                         { return visible_; }, "Toggle meshes");
            else
                bindVisibilityToggle(scene, "scene mesh");
        }

        /// Flips the visibility, and the actor's with it.
        void toggleVisibility() const override
        {
            visible_ = !visible_;
            mp_actor->SetVisibility(visible_);
        }

    private:
        std::string m_path;
        MeshOptions m_options;
        vtkSmartPointer<vtkActor> mp_actor;
    };
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_OBJECTS_SCENEMESH_HPP

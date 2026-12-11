#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>
#include <vtkActor.h>
#include <vtkMapper.h>
#include <vtkPolyData.h>
#include <vtkProperty.h>

#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/objects/SceneMesh.hpp>
#include <spacetime/visualizer/default/utilities.hpp>
#include "STLFixture.hpp"

// Default::SceneMesh: an STL mesh in the scene on its own, with the same MeshOptions as a mesh
// attached to a robot (see ContinuumRobotSTLTests.cpp).
namespace Spacetime
{
    namespace
    {
        using Visualization::MeshOptions;
        using Visualization::Default::Key;
        using Visualization::Default::Scene;
        using Visualization::Default::SceneMesh;
        using VisualizerTests::STLFixture;
    } // namespace

    TEST(SceneMesh, DefaultsDrawTheMeshAsRead)
    {
        STLFixture fixture;
        const SceneMesh mesh(fixture.box.string());
        vtkActor *actor = mesh.createActor();
        ASSERT_NE(actor, nullptr);
        EXPECT_EQ(mesh.actor(), actor);
        EXPECT_TRUE(actor->GetVisibility());
        EXPECT_FALSE(actor->GetPickable());
        EXPECT_DOUBLE_EQ(actor->GetProperty()->GetOpacity(), 1.0);
        EXPECT_EQ(mesh.path(), fixture.box.string());

        const auto original = Visualization::Default::Utilities::loadSTLMesh(fixture.box.string());
        vtkPolyData *drawn = vtkPolyData::SafeDownCast(actor->GetMapper()->GetInput());
        ASSERT_NE(drawn, nullptr);
        ASSERT_EQ(drawn->GetNumberOfPoints(), original->GetNumberOfPoints());
        for (vtkIdType i = 0; i < original->GetNumberOfPoints(); i++)
        {
            double p[3], q[3];
            original->GetPoint(i, p);
            drawn->GetPoint(i, q);
            EXPECT_TRUE(Eigen::Vector3d(p).isApprox(Eigen::Vector3d(q), 1e-6));
        }
    }

    // The offset is the mesh's pose in the world, applied after the scale, both baked into the mesh.
    TEST(SceneMesh, ScaleAndWorldPoseAreBakedIntoTheMesh)
    {
        STLFixture fixture;
        const gtsam::Pose3 world_T_mesh(gtsam::Rot3::Rz(0.7), gtsam::Point3(1.0, -2.0, 0.5));
        constexpr double kScale = 0.5;
        const SceneMesh mesh(fixture.box.string(), MeshOptions{kScale, world_T_mesh});
        const auto original = Visualization::Default::Utilities::loadSTLMesh(fixture.box.string());
        vtkPolyData *drawn = vtkPolyData::SafeDownCast(mesh.createActor()->GetMapper()->GetInput());
        ASSERT_NE(drawn, nullptr);
        for (vtkIdType i = 0; i < original->GetNumberOfPoints(); i++)
        {
            double p[3], q[3];
            original->GetPoint(i, p);
            drawn->GetPoint(i, q);
            const gtsam::Point3 expected = world_T_mesh.transformFrom(gtsam::Point3(kScale * Eigen::Vector3d(p)));
            EXPECT_TRUE(Eigen::Vector3d(q).isApprox(expected, 1e-6)) << i;
        }
    }

    TEST(SceneMesh, ColourAndOpacityAreApplied)
    {
        STLFixture fixture;
        MeshOptions options;
        options.color = Eigen::Vector3d(1.0, 0.5, 0.0);
        options.opacity = 0.25;
        const SceneMesh mesh(fixture.box.string(), options);
        double rgb[3];
        mesh.createActor()->GetProperty()->GetColor(rgb);
        EXPECT_NEAR(rgb[0], 1.0, 1e-12);
        EXPECT_NEAR(rgb[1], 0.5, 1e-12);
        EXPECT_NEAR(rgb[2], 0.0, 1e-12);
        EXPECT_DOUBLE_EQ(mesh.actor()->GetProperty()->GetOpacity(), 0.25);
    }

    TEST(SceneMesh, InvalidOptionsOrFilesThrow)
    {
        STLFixture fixture;
        const std::string box = fixture.box.string();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(SceneMesh((fixture.directory / "missing.stl").string()), std::runtime_error);
        EXPECT_THROW(SceneMesh(fixture.file("garbage.stl", "solid nothing\nendsolid nothing\n")), std::runtime_error);
        for (const double scale : {0.0, -1.0, nan, std::numeric_limits<double>::infinity()})
            EXPECT_THROW(SceneMesh(box, MeshOptions{scale}), std::invalid_argument) << scale;
        for (const double opacity : {0.0, 1.01, nan})
            EXPECT_THROW(SceneMesh(box, MeshOptions{1.0, gtsam::Pose3(), std::nullopt, opacity}), std::invalid_argument) << opacity;
        EXPECT_THROW(SceneMesh(box, MeshOptions{1.0, gtsam::Pose3(), Eigen::Vector3d(0, 0, 2), 1.0}), std::invalid_argument);
    }

    TEST(SceneMesh, ToggleFlipsTheActor)
    {
        STLFixture fixture;
        const SceneMesh mesh(fixture.box.string());
        vtkActor *actor = mesh.createActor();
        mesh.toggleVisibility();
        EXPECT_FALSE(actor->GetVisibility());
        mesh.toggleVisibility();
        EXPECT_TRUE(actor->GetVisibility());
    }

    TEST(SceneMesh, StartsHiddenWhenSetInvisible)
    {
        STLFixture fixture;
        SceneMesh mesh(fixture.box.string());
        mesh.setVisible(false);
        EXPECT_FALSE(mesh.createActor()->GetVisibility());
        mesh.toggleVisibility();
        EXPECT_TRUE(mesh.actor()->GetVisibility());
    }

    // G toggles every mesh at once: those in the scene, like those attached to the robots.
    TEST(SceneMesh, GTogglesEverySceneMesh)
    {
        STLFixture fixture;
        Scene scene;
        auto first = std::make_shared<SceneMesh>(fixture.box.string());
        auto second = std::make_shared<SceneMesh>(fixture.box.string(), MeshOptions{2.0});
        scene.addVisualizable(first);
        scene.addVisualizable(second);
        ASSERT_TRUE(scene.isBound(Key::G));
        scene.pressKey(Key::G);
        EXPECT_FALSE(first->actor()->GetVisibility());
        EXPECT_FALSE(second->actor()->GetVisibility());
        scene.pressKey(Key::G);
        EXPECT_TRUE(first->actor()->GetVisibility());
        EXPECT_TRUE(second->actor()->GetVisibility());
    }
} // namespace Spacetime

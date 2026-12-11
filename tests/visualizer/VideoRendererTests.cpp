#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>
#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkRenderingOpenGLConfigure.h>
#include <vtkWindowToImageFilter.h>

#include <spacetime/estimator/EstimatorSnapshot.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/visualizer/default/VideoRenderer.hpp>
#include <spacetime/visualizer/default/objects/ContinuumRobot.hpp>
#include <spacetime/visualizer/default/objects/GroundPlane.hpp>

#include "VideoProbe.hpp"

namespace Spacetime::Visualization::Default
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using NodeType = ContinuumRobots::WNOA::Node<Pose>;
        using StateType = ContinuumRobots::ContinuumRobotState<NodeType>;
        using PriorT = ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>;

        constexpr double kPeriod = 0.1;

        /// Whether VTK can render here: an X-only VTK needs a display.
        bool canRender()
        {
#if defined(VTK_USE_X) && !defined(VTK_OPENGL_HAS_EGL) && !defined(VTK_OPENGL_HAS_OSMESA)
            const char *display = std::getenv("DISPLAY");
            return display && *display;
#else
            return true;
#endif
        }

        /// A robot whose snapshot holds a row per tick of [0, 1], and a scratch folder per test.
        class VideoRendererTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                folder = std::filesystem::path(::testing::TempDir()) /
                         ("spacetime_video_renderer_" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
                std::filesystem::remove_all(folder);

                PriorT::Options options;
                options.base_start_point.epsilon((Eigen::Vector<double, 6>() << 0, 0, 0, 1.0, 0, 0).finished());
                prior = std::make_shared<PriorT>(0.5, 4, options);
                state = prior->state();
                Spacetime::Types::KeyManager km;
                for (int k = 0; k <= 10; k++)
                {
                    gtsam::Values new_values;
                    prior->extendState(km, k * kPeriod, values, new_values);
                    values.insert(new_values);
                }
                snapshot = std::make_shared<const EstimatorSnapshot>(EstimatorSnapshot{1.0, values});
            }
            void TearDown() override { std::filesystem::remove_all(folder); }

            /// Draws the floor and the robot.
            VideoRenderer::BuildFn build()
            {
                return [this](Scene &scene)
                {
                    scene.addVisualizable(std::make_shared<GroundPlane>());
                    auto view = std::make_shared<ContinuumRobot<NodeType>>(state);
                    scene.addVisualizable(view);
                    view->bindPriorInterpolator(prior);
                    view->bindSnapshotSource([this](double)
                                             { return snapshot; });
                };
            }

            /// The run a session would give the renderer: offline, one frame every kPeriod.
            static RunInfo run() { return RunInfo{kPeriod, false, -1.0}; }

            static VisualizerOptions options()
            {
                VisualizerOptions options;
                VisualizerOptions::CameraOptions camera;
                camera.position = Eigen::Vector3d(0.25, -1.5, 0.5);
                camera.focal_point = Eigen::Vector3d(0.25, 0, 0);
                options.cameras = {camera};
                return options;
            }

            std::filesystem::path folder;
            std::shared_ptr<StateType> state;
            std::shared_ptr<PriorT> prior;
            gtsam::Values values;
            std::shared_ptr<const EstimatorSnapshot> snapshot;
        };
    } // namespace

    TEST_F(VideoRendererTest, WritesOneFramePerEstimationTickAtTheEstimationRate)
    {
        if (!canRender())
            GTEST_SKIP() << "VTK renders through X only, and there is no display";
        if (!Tests::onPath("ffmpeg") || !Tests::onPath("ffprobe"))
            GTEST_SKIP() << "ffmpeg/ffprobe not on PATH";

        bool closed = false;
        VideoRenderer renderer(options(), VideoOptions{folder / "run.mp4", 161, 120}, build());
        renderer.setRunInfo(run());
        EXPECT_EQ(renderer.width(), 160); // rounded down to even
        renderer.open([&closed]()
                      { closed = true; });
        renderer.beginPlayback(0.0, 1.0, nullptr);
        EXPECT_EQ(renderer.run(), 0);
        EXPECT_TRUE(closed);
        EXPECT_EQ(renderer.framesWritten(), 11u); // 0, 0.1, ..., 1.0

        const auto info = Tests::probeVideo(folder / "run.mp4");
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->frames, 11);
        EXPECT_EQ(info->width, 160);
        EXPECT_EQ(info->height, 120);
        EXPECT_NEAR(info->fps, 1.0 / kPeriod, 1e-6);

        // The last frame shows more than the white background (the floor and the robot).
        vtkNew<vtkWindowToImageFilter> grab;
        grab->SetInput(renderer.getRenderWindow());
        grab->SetInputBufferTypeToRGB();
        grab->ReadFrontBufferOff();
        grab->Update();
        vtkImageData *image = grab->GetOutput();
        int dimensions[3];
        image->GetDimensions(dimensions);
        const auto *pixels = static_cast<const unsigned char *>(image->GetScalarPointer());
        int drawn = 0;
        for (int i = 0; i < dimensions[0] * dimensions[1]; i++)
            drawn += (pixels[3 * i] < 200 || pixels[3 * i + 1] < 200 || pixels[3 * i + 2] < 200) ? 1 : 0;
        EXPECT_GT(drawn, dimensions[0] * dimensions[1] / 100);
    }

    TEST_F(VideoRendererTest, CloseBeforeRunWritesNothing)
    {
        if (!canRender())
            GTEST_SKIP() << "VTK renders through X only, and there is no display";
        bool closed = false;
        VideoRenderer renderer(options(), VideoOptions{folder / "none.mp4", 64, 48}, build());
        renderer.setRunInfo(run());
        renderer.open([&closed]()
                      { closed = true; });
        renderer.requestClose();
        EXPECT_EQ(renderer.run(), 0);
        EXPECT_TRUE(closed);
        EXPECT_EQ(renderer.framesWritten(), 0u);
        EXPECT_FALSE(std::filesystem::exists(folder / "none.mp4"));
    }

    TEST_F(VideoRendererTest, LifecycleMisuseThrows)
    {
        if (!canRender())
            GTEST_SKIP() << "VTK renders through X only, and there is no display";
        VideoRenderer renderer(options(), VideoOptions{folder / "misuse.mp4", 64, 48}, build());
        renderer.setRunInfo(run());
        EXPECT_THROW(renderer.run(), std::logic_error); // not opened
        renderer.open();
        EXPECT_THROW(renderer.open(), std::logic_error);
        EXPECT_THROW(renderer.run(), std::logic_error); // no playback range
        EXPECT_FALSE(renderer.isOnline());
    }

    TEST_F(VideoRendererTest, BuildErrorsAreRethrownAndClose)
    {
        if (!canRender())
            GTEST_SKIP() << "VTK renders through X only, and there is no display";
        bool closed = false;
        VideoRenderer renderer(options(), VideoOptions{folder / "error.mp4", 64, 48}, [](Scene &)
                               { throw std::runtime_error("bad view"); });
        renderer.setRunInfo(run());
        EXPECT_THROW(renderer.open([&closed]()
                                   { closed = true; }),
                     std::runtime_error);
        EXPECT_TRUE(closed);
    }

    TEST(VideoRenderer, InvalidOptionsAreRejected)
    {
        VisualizerOptions valid;
        EXPECT_THROW(VideoRenderer(valid, VideoOptions{"a.mp4", 1, 100}, nullptr), std::invalid_argument);
        EXPECT_NO_THROW(VideoRenderer(valid, VideoOptions{"a.mp4", 2, 2}, nullptr));
        VideoRenderer no_period(valid, VideoOptions{"a.mp4", 2, 2}, nullptr); // the period comes from the session: open() needs it
        EXPECT_THROW(no_period.open(), std::invalid_argument);
    }

    // The run comes from the session: a video replays a finished run, so a real-time session is refused.
    TEST(VideoRenderer, RealTimeSessionsAreRejected)
    {
        VideoRenderer renderer(VisualizerOptions(), VideoOptions{}, nullptr);
        EXPECT_THROW(renderer.setRunInfo(RunInfo{kPeriod, true, -1.0}), std::invalid_argument);
        EXPECT_NO_THROW(renderer.setRunInfo(RunInfo{kPeriod, false, -1.0}));
        EXPECT_DOUBLE_EQ(renderer.runInfo().period, kPeriod);
        EXPECT_FALSE(renderer.isOnline());
    }

    TEST(SceneTicks, TickTimesCoverTheRangeWithoutDrift)
    {
        EXPECT_DOUBLE_EQ(*Scene::tickTime(0.0, 1.0, 0.1, 0), 0.0);
        EXPECT_NEAR(*Scene::tickTime(0.0, 1.0, 0.1, 10), 1.0, 1e-12); // 10 * 0.1 is a rounding error past 1.0
        EXPECT_FALSE(Scene::tickTime(0.0, 1.0, 0.1, 11).has_value());
        EXPECT_DOUBLE_EQ(*Scene::tickTime(2.0, 2.0, 0.5, 0), 2.0);
        EXPECT_FALSE(Scene::tickTime(2.0, 2.0, 0.5, 1).has_value());
    }

    TEST(SceneKeys, KeysAreRecordedAndPressedWithoutAWindow)
    {
        VisualizerOptions options;
        Scene scene(options);
        int presses = 0;
        bool on = false;
        scene.bindShortcut(Key::B, [&presses]()
                           { presses++; });
        scene.bindToggleShortcut(Key::T, [&on]()
                                 { on = !on; }, [&on]()
                                 { return on; }, "Toggle");
        EXPECT_TRUE(scene.isBound(Key::B));
        EXPECT_FALSE(scene.isBound(Key::C));
        scene.pressKey(Key::B);
        scene.pressKey(Key::T);
        scene.pressKey(Key::C); // unbound: nothing happens
        EXPECT_EQ(presses, 1);
        EXPECT_TRUE(on);
    }
} // namespace Spacetime::Visualization::Default

#include <memory>

#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/visualizer/default/Scene.hpp>
#include <spacetime/visualizer/default/objects/ContinuumRobot.hpp>

#include "../TestEstimatorOptions.hpp"

// Scene::snapshotSource: which snapshot the views draw. Offline, a replay runs after
// estimation, when a fixed-lag smoother's latest snapshot only holds its last window, so the
// scene records every snapshot and draws the one of the frame's time.
namespace Spacetime::Visualization::Default
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using NodeType = ContinuumRobots::WNOA::Node<Pose>;
        using StateType = ContinuumRobots::ContinuumRobotState<NodeType>;
        using PriorT = ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>;

        constexpr double kLag = 0.1;

        VisualizerOptions sceneOptions(bool online)
        {
            VisualizerOptions options;
            options.online = online;
            return options;
        }

        struct RobotRun
        {
            std::shared_ptr<PriorT> prior = std::make_shared<PriorT>(1.0, 3);
            std::shared_ptr<StateType> state = prior->state();
            Estimator estimator;

            explicit RobotRun(double lag) : estimator(Testing::estimatorOptions(lag)) { estimator.addPrior(prior); }

            /// Estimates at 0, 0.1, ..., 1.0 (each time a sum of the period, as a session's schedule is).
            void estimate()
            {
                double time = 0.0;
                for (int k = 0; k <= 10; k++, time += 0.1)
                    estimator.estimate(time);
            }
        };
    } // namespace

    TEST(SceneSnapshotSource, OfflineGivesTheSnapshotOfTheEstimateTime)
    {
        RobotRun run(kLag);
        Scene scene(sceneOptions(false));
        const auto source = scene.snapshotSource(run.estimator);
        run.estimate();

        ASSERT_NE(source(0.3), nullptr);
        EXPECT_NEAR(source(0.3)->time, 0.3, 1e-12) << "0.3 itself, though the run's sum of 0.1s rounds to 0.30000000000000004";
        EXPECT_NEAR(source(0.35)->time, 0.3, 1e-12) << "between ticks: the one before";
        EXPECT_NEAR(source(5.0)->time, 1.0, 1e-12);
        EXPECT_EQ(source(-0.5), nullptr) << "before the first estimate";
    }

    TEST(SceneSnapshotSource, OnlineGivesTheLatestSnapshot)
    {
        RobotRun run(kLag);
        Scene scene(sceneOptions(true));
        const auto source = scene.snapshotSource(run.estimator);
        run.estimate();
        EXPECT_EQ(source(0.3), run.estimator.getSnapshot());
    }

    TEST(SceneSnapshotSource, BatchGivesItsOneSnapshot)
    {
        RobotRun run(Estimator::BATCH_LAG);
        Scene scene(sceneOptions(false));
        const auto source = scene.snapshotSource(run.estimator);
        run.estimate();
        run.estimator.finalize();
        EXPECT_EQ(source(0.3), run.estimator.getSnapshot()) << "it holds the whole run";
    }

    TEST(SceneSnapshotSource, BeforeAnyIsRecordedGivesTheLatest)
    {
        RobotRun run(kLag);
        run.estimate(); // before the scene asks: nothing recorded
        Scene scene(sceneOptions(false));
        const auto source = scene.snapshotSource(run.estimator);
        EXPECT_EQ(source(0.3), run.estimator.getSnapshot());
    }

    TEST(SceneSnapshotSource, OneEstimatorPerScene)
    {
        RobotRun a(kLag), b(kLag);
        Scene scene(sceneOptions(false));
        scene.snapshotSource(a.estimator);
        EXPECT_NO_THROW(scene.snapshotSource(a.estimator));
        EXPECT_THROW(scene.snapshotSource(b.estimator), std::logic_error);
    }

    TEST(SceneSnapshotSource, StopsRecordingWhenTheSceneIsDestroyed)
    {
        RobotRun run(kLag);
        Scene::SnapshotSource source;
        {
            Scene scene(sceneOptions(false));
            source = scene.snapshotSource(run.estimator);
            run.estimator.estimate(0.0);
        }
        run.estimator.estimate(0.1); // no callback left to run
        EXPECT_NEAR(source(0.1)->time, 0.0, 1e-12) << "recorded only while the scene existed";
    }

    // The scene may outlive the estimator (e.g. Python frees them in either order): destroying
    // it then must not touch the estimator (this crashed on macOS, where locking a destroyed
    // mutex aborts).
    TEST(SceneSnapshotSource, TheSceneMayOutliveTheEstimator)
    {
        auto scene = std::make_unique<Scene>(sceneOptions(false));
        {
            RobotRun run(kLag);
            scene->snapshotSource(run.estimator);
            run.estimator.estimate(0.0);
        }
        scene.reset();
    }

    TEST(EstimatorSnapshotCallback, RunsWhileItsHandleIsHeld)
    {
        RobotRun run(kLag);
        int calls = 0;
        auto handle = run.estimator.addSnapshotCallback([&calls](const std::shared_ptr<const EstimatorSnapshot> &snapshot)
                                                        { calls += snapshot ? 1 : 0; });
        run.estimator.estimate(0.0);
        EXPECT_EQ(calls, 1);
        handle.reset();
        run.estimator.estimate(0.1);
        EXPECT_EQ(calls, 1) << "released: no longer called";
    }

    TEST(EstimatorSnapshotCallback, TheHandleMayOutliveTheEstimator)
    {
        std::shared_ptr<void> handle;
        {
            RobotRun run(kLag);
            handle = run.estimator.addSnapshotCallback([](const std::shared_ptr<const EstimatorSnapshot> &) {});
        }
        handle.reset(); // nothing left to remove it from
    }

    // The fault this fixes: after a fixed-lag run, an offline replay draws the robot at early
    // times too, not only within the last window.
    TEST(SceneSnapshotSource, AFixedLagReplayDrawsTheRobotThroughoutTheRun)
    {
        RobotRun run(kLag);
        Scene scene(sceneOptions(false));
        ContinuumRobot<NodeType> view(run.state);
        view.bindPriorInterpolator(run.prior);
        view.bindSnapshotSource(scene.snapshotSource(run.estimator));
        run.estimate();

        EXPECT_TRUE(view.poseAt(0.2, 0.5, 0.2).has_value());
        EXPECT_TRUE(view.poseAt(1.0, 0.5, 1.0).has_value());

        // As it was: the latest snapshot has marginalized the start of the run.
        view.bindSnapshotSource([&](double)
                                { return run.estimator.getSnapshot(); });
        EXPECT_FALSE(view.poseAt(0.2, 0.5, 0.2).has_value());
    }
} // namespace Spacetime::Visualization::Default

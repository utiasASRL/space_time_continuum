/**
 * @file ModelViewsTests.cpp
 * @brief Default::ModelViewRegistry and the visualizers built from an estimator: every model
 *        with a view is drawn, whatever order the models were added in; models drawn already
 *        are skipped; and builders registered later extend (or override) the built-in ones.
 */

#include <atomic>
#include <memory>

#include <Eigen/Core>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV.hpp>
#include <spacetime/estimator/joint_models/EndEffector.hpp>
#include <spacetime/estimator/joint_models/Joint.hpp>
#include <spacetime/estimator/sensor_models/GyroSensor.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/visualizer/default/ModelViews.hpp>
#include <spacetime/visualizer/default/VideoRenderer.hpp>
#include <spacetime/visualizer/default/Visualizer.hpp>
#include <spacetime/visualizer/default/VisualizerHost.hpp>

#include "../TestEstimatorOptions.hpp"
#include "OverlayRender.hpp"

namespace Spacetime::Visualization::Default
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using WnoaPrior = ContinuumRobots::WNOA::Prior<>;
        using WnovPrior = ContinuumRobots::WNOV::Prior<>;
        using EndEffectorModel = Joints::EndEffector<>;

        /// A model only a builder registered by these tests draws.
        struct Marker : Types::Model
        {
        };

        /// Two robots joined, an end effector on the first, sensors on both, and a Marker.
        struct Models
        {
            std::shared_ptr<WnoaPrior> a = std::make_shared<WnoaPrior>(0.2, 3);
            std::shared_ptr<WnovPrior> b = std::make_shared<WnovPrior>(0.2, 3);
            std::shared_ptr<Joints::Joint<WnoaPrior, WnovPrior>> joint =
                std::make_shared<Joints::Joint<WnoaPrior, WnovPrior>>(a, 0.1, b, 0.0, Eigen::MatrixXd::Identity(6, 6) * 1e-4);
            std::shared_ptr<EndEffectorModel> end_effector = std::make_shared<EndEffectorModel>(Pose(gtsam::Rot3(), gtsam::Point3(0.2, 0, 0)));
            std::shared_ptr<Sensors::PoseSensor<WnoaPrior::ValuesType>> pose_a = std::make_shared<Sensors::PoseSensor<WnoaPrior::ValuesType>>(a);
            std::shared_ptr<Sensors::GyroSensor<WnoaPrior::ValuesType>> gyro_a = std::make_shared<Sensors::GyroSensor<WnoaPrior::ValuesType>>(a);
            std::shared_ptr<Sensors::PoseSensor<Joints::EndEffectorNodeValues<Pose>>> pose_ee =
                std::make_shared<Sensors::PoseSensor<Joints::EndEffectorNodeValues<Pose>>>(end_effector->endEffectorPrior());
            std::shared_ptr<Marker> marker = std::make_shared<Marker>();

            Models() { end_effector->attach(a, 0.2, Eigen::MatrixXd::Identity(6, 6) * 1e-4); }

            /// Adds them, joints and sensors before the robots they attach to.
            void addTo(Estimator &estimator) const
            {
                estimator.addModel(joint);
                estimator.addSensor(pose_a);
                estimator.addSensor(pose_ee);
                estimator.addModel(end_effector);
                estimator.addPrior(a);
                estimator.addPrior(b);
                estimator.addSensor(gyro_a);
                estimator.addModel(marker);
            }
        };

        std::atomic<int> markers_drawn{0};

        class ModelViewsTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if (!VisualizerTests::canRender())
                    GTEST_SKIP() << "VTK renders through X only, and there is no display";
                static const bool registered = []()
                {
                    ModelViewRegistry::add<Marker>(ModelViewRegistry::Pass::Robots, [](ModelViewContext &, const std::shared_ptr<Marker> &)
                                                   { markers_drawn++; });
                    return true;
                }();
                (void)registered;
            }
        };
    } // namespace

    TEST_F(ModelViewsTest, DrawsEveryModelWithAViewWhateverTheOrderAdded)
    {
        Models models;
        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        models.addTo(estimator);
        Visualizer scene(VisualizerOptions(), "", WindowMode::Offscreen);
        ModelViewContext context{scene, estimator, scene.options(), {}, {}, {}};
        const int markers_before = markers_drawn;
        ModelViewRegistry::build(context);

        for (const auto &model : estimator.models())
            EXPECT_TRUE(context.drawn.count(model.get())) << "a model was not drawn";
        EXPECT_EQ(markers_drawn, markers_before + 1);
        // Robots and the end effector: the points joints attach to, and what sensors measure.
        EXPECT_EQ(context.point_sources.size(), 3u);
        EXPECT_TRUE(context.point_sources.count(models.a->state().get()));
        EXPECT_TRUE(context.point_sources.count(models.b->state().get()));
        EXPECT_TRUE(context.point_sources.count(models.end_effector->state().get()));
        EXPECT_TRUE(context.sensor_views.count(models.a.get()));
        EXPECT_TRUE(context.sensor_views.count(models.end_effector->endEffectorPrior().get()));
    }

    // The robot views the registry drew are found by prior, e.g. to attach a mesh in a host's build function.
    TEST_F(ModelViewsTest, RobotViewFindsTheViewDrawnForAPrior)
    {
        Models models;
        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        models.addTo(estimator);
        Visualizer visualizer(estimator, VisualizerOptions(), "", WindowMode::Offscreen);
        const auto view_a = robotView(visualizer, *models.a);
        ASSERT_NE(view_a, nullptr);
        EXPECT_EQ(view_a->state(), models.a->state());
        EXPECT_NE(robotView(visualizer, *models.b), nullptr);

        WnoaPrior undrawn(0.2, 3);
        EXPECT_THROW(robotView(visualizer, undrawn), std::invalid_argument);
        Visualizer empty(VisualizerOptions(), "", WindowMode::Offscreen);
        EXPECT_THROW(robotView(empty, *models.a), std::invalid_argument);
    }

    TEST_F(ModelViewsTest, SkipsModelsDrawnAlready)
    {
        Models models;
        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        models.addTo(estimator);
        Visualizer scene(VisualizerOptions(), "", WindowMode::Offscreen);
        ModelViewContext context{scene, estimator, scene.options(), {}, {}, {}};
        context.drawn.insert(models.b.get()); // e.g. drawn by the caller with options of its own
        ModelViewRegistry::build(context);

        EXPECT_FALSE(context.point_sources.count(models.b->state().get()));
        EXPECT_FALSE(context.drawn.count(models.joint.get())); // robot B has no view to join
        EXPECT_TRUE(context.drawn.count(models.a.get()));
    }

    TEST_F(ModelViewsTest, VisualizerBuiltFromAnEstimatorDrawsItsModels)
    {
        Models models;
        Estimator estimator(Testing::estimatorOptions(1.0));
        models.addTo(estimator);
        Visualizer visualizer(estimator, VisualizerOptions(), "", WindowMode::Offscreen, Interface::runInfo(estimator, 0.1, false));
        EXPECT_DOUBLE_EQ(visualizer.runInfo().estimator_window, 1.0); // the run's window is the estimator's lag
        EXPECT_DOUBLE_EQ(visualizer.runInfo().period, 0.1);
    }

    TEST_F(ModelViewsTest, HostBuiltFromAnEstimatorDrawsTheModelsAddedBeforeItOpens)
    {
        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        VisualizerHost host(estimator, VisualizerOptions(), "", nullptr, HostMode::CallingThread, 0, WindowMode::Offscreen);
        Models models;
        models.addTo(estimator); // after the host is built
        const int markers_before = markers_drawn;
        host.setRunInfo(Interface::runInfo(estimator, 0.1, false));
        host.open(estimator, nullptr);
        EXPECT_EQ(markers_drawn, markers_before + 1);
        host.requestClose();
        host.run();

        Estimator other(Testing::estimatorOptions(Estimator::BATCH_LAG));
        VisualizerHost mismatched(estimator, VisualizerOptions(), "", nullptr, HostMode::CallingThread, 0, WindowMode::Offscreen);
        EXPECT_THROW(mismatched.open(other, nullptr), std::invalid_argument);
    }

    TEST_F(ModelViewsTest, RendererBuiltFromAnEstimatorTakesTheSessionsPeriod)
    {
        Estimator estimator(Testing::estimatorOptions(Estimator::BATCH_LAG));
        Models models;
        models.addTo(estimator);
        VideoOptions video;
        video.path = testing::TempDir() + "/" + ::testing::UnitTest::GetInstance()->current_test_info()->name() + ".mp4";
        {
            VideoRenderer renderer(estimator, VisualizerOptions(), video); // no period yet: not an error until open()
            EXPECT_THROW(renderer.open(estimator, nullptr), std::invalid_argument);
        }
        VideoRenderer renderer(estimator, VisualizerOptions(), video);
        renderer.setRunInfo(Interface::runInfo(estimator, 0.1, false));
        const int markers_before = markers_drawn;
        renderer.open(estimator, nullptr);
        EXPECT_EQ(markers_drawn, markers_before + 1);
        EXPECT_DOUBLE_EQ(renderer.runInfo().period, 0.1);
        renderer.requestClose();
    }
} // namespace Spacetime::Visualization::Default

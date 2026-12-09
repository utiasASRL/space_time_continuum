#include <cmath>
#include <limits>
#include <memory>

#include <gtest/gtest.h>

#include <spacetime/Types.hpp>
#include <spacetime/estimator/EstimatorSnapshot.hpp>
#include <spacetime/estimator/bias_models/Bias.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOV.hpp>
#include <spacetime/estimator/utilities/KeyManager.hpp>
#include <spacetime/visualizer/default/PlotRendering.hpp>
#include <spacetime/visualizer/default/objects/InfoWidget.hpp>
#include <spacetime/visualizer/default/objects/PlotPanel.hpp>
#include <spacetime/visualizer/default/objects/PlotWidget.hpp>

#include "OverlayRender.hpp"

namespace Spacetime
{
    using namespace Visualization;
    using namespace Visualization::Default;
    using VisualizerTests::canRender;
    using VisualizerTests::hasColor;
    using VisualizerTests::hasInk;
    using VisualizerTests::renderOverlay;

    static_assert(IsVisualizable<PlotWidget<ContinuumRobots::WNOA::Node<gtsam::Pose3>>>);
    static_assert(IsVisualizableWithToggle<PlotWidget<ContinuumRobots::WNOA::Node<gtsam::Pose3>>>);
    static_assert(IsVisualizable<PlotWidget<ContinuumRobots::WNOV::Node<gtsam::Pose3>>>);
    static_assert(IsVisualizable<PlotWidget<Biases::BiasNode<gtsam::Vector3>>>);

    namespace
    {
        constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
        const Size kSize{400, 200};

        /// One plot painted alone (see paintPlot), as an RGB frame of kSize.
        vtkSmartPointer<vtkImageData> renderPlot(const PlotSeries &series, const std::vector<double> &gt_x, const std::vector<double> &gt_y,
                                                 const std::string &title, Color color, double marker_x = kNaN,
                                                 const std::optional<PlotRange> &range = std::nullopt)
        {
            return renderOverlay(kSize, [&](Canvas &canvas)
                                 { paintPlot(canvas, Point{0, 0}, series, gt_x, gt_y, title, color, kSize, marker_x, range); });
        }

        class PlotRenderingTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if (!canRender())
                    GTEST_SKIP() << "VTK renders through X only, and there is no display";
            }
        };

        class PlotViewTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                PlotView::Content content;
                content.series = PlotSeries{{0.0, 1.0, 2.0}, {0.0, 1.0, 0.5}, {kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}};
                content.title = "test";
                content.color = Color{255, 0, 0, 255};
                content.size = kSize;
                view.setContent(content);
                fit = *fitRange(content.series, {}, {});
                area = plotArea(kSize);
            }

            Point center() const { return Point{area.x + area.width / 2, area.y + area.height / 2}; }

            static double xSpan(const PlotRange &r) { return r.x_max - r.x_min; }
            static double ySpan(const PlotRange &r) { return r.y_max - r.y_min; }

            PlotView view;
            PlotRange fit{};
            Rect area;
        };
    } // namespace

    TEST_F(PlotRenderingTest, EmptySeriesRendersAPlaceholder)
    {
        const auto image = renderPlot(PlotSeries{}, {}, {}, "empty", Color{255, 0, 0, 255});
        EXPECT_TRUE(hasInk(image)); // the "No data available" text
        EXPECT_FALSE(hasColor(image, 255, 0, 0));
    }

    TEST_F(PlotRenderingTest, ConstantSeriesIsDrawnInItsColor)
    {
        PlotSeries series{{0.0, 1.0, 2.0}, {5.0, 5.0, 5.0}, {kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}};
        EXPECT_TRUE(hasColor(renderPlot(series, {}, {}, "constant", Color{0, 0, 255, 255}), 0, 0, 255));
    }

    TEST_F(PlotRenderingTest, PartialNaNBoundsAndGroundTruthAreHandled)
    {
        PlotSeries series{{0.0, 1.0, 2.0}, {0.0, 1.0, 0.5}, {-1.0, kNaN, 0.0}, {1.0, kNaN, 1.0}};
        const std::vector<double> gt_x{0.5, 1.5, 3.0};
        const std::vector<double> gt_y{0.2, kNaN, 0.4};
        EXPECT_TRUE(hasColor(renderPlot(series, gt_x, gt_y, "bounds", Color{255, 0, 0, 255}, /*marker_x=*/1.0), 255, 0, 0));
    }

    TEST_F(PlotRenderingTest, ExplicitRangeReplacesTheFittedOne)
    {
        PlotSeries series{{0.0, 1.0, 2.0}, {0.0, 1.0, 0.5}, {kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}};
        EXPECT_TRUE(hasColor(renderPlot(series, {}, {}, "range", Color{0, 0, 255, 255}), 0, 0, 255));
        EXPECT_FALSE(hasColor(renderPlot(series, {}, {}, "range", Color{0, 0, 255, 255}, kNaN, PlotRange{100.0, 101.0, 100.0, 101.0}), 0, 0, 255))
            << "the data lies outside the view";
    }

    TEST(PlotRendering, DegenerateSizeIsClampedToAMinimum)
    {
        const Size size = clampedPlotSize(Size{0, -5});
        EXPECT_EQ(size.width, 100);
        EXPECT_EQ(size.height, 60);
    }

    TEST(PlotRendering, PlotAreaRegionsAreTheAxesAndTheInterior)
    {
        const Rect area = plotArea(kSize);
        EXPECT_GE(area.left(), 0);
        EXPECT_GE(area.top(), 0);
        EXPECT_LT(area.right(), kSize.width);
        EXPECT_LT(area.bottom(), kSize.height);
        const Point center{area.x + area.width / 2, area.y + area.height / 2};
        EXPECT_EQ(regionAt(center, kSize), PlotRegion::Plot);
        EXPECT_EQ(regionAt(Point{area.left() - 5, center.y}, kSize), PlotRegion::YAxis);
        EXPECT_EQ(regionAt(Point{center.x, area.bottom() + 5}, kSize), PlotRegion::XAxis);
        EXPECT_EQ(regionAt(Point{center.x, 1}, kSize), PlotRegion::Outside);                  // title strip
        EXPECT_EQ(regionAt(Point{area.left() - 5, area.bottom() + 5}, kSize), PlotRegion::Outside); // corner
    }

    TEST_F(PlotViewTest, WheelInsideZoomsBothAxes)
    {
        EXPECT_TRUE(view.wheel(center(), 1.0));
        ASSERT_TRUE(view.view().has_value());
        EXPECT_LT(xSpan(*view.view()), xSpan(fit));
        EXPECT_LT(ySpan(*view.view()), ySpan(fit));
        EXPECT_NEAR(xSpan(*view.view()) / xSpan(fit), ySpan(*view.view()) / ySpan(fit), 1e-12);
    }

    TEST_F(PlotViewTest, WheelOnTheYAxisZoomsOnlyVertically)
    {
        EXPECT_TRUE(view.wheel(Point{area.left() - 5, center().y}, 1.0));
        ASSERT_TRUE(view.view().has_value());
        EXPECT_DOUBLE_EQ(view.view()->x_min, fit.x_min);
        EXPECT_DOUBLE_EQ(view.view()->x_max, fit.x_max);
        EXPECT_LT(ySpan(*view.view()), ySpan(fit));
    }

    TEST_F(PlotViewTest, WheelOnTheXAxisZoomsOnlyHorizontally)
    {
        EXPECT_TRUE(view.wheel(Point{center().x, area.bottom() + 5}, -1.0)); // zoom out
        ASSERT_TRUE(view.view().has_value());
        EXPECT_GT(xSpan(*view.view()), xSpan(fit));
        EXPECT_DOUBLE_EQ(view.view()->y_min, fit.y_min);
        EXPECT_DOUBLE_EQ(view.view()->y_max, fit.y_max);
    }

    TEST_F(PlotViewTest, WheelOutsideTheAxesIsLeftForThePanelToScroll)
    {
        EXPECT_FALSE(view.wheel(Point{center().x, 1}, 1.0));
        EXPECT_FALSE(view.view().has_value());
    }

    TEST_F(PlotViewTest, DragInsidePansBothAxes)
    {
        const Point start = center();
        ASSERT_TRUE(view.press(start));
        view.move(Point{start.x + 40, start.y + 20});
        view.release();
        ASSERT_TRUE(view.view().has_value());
        // Content follows the cursor: dragging right/down shows earlier x and larger y.
        EXPECT_NEAR(view.view()->x_min, fit.x_min - 40.0 * xSpan(fit) / area.width, 1e-9);
        EXPECT_NEAR(view.view()->y_min, fit.y_min + 20.0 * ySpan(fit) / area.height, 1e-9);
        EXPECT_NEAR(xSpan(*view.view()), xSpan(fit), 1e-12);
        EXPECT_FALSE(view.dragging());
    }

    TEST_F(PlotViewTest, DragOnAnAxisPansOnlyThatAxis)
    {
        const Point start{center().x, area.bottom() + 5};
        ASSERT_TRUE(view.press(start));
        view.move(Point{start.x + 30, start.y + 30});
        view.release();
        ASSERT_TRUE(view.view().has_value());
        EXPECT_LT(view.view()->x_min, fit.x_min);
        EXPECT_DOUBLE_EQ(view.view()->y_min, fit.y_min);
    }

    TEST_F(PlotViewTest, ViewSurvivesNewContentUntilReset)
    {
        view.wheel(center(), 1.0);
        const PlotRange zoomed = *view.view();
        PlotView::Content content;
        content.series = PlotSeries{{0.0, 5.0}, {3.0, 4.0}, {kNaN, kNaN}, {kNaN, kNaN}};
        content.size = kSize;
        view.setContent(content);
        ASSERT_TRUE(view.view().has_value());
        EXPECT_DOUBLE_EQ(view.view()->x_min, zoomed.x_min);

        view.resetView();
        EXPECT_FALSE(view.view().has_value());
    }

    TEST_F(PlotViewTest, WheelWithoutDataDoesNothing)
    {
        PlotView empty;
        PlotView::Content content;
        content.size = kSize;
        empty.setContent(content);
        EXPECT_FALSE(empty.wheel(center(), 1.0));
        EXPECT_FALSE(empty.view().has_value());
    }

    TEST_F(PlotViewTest, PanelResetsEveryPlotsView)
    {
        PlotPanel panel({});
        panel.setGroups({{"a", 2}, {"b", 1}});
        PlotView::Content content;
        content.series = PlotSeries{{0.0, 1.0}, {0.0, 1.0}, {kNaN, kNaN}, {kNaN, kNaN}};
        content.size = kSize;
        for (auto [g, c] : {std::pair{0, 0}, std::pair{0, 1}, std::pair{1, 0}})
            panel.setPlot(g, c, content);
        ASSERT_NE(panel.plot(1, 0), nullptr);
        EXPECT_EQ(panel.plot(2, 0), nullptr);

        ASSERT_TRUE(panel.plot(1, 0)->wheel(center(), 1.0));
        ASSERT_TRUE(panel.plot(1, 0)->view().has_value());

        panel.resetViews();
        EXPECT_FALSE(panel.plot(0, 0)->view().has_value());
        EXPECT_FALSE(panel.plot(1, 0)->view().has_value());
    }

    // The panel routes the mouse: the mode button, a plot's pan and zoom, and scrolling elsewhere.
    TEST(PlotPanel, RoutesTheMouseToTheButtonThePlotsAndTheScroll)
    {
        int clicks = 0;
        PlotPanel panel([&clicks]()
                        { clicks++; });
        panel.setVisible(true);
        panel.setGeometry(Rect{100, 50, 500, 400});
        panel.setGroups({{"a", 3}, {"b", 3}});
        PlotView::Content content;
        content.series = PlotSeries{{0.0, 1.0}, {0.0, 1.0}, {kNaN, kNaN}, {kNaN, kNaN}};
        content.size = panel.plotSize();
        for (std::size_t g = 0; g < 2; g++)
            for (std::size_t c = 0; c < 3; c++)
                panel.setPlot(g, c, content);
        EXPECT_TRUE(panel.takesMouseAt(150, 60));
        EXPECT_FALSE(panel.takesMouseAt(50, 60));

        // The mode button is at the top.
        EXPECT_FALSE(panel.mousePress(350, 50 + 15)); // pressed, nothing to drag
        EXPECT_EQ(clicks, 1);

        // A plot: find the first one, and pan it.
        int y = 50;
        while (y < 450 && panel.itemAt(350, y).kind != PlotPanel::Item::Kind::Plot)
            y++;
        const PlotPanel::Item item = panel.itemAt(350, y + panel.plotSize().height / 2);
        ASSERT_EQ(item.kind, PlotPanel::Item::Kind::Plot);
        EXPECT_EQ(item.group, 0u);
        EXPECT_EQ(item.component, 0u);
        const int cx = item.rect.x + item.rect.width / 2, cy = item.rect.y + item.rect.height / 2;
        ASSERT_TRUE(panel.mousePress(cx, cy));
        panel.mouseMove(cx + 30, cy);
        panel.mouseRelease(cx + 30, cy);
        EXPECT_TRUE(panel.plot(0, 0)->view().has_value());

        // A wheel turn over the filter line scrolls; six plots do not fit, so it moves.
        panel.wheel(350, 50 + 50, -1.0);
        EXPECT_GT(panel.scrollOffset(), 0);
        panel.wheel(350, 50 + 50, 100.0);
        EXPECT_EQ(panel.scrollOffset(), 0);
    }

    TEST(InfoWidget, RefreshShowsChangedValuesAndBreaksLines)
    {
        InfoWidget widget;
        int value = 1;
        widget.addHeader("Header");
        widget.addLabel("Value", [&value]()
                        { return std::to_string(value); });
        widget.addLabel("Split", []()
                        { return std::string("<br>a<br>b"); });
        EXPECT_EQ(widget.lines(), (std::vector<std::string>{"Header", "Value: 1", "Split: ", "a", "b"}));
        value = 2;
        widget.refresh();
        EXPECT_EQ(widget.lines()[1], "Value: 2");
    }

    TEST(InfoWidget, ScrollsWhenTheTextDoesNotFit)
    {
        InfoWidget widget;
        widget.setVisible(true);
        for (int i = 0; i < 40; i++)
            widget.addLabel("Row " + std::to_string(i));
        widget.setGeometry(Rect{10, 10, 340, 120});
        EXPECT_TRUE(widget.takesMouseAt(20, 20));
        widget.wheel(20, 20, -2.0);
        EXPECT_EQ(widget.scrollOffset(), 6);
        widget.wheel(20, 20, 10.0);
        EXPECT_EQ(widget.scrollOffset(), 0);
    }

    TEST_F(PlotRenderingTest, InfoWidgetDrawsItsTextOnADarkBackground)
    {
        InfoWidget widget;
        widget.setVisible(true);
        widget.addLabel("Value: 1");
        const auto image = renderOverlay(Size{360, 80}, [&](Canvas &canvas)
                                         {
            widget.setGeometry(Rect{10, 10, 340, 60});
            widget.paint(canvas); });
        EXPECT_EQ(VisualizerTests::pixel(image, 5, 5)[0], 255) << "white outside the panel";
        EXPECT_LT(VisualizerTests::pixel(image, 15, 12)[0], 200) << "dark inside it";
    }

    namespace
    {
        using BiasNode3 = Biases::BiasNode<gtsam::Vector3>;
        using BiasPlotWidget = PlotWidget<BiasNode3>;

        /// Two accelerometer biases sharing a key manager (as the IMUs of one estimator do), with rows at t = 0 and 0.1.
        struct TwoBiases
        {
            Spacetime::Types::KeyManager km;
            std::shared_ptr<Biases::BiasModel<gtsam::Vector3>> accelerometer0 = std::make_shared<Biases::BiasModel<gtsam::Vector3>>();
            std::shared_ptr<Biases::BiasModel<gtsam::Vector3>> accelerometer1 = std::make_shared<Biases::BiasModel<gtsam::Vector3>>();
            gtsam::Values values;

            TwoBiases()
            {
                for (double time : {0.0, 0.1})
                    for (const auto &model : {accelerometer0, accelerometer1})
                    {
                        gtsam::Values new_values;
                        model->extendState(km, time, values, new_values);
                        values.insert(new_values);
                    }
                // accelerometer0's bias is (t, 2t, 3t), accelerometer1's is -(t, 2t, 3t).
                for (const auto &node : accelerometer0->state()->estimation_nodes)
                    values.update(node->biasKey(), gtsam::Vector3(node->time, 2 * node->time, 3 * node->time));
                for (const auto &node : accelerometer1->state()->estimation_nodes)
                    values.update(node->biasKey(), gtsam::Vector3(-node->time, -2 * node->time, -3 * node->time));
            }

            std::vector<BiasPlotWidget::NamedState> states() const { return {{"accelerometer0", accelerometer0->state()}, {"accelerometer1", accelerometer1->state()}}; }
        };

        BiasPlotWidget::SnapshotSource fixedSnapshot(double time, const gtsam::Values &values)
        {
            auto snapshot = std::make_shared<const EstimatorSnapshot>(EstimatorSnapshot{time, values});
            return [snapshot](double) { return snapshot; };
        }
    } // namespace

    TEST(PlotWidgetStates, PlotsEveryStateAgainstTimeUnderItsName)
    {
        TwoBiases biases;
        BiasPlotWidget widget(biases.states(), fixedSnapshot(0.1, biases.values));
        EXPECT_TRUE(widget.ingest(0.1));
        EXPECT_FALSE(widget.ingest(0.1)); // the same snapshot again

        const auto groups = widget.plotGroups(0.1);
        ASSERT_EQ(groups.size(), 2u);
        EXPECT_EQ(groups[0].name, "accelerometer0 bias");
        EXPECT_EQ(groups[1].name, "accelerometer1 bias");
        EXPECT_EQ(groups[0].labels, (std::vector<std::string>{"bias[0]", "bias[1]", "bias[2]"}));
        for (std::size_t g = 0; g < groups.size(); g++)
        {
            ASSERT_EQ(groups[g].series.size(), 3u);
            const double sign = g == 0 ? 1.0 : -1.0;
            for (std::size_t c = 0; c < 3; c++)
            {
                EXPECT_EQ(groups[g].series[c].x, (std::vector<double>{0.0, 0.1}));
                ASSERT_EQ(groups[g].series[c].mean.size(), 2u);
                EXPECT_DOUBLE_EQ(groups[g].series[c].mean[0], 0.0);
                EXPECT_DOUBLE_EQ(groups[g].series[c].mean[1], sign * 0.1 * static_cast<double>(c + 1));
            }
        }

        // Earlier display times show only the rows estimated by then.
        const auto earlier = widget.plotGroups(0.05);
        ASSERT_EQ(earlier.size(), 2u);
        EXPECT_EQ(earlier[0].series[0].x, (std::vector<double>{0.0}));
    }

    TEST(PlotWidgetStates, NothingToPlotBeforeASnapshot)
    {
        TwoBiases biases;
        BiasPlotWidget widget(biases.states(), [](double) { return std::shared_ptr<const EstimatorSnapshot>(); });
        EXPECT_FALSE(widget.ingest(0.1));
        EXPECT_TRUE(widget.plotGroups(0.1).empty());
    }

    TEST(PlotWidgetStates, RequiresStatesAndASnapshotSource)
    {
        TwoBiases biases;
        const auto source = fixedSnapshot(0.1, biases.values);
        EXPECT_THROW(BiasPlotWidget({}, source), std::invalid_argument);
        EXPECT_THROW(BiasPlotWidget({{"accelerometer0", nullptr}}, source), std::invalid_argument);
        EXPECT_THROW(BiasPlotWidget(biases.states(), nullptr), std::invalid_argument);
    }

    TEST(PlotWidgetStates, GroundTruthGoesWithItsStatesFirstGroup)
    {
        TwoBiases biases;
        std::vector<std::pair<double, Eigen::VectorXd>> truth = {{0.0, Eigen::Vector3d(0, 0, 0)}, {0.1, Eigen::Vector3d(1, 2, 3)}};
        auto states = biases.states();
        states[1].ground_truth = truth;
        BiasPlotWidget widget(states, fixedSnapshot(0.1, biases.values));
        widget.ingest(0.1);
        std::vector<const std::vector<std::pair<double, Eigen::VectorXd>> *> ground_truth;
        const auto groups = widget.plotGroups(0.1, &ground_truth);
        ASSERT_EQ(ground_truth.size(), groups.size());
        EXPECT_EQ(ground_truth[0], nullptr); // accelerometer0 has none
        ASSERT_NE(ground_truth[1], nullptr);
        EXPECT_EQ(ground_truth[1]->size(), 2u);
    }

    TEST(PlotWidgetStates, GroundTruthIsDrawnUpToTheDisplayedTime)
    {
        const std::vector<std::pair<double, Eigen::VectorXd>> truth = {
            {0.0, Eigen::Vector3d(0, 0, 0)}, {0.1, Eigen::Vector3d(1, 2, 3)}, {0.2, Eigen::Vector3d(2, 4, 6)}};
        const GroundTruthPoints points = BiasPlotWidget::stateGroundTruth(truth, 0.1);
        EXPECT_EQ(points.x, (std::vector<double>{0.0, 0.1}));
        ASSERT_EQ(points.components.size(), 3u);
        EXPECT_EQ(points.components[2], (std::vector<double>{0.0, 3.0}));
    }

    TEST(PlotWidgetStates, GroundTruthMustBeInTimeOrder)
    {
        TwoBiases biases;
        auto states = biases.states();
        states[0].ground_truth = {{0.1, Eigen::Vector3d::Zero()}, {0.0, Eigen::Vector3d::Zero()}};
        EXPECT_THROW(BiasPlotWidget(states, fixedSnapshot(0.1, biases.values)), std::invalid_argument);
    }

    TEST(PlotWidgetStates, RobotViewGroupsAreNotPrefixed)
    {
        using Node = ContinuumRobots::WNOA::Node<gtsam::Pose3>;
        ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<gtsam::Pose3>>::Options options;
        options.base_start_point.epsilon((Eigen::Vector<double, 6>() << 0, 0, 0, 1, 0, 0).finished());
        auto prior = std::make_shared<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<gtsam::Pose3>>>(1.0, 2, options);
        auto state = prior->state();
        Spacetime::Types::KeyManager km;
        gtsam::Values values;
        prior->extendState(km, 0.0, gtsam::Values(), values);

        auto robot_view = std::make_shared<ContinuumRobot<Node>>(state);
        robot_view->bindSnapshotSource(PlotWidget<Node>::SnapshotSource(fixedSnapshot(0.0, values)));
        PlotWidget<Node> widget(robot_view);
        EXPECT_TRUE(widget.ingest(0.0));
        const auto groups = widget.plotGroups(0.0);
        ASSERT_EQ(groups.size(), 3u);
        EXPECT_EQ(groups[0].name, "pose");
        EXPECT_EQ(groups[1].name, "strain");
        EXPECT_EQ(groups[2].name, "velocity");
        EXPECT_EQ(groups[0].series[0].x, (std::vector<double>{0.0}));
    }
} // namespace Spacetime

#include <chrono>
#include <cmath>
#include <thread>

#include <gtest/gtest.h>
#include <vtkCallbackCommand.h>
#include <vtkCamera.h>
#include <vtkCommand.h>
#include <vtkNew.h>
#include <vtkRenderWindow.h>
#include <vtkRenderer.h>
#include <vtkRenderWindowInteractor.h>

#include <spacetime/visualizer/default/Visualizer.hpp>

#include "OverlayRender.hpp"

// The window's interaction, driven through its interactor as a real window's events are
// (offscreen, the interactor has no platform window behind it, but its style is the window's).
namespace Spacetime::Visualization::Default
{
    namespace
    {
        class VisualizerWindowTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if (!VisualizerTests::canRender())
                    GTEST_SKIP() << "VTK renders through X only, and there is no display";
            }

            /// A left click at window pixel (x, y), origin at the top left.
            static void click(Visualizer &visualizer, int x, int y)
            {
                vtkRenderWindowInteractor *interactor = visualizer.getInteractor();
                const int vtk_y = visualizer.windowSize().height - 1 - y; // VTK's origin is the bottom left
                interactor->SetEventInformation(x, vtk_y);
                interactor->InvokeEvent(vtkCommand::LeftButtonPressEvent);
                interactor->SetEventInformation(x, vtk_y);
                interactor->InvokeEvent(vtkCommand::LeftButtonReleaseEvent);
            }

            /// A key press, as the window delivers it.
            static void key(Visualizer &visualizer, char code, const char *sym)
            {
                vtkRenderWindowInteractor *interactor = visualizer.getInteractor();
                interactor->SetKeyEventInformation(0, 0, code, 1, sym);
                interactor->InvokeEvent(vtkCommand::KeyPressEvent);
                interactor->InvokeEvent(vtkCommand::CharEvent);
            }
        };
    } // namespace

    // Clicking the timeline jumps straight to the clicked time (it does not step towards it),
    // wherever along the strip (bar or tick labels) the click is.
    TEST_F(VisualizerWindowTest, ClickingTheTimelineJumpsToTheClickedTime)
    {
        VisualizerOptions options;
        options.show_timeline_widget = true;
        Visualizer visualizer(options, "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 10.0);
        visualizer.playback().pause();
        visualizer.update(0.0); // lays the overlays out

        const Rect bar = visualizer.timeline().bar();
        const auto x_at = [&](double fraction)
        { return bar.x + static_cast<int>(std::lround(fraction * (bar.width - 1))); };

        click(visualizer, x_at(0.7), bar.y + bar.height / 2);
        EXPECT_NEAR(visualizer.playback().displayedTime(), 7.0, 0.02);
        EXPECT_FALSE(visualizer.timeline().isDragging());

        // Back, far from the current time, clicking on the tick labels below the bar.
        click(visualizer, x_at(0.2), bar.y + bar.height + 14);
        EXPECT_NEAR(visualizer.playback().displayedTime(), 2.0, 0.02);

        // The marker follows once playback is drawn again.
        visualizer.update(visualizer.playback().displayedTime());
        EXPECT_NEAR(visualizer.timeline().value(), 200, 1);
    }

    // The animation keeps ticking while the camera is dragged (the trackball style takes the
    // interactor's timer events during a drag), and the camera does not drift between mouse moves.
    TEST_F(VisualizerWindowTest, TimerTicksDuringACameraDrag)
    {
        Visualizer visualizer(VisualizerOptions(), "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 10.0);
        visualizer.update(0.0);
        int ticks = 0;
        visualizer.addTickCallback([&ticks]()
                                   { ticks++; });
        vtkRenderWindowInteractor *interactor = visualizer.getInteractor();
        int timer_id = 1;

        interactor->InvokeEvent(vtkCommand::TimerEvent, &timer_id);
        EXPECT_EQ(ticks, 1) << "idle";

        // A press on the 3D view (no overlay there): the camera starts turning.
        interactor->SetEventInformation(640, 360);
        interactor->InvokeEvent(vtkCommand::LeftButtonPressEvent);
        interactor->SetEventInformation(660, 370);
        interactor->InvokeEvent(vtkCommand::MouseMoveEvent);
        double before[3], after[3];
        visualizer.getRenderer()->GetActiveCamera()->GetPosition(before);
        const int before_timers = ticks; // the move may have ticked too, if a frame was due
        for (int i = 0; i < 3; i++)
            interactor->InvokeEvent(vtkCommand::TimerEvent, &timer_id);
        visualizer.getRenderer()->GetActiveCamera()->GetPosition(after);
        EXPECT_EQ(ticks, before_timers + 3) << "while dragging";
        for (int i = 0; i < 3; i++)
            EXPECT_DOUBLE_EQ(after[i], before[i]) << "the camera moves with the mouse only";

        interactor->InvokeEvent(vtkCommand::LeftButtonReleaseEvent);
        interactor->InvokeEvent(vtkCommand::TimerEvent, &timer_id);
        EXPECT_EQ(ticks, before_timers + 4) << "after the drag";
    }

    // Mouse motion ticks the animation too if the timer is well overdue (two frames), in case a
    // stream of it keeps the platform's event loop from delivering the timer.
    TEST_F(VisualizerWindowTest, MouseMotionTicksWhenTheTimerIsOverdue)
    {
        Visualizer visualizer(VisualizerOptions(), "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 10.0);
        visualizer.update(0.0);
        int ticks = 0;
        visualizer.addTickCallback([&ticks]()
                                   { ticks++; });
        vtkRenderWindowInteractor *interactor = visualizer.getInteractor();
        interactor->SetEventInformation(640, 360);
        interactor->InvokeEvent(vtkCommand::LeftButtonPressEvent);

        // Motion events only (no timer event), for about 0.3 s.
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; std::chrono::steady_clock::now() - start < std::chrono::milliseconds(300); i++)
        {
            interactor->SetEventInformation(640 + i % 50, 360);
            interactor->InvokeEvent(vtkCommand::MouseMoveEvent);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        interactor->InvokeEvent(vtkCommand::LeftButtonReleaseEvent);
        // About one tick per 66 ms: a few, and not one per motion event.
        EXPECT_GE(ticks, 3);
        EXPECT_LE(ticks, 6);
    }

    // Mouse and wheel events move the camera without rendering: only the tick renders, so a burst
    // of events never backs the event queue up, and the camera and animation are drawn together.
    TEST_F(VisualizerWindowTest, OnlyTheTickRenders)
    {
        Visualizer visualizer(VisualizerOptions(), "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 10.0);
        visualizer.update(0.0);
        int renders = 0;
        vtkNew<vtkCallbackCommand> count;
        count->SetClientData(&renders);
        count->SetCallback([](vtkObject *, unsigned long, void *renders, void *)
                           { ++*static_cast<int *>(renders); });
        visualizer.getRenderWindow()->AddObserver(vtkCommand::StartEvent, count);
        vtkRenderWindowInteractor *interactor = visualizer.getInteractor();
        int timer_id = 1;
        interactor->InvokeEvent(vtkCommand::TimerEvent, &timer_id); // a tick just now: not overdue
        renders = 0;
        vtkCamera *camera = visualizer.getRenderer()->GetActiveCamera();
        double before[3], after[3];
        camera->GetPosition(before);

        interactor->SetEventInformation(640, 360);
        for (int i = 0; i < 5; i++)
            interactor->InvokeEvent(vtkCommand::MouseWheelForwardEvent);
        interactor->InvokeEvent(vtkCommand::LeftButtonPressEvent);
        for (int i = 0; i < 5; i++)
        {
            interactor->SetEventInformation(640 + 10 * i, 360);
            interactor->InvokeEvent(vtkCommand::MouseMoveEvent);
        }
        interactor->InvokeEvent(vtkCommand::LeftButtonReleaseEvent);
        camera->GetPosition(after);
        EXPECT_EQ(renders, 0);
        EXPECT_FALSE(after[0] == before[0] && after[1] == before[1] && after[2] == before[2]) << "the camera moved";

        interactor->InvokeEvent(vtkCommand::TimerEvent, &timer_id);
        EXPECT_EQ(renders, 1);
    }

    // Online the timeline is display only: a click on it goes to the camera, not to playback.
    TEST_F(VisualizerWindowTest, OnlineTheTimelineDoesNotSeek)
    {
        VisualizerOptions options;
        options.show_timeline_widget = true;
        options.online = true;
        Visualizer visualizer(options, "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 10.0);
        visualizer.update(0.0);
        const Rect bar = visualizer.timeline().bar();
        EXPECT_FALSE(visualizer.takesMouseAt(bar.x + bar.width / 2, bar.y + bar.height / 2));
    }

    // Keys reach the scene's bindings through the window's interactor style (and VTK's own
    // key shortcuts, e.g. q to exit, are off).
    TEST_F(VisualizerWindowTest, KeysReachTheBindings)
    {
        VisualizerOptions options;
        options.estimation_period = 0.1;
        Visualizer visualizer(options, "", WindowMode::Offscreen);
        visualizer.setTimeRange(0.0, 1.0);
        visualizer.update(0.0);
        ASSERT_EQ(visualizer.playback().state(), PlaybackState::Playing);

        key(visualizer, ' ', "space");
        EXPECT_EQ(visualizer.playback().state(), PlaybackState::Paused);

        visualizer.playback().seek(0.23);
        key(visualizer, 0, "Right");
        EXPECT_NEAR(visualizer.playback().displayedTime(), 0.3, 1e-9);

        key(visualizer, 'h', "h");
        EXPECT_TRUE(visualizer.diagnosticsVisible());
        key(visualizer, 'H', "H"); // either case
        EXPECT_FALSE(visualizer.diagnosticsVisible());
    }
} // namespace Spacetime::Visualization::Default

#ifndef TESTS_VISUALIZER_OVERLAYRENDER_HPP
#define TESTS_VISUALIZER_OVERLAYRENDER_HPP

#include <array>
#include <cstdlib>
#include <functional>

#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkRenderWindow.h>
#include <vtkRenderingOpenGLConfigure.h>
#include <vtkSmartPointer.h>
#include <vtkWindowToImageFilter.h>

#include <spacetime/visualizer/default/Overlay.hpp>
#include <spacetime/visualizer/default/Scene.hpp>

/// Rendering overlays offscreen in tests (see renderOverlay).
namespace Spacetime::VisualizerTests
{
    /// Whether VTK can render here: an X-only VTK needs a display.
    inline bool canRender()
    {
#if defined(VTK_USE_X) && !defined(VTK_OPENGL_HAS_EGL) && !defined(VTK_OPENGL_HAS_OSMESA)
        const char *display = std::getenv("DISPLAY");
        return display && *display;
#else
        return true;
#endif
    }

    /// A Scene in an offscreen window of a given size, for drawing overlays into.
    class OffscreenScene : public Visualization::Default::Scene
    {
    public:
        /// Without the world frame (`show_world_frame` off), so only what is added is drawn.
        explicit OffscreenScene(Visualization::Default::Size size) : Scene(noWorldFrame())
        {
            auto window = vtkSmartPointer<vtkRenderWindow>::New();
            window->SetOffScreenRendering(1);
            window->SetSize(size.width, size.height);
            attachRenderWindow(window);
            initScene();
        }

        static Visualization::VisualizerOptions noWorldFrame()
        {
            Visualization::VisualizerOptions options;
            options.show_world_frame = false;
            return options;
        }

        /// Renders, and returns the frame (RGB, bottom row first).
        vtkSmartPointer<vtkImageData> render()
        {
            renderScene();
            vtkNew<vtkWindowToImageFilter> grab;
            grab->SetInput(getRenderWindow());
            grab->SetInputBufferTypeToRGB();
            grab->ReadFrontBufferOff();
            grab->ShouldRerenderOff();
            grab->Update();
            auto frame = vtkSmartPointer<vtkImageData>::New();
            frame->DeepCopy(grab->GetOutput());
            return frame;
        }
    };

    /// An overlay painting with `paint`, over the whole window.
    struct FunctionOverlay : Visualization::Default::Overlay
    {
        std::function<void(Visualization::Default::Canvas &)> fn;
        void paint(Visualization::Default::Canvas &canvas) const override { fn(canvas); }
    };

    /// `paint` drawn alone in a window of `size` (on the scene's white background), as an RGB frame.
    inline vtkSmartPointer<vtkImageData> renderOverlay(Visualization::Default::Size size, std::function<void(Visualization::Default::Canvas &)> paint)
    {
        OffscreenScene scene(size);
        FunctionOverlay overlay;
        overlay.fn = std::move(paint);
        scene.addOverlay(&overlay, [](Visualization::Default::Size window)
                         { return Visualization::Default::Rect{0, 0, window.width, window.height}; });
        return scene.render();
    }

    /// The pixel at (x, y) of `frame` (y from the top), as RGB.
    inline std::array<int, 3> pixel(vtkImageData *frame, int x, int y)
    {
        int dimensions[3];
        frame->GetDimensions(dimensions);
        const auto *p = static_cast<const unsigned char *>(frame->GetScalarPointer(x, dimensions[1] - 1 - y, 0));
        return {p[0], p[1], p[2]};
    }

    /// Whether any pixel of `frame` is within `tolerance` of (r, g, b).
    inline bool hasColor(vtkImageData *frame, int r, int g, int b, int tolerance = 40)
    {
        int dimensions[3];
        frame->GetDimensions(dimensions);
        for (int y = 0; y < dimensions[1]; y++)
            for (int x = 0; x < dimensions[0]; x++)
            {
                const auto c = pixel(frame, x, y);
                if (std::abs(c[0] - r) <= tolerance && std::abs(c[1] - g) <= tolerance && std::abs(c[2] - b) <= tolerance)
                    return true;
            }
        return false;
    }

    /// Whether any pixel of `frame` is not white (something was drawn).
    inline bool hasInk(vtkImageData *frame)
    {
        int dimensions[3];
        frame->GetDimensions(dimensions);
        for (int y = 0; y < dimensions[1]; y++)
            for (int x = 0; x < dimensions[0]; x++)
            {
                const auto c = pixel(frame, x, y);
                if (c[0] < 200 || c[1] < 200 || c[2] < 200)
                    return true;
            }
        return false;
    }
} // namespace Spacetime::VisualizerTests

#endif // TESTS_VISUALIZER_OVERLAYRENDER_HPP

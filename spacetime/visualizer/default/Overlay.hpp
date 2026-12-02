/**
 * @file Overlay.hpp
 * @brief The default backend's 2D overlays (panels, labels, the timeline, plots), drawn over a
 *        Scene's 3D view with VTK's 2D context: Overlay (a rectangle of the window that paints
 *        itself and may take the mouse), Canvas (what it paints with), and their geometry types.
 *        Coordinates are window pixels with the origin at the top left, y down (Canvas converts
 *        to VTK's bottom-left origin).
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_OVERLAY_HPP
#define SPACETIME_VISUALIZER_DEFAULT_OVERLAY_HPP

#include <algorithm>
#include <string>
#include <vector>

class vtkContext2D;

namespace Spacetime::Visualization::Default
{
    /// An 8-bit RGBA colour.
    struct Color
    {
        unsigned char r = 0, g = 0, b = 0, a = 255;
    };

    /// A size [px].
    struct Size
    {
        int width = 0, height = 0;
        bool operator==(const Size &other) const { return width == other.width && height == other.height; }
        bool operator!=(const Size &other) const { return !(*this == other); }
    };

    /// A point [px], origin at the window's top left, y down.
    struct Point
    {
        int x = 0, y = 0;
    };

    /// A rectangle [px], origin at the window's top left, y down.
    struct Rect
    {
        int x = 0, y = 0, width = 0, height = 0;

        int left() const { return x; }
        int top() const { return y; }
        /// The last column inside (as QRect::right).
        int right() const { return x + width - 1; }
        /// The last row inside (as QRect::bottom).
        int bottom() const { return y + height - 1; }
        Size size() const { return {width, height}; }
        bool contains(int px, int py) const { return px >= x && px < x + width && py >= y && py < y + height; }
        bool contains(Point p) const { return contains(p.x, p.y); }
        bool operator==(const Rect &other) const { return x == other.x && y == other.y && width == other.width && height == other.height; }
    };

    /// How Canvas::text sets a string in its rectangle.
    struct TextStyle
    {
        enum class Align
        {
            Left,
            Center,
            Right
        };
        double size = 12.0;     ///< Font size [px].
        bool bold = false;
        bool italic = false;
        Color color{0, 0, 0, 255};
        Align align = Align::Center; ///< Horizontal; vertically, text is always centred.
    };

    /**
     * @brief What an Overlay paints with: a thin, QPainter-like layer over vtkContext2D in
     *        top-left window coordinates. A pen strokes lines and outlines, a brush fills.
     *        Only valid during the paint it was made for.
     */
    class Canvas
    {
    public:
        /// Paints with `painter` into a window of `window` pixels.
        Canvas(vtkContext2D *painter, Size window);
        ~Canvas();

        /// Strokes with `color`, `width` px wide, dashed or solid.
        void setPen(Color color, float width = 1.0f, bool dashed = false);
        /// No outlines.
        void noPen();
        /// Fills with `color`.
        void setBrush(Color color);
        /// No fill.
        void noBrush();

        void line(double x1, double y1, double x2, double y2);
        /// The pen's outline and the brush's fill of `rect`.
        void rect(const Rect &rect);
        /// `rect` filled with `color` (pen and brush kept).
        void fillRect(const Rect &rect, Color color);
        /// A circle of radius `radius` at (cx, cy), outlined by the pen and filled by the brush.
        void circle(double cx, double cy, double radius);
        /// `text` (one line) set in `rect` as `style` says.
        void text(const Rect &rect, const std::string &text, const TextStyle &style);
        /// Clips further painting to `rect` (in the window), within any clip already set, until the matching unclip().
        void clip(const Rect &rect);
        /// Undoes the last clip().
        void unclip();

        Size window() const { return m_window; }

    private:
        vtkContext2D *mp_painter;
        Size m_window;
        bool m_pen = true, m_brush = false;
        /// The clips set (see clip), each within the previous one.
        std::vector<Rect> m_clips;
        void applyClip();

        /// VTK's y (origin at the bottom) for top-left y `y`.
        float flip(double y) const { return static_cast<float>(m_window.height - y); }
    };

    /**
     * @brief A 2D element drawn over a Scene's 3D view, in a rectangle of the window (its
     *        geometry, set by the layout it was added with, see Scene::addOverlay). Hidden ones
     *        are neither drawn nor take the mouse. Mouse events where an overlay
     *        takesMouseAt() go to it and never reach the camera; a press it accepts also
     *        sends it the moves and the release that follow.
     */
    class Overlay
    {
    public:
        virtual ~Overlay() = default;

        /// Paints the overlay (only called while visible).
        virtual void paint(Canvas &canvas) const = 0;

        void setGeometry(const Rect &geometry)
        {
            m_geometry = geometry;
            geometryChanged();
        }
        /// The same, from its parts.
        void setGeometry(int x, int y, int width, int height) { setGeometry(Rect{x, y, width, height}); }
        const Rect &geometry() const { return m_geometry; }
        int width() const { return m_geometry.width; }
        int height() const { return m_geometry.height; }

        void setVisible(bool visible) { m_visible = visible; }
        bool isVisible() const { return m_visible; }
        bool isHidden() const { return !m_visible; }

        /// Whether mouse events at (x, y) go to this overlay rather than the camera. By default: while shown, inside its geometry.
        virtual bool takesMouseAt(int x, int y) const { return m_visible && m_geometry.contains(x, y); }
        /// A left press at (x, y); true to receive the moves and the release that follow.
        virtual bool mousePress(int x, int y) { return false; }
        /// The mouse moved to (x, y) after an accepted press.
        virtual void mouseMove(int x, int y) {}
        /// The press ended at (x, y).
        virtual void mouseRelease(int x, int y) {}
        /// A wheel turn of `notches` (positive: away from the user) at (x, y).
        virtual void wheel(int x, int y, double notches) {}

    protected:
        /// Called after setGeometry.
        virtual void geometryChanged() {}

    private:
        Rect m_geometry;
        bool m_visible = true;
    };
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_OVERLAY_HPP

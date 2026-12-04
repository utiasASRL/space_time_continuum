#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include <spacetime/estimator/utilities/logger.hpp>
#include <spacetime/visualizer/default/Overlay.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief Timeline overlay: a thin bar marking the current time, with labelled major/minor
     *        tick marks underneath and an optional highlighted window (e.g. the estimator's
     *        fixed-lag window) ending at the current time. Visualizer::update() sets the value
     *        every frame, except while it is being dragged. With a seek callback (see
     *        setSeekCallback; the visualizer sets one offline only), clicking the timeline jumps
     *        playback to the time under the cursor, and dragging follows it; without one it lets
     *        the mouse through to the camera.
     */
    class TimelineWidget : public Overlay
    {
        // Layout [px].
        static constexpr int _element_padding = 2;          ///< Gap between bar, ticks and labels.
        static constexpr int _font_px_size = 13;            ///< Tick label font size.
        static constexpr int _tick_height = 10;             ///< Major tick length (minor ticks are 4 px shorter).
        static constexpr int _slider_height = 10;           ///< Bar height.
        static constexpr int _handle_width = 1;             ///< Current-time marker width.
        static constexpr int _x_padding = _font_px_size;    ///< Horizontal inset, so edge labels fit.

        /// Top offset vertically centring the bar and ticks (see geometryChanged).
        int m_y_padding = 0;
        /// Slider value range, and the time span [s] it maps to (see setRange).
        int m_min = 0, m_max = 1000;
        int m_value = 0;
        double m_start_time = 0.0;
        double m_end_time = 10.0;
        /// Highlighted window width [s], or negative for none (see setRange).
        double m_window_size = -1.0;
        /// Called with the time the user moved to; empty if display only.
        std::function<void(double)> m_on_seek;
        bool m_dragging = false;


        /// The x [px] of the current-time marker.
        int handleX() const
        {
            const int range = std::max(1, m_max - m_min);
            return bar().x + static_cast<int>(std::lround(static_cast<double>(m_value - m_min) * (bar().width - _handle_width) / range));
        }

        /// The value at window x `x`.
        int valueAt(int x) const
        {
            const Rect b = bar();
            const double fraction = std::clamp(static_cast<double>(x - b.x) / std::max(1, b.width - _handle_width), 0.0, 1.0);
            return m_min + static_cast<int>(std::lround(fraction * (m_max - m_min)));
        }

        /// Seeks to window x `x`.
        void seekTo(int x)
        {
            m_value = valueAt(x);
            if (m_on_seek)
                m_on_seek(timeAt(m_value));
        }

        /// The time [s] at slider value `value`.
        double timeAt(int value) const
        {
            const int range = std::max(1, m_max - m_min);
            return m_start_time + (m_end_time - m_start_time) * static_cast<double>(value - m_min) / range;
        }

        /// The label of a major tick at `tick_time`, formatted for `major_tick_interval`.
        static std::string tickLabel(double tick_time, double major_tick_interval)
        {
            char buffer[32];
            const int total_seconds = static_cast<int>(tick_time);
            if (major_tick_interval >= 3600.0)
                std::snprintf(buffer, sizeof(buffer), "%d:%02d", total_seconds / 3600, (total_seconds % 3600) / 60); // hours:minutes
            else if (major_tick_interval >= 60.0)
                std::snprintf(buffer, sizeof(buffer), "%d:%02d", total_seconds / 60, total_seconds % 60); // minutes:seconds
            else
                std::snprintf(buffer, sizeof(buffer), major_tick_interval < 1.0 ? "%.1f" : "%.0f", tick_time);
            return buffer;
        }

    public:
        /// The bar's rectangle in the window (the ticks and labels are below it).
        Rect bar() const { return Rect{geometry().x + _x_padding, geometry().y + m_y_padding, std::max(1, width() - 2 * _x_padding), _slider_height}; }

        /// A display-only timeline. Call setRange() and setGeometry() before use.
        TimelineWidget() = default;

        /// Moves the marker to `value` (in the units passed to setRange as min/max).
        void setValue(int value) { m_value = std::clamp(value, m_min, m_max); }
        /// The marker's value.
        int value() const { return m_value; }

        /**
         * @brief Lets the user seek: dragging or clicking the bar calls `on_seek` with the time
         *        [s] it was moved to. An empty function makes it display only again (the mouse
         *        then goes through to the camera).
         */
        void setSeekCallback(std::function<void(double)> on_seek) { m_on_seek = std::move(on_seek); }

        /// True while the user drags the marker (see Visualizer::update).
        bool isDragging() const { return m_dragging; }

        /**
         * @brief Sets the integer value range and the time span it represents.
         * @param min, max     Value range (mapped linearly to [start_time, end_time]).
         * @param start_time, end_time Time span [s] labelled by the ticks.
         * @param window_size  Width [s] of the highlighted window, ending at the marker's time;
         *                     negative, or not shorter than the span, highlights the whole bar.
         */
        void setRange(int min, int max, double start_time, double end_time, double window_size = -1)
        {
            m_min = min;
            m_max = std::max(min, max);
            m_value = std::clamp(m_value, m_min, m_max);
            m_start_time = start_time;
            m_end_time = end_time;
            m_window_size = (window_size < m_end_time - m_start_time) ? window_size : -1.0;
        }

        void paint(Canvas &canvas) const override
        {
            const Rect b = bar();
            // Without a window, the whole bar; with one, a light shade up to the marker and the
            // window [marker time - window, marker time] in the highlight colour.
            const int handle_x = handleX();
            if (m_window_size < 0)
                canvas.fillRect(b, Color{255, 120, 120, 255});
            else
            {
                const double px_per_second = (b.width - _handle_width) / std::max(1e-12, m_end_time - m_start_time);
                const int window_x = std::max(b.x, handle_x - static_cast<int>(std::lround(m_window_size * px_per_second)));
                canvas.fillRect(Rect{b.x, b.y, handle_x - b.x, b.height}, Color{255, 201, 201, 255});
                canvas.fillRect(Rect{window_x, b.y, handle_x - window_x, b.height}, Color{255, 120, 120, 255});
            }
            canvas.fillRect(Rect{handle_x, b.y - 2, std::max(2, _handle_width), b.height + 4}, Color{0, 0, 0, 255});

            // Ticks: the major interval is the smallest preset giving <= 20 major ticks, with 10 minor ticks each.
            const double duration = m_end_time - m_start_time;
            if (!(duration > 0.0))
                return;
            double major_tick_interval = 1.0;
            for (double interval : {1.0, 2.0, 4.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0})
            {
                major_tick_interval = interval;
                if (duration / interval <= 20.0)
                    break;
            }
            const double minor_tick_interval = major_tick_interval / 10.0;
            canvas.setPen(Color{0, 0, 0, 255}, 1.0f);
            const int y = b.y + _slider_height + _element_padding;
            const auto x_of = [&](double t)
            { return std::round(static_cast<double>(b.x) + ((t - m_start_time) / duration) * (b.width - _handle_width)); };
            for (int i = static_cast<int>(std::ceil(m_start_time / minor_tick_interval)); i <= static_cast<int>(std::floor(m_end_time / minor_tick_interval)); i++)
            {
                const double tick_time = i * minor_tick_interval;
                if (tick_time < m_start_time || tick_time > m_end_time || std::abs(std::fmod(tick_time, major_tick_interval)) < minor_tick_interval * 0.1)
                    continue;
                canvas.line(x_of(tick_time), y, x_of(tick_time), y + _tick_height - 4);
            }
            TextStyle label_style;
            label_style.size = _font_px_size;
            for (int i = static_cast<int>(std::ceil(m_start_time / major_tick_interval)); i <= static_cast<int>(std::floor(m_end_time / major_tick_interval)); i++)
            {
                const double tick_time = i * major_tick_interval;
                if (tick_time < m_start_time || tick_time > m_end_time)
                    continue;
                const double x = x_of(tick_time);
                canvas.line(x, y, x, y + _tick_height);
                canvas.text(Rect{static_cast<int>(x) - 2 * _font_px_size, y + _tick_height + _element_padding, 4 * _font_px_size, _font_px_size + 2},
                            tickLabel(tick_time, major_tick_interval), label_style);
            }
        }

        /// The whole strip (the bar, its ticks and labels), and only with a seek callback: a click anywhere along it jumps to the time under the cursor.
        bool takesMouseAt(int x, int y) const override
        {
            if (!isVisible() || !m_on_seek)
                return false;
            const Rect b = bar();
            return Rect{b.x - _x_padding, geometry().y, b.width + 2 * _x_padding, height()}.contains(x, y);
        }
        bool mousePress(int x, int) override
        {
            m_dragging = true;
            seekTo(x);
            return true;
        }
        void mouseMove(int x, int) override
        {
            if (m_dragging)
                seekTo(x);
        }
        void mouseRelease(int x, int) override
        {
            if (m_dragging)
                seekTo(x);
            m_dragging = false;
        }

    protected:
        /// Vertically centres the bar and ticks; warns if the height is too small to fit them.
        void geometryChanged() override
        {
            m_y_padding = (height() - _slider_height - _font_px_size - _tick_height - 2 * _element_padding) / 2;
            if (m_y_padding < 0)
                internal::warning() << "TimelineWidget: Not enough height to display timeline properly. Minimum: "
                          << (_slider_height + _font_px_size + _tick_height + 2 * _element_padding) << "px required.";
        }
    };
} // namespace Spacetime::Visualization::Default

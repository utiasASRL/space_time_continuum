#include <algorithm>
#include <cmath>
#include <cstdio>

#include "PlotRendering.hpp"

namespace Spacetime::Visualization::Default
{
    namespace
    {
        /// Whether xs[i] and ys[i] are both finite.
        bool finitePair(const std::vector<double> &xs, const std::vector<double> &ys, std::size_t i)
        {
            return std::isfinite(xs[i]) && std::isfinite(ys[i]);
        }

        /// Whether `xs` and `ys` have the same, non-zero length.
        bool matched(const std::vector<double> &xs, const std::vector<double> &ys)
        {
            return !xs.empty() && xs.size() == ys.size();
        }

        /// Title font size [px] for a plot `height` pixels tall.
        double titleSize(int height) { return 1.33 * std::clamp(height / 25, 8, 12); }
        /// Height [px] of the title line.
        int titleHeight(int height) { return static_cast<int>(std::ceil(1.5 * titleSize(height))); }

        /// `value` formatted as printf's `format`.
        std::string format(const char *format, double value)
        {
            char buffer[48];
            std::snprintf(buffer, sizeof(buffer), format, value);
            return buffer;
        }
    } // namespace

    Size clampedPlotSize(Size size) { return Size{std::max(100, size.width), std::max(60, size.height)}; }

    Rect plotArea(Size size)
    {
        size = clampedPlotSize(size);
        const int width = size.width, height = size.height;
        const int left_margin = std::max(50, width / 8);
        const int margin = std::max(25, std::min(width, height) / 15);
        const int top_margin = std::max(margin, titleHeight(height) + 10);
        return Rect{left_margin, top_margin, width - left_margin - margin, height - top_margin - margin};
    }

    PlotRegion regionAt(Point position, Size size)
    {
        const Rect area = plotArea(size);
        const bool in_x = position.x >= area.left() && position.x <= area.right();
        const bool in_y = position.y >= area.top() && position.y <= area.bottom();
        if (in_x && in_y)
            return PlotRegion::Plot;
        if (in_y && position.x >= 0 && position.x < area.left())
            return PlotRegion::YAxis;
        if (in_x && position.y > area.bottom() && position.y < clampedPlotSize(size).height)
            return PlotRegion::XAxis;
        return PlotRegion::Outside;
    }

    void paintPlot(Canvas &canvas, Point origin, const PlotSeries &series, const std::vector<double> &gt_x, const std::vector<double> &gt_y,
                   const std::string &title, Color color, Size size, double marker_x, const std::optional<PlotRange> &range)
    {
        size = clampedPlotSize(size);
        const int width = size.width;
        const int height = size.height;
        const Rect image{origin.x, origin.y, width, height};
        canvas.fillRect(image, Color{255, 255, 255, 255});

        const bool has_mean = matched(series.x, series.mean);
        const bool has_bounds = has_mean && series.lower.size() == series.x.size() && series.upper.size() == series.x.size();
        const bool has_gt = matched(gt_x, gt_y);

        TextStyle label_style;
        label_style.size = std::max(8, height / 25);
        const std::optional<PlotRange> fitted = fitRange(series, gt_x, gt_y);
        if (!fitted)
        {
            canvas.text(image, "No data available", label_style);
            return;
        }
        const PlotRange shown = range ? *range : *fitted;
        const double x_min = shown.x_min, x_max = shown.x_max;
        const double y_min = shown.y_min, y_max = shown.y_max;
        const double y_range = y_max - y_min;

        // Common power-of-ten factor for very small or large values.
        const double max_abs = std::max(std::abs(y_min), std::abs(y_max));
        int exponent = 0;
        double scale = 1.0;
        if (max_abs > 0 && (max_abs < 0.001 || max_abs >= 10000))
        {
            exponent = static_cast<int>(std::floor(std::log10(max_abs)));
            scale = std::pow(10.0, -exponent);
        }

        const Rect area = plotArea(size);
        const Rect plot_rect{origin.x + area.x, origin.y + area.y, area.width, area.height};
        auto px = [&](double x)
        { return plot_rect.left() + (x - x_min) / (x_max - x_min) * plot_rect.width; };
        auto py = [&](double y)
        { return plot_rect.bottom() - (y - y_min) / (y_max - y_min) * plot_rect.height; };

        TextStyle title_style;
        title_style.size = titleSize(height);
        title_style.bold = true;
        canvas.text(Rect{origin.x, origin.y + 4, width, titleHeight(height)}, title, title_style);
        if (exponent != 0)
        {
            TextStyle exponent_style = label_style;
            exponent_style.align = TextStyle::Align::Left;
            canvas.text(Rect{plot_rect.left() + 5, plot_rect.top() - 18, 80, 15}, "x10^" + std::to_string(exponent), exponent_style);
        }

        // Grid with tick labels.
        const Color grid{211, 211, 211, 255}, black{0, 0, 0, 255};
        const int x_grids = std::max(3, std::min(6, width / 120));
        for (int i = 0; i <= x_grids; i++)
        {
            const double x = x_min + (x_max - x_min) * i / x_grids;
            const int sx = static_cast<int>(px(x));
            canvas.setPen(grid, 1.0f);
            canvas.line(sx, plot_rect.top(), sx, plot_rect.bottom());
            canvas.text(Rect{sx - 25, plot_rect.bottom() + 5, 50, 15}, format("%.3g", x), label_style);
        }
        const double scaled_range = y_range * scale;
        const int decimals = scaled_range < 0.1 ? 3 : (scaled_range > 100 ? 1 : 2);
        const int y_grids = std::max(3, std::min(6, height / 60));
        TextStyle y_style = label_style;
        y_style.align = TextStyle::Align::Right;
        for (int i = 0; i <= y_grids; i++)
        {
            const double y = y_min + (y_max - y_min) * i / y_grids;
            const int sy = static_cast<int>(py(y));
            canvas.setPen(grid, 1.0f);
            canvas.line(plot_rect.left(), sy, plot_rect.right(), sy);
            const double display = y * scale;
            const std::string label = std::abs(display) < 1000 ? format(decimals == 3 ? "%.3f" : decimals == 2 ? "%.2f" : "%.1f", display) : format("%.1e", display);
            canvas.text(Rect{origin.x + 5, sy - 8, area.x - 10, 16}, label, y_style);
        }
        canvas.setPen(black, 1.0f);
        canvas.noBrush();
        canvas.rect(plot_rect);

        if (std::isfinite(marker_x) && marker_x >= x_min && marker_x <= x_max)
        {
            canvas.setPen(Color{128, 128, 128, 255}, 1.0f, true);
            canvas.line(px(marker_x), plot_rect.top(), px(marker_x), plot_rect.bottom());
        }

        canvas.clip(plot_rect);

        // A polyline through the finite samples of `ys`, broken at non-finite ones.
        auto draw_line = [&](const std::vector<double> &ys)
        {
            bool has_previous = false;
            double previous_x = 0.0, previous_y = 0.0;
            for (std::size_t i = 0; i < series.x.size(); i++)
            {
                if (!finitePair(series.x, ys, i))
                {
                    has_previous = false;
                    continue;
                }
                const double x = px(series.x[i]), y = py(ys[i]);
                if (has_previous)
                    canvas.line(previous_x, previous_y, x, y);
                previous_x = x, previous_y = y;
                has_previous = true;
            }
        };

        if (has_mean)
        {
            canvas.setPen(color, 2.0f);
            draw_line(series.mean);
            canvas.noPen();
            canvas.setBrush(color);
            for (std::size_t i = 0; i < series.x.size(); i++)
                if (finitePair(series.x, series.mean, i))
                    canvas.circle(px(series.x[i]), py(series.mean[i]), 2.0);
            canvas.noBrush();
        }
        if (has_bounds)
        {
            canvas.setPen(color, 1.0f, true);
            draw_line(series.lower);
            draw_line(series.upper);
        }
        if (has_gt)
        {
            canvas.noPen();
            canvas.setBrush(black);
            for (std::size_t i = 0; i < gt_x.size(); i++)
                if (finitePair(gt_x, gt_y, i))
                    canvas.circle(px(gt_x[i]), py(gt_y[i]), 1.5);
            canvas.noBrush();
        }
        canvas.unclip();
    }
} // namespace Spacetime::Visualization::Default

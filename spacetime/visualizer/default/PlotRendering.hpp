#ifndef DEFAULT_PLOTRENDERING_HPP
#define DEFAULT_PLOTRENDERING_HPP

#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <spacetime/visualizer/PlotData.hpp>
#include <spacetime/visualizer/default/Overlay.hpp>

namespace Spacetime::Visualization::Default
{
    /// Where a point on a plot lies: inside the axes, on the x-axis strip below them, on the y-axis strip left of them, or elsewhere (title, corners).
    enum class PlotRegion
    {
        Outside, ///< Title, corners or outside the plot.
        Plot,    ///< Inside the axes rectangle (see plotArea).
        XAxis,   ///< The tick-label strip below the axes.
        YAxis    ///< The tick-label strip left of the axes.
    };

    /// `size` clamped to the smallest plot drawn (100 x 60).
    Size clampedPlotSize(Size size);

    /// The axes rectangle paintPlot() draws into, for a plot of `size` (after the same clamping), relative to the plot's top left.
    Rect plotArea(Size size);

    /// The region of a plot of `size` that `position` (relative to the plot's top left) falls in.
    PlotRegion regionAt(Point position, Size size);

    /**
     * @brief Paints one plot at `origin` (its top left in the window): `series`' mean as a
     *        solid line with a marker per sample, its finite +/- 3 sigma bounds as dashed
     *        lines, and ground truth (`gt_x`, `gt_y`) as black dots, on white. Non-finite
     *        samples break the lines instead of being drawn. Shows "No data available" if
     *        nothing is finite.
     * @param series   The plotted line (mean and bounds, see PlotSeries).
     * @param gt_x, gt_y Ground-truth samples; ignored unless of equal, non-zero length.
     * @param title    Drawn centred above the axes.
     * @param color    Colour of the mean and bounds.
     * @param size     Plot size; clamped to at least 100 x 60.
     * @param marker_x If finite and within the x range, a dashed vertical marker is drawn there.
     * @param range    Data window to show; fitted to the data (see fitRange) if nullopt.
     */
    void paintPlot(Canvas &canvas, Point origin, const PlotSeries &series, const std::vector<double> &gt_x, const std::vector<double> &gt_y,
                   const std::string &title, Color color, Size size, double marker_x = std::numeric_limits<double>::quiet_NaN(),
                   const std::optional<PlotRange> &range = std::nullopt);
} // namespace Spacetime::Visualization::Default

#endif // DEFAULT_PLOTRENDERING_HPP

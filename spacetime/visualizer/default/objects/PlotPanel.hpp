#ifndef DEFAULT_PLOTPANEL_HPP
#define DEFAULT_PLOTPANEL_HPP

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <spacetime/visualizer/PlotData.hpp>
#include <spacetime/visualizer/default/Overlay.hpp>
#include <spacetime/visualizer/default/PlotRendering.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief One interactive plot: shows paintPlot() of its content and lets the user pan
     *        (left-drag) and zoom (wheel, anchored at the cursor). Where the cursor is decides
     *        the axes affected (see regionAt): on the y-axis only the vertical range changes,
     *        on the x-axis only the horizontal one, inside the axes both. Wheel turns elsewhere
     *        (e.g. the title) are not used, so they scroll the enclosing panel. The view
     *        persists across setContent() until resetView(). Positions are relative to the
     *        plot's top left [px].
     */
    class PlotView
    {
    public:
        /// What is plotted (see paintPlot).
        struct Content
        {
            PlotSeries series;              ///< Mean and +/- 3 sigma bounds.
            std::vector<double> gt_x, gt_y; ///< Ground-truth samples (drawn as dots); may be empty.
            std::string title;              ///< Drawn above the axes.
            Color color{0, 0, 0, 255};      ///< Colour of the mean and bounds.
            Size size;                      ///< Plotted size [px]; at least 100 x 60.
            double marker_x = std::numeric_limits<double>::quiet_NaN(); ///< x of the dashed vertical marker; NaN for none.
        };

        /// Replaces what is plotted, keeping the current view.
        void setContent(Content content) { m_content = std::move(content); }
        const Content &content() const { return m_content; }

        /// Returns to the view fitted to the data.
        void resetView()
        {
            m_view.reset();
            m_drag.reset();
        }

        /// The user's view, or nullopt while fitted to the data.
        const std::optional<PlotRange> &view() const { return m_view; }
        /// The size it is drawn at (Content::size, clamped as paintPlot clamps it).
        Size size() const { return clampedPlotSize(m_content.size); }

        /// A wheel turn of `notches` (positive: away from the user, zooming in) at `position`; whether it zoomed.
        bool wheel(Point position, double notches)
        {
            const PlotRegion region = regionAt(position, size());
            const std::optional<PlotRange> current = shownRange();
            if (region == PlotRegion::Outside || !current || notches == 0.0)
                return false;
            const double scale = std::pow(kZoomPerNotch, notches);
            const auto [anchor_x, anchor_y] = toData(*current, position);
            m_view = zoomRange(*current, anchor_x, anchor_y,
                               region == PlotRegion::YAxis ? 1.0 : scale,
                               region == PlotRegion::XAxis ? 1.0 : scale);
            return true;
        }

        /// A left press at `position`: starts a pan on the axes or an axis strip (see move); whether it did.
        bool press(Point position)
        {
            const PlotRegion region = regionAt(position, size());
            const std::optional<PlotRange> current = shownRange();
            if (region == PlotRegion::Outside || !current)
                return false;
            m_drag = Drag{position, *current, region};
            return true;
        }

        /// The data under the cursor follows it; on an axis only that axis moves.
        void move(Point position)
        {
            if (!m_drag)
                return;
            const Rect area = plotArea(size());
            const int dx_px = position.x - m_drag->start.x, dy_px = position.y - m_drag->start.y;
            const PlotRange &start = m_drag->start_range;
            const double dx = m_drag->region == PlotRegion::YAxis ? 0.0 : -dx_px * (start.x_max - start.x_min) / area.width;
            const double dy = m_drag->region == PlotRegion::XAxis ? 0.0 : dy_px * (start.y_max - start.y_min) / area.height;
            m_view = panRange(start, dx, dy);
        }

        /// Ends a pan, keeping the panned view.
        void release() { m_drag.reset(); }
        bool dragging() const { return m_drag.has_value(); }

        /// Paints the plot with its top left at `origin` (in the window).
        void paint(Canvas &canvas, Point origin) const
        {
            paintPlot(canvas, origin, m_content.series, m_content.gt_x, m_content.gt_y, m_content.title, m_content.color, m_content.size,
                      m_content.marker_x, m_view);
        }

    private:
        /// An in-progress drag: where it started and the range shown then.
        struct Drag
        {
            Point start;           ///< Press position [px].
            PlotRange start_range; ///< Range shown at the press.
            PlotRegion region;     ///< Region pressed, which decides the axes panned.
        };

        /// Span scale per wheel notch (< 1 zooms in on wheel up).
        static constexpr double kZoomPerNotch = 0.8;

        /// The range currently drawn: the user's view, or the fit (nullopt without data).
        std::optional<PlotRange> shownRange() const { return m_view ? m_view : fitRange(m_content.series, m_content.gt_x, m_content.gt_y); }

        /// Data coordinates of `position` under `range` (the inverse of paintPlot's mapping).
        std::pair<double, double> toData(const PlotRange &range, Point position) const
        {
            const Rect area = plotArea(size());
            const double x = range.x_min + (position.x - area.left()) * (range.x_max - range.x_min) / area.width;
            const double y = range.y_min + (area.bottom() - position.y) * (range.y_max - range.y_min) / area.height;
            return {x, y};
        }

        Content m_content;
        /// The user's panned/zoomed range, or nullopt to fit the data.
        std::optional<PlotRange> m_view;
        /// The pan in progress, if any.
        std::optional<Drag> m_drag;
    };

    /**
     * @brief The scrollable overlay a PlotWidget draws into: a mode button, a line saying
     *        where the plots are sliced, then per plotted variable a header and one PlotView
     *        per component. Holds no data of its own: setGroups() lays it out and setPlot()
     *        fills it. Takes every mouse event over it (so none turns the camera): wheel turns
     *        a plot does not use scroll the panel.
     */
    class PlotPanel : public Overlay
    {
    public:
        /// Header and plot count of one variable group. `count` is 0 for a group with nothing to plot.
        struct GroupLayout
        {
            std::string header; ///< Header text.
            int count = 0;      ///< Number of component plots.
        };

        /// What is at a point of the panel (see itemAt).
        struct Item
        {
            enum class Kind
            {
                None,
                ModeButton,
                Plot
            };
            Kind kind = Kind::None;
            std::size_t group = 0, component = 0;
            Rect rect; ///< In the window.
        };

        /// Creates the (hidden) panel; `on_mode_clicked` runs when the mode button is pressed.
        explicit PlotPanel(std::function<void()> on_mode_clicked) : m_on_mode_clicked(std::move(on_mode_clicked)) { setVisible(false); }

        /// Sets the mode button's label.
        void setModeButtonText(const std::string &text) { m_mode_text = text; }
        const std::string &modeButtonText() const { return m_mode_text; }
        /// Shows or hides the mode button (e.g. for plots with a single mode).
        void setModeButtonVisible(bool visible) { m_mode_visible = visible; }
        bool modeButtonVisible() const { return m_mode_visible; }
        /// Sets the line under the mode button saying where the plots are sliced.
        void setFilterText(const std::string &text) { m_filter_text = text; }
        const std::string &filterText() const { return m_filter_text; }

        /// Lays the panel out for `groups`, rebuilding the plots only if their counts changed (headers are always updated).
        void setGroups(const std::vector<GroupLayout> &groups)
        {
            bool same = groups.size() == m_headers.size();
            for (std::size_t g = 0; same && g < groups.size(); g++)
                same = static_cast<std::size_t>(groups[g].count) == m_plots[g].size();
            if (!same)
            {
                m_headers.clear();
                m_plots.clear();
                for (const auto &group : groups)
                {
                    m_headers.push_back(group.header);
                    m_plots.emplace_back(static_cast<std::size_t>(std::max(0, group.count)));
                }
                m_grabbed.reset();
            }
            for (std::size_t g = 0; g < groups.size(); g++)
                m_headers[g] = groups[g].header;
            clampScroll();
        }
        /// The headers, one per group.
        const std::vector<std::string> &headers() const { return m_headers; }

        /// Shows `content` as plot `component` of group `group`, keeping that plot's view (ignored if out of range).
        void setPlot(std::size_t group, std::size_t component, PlotView::Content content)
        {
            if (PlotView *view = plot(group, component))
                view->setContent(std::move(content));
        }

        /// Plot `component` of group `group`, or nullptr if out of range.
        PlotView *plot(std::size_t group, std::size_t component)
        {
            if (group >= m_plots.size() || component >= m_plots[group].size())
                return nullptr;
            return &m_plots[group][component];
        }
        const PlotView *plot(std::size_t group, std::size_t component) const { return const_cast<PlotPanel *>(this)->plot(group, component); }

        /// Returns every plot to the view fitted to its data.
        void resetViews()
        {
            for (auto &plots : m_plots)
                for (auto &view : plots)
                    view.resetView();
        }

        /// Size each plot is drawn at: the panel width minus padding, about a third as tall.
        Size plotSize() const
        {
            const int width = std::max(300, this->width() - kPadding);
            return Size{width, std::clamp(width / 3, 150, 300)};
        }

        /// How far the panel is scrolled [px].
        int scrollOffset() const { return m_scroll; }

        /// What is at window point (x, y), given the current scroll.
        Item itemAt(int x, int y) const
        {
            Item found;
            forEachItem([&](const Item &item, const std::string *)
                        {
                if (item.kind != Item::Kind::None && item.rect.contains(x, y))
                    found = item; });
            return found;
        }

        void paint(Canvas &canvas) const override
        {
            canvas.fillRect(geometry(), Color{245, 245, 245, 235});
            canvas.setPen(Color{160, 160, 160, 255}, 1.0f);
            canvas.noBrush();
            canvas.rect(geometry());
            canvas.clip(geometry());
            forEachItem([&](const Item &item, const std::string *text)
                        {
                if (item.rect.bottom() < geometry().top() || item.rect.top() > geometry().bottom())
                    return; // scrolled out of view
                TextStyle style;
                style.size = 13;
                switch (item.kind)
                {
                case Item::Kind::ModeButton:
                    canvas.setPen(Color{120, 120, 120, 255}, 1.0f);
                    canvas.setBrush(Color{225, 225, 225, 255});
                    canvas.rect(item.rect);
                    canvas.noBrush();
                    canvas.text(item.rect, m_mode_text, style);
                    break;
                case Item::Kind::Plot:
                    m_plots[item.group][item.component].paint(canvas, Point{item.rect.x, item.rect.y});
                    break;
                case Item::Kind::None:
                    if (text)
                    {
                        style.bold = text != &m_filter_text;
                        style.italic = text == &m_filter_text;
                        style.color = text == &m_filter_text ? Color{68, 68, 68, 255} : Color{0, 0, 0, 255};
                        canvas.text(item.rect, *text, style);
                    }
                    break;
                } });
            canvas.unclip();
        }

        /// Presses the mode button, or starts a pan on the plot under the cursor.
        bool mousePress(int x, int y) override
        {
            const Item item = itemAt(x, y);
            if (item.kind == Item::Kind::ModeButton)
            {
                if (m_on_mode_clicked)
                    m_on_mode_clicked();
                return false;
            }
            if (item.kind == Item::Kind::Plot && m_plots[item.group][item.component].press(local(item, x, y)))
            {
                m_grabbed = item;
                return true;
            }
            return false;
        }
        void mouseMove(int x, int y) override
        {
            if (m_grabbed)
                if (PlotView *view = plot(m_grabbed->group, m_grabbed->component))
                    view->move(local(*m_grabbed, x, y));
        }
        void mouseRelease(int, int) override
        {
            if (m_grabbed)
                if (PlotView *view = plot(m_grabbed->group, m_grabbed->component))
                    view->release();
            m_grabbed.reset();
        }
        /// Zooms the plot under the cursor, or else scrolls the panel.
        void wheel(int x, int y, double notches) override
        {
            const Item item = itemAt(x, y);
            if (item.kind == Item::Kind::Plot && m_plots[item.group][item.component].wheel(local(item, x, y), notches))
                return;
            m_scroll -= static_cast<int>(std::lround(kScrollPerNotch * notches));
            clampScroll();
        }

    protected:
        void geometryChanged() override { clampScroll(); }

    private:
        /// Margin around the plots [px], and the heights of the rows above them.
        static constexpr int kPadding = 20;
        static constexpr int kHeaderHeight = 30;
        static constexpr int kButtonHeight = 28;
        static constexpr int kFilterHeight = 22;
        static constexpr int kSpacing = 6;
        static constexpr int kScrollPerNotch = 40;

        /// Calls `fn(item, text)` for every row, top to bottom, at its window position (headers and the filter line as Kind::None with their text).
        template <typename Fn>
        void forEachItem(Fn &&fn) const
        {
            const int x = geometry().x + kPadding / 2, w = std::max(0, width() - kPadding);
            int y = geometry().y + kPadding / 2 - m_scroll;
            if (m_mode_visible)
            {
                fn(Item{Item::Kind::ModeButton, 0, 0, Rect{x, y, w, kButtonHeight}}, nullptr);
                y += kButtonHeight + kSpacing;
            }
            fn(Item{Item::Kind::None, 0, 0, Rect{x, y, w, kFilterHeight}}, &m_filter_text);
            y += kFilterHeight + kSpacing;
            const Size plot_size = plotSize();
            for (std::size_t g = 0; g < m_plots.size(); g++)
            {
                fn(Item{Item::Kind::None, g, 0, Rect{x, y, w, kHeaderHeight}}, &m_headers[g]);
                y += kHeaderHeight + kSpacing;
                for (std::size_t c = 0; c < m_plots[g].size(); c++)
                {
                    // The size it was given (PlotWidget gives plotSize()), or plotSize() before any content.
                    const Size size = m_plots[g][c].content().size.width > 0 ? m_plots[g][c].size() : clampedPlotSize(plot_size);
                    fn(Item{Item::Kind::Plot, g, c, Rect{geometry().x + (width() - size.width) / 2, y, size.width, size.height}}, nullptr);
                    y += size.height + kSpacing;
                }
            }
        }

        /// The height of everything in the panel [px].
        int contentHeight() const
        {
            int bottom = geometry().y - m_scroll;
            forEachItem([&](const Item &item, const std::string *)
                        { bottom = std::max(bottom, item.rect.y + item.rect.height); });
            return bottom + m_scroll - geometry().y + kPadding / 2;
        }

        void clampScroll() { m_scroll = std::clamp(m_scroll, 0, std::max(0, contentHeight() - height())); }

        /// (x, y) relative to `item`'s top left.
        static Point local(const Item &item, int x, int y) { return Point{x - item.rect.x, y - item.rect.y}; }

        std::function<void()> m_on_mode_clicked;
        std::string m_mode_text;
        bool m_mode_visible = true;
        std::string m_filter_text;
        /// One header per group.
        std::vector<std::string> m_headers;
        /// Per group, one plot per component.
        std::vector<std::vector<PlotView>> m_plots;
        /// The plot being panned, if any.
        std::optional<Item> m_grabbed;
        int m_scroll = 0;
    };
} // namespace Spacetime::Visualization::Default

#endif // DEFAULT_PLOTPANEL_HPP

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <spacetime/visualizer/default/Overlay.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief A translucent, scrollable text panel (the visualizer's diagnostics panel): rows
     *        of bold headers and `label: value` lines, on a dark background sized to the text
     *        and bounded by the panel's geometry. Text that overflows it scrolls with the
     *        wheel instead of being cropped. A `<br>` in a label or value breaks the line.
     *        Value functions run on every refresh(). Used on one thread (the window's).
     */
    class InfoWidget : public Overlay
    {
    private:
        /// One panel row: a bold header, or a label with an optional value.
        struct DisplayItem
        {
            /// Kind of row.
            enum Type
            {
                VALUE, ///< A label, optionally followed by ": <value>".
                HEADER ///< A bold section header.
            };
            Type type;                                ///< Kind of row.
            std::string label;                        ///< Header text, or the row's label.
            void *value;                              ///< Pointer the row streams (only checked for null), or nullptr.
            std::function<std::string()> stringifier; ///< Produces the value text; empty for a label-only row.

            /// A value row: label `l`, optional pointer `v` (only checked for null), and stringifier `s` (may be empty for a label-only row).
            DisplayItem(const std::string &l, void *v, std::function<std::string()> s)
                : type(VALUE), label(l), value(v), stringifier(std::move(s)) {}

            /// A header row.
            DisplayItem(const std::string &headerText)
                : type(HEADER), label(headerText), value(nullptr) {}
        };

        /// One painted line.
        struct Line
        {
            std::string text;
            bool bold = false;
        };

        /// The rows, in display order.
        std::vector<DisplayItem> m_displayItems;
        /// The lines last laid out (see updateDisplay).
        std::vector<Line> m_lines;
        /// First line shown (see wheel).
        mutable int m_scroll = 0;

        /// Splits `text` at every `<br>`.
        static std::vector<std::string> splitBreaks(const std::string &text)
        {
            std::vector<std::string> parts;
            std::size_t start = 0;
            for (std::size_t at; (at = text.find("<br>", start)) != std::string::npos; start = at + 4)
                parts.push_back(text.substr(start, at - start));
            parts.push_back(text.substr(start));
            return parts;
        }

        /// Re-renders every row (an exception from a stringifier shows "Error displaying value").
        void updateDisplay()
        {
            std::vector<Line> lines;
            for (const auto &item : m_displayItems)
            {
                if (item.type == DisplayItem::HEADER)
                {
                    if (!lines.empty())
                        lines.push_back({"", false});
                    lines.push_back({item.label, true});
                    continue;
                }
                std::string text = item.label;
                if (item.value || item.stringifier)
                {
                    text += ": ";
                    try
                    {
                        text += item.stringifier();
                    }
                    catch (...)
                    {
                        text += "Error displaying value";
                    }
                }
                for (auto &part : splitBreaks(text))
                    lines.push_back({std::move(part), false});
            }
            m_lines = std::move(lines);
            clampScroll();
        }

        /// The lines that fit in the panel.
        int visibleLines() const { return std::max(1, (height() - 2 * kPadding) / kLineHeight); }

        void clampScroll() const { m_scroll = std::clamp(m_scroll, 0, std::max(0, static_cast<int>(m_lines.size()) - visibleLines())); }

        /// The background: the text's height, at most the panel's.
        Rect contentRect() const
        {
            const int text_height = static_cast<int>(m_lines.size()) * kLineHeight + 2 * kPadding;
            return Rect{geometry().x, geometry().y, geometry().width, std::min(geometry().height, text_height)};
        }

        /// SFINAE trait: whether `std::ostream << T` is well-formed.
        template <typename T>
        struct is_streamable
        {
        private:
            template <typename U>
            static auto test(int) -> decltype(std::declval<std::ostream &>() << std::declval<U>(), std::true_type{});
            template <typename>
            static std::false_type test(...);

        public:
            static constexpr bool value = decltype(test<T>(0))::value;
        };

    public:
        /// Text size [px], line pitch and inner margin [px].
        static constexpr int kFontSize = 13;
        static constexpr int kLineHeight = 18;
        static constexpr int kPadding = 6;

        /// Creates the (initially hidden) panel; the owner sets its geometry.
        InfoWidget() { setVisible(false); }

        /// Appends a bold header row.
        void addHeader(const std::string &label)
        {
            m_displayItems.emplace_back(label);
            updateDisplay();
        }

        /// Appends a `label: value` row whose value is re-evaluated by `valueFunction` on every refresh().
        void addLabel(const std::string &label, std::function<std::string()> valueFunction)
        {
            m_displayItems.emplace_back(label, nullptr, std::move(valueFunction));
            updateDisplay();
        }

        /// Appends a `label: *value` row, streamed on every refresh() ("null" if `value` is null). `value` must outlive the row.
        template <typename T>
        typename std::enable_if<is_streamable<T>::value, void>::type
        addLabel(const std::string &label, T *value)
        {
            auto stringifier = [value]() -> std::string
            {
                if (value == nullptr)
                    return "null";
                std::ostringstream oss;
                oss << *value;
                return oss.str();
            };
            m_displayItems.emplace_back(label, static_cast<void *>(value), stringifier);
            updateDisplay();
        }

        /// Appends a label-only row (e.g. a control description).
        void addLabel(const std::string &label)
        {
            m_displayItems.emplace_back(label, nullptr, nullptr);
            updateDisplay();
        }

        /// Overload for non-streamable types: fails to compile with a descriptive static_assert.
        template <typename T>
        typename std::enable_if<!is_streamable<T>::value, void>::type
        addLabel(const std::string &label, T *value)
        {
            static_assert(is_streamable<T>::value,
                          "Type T must be streamable (support std::cout << value). "
                          "Please define operator<< for your type or use a streamable type.");
        }

        /// Removes every value row labelled `label`.
        void removeDiagnosticValue(const std::string &label)
        {
            m_displayItems.erase(std::remove_if(m_displayItems.begin(), m_displayItems.end(), [&label](const DisplayItem &item)
                                                { return item.type == DisplayItem::VALUE && item.label == label; }),
                                 m_displayItems.end());
            updateDisplay();
        }

        /// Removes every header row labelled `label`.
        void removeHeader(const std::string &label)
        {
            m_displayItems.erase(std::remove_if(m_displayItems.begin(), m_displayItems.end(), [&label](const DisplayItem &item)
                                                { return item.type == DisplayItem::HEADER && item.label == label; }),
                                 m_displayItems.end());
            updateDisplay();
        }

        /// Removes every row, headers included.
        void clearAll()
        {
            m_displayItems.clear();
            updateDisplay();
        }

        /// Removes every value row, keeping headers.
        void clearDiagnosticValues()
        {
            m_displayItems.erase(std::remove_if(m_displayItems.begin(), m_displayItems.end(), [](const DisplayItem &item)
                                                { return item.type == DisplayItem::VALUE; }),
                                 m_displayItems.end());
            updateDisplay();
        }

        /// Re-evaluates every value; call when values change (the visualizer does so every frame).
        void refresh() { updateDisplay(); }

        /// The panel's lines as last refreshed, one string each (headers included), e.g. for tests.
        std::vector<std::string> lines() const
        {
            std::vector<std::string> texts;
            for (const auto &line : m_lines)
                texts.push_back(line.text);
            return texts;
        }

        /// The first line shown (scrolled with the wheel).
        int scrollOffset() const { return m_scroll; }

        void paint(Canvas &canvas) const override
        {
            if (m_lines.empty())
                return;
            clampScroll();
            const Rect box = contentRect();
            canvas.fillRect(box, Color{0, 0, 0, 150});
            canvas.clip(box);
            TextStyle style;
            style.size = kFontSize;
            style.color = Color{255, 255, 255, 255};
            style.align = TextStyle::Align::Left;
            const int shown = visibleLines();
            for (int i = 0; i < shown && m_scroll + i < static_cast<int>(m_lines.size()); i++)
            {
                const Line &line = m_lines[m_scroll + i];
                style.bold = line.bold;
                canvas.text(Rect{box.x + kPadding, box.y + kPadding + i * kLineHeight, box.width - 2 * kPadding, kLineHeight}, line.text, style);
            }
            canvas.unclip();
        }

        /// Only where the text's background is (the rest of the panel's rectangle lets the mouse through).
        bool takesMouseAt(int x, int y) const override { return isVisible() && !m_lines.empty() && contentRect().contains(x, y); }
        /// Takes presses, so a drag over the panel does not turn the camera.
        bool mousePress(int, int) override { return true; }
        /// Scrolls three lines per notch.
        void wheel(int, int, double notches) override
        {
            m_scroll -= static_cast<int>(std::lround(3.0 * notches));
            clampScroll();
        }

    protected:
        void geometryChanged() override { clampScroll(); }
    };
} // namespace Spacetime::Visualization::Default

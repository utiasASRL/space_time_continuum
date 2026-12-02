#include <spacetime/visualizer/default/Overlay.hpp>

#include <vtkBrush.h>
#include <vtkContext2D.h>
#include <vtkContextDevice2D.h>
#include <vtkPen.h>
#include <vtkTextProperty.h>

#include <string>
#include <vector>

namespace Spacetime::Visualization::Default
{
    Canvas::Canvas(vtkContext2D *painter, Size window) : mp_painter(painter), m_window(window)
    {
        setPen(Color{0, 0, 0, 255});
        noBrush();
    }

    Canvas::~Canvas()
    {
        m_clips.clear();
        applyClip();
    }

    void Canvas::setPen(Color color, float width, bool dashed)
    {
        m_pen = true;
        vtkPen *pen = mp_painter->GetPen();
        pen->SetColor(color.r, color.g, color.b, color.a);
        pen->SetWidth(width);
        pen->SetLineType(dashed ? vtkPen::DASH_LINE : vtkPen::SOLID_LINE);
    }

    void Canvas::noPen()
    {
        m_pen = false;
    }

    void Canvas::setBrush(Color color)
    {
        m_brush = true;
        mp_painter->GetBrush()->SetColor(color.r, color.g, color.b, color.a);
    }

    void Canvas::noBrush()
    {
        m_brush = false;
        mp_painter->GetBrush()->SetOpacity(0);
    }

    void Canvas::line(double x1, double y1, double x2, double y2)
    {
        if (!m_pen)
            return;
        mp_painter->DrawLine(static_cast<float>(x1), flip(y1), static_cast<float>(x2), flip(y2));
    }

    void Canvas::rect(const Rect &rect)
    {
        // vtkContext2D::DrawRect fills with the brush and outlines with the pen.
        const int saved_type = mp_painter->GetPen()->GetLineType();
        if (!m_pen)
            mp_painter->GetPen()->SetLineType(vtkPen::NO_PEN);
        const unsigned char saved_alpha = mp_painter->GetBrush()->GetOpacity();
        if (!m_brush)
            mp_painter->GetBrush()->SetOpacity(0);
        mp_painter->DrawRect(static_cast<float>(rect.x), flip(rect.y + rect.height), static_cast<float>(rect.width), static_cast<float>(rect.height));
        mp_painter->GetPen()->SetLineType(saved_type);
        mp_painter->GetBrush()->SetOpacity(saved_alpha);
    }

    void Canvas::fillRect(const Rect &rect, Color color)
    {
        unsigned char saved_color[4];
        mp_painter->GetBrush()->GetColor(saved_color);
        const int saved_type = mp_painter->GetPen()->GetLineType();
        mp_painter->GetBrush()->SetColor(color.r, color.g, color.b, color.a);
        mp_painter->GetPen()->SetLineType(vtkPen::NO_PEN);
        mp_painter->DrawRect(static_cast<float>(rect.x), flip(rect.y + rect.height), static_cast<float>(rect.width), static_cast<float>(rect.height));
        mp_painter->GetBrush()->SetColor(saved_color);
        mp_painter->GetPen()->SetLineType(saved_type);
    }

    void Canvas::circle(double cx, double cy, double radius)
    {
        const int saved_type = mp_painter->GetPen()->GetLineType();
        if (!m_pen)
            mp_painter->GetPen()->SetLineType(vtkPen::NO_PEN);
        const unsigned char saved_alpha = mp_painter->GetBrush()->GetOpacity();
        if (!m_brush)
            mp_painter->GetBrush()->SetOpacity(0);
        mp_painter->DrawEllipse(static_cast<float>(cx), flip(cy), static_cast<float>(radius), static_cast<float>(radius));
        mp_painter->GetPen()->SetLineType(saved_type);
        mp_painter->GetBrush()->SetOpacity(saved_alpha);
    }

    void Canvas::text(const Rect &rect, const std::string &text, const TextStyle &style)
    {
        if (text.empty())
            return;
        vtkTextProperty *property = mp_painter->GetTextProp();
        property->SetFontSize(static_cast<int>(style.size + 0.5));
        property->SetBold(style.bold);
        property->SetItalic(style.italic);
        property->SetColor(style.color.r / 255.0, style.color.g / 255.0, style.color.b / 255.0);
        property->SetOpacity(style.color.a / 255.0);
        property->SetBackgroundOpacity(0.0);
        property->SetFrame(false);
        property->SetVerticalJustificationToCentered();

        // VTK's built-in sans-serif face draws [ and ] as round parentheses: draw those two from its
        // serif face, piece by piece (measured, so the whole string is still aligned as asked).
        if (text.find_first_of("[]") == std::string::npos)
        {
            property->SetFontFamilyToArial();
            property->SetJustification(style.align == TextStyle::Align::Left ? VTK_TEXT_LEFT : style.align == TextStyle::Align::Right ? VTK_TEXT_RIGHT
                                                                                                                                     : VTK_TEXT_CENTERED);
            const float box[4] = {static_cast<float>(rect.x), flip(rect.y + rect.height), static_cast<float>(rect.width), static_cast<float>(rect.height)};
            mp_painter->DrawStringRect(box, text.c_str());
            return;
        }
        struct Piece
        {
            std::string text;
            bool bracket;
            float width = 0.0f;
        };
        std::vector<Piece> pieces;
        for (const char c : text)
        {
            const bool bracket = c == '[' || c == ']';
            if (pieces.empty() || pieces.back().bracket != bracket || bracket)
                pieces.push_back({std::string(), bracket});
            pieces.back().text += c;
        }
        property->SetJustificationToLeft();
        float total = 0.0f;
        for (auto &piece : pieces)
        {
            if (piece.bracket)
                property->SetFontFamilyToTimes();
            else
                property->SetFontFamilyToArial();
            float bounds[4];
            mp_painter->ComputeStringBounds(piece.text.c_str(), bounds);
            // Spaces at either end are not in the bounds: count them as the font's space width.
            piece.width = bounds[2];
            total += piece.width;
        }
        float x = static_cast<float>(rect.x);
        if (style.align == TextStyle::Align::Center)
            x += (rect.width - total) / 2.0f;
        else if (style.align == TextStyle::Align::Right)
            x += rect.width - total;
        const float y = flip(rect.y + rect.height / 2.0);
        for (const auto &piece : pieces)
        {
            if (piece.bracket)
                property->SetFontFamilyToTimes();
            else
                property->SetFontFamilyToArial();
            mp_painter->DrawString(x, y, piece.text.c_str());
            x += piece.width;
        }
    }

    void Canvas::clip(const Rect &rect)
    {
        Rect clipped = rect;
        if (!m_clips.empty())
        {
            const Rect &outer = m_clips.back();
            const int left = std::max(clipped.x, outer.x), top = std::max(clipped.y, outer.y);
            const int right = std::min(clipped.x + clipped.width, outer.x + outer.width);
            const int bottom = std::min(clipped.y + clipped.height, outer.y + outer.height);
            clipped = Rect{left, top, std::max(0, right - left), std::max(0, bottom - top)};
        }
        m_clips.push_back(clipped);
        applyClip();
    }

    void Canvas::unclip()
    {
        if (m_clips.empty())
            return;
        m_clips.pop_back();
        applyClip();
    }

    void Canvas::applyClip()
    {
        if (m_clips.empty())
        {
            mp_painter->GetDevice()->EnableClipping(false);
            return;
        }
        const Rect &rect = m_clips.back();
        int box[4] = {rect.x, static_cast<int>(flip(rect.y + rect.height)), rect.width, rect.height};
        mp_painter->GetDevice()->SetClipping(box);
        mp_painter->GetDevice()->EnableClipping(true);
    }
} // namespace Spacetime::Visualization::Default

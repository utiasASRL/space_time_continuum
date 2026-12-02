/**
 * @file Key.hpp
 * @brief Default::Key: the keys the default backend's views bind (see Scene::bindShortcut); the
 *        window maps VTK's key events to them.
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_VISUALIZER_DEFAULT_KEY_HPP
#define SPACETIME_VISUALIZER_DEFAULT_KEY_HPP

#include <string>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief A keyboard key a view binds (see Scene::bindShortcut). Letters are their upper-case
     *        ASCII codes, whichever case is typed.
     */
    enum class Key : int
    {
        Space = 0x20,
        Comma = 0x2c,
        Minus = 0x2d,
        Period = 0x2e,
        Equal = 0x3d,
        A = 0x41, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
        BracketLeft = 0x5b,
        BracketRight = 0x5d,
        Left = 0x01000012,
        Up = 0x01000013,
        Right = 0x01000014,
        Down = 0x01000015,
    };

    /// The key's label in the controls list, e.g. "B" or "[".
    inline std::string keyName(Key key)
    {
        switch (key)
        {
        case Key::Space:
            return "Space";
        case Key::Left:
            return "Left";
        case Key::Up:
            return "Up";
        case Key::Right:
            return "Right";
        case Key::Down:
            return "Down";
        default:
            return std::string(1, static_cast<char>(static_cast<int>(key)));
        }
    }
} // namespace Spacetime::Visualization::Default

#endif // SPACETIME_VISUALIZER_DEFAULT_KEY_HPP

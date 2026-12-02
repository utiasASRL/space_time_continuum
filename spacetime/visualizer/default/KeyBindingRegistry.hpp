#ifndef KEY_BINDING_REGISTRY_HPP
#define KEY_BINDING_REGISTRY_HPP

#include <algorithm>
#include <functional>
#include <map>
#include <vector>

#include <spacetime/visualizer/default/Key.hpp>

namespace Spacetime::Visualization::Default
{
    /**
     * @brief Per-key bookkeeping behind Scene::bindShortcut / bindToggleShortcut, so
     *        several objects can share one key (e.g. every PoseSensor bound to Key::S):
     *        a press runs every handler registered for the key, in order, and a key's
     *        toggles share one controls-list row (see allOn). Not thread-safe (the
     *        window uses it on its GUI thread only). Handlers cannot be removed.
     */
    class KeyBindingRegistry
    {
    public:
        /// Adds a handler for key. Returns true only for the key's first handler, i.e. when the caller should create the (single) QShortcut for it.
        bool addHandler(Key key, std::function<void()> fn)
        {
            auto &handlers = m_handlers[key];
            handlers.push_back(std::move(fn));
            return handlers.size() == 1;
        }

        /// Runs every handler registered for key, in registration order. A no-op for an unregistered key.
        void dispatch(Key key) const
        {
            auto it = m_handlers.find(key);
            if (it == m_handlers.end())
                return;
            for (const auto &fn : it->second)
                fn();
        }

        /// Whether key has a handler.
        bool isBound(Key key) const { return m_handlers.count(key) != 0; }

        /// Adds a toggle-state query for key. Returns true only for the key's first one, i.e. when the caller should add the (single) diagnostics-panel row for it.
        bool addToggleState(Key key, std::function<bool()> stateFn)
        {
            auto &states = m_states[key];
            states.push_back(std::move(stateFn));
            return states.size() == 1;
        }

        /// Whether every toggle bound to key is on. Vacuously true for a key with no toggle states.
        bool allOn(Key key) const
        {
            auto it = m_states.find(key);
            if (it == m_states.end())
                return true;
            return std::all_of(it->second.begin(), it->second.end(), [](const auto &stateFn)
                               { return stateFn(); });
        }

    private:
        /// Per key, its handlers in registration order.
        std::map<Key, std::vector<std::function<void()>>> m_handlers;
        /// Per key, its toggle-state queries (see allOn).
        std::map<Key, std::vector<std::function<bool()>>> m_states;
    };
} // namespace Spacetime::Visualization::Default

#endif // KEY_BINDING_REGISTRY_HPP

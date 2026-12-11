/**
 * @file Clock.hpp
 * @brief The standalone interface's clocks, which its threads also sleep on: SteppedClock
 *        for offline playback as fast as possible, WallClock for real-time playback, and
 *        ExternalClock to follow another clock (SessionOptions::clock), e.g. a simulator's.
 * @author Spencer Teetaert
 */

#ifndef SPACETIME_STANDALONE_CLOCK_HPP
#define SPACETIME_STANDALONE_CLOCK_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <stop_token>

#include <spacetime/interface/ClockBase.hpp>

namespace Spacetime::Interface::Standalone
{
    /// An Interface::ClockBase that the standalone threads can (re)start and sleep on. All methods are safe to call from any thread.
    struct PacingClockBase : public Interface::ClockBase
    {
        /// (Re)starts the clock so that now() reads `time`. Called by the runner as it starts.
        virtual void start(double time) = 0;
        /// Blocks until now() >= `time`, or a stop is requested on `stop`.
        virtual void sleepUntil(double time, std::stop_token stop) = 0;
        /**
         * @brief Whether each estimate is stamped with its schedule time (true), or with what the
         *        clock reads once the wait for it is over (false). By default, offline clocks
         *        stamp on the schedule and real-time ones with the clock's reading.
         */
        virtual bool stampsOnSchedule() const { return !isRealTime(); }
    };

    /**
     * @brief Offline time, advanced only by the estimator runner: sleepUntil jumps straight
     *        to the requested time, so playback runs as fast as the estimator can go.
     */
    class SteppedClock : public PacingClockBase
    {
    public:
        /// Sets the time to `time` (seconds).
        void start(double time) override { m_time.store(time); }
        /// The last time set by start() or sleepUntil(). Lock-free.
        double now() const override { return m_time.load(); }
        /// Advances to `time` (never backwards) without waiting.
        void sleepUntil(double time, std::stop_token) override { m_time.store(std::max(m_time.load(), time)); }
        /// Always false: time advances only through sleepUntil().
        bool isRealTime() const override { return false; }

    private:
        std::atomic<double> m_time{0.0};
    };

    /// Real time: the wall-clock (steady_clock) time elapsed since start(), offset by the start time.
    class WallClock : public PacingClockBase
    {
    public:
        /// Starts at time 0 now; EstimatorRunner::start() restarts it at the start time.
        WallClock() { start(0.0); }

        /// Makes now() read `time` (seconds) at this instant. Thread-safe.
        void start(double time) override
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_start_time = time;
            m_start_wall_time = SteadyClock::now();
        }

        /// Thread-safe (takes a mutex).
        double now() const override
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            return m_start_time + std::chrono::duration<double>(SteadyClock::now() - m_start_wall_time).count();
        }

        /// Blocks until the wall clock reaches `time` (returns at once if it already has), or a stop is requested.
        void sleepUntil(double time, std::stop_token stop) override
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            const auto wake_time = m_start_wall_time + std::chrono::duration_cast<SteadyClock::duration>(std::chrono::duration<double>(time - m_start_time));
            // Wakes early only on a stop request; nothing else notifies m_stop.
            m_stop.wait_until(lock, stop, wake_time, []()
                              { return false; });
        }

        /// Always true.
        bool isRealTime() const override { return true; }

    private:
        using SteadyClock = std::chrono::steady_clock;

        mutable std::mutex m_mutex; // guards the start pair, so now() never mixes two start() calls
        std::condition_variable_any m_stop;
        double m_start_time = 0.0;
        SteadyClock::time_point m_start_wall_time;
    };

    /**
     * @brief Follows an external time source (SessionOptions::clock), e.g. a simulator's time:
     *        now() reads it, and sleepUntil() polls it until it gets there, so a run on this clock
     *        waits while the source stands still (a paused simulator) and never gets ahead of it.
     *        It is a live clock (isRealTime()), as the source runs on its own. All methods are
     *        safe from any thread; the source is called from each one that uses the clock.
     */
    class ExternalClock : public PacingClockBase
    {
    public:
        /**
         * @param source Returns the current time [s]; it should never go backwards.
         * @param poll_interval How often sleepUntil() reads the source while it waits.
         * @throws std::invalid_argument if `source` is empty or `poll_interval` is not positive.
         */
        explicit ExternalClock(std::function<double()> source, std::chrono::microseconds poll_interval = std::chrono::milliseconds(1))
            : m_source(std::move(source)), m_poll_interval(poll_interval)
        {
            if (!m_source)
                throw std::invalid_argument("ExternalClock: the time source is empty.");
            if (m_poll_interval.count() <= 0)
                throw std::invalid_argument("ExternalClock: the poll interval must be positive.");
        }
        /// Does nothing: the source owns the time.
        void start(double) override {}
        /// The source's time.
        double now() const override { return m_source(); }
        /// Times within this of each other are the same (e.g. a source's 0.3 and a schedule's 3 * 0.1).
        static constexpr double kTolerance = 1e-9;

        /// Blocks until the source reads `time` or later, to within kTolerance (returns at once if it already does), or a stop is requested.
        void sleepUntil(double time, std::stop_token stop) override
        {
            // The source is read without the mutex held: it may take a lock of its own (e.g. Python's GIL).
            while (!stop.stop_requested() && m_source() < time - kTolerance)
            {
                std::unique_lock<std::mutex> lock(m_mutex);
                // Wakes early only on a stop request; nothing else notifies m_stop.
                m_stop.wait_for(lock, stop, m_poll_interval, []()
                                { return false; });
            }
        }
        /// Always true: the source runs on its own.
        bool isRealTime() const override { return true; }
        /**
         * @brief Always true: an estimate is stamped with its schedule time, which is when its
         *        measurements are stamped too, even when the source steps past it (e.g. a
         *        simulator stepping a frame at a time). After an overrun, it is the source's time.
         */
        bool stampsOnSchedule() const override { return true; }

    private:
        std::function<double()> m_source;
        std::chrono::microseconds m_poll_interval;
        std::mutex m_mutex;
        std::condition_variable_any m_stop;
    };
} // namespace Spacetime::Interface::Standalone

#endif // SPACETIME_STANDALONE_CLOCK_HPP

/**
 * @file ExternalClockTests.cpp
 * @brief Tests of Interface::Standalone::ExternalClock and SessionOptions::clock: a session that
 *        follows another clock (e.g. a simulator's) estimates as it passes each period, and waits
 *        while it stands still.
 */

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <vector>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/interface/standalone/Interface.hpp>

#include "TestEstimatorOptions.hpp"

using namespace Spacetime;
using Interface::Standalone::ExternalClock;
using namespace std::chrono_literals;

namespace
{
    /// A clock source that a test advances by hand, like a simulator's time.
    struct ManualTime
    {
        std::atomic<double> time{0.0};
        double operator()() const { return time.load(); }
    };
} // namespace

TEST(ExternalClockTests, RejectsAnEmptySourceOrPollInterval)
{
    EXPECT_THROW(ExternalClock(nullptr), std::invalid_argument);
    EXPECT_THROW(ExternalClock([]() { return 0.0; }, 0us), std::invalid_argument);
}

TEST(ExternalClockTests, ReadsItsSourceAndIsLive)
{
    auto source = std::make_shared<ManualTime>();
    ExternalClock clock([source]() { return (*source)(); });
    EXPECT_TRUE(clock.isRealTime());
    source->time = 1.25;
    EXPECT_DOUBLE_EQ(clock.now(), 1.25);
    clock.start(0.0); // the source owns the time
    EXPECT_DOUBLE_EQ(clock.now(), 1.25);
}

TEST(ExternalClockTests, SleepUntilWaitsForTheSource)
{
    auto source = std::make_shared<ManualTime>();
    ExternalClock clock([source]() { return (*source)(); });
    std::atomic<bool> woke{false};
    std::jthread sleeper([&](std::stop_token stop)
                         { clock.sleepUntil(0.5, stop); woke = true; });
    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(woke); // the source stands still: so does the clock
    source->time = 0.5;
    sleeper.join();
    EXPECT_TRUE(woke);
}

TEST(ExternalClockTests, AStopRequestWakesASleeper)
{
    ExternalClock clock([]() { return 0.0; });
    std::stop_source stop;
    std::jthread sleeper([&]()
                         { clock.sleepUntil(1.0, stop.get_token()); });
    std::this_thread::sleep_for(20ms);
    stop.request_stop();
    sleeper.join(); // returns although the source never gets there
}

TEST(ExternalClockTests, ASessionFollowsTheClockAndWaitsWhileItStandsStill)
{
    auto prior = std::make_shared<ContinuumRobots::WNOA::Prior<>>(0.2, 3);
    prior->state()->lock("pose", 0.0);
    Estimator estimator(Testing::estimatorOptions(0.5)); // fixed-lag: a live run cannot be batch
    estimator.addModel(prior);

    auto source = std::make_shared<ManualTime>();
    Interface::SessionOptions options;
    options.end_time = 0.5;
    options.period = 0.1;
    options.clock = [source]() { return (*source)(); };
    Interface::Standalone::Session session(options);
    EXPECT_TRUE(session.isRealTime());

    std::mutex mutex;
    std::vector<std::pair<double, double>> ticks; // (estimate time, the source's time then)
    session.setTickCallback([&](double time)
                            { std::lock_guard<std::mutex> lock(mutex); ticks.emplace_back(time, (*source)()); });
    session.start(estimator);

    auto tick_count = [&]()
    { std::lock_guard<std::mutex> lock(mutex); return ticks.size(); };
    auto advance_to = [&](double time)
    {
        source->time = time;
        for (auto deadline = std::chrono::steady_clock::now() + 2s; std::chrono::steady_clock::now() < deadline;)
        {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (!ticks.empty() && ticks.back().first >= time - 1e-9)
                    return;
            }
            std::this_thread::sleep_for(1ms);
        }
        FAIL() << "no estimate at t = " << time;
    };

    advance_to(0.0);
    advance_to(0.1);
    advance_to(0.2);
    // Held: no estimate gets ahead of the source, however long it stands still.
    const auto held = tick_count();
    std::this_thread::sleep_for(150ms);
    EXPECT_EQ(tick_count(), held);
    EXPECT_DOUBLE_EQ(session.now(), 0.2);
    for (double time : {0.3, 0.4, 0.5})
        advance_to(time);
    session.join();

    ASSERT_EQ(ticks.size(), 6u);
    for (std::size_t i = 0; i < ticks.size(); ++i)
    {
        EXPECT_NEAR(ticks[i].first, 0.1 * static_cast<double>(i), 1e-9); // on the schedule
        EXPECT_LE(ticks[i].first, ticks[i].second + 1e-9);               // never ahead of the source
    }
}

TEST(ExternalClockTests, RequestStopEndsASessionWaitingOnTheClock)
{
    auto prior = std::make_shared<ContinuumRobots::WNOA::Prior<>>(0.2, 3);
    Estimator estimator(Testing::estimatorOptions(0.5));
    estimator.addModel(prior);
    Interface::SessionOptions options;
    options.end_time = Interface::SessionOptions::UNTIL_STOPPED;
    options.clock = []() { return 0.0; }; // never moves
    Interface::Standalone::Session session(options);
    session.start(estimator);
    std::this_thread::sleep_for(50ms);
    EXPECT_FALSE(session.finished());
    session.requestStop();
    session.join();
    EXPECT_TRUE(session.finished());
}

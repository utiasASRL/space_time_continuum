#include <chrono>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>

#include <spacetime/Types.hpp>
#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/sensor_models/PoseSensor.hpp>
#include <spacetime/interface/standalone/Clock.hpp>
#include <spacetime/interface/standalone/EstimatorRunner.hpp>
#include <spacetime/interface/standalone/FileDataloader.hpp>
#include "../TestEstimatorOptions.hpp"

namespace Spacetime::Interface::Standalone
{
    namespace
    {
        using Pose = gtsam::Pose3;
        using ValueType = ContinuumRobots::WNOA::NodeValues<Pose>;

        std::shared_ptr<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>> makePrior()
        {
            return std::make_shared<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>>(1.0, 2);
        }

        std::shared_ptr<Types::Measurement> makeMeasurement(double time, double x = 0.0)
        {
            Eigen::Matrix4d value = Eigen::Matrix4d::Identity();
            value(0, 3) = x;
            Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Identity() * 0.01;
            return std::make_shared<Types::Measurement>(0.0, time, value, covariance, Eigen::MatrixXi::Ones(6, 1));
        }

        /// A sliding-window pose problem with one sensor.
        struct Problem
        {
            std::shared_ptr<ContinuumRobots::WNOA::Prior<ContinuumRobots::WNOA::Node<Pose>>> prior = makePrior();
            Estimator estimator{Testing::estimatorOptions(0.35)};
            std::shared_ptr<Sensors::PoseSensor<ValueType>> sensor;

            explicit Problem(std::initializer_list<double> times)
            {
                estimator.addPrior(prior);
                sensor = std::make_shared<Sensors::PoseSensor<ValueType>>(prior);
                estimator.addSensor(sensor);
                for (double t : times)
                    sensor->addMeasurement(makeMeasurement(t, 0.1 * t));
            }
        };

        Interface::SessionOptions sessionOptions(double start_time, double end_time, double period, bool real_time = false)
        {
            Interface::SessionOptions options;
            options.start_time = start_time;
            options.end_time = end_time;
            options.period = period;
            options.real_time = real_time;
            return options;
        }

        /// Generic downstream code: only the interface's constant is known here.
        template <int I>
        double runGeneric(Estimator &estimator, const Spacetime::SessionOptions &options, std::vector<double> &ticks,
                          std::thread::id &tick_thread)
        {
            Spacetime::Session<I> session(options);
            session.setTickCallback([&](double t)
                                    {
                ticks.push_back(t);
                tick_thread = std::this_thread::get_id(); });
            session.start(estimator);
            session.join();
            EXPECT_TRUE(session.finished());
            return session.endTime();
        }

        double secondsSince(std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
    } // namespace

    // The session is only a facade: the same estimate as driving the runner directly.
    TEST(StandaloneInterface, OfflineResultMatchesTheRunner)
    {
        Problem through_session({0.0, 0.1, 0.2, 0.3, 0.4, 0.5});
        std::vector<double> ticks;
        std::thread::id tick_thread;
        runGeneric<INTERFACE_STANDALONE>(through_session.estimator, sessionOptions(0.0, 0.5, 0.1), ticks, tick_thread);

        Problem through_runner({0.0, 0.1, 0.2, 0.3, 0.4, 0.5});
        auto clock = std::make_shared<SteppedClock>();
        RunnerOptions runner_options;
        runner_options.start_time = 0.0;
        runner_options.end_time = 0.5;
        runner_options.period = 0.1;
        EstimatorRunner runner(through_runner.estimator, clock, runner_options);
        runner.addDataloader(std::make_shared<FileDataloader>(through_runner.estimator.getMeasurementQueues(), clock));
        runner.run();

        ASSERT_GT(through_runner.estimator.getCurrentValues().size(), 0u);
        EXPECT_TRUE(through_runner.estimator.getCurrentValues().equals(through_session.estimator.getCurrentValues(), 1e-12));
    }

    TEST(StandaloneInterface, OfflineTimeFollowsTheEstimates)
    {
        Estimator estimator(Testing::estimatorOptions(0.0));
        Spacetime::Session session(sessionOptions(2.0, 2.2, 0.1));
        EXPECT_FALSE(session.isRealTime());
        std::vector<double> now_at_tick;
        session.setTickCallback([&](double)
                                { now_at_tick.push_back(session.now()); });
        session.start(estimator);
        session.join();
        ASSERT_EQ(now_at_tick.size(), 3u);
        EXPECT_DOUBLE_EQ(now_at_tick.front(), 2.0);
    }

    TEST(StandaloneInterface, RealTimeFollowsTheWallClockAndStopsPromptly)
    {
        Estimator estimator(Testing::estimatorOptions(0.0));
        Spacetime::Session session(sessionOptions(0.0, 60.0, 0.5, /*real_time=*/true));
        EXPECT_TRUE(session.isRealTime());
        session.start(estimator);
        const double before = session.now();
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        EXPECT_GE(session.now() - before, 0.02);
        EXPECT_FALSE(session.finished());

        const auto stop_time = std::chrono::steady_clock::now();
        session.requestStop();
        session.join();
        EXPECT_LT(secondsSince(stop_time), 1.0);
        EXPECT_TRUE(session.finished());
    }
    // UNTIL_STOPPED: a real-time run with no recorded data (e.g. measurements fed live by another
    // thread) runs until it is stopped, rather than ending with the (empty) data.
    TEST(StandaloneInterface, UntilStoppedRunsUntilRequested)
    {
        Estimator estimator(Testing::estimatorOptions(0.5));
        Spacetime::Session session(sessionOptions(0.0, Interface::SessionOptions::UNTIL_STOPPED, 0.05, /*real_time=*/true));
        session.start(estimator);
        EXPECT_EQ(session.endTime(), std::numeric_limits<double>::infinity());
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        EXPECT_FALSE(session.finished());
        session.requestStop();
        session.join();
        EXPECT_TRUE(session.finished());
    }

    // The session reads the estimator's queues in start(), so models and data added after it is
    // built are still replayed, and count towards an end time of "until the data ends".
    TEST(StandaloneInterface, ReplaysModelsAndDataAddedAfterTheSessionIsBuilt)
    {
        Spacetime::Session session(sessionOptions(0.0, -1.0, 0.25)); // exact binary steps, so the last one lands on 0.75
        Problem problem({0.0, 0.25, 0.5});
        problem.sensor->addMeasurement(makeMeasurement(0.75, 0.075));
        session.start(problem.estimator);
        session.join();
        EXPECT_DOUBLE_EQ(session.endTime(), 0.75);
        EXPECT_TRUE(problem.sensor->empty());
        ASSERT_TRUE(problem.estimator.getSnapshot());
        EXPECT_DOUBLE_EQ(problem.estimator.getSnapshot()->time, 0.75);
    }

    // An observer subscribed before start() (e.g. a visualizer view) sees each measurement once,
    // although start() withholds and redelivers them.
    TEST(StandaloneInterface, ObserversSubscribedBeforeStartSeeEachMeasurementOnce)
    {
        Spacetime::Session session(sessionOptions(0.0, 0.3, 0.1));
        Problem problem({0.0, 0.1, 0.2, 0.3});
        std::vector<double> seen;
        problem.sensor->addMeasurementCallback([&](const Types::MeasurementQueue::pMeasurementType &m)
                                               { seen.push_back(m->time); });
        session.start(problem.estimator);
        session.join();
        EXPECT_EQ(seen, (std::vector<double>{0.0, 0.1, 0.2, 0.3}));
    }

    TEST(StandaloneInterface, StartingTwiceThrows)
    {
        Problem problem({0.0});
        Spacetime::Session session(sessionOptions(0.0, 0.1, 0.1));
        session.start(problem.estimator);
        EXPECT_THROW(session.start(problem.estimator), std::logic_error);
        session.join();
    }

    // A start() that throws hands the withheld measurements back, so a corrected session can run them.
    TEST(StandaloneInterface, AFailedStartLeavesTheDataInPlace)
    {
        Problem problem({0.0, 0.1});
        Spacetime::Session invalid(sessionOptions(0.0, 0.1, 0.0)); // non-positive period
        EXPECT_THROW(invalid.start(problem.estimator), std::invalid_argument);
        EXPECT_EQ(problem.sensor->size(), 2u);
        EXPECT_FALSE(invalid.finished());
    }

    TEST(StandaloneInterface, StopRequestedBeforeStartEndsTheRunAtOnce)
    {
        Problem problem({0.0, 0.1});
        Spacetime::Session session(sessionOptions(0.0, 60.0, 0.5, /*real_time=*/true));
        session.requestStop();
        const auto start = std::chrono::steady_clock::now();
        session.start(problem.estimator);
        session.join();
        EXPECT_LT(secondsSince(start), 1.0);
        EXPECT_TRUE(session.finished());
    }
} // namespace Spacetime::Interface::Standalone

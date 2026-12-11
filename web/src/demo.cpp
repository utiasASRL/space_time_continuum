// JavaScript bindings of the browser demo's estimator (live_demo.hpp), for web/page/worker.js.

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "live_demo.hpp"

namespace
{
    using emscripten::val;

    double number(const val &settings, const char *name, double fallback)
    {
        const val v = settings[name];
        return v.isNumber() ? v.as<double>() : fallback;
    }

    bool flag(const val &settings, const char *name, bool fallback)
    {
        const val v = settings[name];
        return v.isTrue() ? true : (v.isFalse() ? false : fallback);
    }

    val toArray(const std::vector<double> &values)
    {
        val array = val::global("Float64Array").new_(static_cast<unsigned int>(values.size()));
        array.call<void>("set", val(emscripten::typed_memory_view(values.size(), values.data())));
        return array;
    }

    val toJs(const LiveDemoFrame &frame)
    {
        val out = val::object();
        out.set("time", frame.time);
        if (!frame.poses.empty())
        {
            out.set("rowTime", frame.row_time);
            out.set("pointsPerSegment", frame.points_per_segment);
            out.set("poses", toArray(frame.poses));
            if (!frame.ellipsoids.empty())
                out.set("ellipsoids", toArray(frame.ellipsoids));
        }
        val stats = val::object();
        stats.set("construction", frame.last.graph_construction * 1e3);
        stats.set("solve", frame.last.solve * 1e3);
        stats.set("covariance", frame.last.covariance * 1e3);
        stats.set("constructionMean", frame.mean.graph_construction * 1e3);
        stats.set("solveMean", frame.mean.solve * 1e3);
        stats.set("covarianceMean", frame.mean.covariance * 1e3);
        stats.set("steps", static_cast<double>(frame.steps));
        stats.set("variables", static_cast<double>(frame.variables));
        out.set("stats", stats);
        out.set("truth", toArray(frame.truth));
        if (!frame.accuracy.empty())
            out.set("accuracy", toArray(frame.accuracy));
        return out;
    }
} // namespace

/// LiveDemoCore on the module's preloaded /assets, taking the page's settings object.
class LiveDemo
{
public:
    LiveDemo() : m_core("/assets/") {}

    void configure(val js)
    {
        LiveDemoSettings s;
        s.window = number(js, "window", s.window);
        s.covariance = flag(js, "covariance", s.covariance);
        s.iterations = static_cast<int>(number(js, "iterations", 0));
        const char *qs[4] = {"Q1", "Q2", "Q3", "Q4"};
        for (int i = 0; i < 4; i++)
            s.Q[i] = number(js, qs[i], 1.0);
        s.R_pose_rot = number(js, "R_pose_rot", 1.0);
        s.R_pose_trans = number(js, "R_pose_trans", 1.0);
        s.R_gyro = number(js, "R_gyro", 1.0);
        s.aurora1 = flag(js, "aurora1", true);
        s.gyro_ee = flag(js, "gyro_ee", true);
        s.gyro_mid = flag(js, "gyro_mid", true);
        s.lock_base = flag(js, "lockBase", false);
        s.lock_tip = flag(js, "lockTip", false);
        s.start = number(js, "start", -1.0);
        m_core.configure(s);
    }

    val step(double time) { return toJs(m_core.step(time)); }
    val draw(double time) const { return toJs(m_core.draw(time)); }
    double startTime() const { return m_core.startTime(); }
    double endTime() const { return m_core.endTime(); }
    double period() const { return m_core.period(); }
    double length() const { return m_core.length(); }

private:
    LiveDemoCore m_core;
};

EMSCRIPTEN_BINDINGS(spacetime_demo)
{
    emscripten::class_<LiveDemo>("LiveDemo")
        .constructor<>()
        .function("configure", &LiveDemo::configure)
        .function("step", &LiveDemo::step)
        .function("draw", &LiveDemo::draw)
        .function("startTime", &LiveDemo::startTime)
        .function("endTime", &LiveDemo::endTime)
        .function("period", &LiveDemo::period)
        .function("length", &LiveDemo::length);
}

// The browser demo's estimator: the paper's fast-contact trial (configs/trials/fast_contact_fused.json,
// data/video7 from 10 s to 20 s) estimated online by a fixed-lag smoother, built by spacetime itself
// and stepped by the caller (web/page/worker.js through demo.cpp, or web/tests/native_check.cpp).
//
// The paper configs are read as they are, then the page's settings are patched into them: the
// window length (estimator.smootherLag), covariance extraction, scales of the tuned Q1..Q4 and of the
// measurement covariances, the sensors used and the locks.
//
// Asset layout (made by web/build.sh): experiment_base.json, fast_contact_fused.json,
// sensors/<name>/<name>.csv (aurora1, gyro_ee, gyro_mid) and ground_truth/vicon0..4.csv.

#ifndef SPACETIME_WEB_LIVE_DEMO_HPP
#define SPACETIME_WEB_LIVE_DEMO_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtsam/geometry/Pose3.h>
#include <json/json.h>

#include <spacetime/estimator/Estimator.hpp>
#include <spacetime/estimator/continuum_robot_models/WNOA.hpp>
#include <spacetime/estimator/utilities/ConfigLoader.hpp>
#include <spacetime/estimator/utilities/Ellipsoid.hpp>
#include <spacetime/estimator/utilities/RobotShape.hpp>

namespace LiveDemoDetail
{
    using Pose = gtsam::Pose3;
    using Node = Spacetime::ContinuumRobots::WNOA::Node<Pose>;
    using Prior = Spacetime::ContinuumRobots::WNOA::Prior<Node>;

    /// Extra backbone points per node-to-node segment, as the visualizer's spatial interpolation option.
    constexpr unsigned int kSpatialInterpolation = 5;

    inline Json::Value readJson(const std::string &path)
    {
        std::ifstream file(path, std::ifstream::binary);
        Json::CharReaderBuilder builder;
        Json::Value root;
        std::string errors;
        if (!Json::parseFromStream(builder, file, &root, &errors))
            throw std::runtime_error("Cannot parse " + path + ": " + errors);
        return root;
    }

    inline void scaleArray(Json::Value &array, double factor, unsigned int first = 0, unsigned int count = ~0u)
    {
        for (unsigned int i = first; i < array.size() && i - first < count; i++)
            array[i] = array[i].asDouble() * factor;
    }

    /// One ground-truth marker's samples (a vicon file): times and world poses.
    struct Track
    {
        double arclength = 0.0;
        std::vector<double> times;
        std::vector<Pose> poses;
    };

    /// Reads a pose CSV as ConfigLoader::loadData does: rows "time,arclength,Log(T) [trans, rot]".
    inline Track readTrack(const std::string &path)
    {
        Track track;
        std::ifstream file(path);
        if (!file)
            throw std::runtime_error("Cannot open " + path);
        std::string line;
        for (int i = 0; i < 3 && std::getline(file, line); i++)
        {
        }
        while (std::getline(file, line))
        {
            std::vector<double> v;
            std::stringstream row(line);
            for (std::string cell; std::getline(row, cell, ',');)
                if (!cell.empty() && cell != "\r")
                    v.push_back(std::stod(cell));
            if (v.size() != 8)
                continue;
            gtsam::Vector6 xi;
            xi << v[5], v[6], v[7], v[2], v[3], v[4];
            track.arclength = v[1];
            track.times.push_back(v[0]);
            track.poses.push_back(Pose::Expmap(xi));
        }
        return track;
    }
} // namespace LiveDemoDetail

/// The page's settings; every scale multiplies the paper's tuned diagonal.
struct LiveDemoSettings
{
    double window = 0.1;      ///< the sliding window [s], in whole rows (see configure)
    bool covariance = true;   ///< estimator.compute_covariance
    int iterations = 0;       ///< lm_params.maxIterations; 0 keeps the paper's
    double Q[4] = {1, 1, 1, 1};
    double R_pose_rot = 1.0, R_pose_trans = 1.0, R_gyro = 1.0;
    bool aurora1 = true, gyro_ee = true, gyro_mid = true;
    bool lock_base = false;   ///< lock the base pose at its initial guess
    bool lock_tip = false;    ///< lock the tip strain at its initial guess
    double start = -1.0;      ///< first row (and first measurement) time; negative: the trial's start
};

/// What the page draws for one estimate.
struct LiveDemoFrame
{
    double time = 0.0;              ///< the drawn time: the window's tail (see LiveDemoCore::draw)
    double row_time = 0.0;
    unsigned int points_per_segment = 0;
    std::vector<double> poses;      ///< 16 per backbone point, row-major world_T_point
    std::vector<double> ellipsoids; ///< 16 per backbone point (row-major, 99.7%), empty without covariance
    std::vector<double> truth;      ///< per vicon marker seen within kTruthGap of `time`: x, y, z, arclength
    /// Ground-truth samples scored by this step (see LiveDemoCore::step), 4 per sample: time,
    /// arclength, squared position error [m^2] and pose NEES (NaN without covariance).
    std::vector<double> accuracy;
    Spacetime::PhaseTimings last{}, mean{};
    std::size_t steps = 0, variables = 0;
};

class LiveDemoCore
{
public:
    /// A ground-truth marker is drawn only with a sample this close to the drawn time [s].
    static constexpr double kTruthGap = 0.05;

    using Prior = LiveDemoDetail::Prior;
    using Node = LiveDemoDetail::Node;
    using Pose = LiveDemoDetail::Pose;

    explicit LiveDemoCore(std::string assets) : m_assets(std::move(assets))
    {
        if (!m_assets.empty() && m_assets.back() != '/')
            m_assets += '/';
        m_base = LiveDemoDetail::readJson(m_assets + "experiment_base.json");
        m_trial = LiveDemoDetail::readJson(m_assets + "fast_contact_fused.json");
        for (int i = 0; i < 5; i++)
            m_tracks.push_back(LiveDemoDetail::readTrack(m_assets + "ground_truth/vicon" + std::to_string(i) + ".csv"));
        const Json::Value &demo = m_trial["demo_data"];
        m_length = demo["robot_length"].asDouble();
        m_start = demo["start_time"].asDouble();
        m_end = demo["end_time"].asDouble();
        m_period = m_base["prior"]["time_period"].asDouble();
    }

    double startTime() const { return m_start; }
    double endTime() const { return m_end; }
    double period() const { return m_period; }
    double length() const { return m_length; }

    /// Builds a fresh estimator from the paper configs and `s` (see the file comment).
    void configure(const LiveDemoSettings &s)
    {
        using LiveDemoDetail::scaleArray;
        Json::Value base = m_base, trial = m_trial;

        Json::Value &estimator = base["estimator"];
        // The window in whole rows, with the smoother's cut-off (head - lag) half a row past the
        // oldest one: a cut-off on a row time leaves rounding to decide, row by row, whether that
        // row is kept, so the window's tail (what is drawn) would stall and then jump two rows.
        const double rows = std::floor(s.window / m_period + 1e-6);
        estimator["smootherLag"] = (std::max(rows, 1.0) + 0.5) * m_period;
        estimator["smoother"] = "batch";
        estimator["compute_covariance"] = s.covariance;
        if (s.iterations > 0)
            estimator["lm_params"]["maxIterations"] = s.iterations;
        m_covariance = s.covariance;
        m_lock_base = s.lock_base;

        Json::Value &weights = base["prior"]["wnoa"]["weights"];
        const char *qs[4] = {"Q1", "Q2", "Q3", "Q4"};
        for (int i = 0; i < 4; i++)
            scaleArray(weights[qs[i]], s.Q[i]);

        Json::Value &demo = trial["demo_data"];
        demo["start_time"] = s.start >= 0.0 ? s.start : m_start; // measurements from the first row on
        Json::Value &R = demo["weights"];
        scaleArray(R["R_pose"], s.R_pose_rot, 0, 3); // GTSAM order: [rotation, translation]
        scaleArray(R["R_pose"], s.R_pose_trans, 3, 3);
        scaleArray(R["R_gyro"], s.R_gyro);

        Spacetime::Utilities::ConfigLoader config;
        config.addConfig(base);
        config.addConfig(trial);

        Spacetime::EstimatorOptions options = config.loadEstimatorOptions();
        options.lm_params.orderingType = gtsam::Ordering::COLAMD; // the wasm GTSAM has no METIS
        mp_estimator = std::make_unique<Spacetime::Estimator>(options);

        mp_prior = std::make_shared<Prior>(m_length, demo["robot_N"].asUInt(), config.loadWNOAPriorOptions<LiveDemoDetail::Pose>());
        auto state = mp_prior->state();
        if (s.lock_base)
            state->lock("pose", 0.0);
        if (s.lock_tip)
            state->lock("strain", m_length);
        mp_estimator->addPrior(mp_prior);

        // One folder per sensor file, so each can be left out on its own.
        std::vector<std::shared_ptr<Spacetime::Sensors::SensorBase>> sensors, unused;
        const std::pair<const char *, bool> files[] = {{"aurora1", s.aurora1}, {"gyro_ee", s.gyro_ee}, {"gyro_mid", s.gyro_mid}};
        for (const auto &[name, used] : files)
        {
            if (!used)
                continue;
            Json::Value one = trial;
            one["demo_data"]["folder_path"] = m_assets + "sensors/" + name + "/";
            Spacetime::Utilities::ConfigLoader sensor_config;
            sensor_config.addConfig(one);
            sensor_config.loadDemoData(sensors, unused, mp_prior);
        }
        for (const auto &sensor : sensors)
            mp_estimator->addSensor(sensor);

        mp_shape = std::make_unique<Spacetime::Utilities::RobotShape<Node>>(state);
        mp_shape->bindPriorInterpolator(mp_prior);
        m_last_time = -1.0;
        m_scored_until = -1.0;
    }

    /// One online estimate at `time` (a node time), and what is drawn for it.
    LiveDemoFrame step(double time)
    {
        if (!mp_estimator)
            throw std::runtime_error("LiveDemoCore::step before configure");
        if (time > m_last_time)
        {
            mp_estimator->estimate(time);
            m_last_time = time;
        }
        LiveDemoFrame frame = draw(time);
        score(frame, time);
        return frame;
    }

    /**
     * @brief The latest estimate (made at `head`, the newest row), drawn at the tail of the window:
     *        its oldest row that is not marginalized yet, which every measurement around it has
     *        constrained. At the head, the newest row's estimate and covariance depend on how far
     *        it is past the last measurement, which changes from row to row (the 50 Hz Aurora on
     *        30 Hz rows: the covariance pulses at their 10 Hz beat). frame.time is the tail's time.
     */
    LiveDemoFrame draw(double head) const
    {
        LiveDemoFrame frame;
        frame.time = head;
        const auto snapshot = mp_estimator ? mp_estimator->getSnapshot() : nullptr;
        if (snapshot)
        {
            const auto nodes = mp_prior->state()->snapshotEstimationNodes();
            const double time = tailTime(head, *snapshot, nodes);
            frame.time = time;
            const Spacetime::PosteriorCovariance *posterior = m_covariance ? snapshot->covariance.get() : nullptr;
            const auto backbone = mp_shape->backbone(time, *snapshot, nodes, LiveDemoDetail::kSpatialInterpolation, false, posterior);
            if (backbone)
            {
                frame.row_time = backbone->row_time;
                frame.points_per_segment = backbone->points_per_segment;
                bool all_covariances = true;
                for (const auto &point : backbone->points)
                {
                    append(frame.poses, point.pose);
                    if (point.covariance.rows() < 6)
                    {
                        all_covariances = false;
                        continue;
                    }
                    // As the visualizer: the body-frame translation perturbation moves the world
                    // position by R delta_t, so its world covariance is R Sigma_tt R^T.
                    const Eigen::Matrix3d Rwb = point.pose.block<3, 3>(0, 0);
                    const Eigen::Matrix3d position_covariance = Rwb * point.covariance.block<3, 3>(3, 3) * Rwb.transpose();
                    append(frame.ellipsoids, Spacetime::Utilities::ellipsoidTransform(point.pose.block<3, 1>(0, 3), position_covariance));
                }
                if (!all_covariances)
                    frame.ellipsoids.clear();
            }
            frame.last = snapshot->runtime.last();
            frame.mean = snapshot->runtime.average();
            frame.steps = snapshot->runtime.count(Spacetime::RuntimePhase::Solve);
            frame.variables = snapshot->values.size();
        }

        for (const auto &track : m_tracks)
        {
            if (track.times.empty())
                continue;
            const auto it = std::lower_bound(track.times.begin(), track.times.end(), frame.time);
            std::size_t i = std::min<std::size_t>(it - track.times.begin(), track.times.size() - 1);
            if (i > 0 && std::abs(track.times[i - 1] - frame.time) < std::abs(track.times[i] - frame.time))
                i--;
            if (std::abs(track.times[i] - frame.time) > kTruthGap)
                continue; // the marker dropped out (the motion capture loses some during the contact)
            const gtsam::Point3 p = track.poses[i].translation();
            frame.truth.insert(frame.truth.end(), {p.x(), p.y(), p.z(), track.arclength});
        }
        return frame;
    }

private:
    /**
     * @brief Scores every ground-truth sample the window's tail has newly reached, those in the
     *        cell from the tail row (frame.time) to the next row, as the paper's metrics do: the
     *        estimate is queried at the sample's own time and arclength, the error is
     *        Log(T_est^-1 T_gt) ([rotation, translation], the posterior's body-frame
     *        perturbation), and NEES is joint over the pose (expected value 6; none for a
     *        marker on a locked base pose).
     */
    void score(LiveDemoFrame &frame, double head)
    {
        const auto snapshot = mp_estimator->getSnapshot();
        if (!snapshot || frame.poses.empty())
            return;
        const double upper = std::min(frame.time + m_period, head);
        for (const auto &track : m_tracks)
        {
            auto it = std::upper_bound(track.times.begin(), track.times.end(), std::max(m_scored_until, frame.time - 1e-9));
            for (; it != track.times.end() && *it <= upper + 1e-9; ++it)
            {
                const std::size_t i = it - track.times.begin();
                const auto result = mp_prior->queryCovariance(track.times[i], track.arclength, *snapshot);
                if (!result)
                    continue;
                const Pose estimate = result.values->pose();
                const gtsam::Vector6 error = Pose::Logmap(estimate.between(track.poses[i]));
                const double position_error = (estimate.translation() - track.poses[i].translation()).squaredNorm();
                double nees = std::numeric_limits<double>::quiet_NaN();
                // A locked base pose is not estimated: its covariance is ~0, so it has no NEES.
                const bool locked = m_lock_base && track.arclength < 1e-9;
                if (m_covariance && !locked && result.posterior.rows() >= 6)
                    nees = error.dot(result.posterior.topLeftCorner<6, 6>().ldlt().solve(error));
                frame.accuracy.insert(frame.accuracy.end(), {track.times[i], track.arclength, position_error, nees});
            }
        }
        m_scored_until = std::max(m_scored_until, upper);
    }

    /// Time of the oldest row at or before `head` whose nodes are all in the snapshot (`head` if none is).
    double tailTime(double head, const Spacetime::EstimatorSnapshot &snapshot, const std::vector<std::shared_ptr<Node>> &nodes) const
    {
        const unsigned int spatial_dim = mp_prior->state()->spatial_dim;
        for (std::size_t row = 0; row + spatial_dim <= nodes.size(); row += spatial_dim)
        {
            if (nodes[row]->time > head + 1e-9)
                break;
            bool in_window = true;
            for (std::size_t i = row; i < row + spatial_dim && in_window; i++)
                for (const gtsam::Key key : nodes[i]->keys())
                    in_window = in_window && snapshot.values.exists(key);
            if (in_window)
                return nodes[row]->time;
        }
        return head;
    }

    static void append(std::vector<double> &out, const Eigen::Matrix4d &T)
    {
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                out.push_back(T(r, c));
    }

    std::string m_assets;
    Json::Value m_base, m_trial;
    std::vector<LiveDemoDetail::Track> m_tracks;
    double m_length = 0.0, m_start = 0.0, m_end = 0.0, m_period = 1.0 / 30.0;
    bool m_covariance = true;
    bool m_lock_base = false;
    double m_last_time = -1.0;
    double m_scored_until = -1.0; ///< ground-truth samples up to this time are scored
    std::unique_ptr<Spacetime::Estimator> mp_estimator;
    std::shared_ptr<Prior> mp_prior;
    std::unique_ptr<Spacetime::Utilities::RobotShape<Node>> mp_shape;
};

#endif // SPACETIME_WEB_LIVE_DEMO_HPP

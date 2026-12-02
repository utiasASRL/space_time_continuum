#ifndef TESTS_VIDEOPROBE_HPP
#define TESTS_VIDEOPROBE_HPP

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>

#include <spacetime/visualizer/default/VideoWriter.hpp>

namespace Spacetime::Tests
{
    /// Whether `program` (e.g. "ffmpeg") can be run from PATH.
    inline bool onPath(const std::string &program)
    {
        return Visualization::Default::findExecutable(program).has_value();
    }

    /// What ffprobe reports for a video's first stream.
    struct VideoInfo
    {
        int frames = 0;
        int width = 0;
        int height = 0;
        double fps = 0.0;
    };

    /// Decodes `path` with ffprobe (counting every frame); nullopt if it cannot be read.
    inline std::optional<VideoInfo> probeVideo(const std::filesystem::path &path)
    {
        if (!std::filesystem::exists(path))
            return std::nullopt;
        const std::filesystem::path output_file = std::filesystem::path(path).concat(".probe.txt");
        const std::string command = "ffprobe -v error -select_streams v:0 -count_frames -show_entries "
                                    "stream=nb_read_frames,width,height,r_frame_rate -of default=noprint_wrappers=1 \"" +
                                    path.string() + "\" > \"" + output_file.string() + "\"";
        const int status = std::system(command.c_str());
        std::ifstream file(output_file);
        std::stringstream contents;
        contents << file.rdbuf();
        file.close();
        std::filesystem::remove(output_file);
        if (status != 0)
            return std::nullopt;

        VideoInfo info;
        std::istringstream lines(contents.str());
        for (std::string line; std::getline(lines, line);)
        {
            const auto equals = line.find('=');
            if (equals == std::string::npos)
                continue;
            const std::string key = line.substr(0, equals), value = line.substr(equals + 1);
            if (key == "nb_read_frames")
                info.frames = std::stoi(value);
            else if (key == "width")
                info.width = std::stoi(value);
            else if (key == "height")
                info.height = std::stoi(value);
            else if (key == "r_frame_rate") // "num/den"
            {
                const auto slash = value.find('/');
                info.fps = slash == std::string::npos ? std::stod(value) : std::stod(value.substr(0, slash)) / std::stod(value.substr(slash + 1));
            }
        }
        return info;
    }
} // namespace Spacetime::Tests

#endif // TESTS_VIDEOPROBE_HPP

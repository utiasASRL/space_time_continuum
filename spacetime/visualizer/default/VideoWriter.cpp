#include <spacetime/visualizer/default/VideoWriter.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <vtkImageData.h>
#include <vtkNew.h>
#include <vtkPNGWriter.h>

#include <spacetime/estimator/utilities/logger.hpp>

// The only OS-specific code here: finding an executable on PATH, quoting a shell command, and
// reading std::system's result (see CLAUDE.md's list of OS-specific spots).

namespace Spacetime::Visualization::Default
{
    namespace
    {
        namespace fs = std::filesystem;

        bool isExecutableFile(const fs::path &path)
        {
            std::error_code error;
            if (!fs::is_regular_file(path, error))
                return false;
#if defined(_WIN32)
            return true;
#else
            return ::access(path.c_str(), X_OK) == 0;
#endif
        }

        /// `argument` quoted for the platform's shell (sh, or cmd on Windows).
        std::string quote(const std::string &argument)
        {
#if defined(_WIN32)
            return "\"" + argument + "\""; // Windows paths cannot contain a double quote
#else
            std::string quoted = "'";
            for (const char c : argument)
                quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
            return quoted + "'";
#endif
        }

        /// Runs `command` through the shell; whether it exited with 0.
        bool runCommand(const std::string &command)
        {
#if defined(_WIN32)
            // cmd /c drops the outer pair of quotes of a command starting with one, so add a pair.
            return std::system(("\"" + command + "\"").c_str()) == 0;
#else
            const int status = std::system(command.c_str());
            return status != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
        }

        /// A new, empty folder under the system's temporary folder.
        fs::path makeTemporaryFolder()
        {
            std::random_device device;
            std::mt19937_64 generator((static_cast<std::uint64_t>(device()) << 32) ^ device());
            for (int attempt = 0; attempt < 16; attempt++)
            {
                std::ostringstream name;
                name << "spacetime_video_" << std::hex << generator();
                const fs::path folder = fs::temp_directory_path() / name.str();
                if (fs::create_directory(folder))
                    return folder;
            }
            throw std::runtime_error("VideoWriter: could not create a temporary folder for the frames.");
        }

        std::string readFile(const fs::path &path)
        {
            std::ifstream file(path);
            std::ostringstream contents;
            contents << file.rdbuf();
            std::string text = contents.str();
            while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' '))
                text.pop_back();
            return text;
        }

        void removeQuietly(const fs::path &path)
        {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } // namespace

    std::optional<std::filesystem::path> findExecutable(const std::string &program)
    {
        if (program.empty())
            return std::nullopt;
        const fs::path given(program);
#if defined(_WIN32)
        const char separator = ';';
        std::vector<std::string> extensions{""};
        if (!given.has_extension())
        {
            const char *pathext = std::getenv("PATHEXT");
            std::stringstream list(pathext ? pathext : ".COM;.EXE;.BAT;.CMD");
            for (std::string extension; std::getline(list, extension, ';');)
                if (!extension.empty())
                    extensions.push_back(extension);
        }
#else
        const char separator = ':';
        const std::vector<std::string> extensions{""};
#endif
        const auto match = [&](const fs::path &candidate) -> std::optional<fs::path>
        {
            for (const auto &extension : extensions)
            {
                fs::path with_extension = candidate;
                with_extension += extension;
                if (isExecutableFile(with_extension))
                    return with_extension;
            }
            return std::nullopt;
        };
        if (given.has_parent_path())
            return match(given);
        const char *path = std::getenv("PATH");
        std::stringstream folders(path ? path : "");
        for (std::string folder; std::getline(folders, folder, separator);)
            if (!folder.empty())
                if (auto found = match(fs::path(folder) / given))
                    return found;
        return std::nullopt;
    }

    VideoWriter::VideoWriter(const std::filesystem::path &path, int width, int height, double fps, const std::string &program)
        : m_path(path), m_width(width & ~1), m_height(height & ~1), m_fps(fps)
    {
        if (m_width <= 0 || m_height <= 0)
            throw std::invalid_argument("VideoWriter: the frame size must be at least 2 x 2 pixels.");
        if (!(fps > 0.0))
            throw std::invalid_argument("VideoWriter: the frame rate must be positive.");
        const auto found = findExecutable(program);
        if (!found)
            throw std::runtime_error("VideoWriter: could not start \"" + program + "\" (is ffmpeg installed and on PATH?).");
        m_program = *found;
        if (m_path.has_parent_path())
            fs::create_directories(m_path.parent_path());
        m_frame_dir = makeTemporaryFolder();
    }

    VideoWriter::~VideoWriter()
    {
        try
        {
            finish();
        }
        catch (const std::exception &e)
        {
            internal::error() << e.what();
        }
        removeQuietly(m_frame_dir);
    }

    void VideoWriter::write(const VideoFrame &frame)
    {
        if (m_finished)
            throw std::logic_error("VideoWriter::write called after finish().");
        if (!frame.data || (frame.channels != 3 && frame.channels != 4))
            throw std::invalid_argument("VideoWriter::write: a frame needs data and 3 (RGB) or 4 (RGBA) channels.");
        if (frame.width < m_width || frame.height < m_height || frame.stride < static_cast<std::size_t>(frame.width) * frame.channels)
            throw std::invalid_argument("VideoWriter::write: the frame (" + std::to_string(frame.width) + " x " + std::to_string(frame.height) +
                                        ") is smaller than the video (" + std::to_string(m_width) + " x " + std::to_string(m_height) + ").");

        // VTK images start at the bottom row; keep the frame's top-left width() x height().
        vtkNew<vtkImageData> image;
        image->SetDimensions(m_width, m_height, 1);
        image->AllocateScalars(VTK_UNSIGNED_CHAR, 3);
        auto *pixels = static_cast<std::uint8_t *>(image->GetScalarPointer());
        for (int row = 0; row < m_height; row++) // row 0 is the image's bottom
        {
            const int source_row = frame.bottom_up ? (frame.height - m_height) + row : m_height - 1 - row;
            const std::uint8_t *source = frame.data + static_cast<std::size_t>(source_row) * frame.stride;
            std::uint8_t *target = pixels + static_cast<std::size_t>(row) * m_width * 3;
            if (frame.channels == 3)
                std::memcpy(target, source, static_cast<std::size_t>(m_width) * 3);
            else
                for (int x = 0; x < m_width; x++)
                    std::memcpy(target + 3 * x, source + 4 * x, 3);
        }

        char name[32];
        std::snprintf(name, sizeof(name), "%08zu.png", m_frames);
        const fs::path file = m_frame_dir / name;
        vtkNew<vtkPNGWriter> writer;
        writer->SetCompressionLevel(1); // a temporary file: favour speed
        writer->SetInputData(image);
        writer->SetFileName(file.string().c_str());
        writer->Write();
        if (writer->GetErrorCode() != 0 || !fs::exists(file))
            throw std::runtime_error("VideoWriter: could not save frame " + std::to_string(m_frames) + " to " + file.string() + ".");
        m_frames++;
    }

    void VideoWriter::finish()
    {
        if (m_finished)
            return;
        m_finished = true;
        if (m_frames == 0)
        {
            removeQuietly(m_frame_dir);
            return;
        }

        std::ostringstream fps;
        fps.imbue(std::locale::classic());
        fps.precision(17);
        fps << m_fps;
        const fs::path log = m_frame_dir / "ffmpeg.log";
        const std::string command = quote(m_program.string()) + " -y -loglevel error -framerate " + fps.str() + " -i " +
                                    quote((m_frame_dir / "%08d.png").string()) + " -c:v libx264 -pix_fmt yuv420p " +
                                    quote(m_path.string()) + " < " + quote(fs::path(
#if defined(_WIN32)
                                                                       "NUL"
#else
                                                                       "/dev/null"
#endif
                                                                       ).string()) +
                                    " > " + quote(log.string()) + " 2>&1";
        const bool ok = runCommand(command);
        const std::string output = ok ? std::string() : readFile(log);
        removeQuietly(m_frame_dir);
        if (!ok || !fs::exists(m_path))
            throw std::runtime_error("VideoWriter: the encoder failed writing " + m_path.string() + (output.empty() ? std::string(".") : ": " + output));
    }
} // namespace Spacetime::Visualization::Default

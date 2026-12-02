#ifndef DEFAULT_VIDEOWRITER_HPP
#define DEFAULT_VIDEOWRITER_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace Spacetime::Visualization::Default
{
    /// One video frame's pixels, as VideoWriter::write takes them: 8 bits per channel, rows `stride` bytes apart.
    struct VideoFrame
    {
        int width = 0;            ///< [pixels]
        int height = 0;           ///< [pixels]
        int channels = 4;         ///< 3 (RGB) or 4 (RGBA; the alpha channel is dropped).
        std::size_t stride = 0;   ///< Bytes from one row to the next (at least width * channels).
        const std::uint8_t *data = nullptr;
        bool bottom_up = false;   ///< Whether the first row is the bottom one (as VTK images are) rather than the top one (as most image formats are).
    };

    /// Where `program` would be run from: itself if it names a path, else the first match on PATH (on Windows, also trying PATHEXT's extensions); nullopt if none.
    std::optional<std::filesystem::path> findExecutable(const std::string &program);

    /**
     * @brief Encodes frames into an H.264 mp4 with ffmpeg, which must be on PATH: VTK's own
     *        movie writers are not built here. Each frame is saved as a PNG in a
     *        temporary folder, and finish() encodes them in one ffmpeg run, then removes the
     *        folder. The video's size is fixed at construction. Not copyable; finished on
     *        destruction. Not thread-safe; use it from one thread.
     */
    class VideoWriter
    {
    public:
        /**
         * @param path    Output file; its parent folders are created and an existing file is overwritten.
         * @param width, height Frame size [pixels]; rounded down to even numbers, as yuv420p requires.
         * @param fps     Playback rate of the video [frames/s].
         * @param program The encoder executable.
         * @throws std::invalid_argument if the rounded size is empty or `fps` is not positive.
         * @throws std::runtime_error if the encoder is not found, or the temporary folder cannot be created.
         */
        VideoWriter(const std::filesystem::path &path, int width, int height, double fps, const std::string &program = "ffmpeg");
        /// Finishes the video if finish() was not called, logging (not throwing) any error.
        ~VideoWriter();

        VideoWriter(const VideoWriter &) = delete;
        VideoWriter &operator=(const VideoWriter &) = delete;

        /**
         * @brief Appends `frame`. A frame larger than the video (e.g. by the odd pixel the size
         *        was rounded down by) is cropped to its top-left width() x height().
         * @throws std::logic_error after finish().
         * @throws std::invalid_argument if `frame` is smaller than the video, has no data, or neither 3 nor 4 channels.
         * @throws std::runtime_error if the frame cannot be saved.
         */
        void write(const VideoFrame &frame);

        /**
         * @brief Encodes the frames into path() and removes the temporary folder. No-op if
         *        already finished. Writes nothing if no frame was written.
         * @throws std::runtime_error if the encoder failed (with its error output).
         */
        void finish();

        /// The (even) frame width [pixels].
        int width() const { return m_width; }
        /// The (even) frame height [pixels].
        int height() const { return m_height; }
        /// Number of frames written so far.
        std::size_t frames() const { return m_frames; }
        /// The output file.
        const std::filesystem::path &path() const { return m_path; }

    private:
        std::filesystem::path m_path;
        int m_width, m_height;
        double m_fps;
        std::filesystem::path m_program;    ///< The encoder, as found by findExecutable.
        std::filesystem::path m_frame_dir;  ///< The temporary folder of PNG frames.
        std::size_t m_frames = 0;
        bool m_finished = false;
    };
} // namespace Spacetime::Visualization::Default

#endif // DEFAULT_VIDEOWRITER_HPP

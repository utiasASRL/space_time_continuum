#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <spacetime/visualizer/default/VideoWriter.hpp>

#include "VideoProbe.hpp"

namespace Spacetime::Visualization::Default
{
    namespace
    {
        /// A fresh scratch folder per test, removed afterwards.
        class VideoWriterTest : public ::testing::Test
        {
        protected:
            void SetUp() override
            {
                if (!Tests::onPath("ffmpeg") || !Tests::onPath("ffprobe"))
                    GTEST_SKIP() << "ffmpeg/ffprobe not on PATH";
                folder = std::filesystem::path(::testing::TempDir()) / ("spacetime_video_writer_" + std::string(::testing::UnitTest::GetInstance()->current_test_info()->name()));
                std::filesystem::remove_all(folder);
            }
            void TearDown() override { std::filesystem::remove_all(folder); }

            /// A frame of one colour (RGBA, or RGB if `channels` is 3), kept alive by the test.
            VideoFrame solid(int width, int height, std::array<std::uint8_t, 3> rgb, int channels = 4)
            {
                auto &pixels = buffers.emplace_back(static_cast<std::size_t>(width) * height * channels);
                for (std::size_t i = 0; i < pixels.size(); i += channels)
                {
                    pixels[i] = rgb[0], pixels[i + 1] = rgb[1], pixels[i + 2] = rgb[2];
                    if (channels == 4)
                        pixels[i + 3] = 255;
                }
                return VideoFrame{width, height, channels, static_cast<std::size_t>(width) * channels, pixels.data(), false};
            }

            std::filesystem::path folder;
            std::vector<std::vector<std::uint8_t>> buffers;
        };

        constexpr std::array<std::uint8_t, 3> kRed{255, 0, 0}, kGreen{0, 255, 0}, kBlue{0, 0, 255}, kWhite{255, 255, 255}, kBlack{0, 0, 0};
    } // namespace

    TEST_F(VideoWriterTest, WritesEveryFrameAtTheGivenRate)
    {
        const auto path = folder / "nested" / "video.mp4"; // the parent folders are created
        VideoWriter writer(path, 64, 48, 10.0);
        for (const auto &color : {kRed, kGreen, kBlue, kWhite, kBlack})
            writer.write(solid(64, 48, color));
        EXPECT_EQ(writer.frames(), 5u);
        writer.finish();

        const auto info = Tests::probeVideo(path);
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->frames, 5);
        EXPECT_EQ(info->width, 64);
        EXPECT_EQ(info->height, 48);
        EXPECT_DOUBLE_EQ(info->fps, 10.0);
    }

    TEST_F(VideoWriterTest, RgbAndBottomUpFramesAreAccepted)
    {
        const auto path = folder / "rgb.mp4";
        VideoWriter writer(path, 32, 32, 10.0);
        writer.write(solid(32, 32, kBlue, 3));
        VideoFrame bottom_up = solid(32, 32, kGreen, 3);
        bottom_up.bottom_up = true;
        writer.write(bottom_up);
        writer.finish();

        const auto info = Tests::probeVideo(path);
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->frames, 2);
    }

    TEST_F(VideoWriterTest, OddSizesAreRoundedDownToEvenAndFramesCropped)
    {
        const auto path = folder / "odd.mp4";
        VideoWriter writer(path, 65, 47, 20.0);
        EXPECT_EQ(writer.width(), 64);
        EXPECT_EQ(writer.height(), 46);
        writer.write(solid(65, 47, kRed)); // the odd pixel is cropped
        writer.finish();

        const auto info = Tests::probeVideo(path);
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->width, 64);
        EXPECT_EQ(info->height, 46);
    }

    TEST_F(VideoWriterTest, FramesSmallerThanTheVideoAreRejected)
    {
        VideoWriter writer(folder / "small.mp4", 64, 48, 10.0);
        EXPECT_THROW(writer.write(solid(32, 48, kRed)), std::invalid_argument);
        EXPECT_THROW(writer.write(solid(64, 24, kRed)), std::invalid_argument);
        EXPECT_THROW(writer.write(VideoFrame{64, 48, 4, 256, nullptr, false}), std::invalid_argument);
        VideoFrame two_channels = solid(64, 48, kRed);
        two_channels.channels = 2;
        EXPECT_THROW(writer.write(two_channels), std::invalid_argument);
        EXPECT_EQ(writer.frames(), 0u);
    }

    TEST_F(VideoWriterTest, FinishingTwiceIsANoOpAndTheDestructorFinishes)
    {
        const auto finished = folder / "finished.mp4";
        {
            VideoWriter writer(finished, 32, 32, 10.0);
            writer.write(solid(32, 32, kRed));
            writer.finish();
            EXPECT_NO_THROW(writer.finish());
        }
        const auto destroyed = folder / "destroyed.mp4";
        {
            VideoWriter writer(destroyed, 32, 32, 10.0);
            writer.write(solid(32, 32, kRed));
        }
        ASSERT_TRUE(Tests::probeVideo(finished).has_value());
        const auto info = Tests::probeVideo(destroyed);
        ASSERT_TRUE(info.has_value());
        EXPECT_EQ(info->frames, 1);
    }

    TEST_F(VideoWriterTest, NoFramesWriteNoFile)
    {
        const auto path = folder / "empty.mp4";
        VideoWriter writer(path, 32, 32, 10.0);
        EXPECT_NO_THROW(writer.finish());
        EXPECT_FALSE(std::filesystem::exists(path));
    }

    TEST_F(VideoWriterTest, WritingAfterFinishThrows)
    {
        VideoWriter writer(folder / "closed.mp4", 32, 32, 10.0);
        writer.finish();
        EXPECT_THROW(writer.write(solid(32, 32, kRed)), std::logic_error);
    }

    TEST_F(VideoWriterTest, InvalidArgumentsAreRejected)
    {
        EXPECT_THROW(VideoWriter(folder / "a.mp4", 1, 1, 10.0), std::invalid_argument); // rounds to 0 x 0
        EXPECT_THROW(VideoWriter(folder / "b.mp4", 32, 32, 0.0), std::invalid_argument);
        EXPECT_THROW(VideoWriter(folder / "c.mp4", 32, 32, -5.0), std::invalid_argument);
    }

    TEST_F(VideoWriterTest, AMissingEncoderThrows)
    {
        EXPECT_THROW(VideoWriter(folder / "missing.mp4", 32, 32, 10.0, "spacetime-no-such-ffmpeg"), std::runtime_error);
    }

    TEST(FindExecutable, FindsProgramsOnPathAndRejectsMissingOnes)
    {
        EXPECT_FALSE(findExecutable("spacetime-no-such-program").has_value());
        EXPECT_FALSE(findExecutable("").has_value());
        if (Tests::onPath("ffmpeg"))
        {
            const auto found = findExecutable("ffmpeg");
            ASSERT_TRUE(found.has_value());
            EXPECT_TRUE(found->is_absolute() || found->has_parent_path());
            EXPECT_EQ(findExecutable(found->string()), found); // a path is taken as is
        }
    }
} // namespace Spacetime::Visualization::Default

/**
 * @file STLFixture.hpp
 * @brief A temporary STL box for the visualizer's mesh tests (robot-attached and scene meshes).
 */

#ifndef SPACETIME_TESTS_VISUALIZER_STLFIXTURE_HPP
#define SPACETIME_TESTS_VISUALIZER_STLFIXTURE_HPP

#include <filesystem>
#include <fstream>
#include <string>

#include <gtest/gtest.h>
#include <vtkCubeSource.h>
#include <vtkSTLWriter.h>
#include <vtkSmartPointer.h>

namespace Spacetime::VisualizerTests
{
    namespace fs = std::filesystem;

    /// A temporary directory holding a binary STL box of extents (0.2, 0.4, 0.6), centred at (0.1, -0.2, 0.3), removed on destruction.
    struct STLFixture
    {
        fs::path directory, box;

        STLFixture()
        {
            directory = fs::temp_directory_path() / ("spacetime_stl_tests_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
                                                     ::testing::UnitTest::GetInstance()->current_test_info()->name());
            fs::create_directories(directory);
            box = directory / "box.stl";
            vtkSmartPointer<vtkCubeSource> cube = vtkSmartPointer<vtkCubeSource>::New();
            cube->SetXLength(0.2);
            cube->SetYLength(0.4);
            cube->SetZLength(0.6);
            cube->SetCenter(0.1, -0.2, 0.3);
            vtkSmartPointer<vtkSTLWriter> writer = vtkSmartPointer<vtkSTLWriter>::New();
            writer->SetInputConnection(cube->GetOutputPort());
            writer->SetFileName(box.c_str());
            writer->SetFileTypeToBinary();
            writer->Write();
        }

        ~STLFixture() { fs::remove_all(directory); }

        /// A file holding `content` (e.g. not an STL at all).
        std::string file(const std::string &name, const std::string &content) const
        {
            const fs::path path = directory / name;
            std::ofstream(path) << content;
            return path.string();
        }
    };

} // namespace Spacetime::VisualizerTests

#endif // SPACETIME_TESTS_VISUALIZER_STLFIXTURE_HPP

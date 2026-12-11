// Runs the browser demo's estimator (live_demo.hpp) natively, for comparison with the wasm build:
//   native_check <assets dir> <seconds> <window> <out.csv>
// Writes the tip position of every row (time, x, y, z) and prints the mean step time.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>

#include "../src/live_demo.hpp"

int main(int argc, char *argv[])
{
    if (argc < 5)
    {
        std::cerr << "Usage: native_check <assets dir> <seconds> <window> <out.csv>\n";
        return 1;
    }
    LiveDemoCore demo(argv[1]);
    LiveDemoSettings settings;
    settings.window = std::stod(argv[3]);
    demo.configure(settings);
    std::ofstream out(argv[4]);
    out.precision(10);
    double total = 0.0;
    int rows = 0;
    for (int k = 0; demo.startTime() + k * demo.period() <= demo.startTime() + std::stod(argv[2]) + 1e-9; k++)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const LiveDemoFrame frame = demo.step(demo.startTime() + k * demo.period());
        total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        rows++;
        const std::size_t n = frame.poses.size() / 16;
        if (n)
            out << frame.time << "," << frame.poses[16 * (n - 1) + 3] << "," << frame.poses[16 * (n - 1) + 7] << "," << frame.poses[16 * (n - 1) + 11] << "\n";
    }
    std::printf("native: %d rows, %.1f ms per step\n", rows, total / rows);
    return 0;
}

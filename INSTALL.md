# Installation

There are two ways to install spacetime:

- **Prebuilt Python wheels.** Nothing is compiled. See [Quick Start](README.md#quick-start) for the basics, and [Prebuilt wheels](#prebuilt-wheels) below for the details.
- **From source.** This builds the C++ library, and optionally the Python bindings. It is described in the rest of this page.

Once it is installed, [Getting Started](docs/getting_started.md) walks through the library.

## Supported platforms

This project has been developed and tested on Ubuntu 24.04 LTS. Other Linux distributions are expected to work too. The code and CMake files also support macOS (11 or later, x86_64 and arm64, with a recent Xcode) and Windows (Visual Studio 2022), but neither has been tested yet. The compiler's standard library must provide C++20's `std::jthread`, and CMake checks for it. OS-specific behaviour is kept in a few places:

- **Thread priority** (`spacetime/interface/standalone/ThreadPriority.hpp`): nice values on Linux, QoS classes on macOS and thread priorities on Windows.
- **The visualizer's GUI thread** (`Visualization::Default::HostMode`, see [Threading and interfaces](docs/getting_started.md#threading-and-interfaces)): on macOS it must be the main thread.
- **Compiler flags** (top-level `CMakeLists.txt`): `MarchNative` and `Profile` are not available with MSVC, so configure with `-DMarchNative=OFF` there. On a multi-config generator (Visual Studio, Xcode), build with `--config Release`.

## Prerequisites

The packages below must be installed before building. The version numbers are the ones this work was developed and tested with. Nearby versions may work, but are untested.

- [CMake](https://cmake.org/) ≥ 3.16 and a C++20 compiler
- [Eigen 3.4](https://libeigen.gitlab.io/)
- [GTSAM](https://gtsam.org/)
- [jsoncpp](https://github.com/open-source-parsers/jsoncpp)
- [VTK](https://vtk.org/) ≥ 9.3, for the visualizer (always built). VTK 9.4 and later can also render without a display (EGL or OSMesa), which `VideoRenderer` and the offscreen tests then use
- For video export (optional): [ffmpeg](https://ffmpeg.org/) on `PATH`
- For the API documentation (optional): [Doxygen](https://www.doxygen.nl/) and Graphviz (`dot`)
- For the ROS2 interface (optional): a sourced ROS2 distribution
- For the Python bindings (optional): GTSAM's Python module and the packages in `python/requirements.txt` (see [Python bindings](#python-bindings))

GoogleTest is downloaded automatically when the tests are built.

Dependencies are found through CMake's usual search, so system installs need no configuration. For a dependency installed elsewhere, such as a VTK built from source, add its prefix to `CMAKE_PREFIX_PATH`:

```bash
./build_release.sh -DCMAKE_PREFIX_PATH="$HOME/vtk-9.7"   # or export CMAKE_PREFIX_PATH=...
```

## Building

```bash
git clone https://github.com/utiasASRL/space_time_continuum
cd space_time_continuum
./build_release.sh            # --python also builds the Python bindings; -D<option> is passed on to cmake
```

`build_release.sh` configures `build/` as a Release build with the tests, then builds it. To choose the options yourself:

```bash
cmake -B build -DBuildTests=ON
cmake --build build --config Release -j 8     # --config: Visual Studio and Xcode only
```

| Option | Default | Effect |
|---|---|---|
| `Debug` | `OFF` | Debug build (`-Og -g3 -Wall -Wextra`) with debug logging. Otherwise Release (`-O3`). On Visual Studio and Xcode, pick the configuration with `--config` instead. |
| `MarchNative` | `ON` (`OFF` with MSVC) | Compile Release builds with `-march=native` (`-mcpu=native` on Apple Silicon). Not available with MSVC. **Must match how GTSAM was built** (see below). |
| `VTKMinimumVersion` | `9.3` | Oldest VTK accepted (9.3 is the oldest tested). The prebuilt wheels are built against exactly VTK 9.7.2. |
| `BuildTests` | `ON` | Build the unit tests. |
| `InterfaceStandalone` | `ON` | Build the standalone (file playback) interface. Used by the demos. |
| `InterfaceROS2` | `OFF` | Build the ROS2 interface and the rviz2 publisher. Requires `InterfaceStandalone`. |
| `InterfaceMujoco` | `OFF` | Reserved; not implemented yet. |
| `Python` | `OFF` | Build the Python bindings. Requires `InterfaceStandalone`. |
| `Profile` | `OFF` | Add `-pg` for gprof. Not available with MSVC. |

`-march=native` changes Eigen's memory alignment, so GTSAM, spacetime and any downstream project must all agree on it. A mismatch compiles fine but crashes at runtime.

## Running the tests

The C++ tests use GoogleTest and are compiled into one executable, `build/tests/tests`. The visualizer's threading tests are a separate executable, `visualizer_thread_tests`, and so are the ROS2 tests, `ros2_tests`, when `InterfaceROS2=ON`.

```bash
ctest --test-dir build/tests --output-on-failure    # every test (enable_testing() lives in tests/, so point ctest there)
./build/tests/tests --gtest_filter='JointTests.*'   # a subset of the tests
```

The visualizer tests render offscreen. With a VTK built for X only, they need a display; VTK 9.4 and later fall back to EGL or OSMesa without one. The Python tests are described under [Python bindings](#python-bindings).

## Python bindings

The Python bindings use GTSAM's own Python types (`gtsam.Pose3`, `gtsam.Values`, factors, noise models). So GTSAM's Python module must be installed, and it must be built from the same GTSAM as the C++ library (`GTSAM_BUILD_PYTHON=ON`). The bindings must be built with the pybind11 version GTSAM's wrapper uses, which is pinned in `python/requirements.txt`.

```bash
pip install -r python/requirements.txt
./build_release.sh --python         # builds the bindings and pip-installs `spacetime` (into the current Python environment: python3 on PATH, or $PYTHON)
python -m pytest python/tests       # the Python tests
```

`pip install .` from a checkout builds the bindings from source with scikit-build-core instead. For that, GTSAM (with its Python module installed in the same environment), Eigen 3.4 and jsoncpp must be findable by CMake.

The Python bindings have docstrings, so `help()` works on them, e.g. `python -c "import spacetime; help(spacetime.Estimator)"`. The package also ships type stubs (`.pyi` files and a `py.typed` marker), so editors and type checkers (Pylance, pyright, mypy) complete its names and show the same docstrings. The stubs are generated from the built extension and checked in under `python/spacetime/`. After changing the bindings, regenerate them from a build with `InterfaceROS2=ON` (as `build_release.sh` configures it), with `pybind11-stubgen` from `python/requirements.txt` installed:

```bash
cmake --build build --target python-stubs   # or: python python/generate_stubs.py, with spacetime importable
```

`python/tests/test_stubs.py` fails while the checked-in stubs differ from what the build generates.

## Prebuilt wheels

Releases on GitHub have prebuilt wheels for Linux x86_64 (what Google Colab runs), macOS (arm64 and x86_64) and Windows (AMD64). The release page lists which Python versions have a wheel. Nothing gets compiled when you install one:

```bash
pip install spacetime-continuum -f https://github.com/utiasASRL/space_time_continuum/releases/expanded_assets/v1.0.0-alpha
```

The package is named `spacetime-continuum` and imported as `spacetime`. (`spacetime` on PyPI is an unrelated project; if it is already installed, `pip uninstall spacetime` first.) In a Colab cell, prefix the command with `%` or `!`, and restart the session if `spacetime` was imported before. The wheel bundles a `gtsam` module built from the same GTSAM 4.3.0 as the bindings (without TBB and Boost), so **don't** also `pip install gtsam`, which would replace it. The wheels are built with `MarchNative=OFF` and without ROS2. They include the visualizer, built against the pip `vtk` wheel, which they depend on (an exact version: don't upgrade `vtk` separately).

Publishing a release on GitHub builds the wheels for every platform and attaches them to the release (`.github/workflows/wheels.yml`, which can also be run by hand from the Actions tab). To build the Linux wheels locally (Docker is required), run `ci/build_wheels.sh [python version...]`. It uses [cibuildwheel](https://cibuildwheel.pypa.io) with the settings in `pyproject.toml`, which builds the dependencies with `ci/build_deps.py`. Then test a wheel in a fresh Colab-like container with `ci/test_fresh.sh [python version]`, which runs `ci/colab_test.ipynb` and `python/tests`, and upload the wheels from `local_testing/wheelhouse/` to the release. The default Python version for both scripts is 3.13, Colab's.

## Building the documentation

The documentation is published at [utiasasrl.github.io/space_time_continuum](https://utiasasrl.github.io/space_time_continuum/), rebuilt by `.github/workflows/docs.yml` on every push to `main`. It is generated by Doxygen from `docs/Doxyfile`: the README is its main page, the other Markdown files (this page, [Getting Started](docs/getting_started.md), the [changelog](CHANGELOG.md)) are pages of their own, and the API reference comes from the docstrings in `spacetime/`. To build and preview the site locally (in `local_testing/docs_site/html`, which git ignores), run the following. The script uses the Doxygen version it pins, and on Linux it downloads that version if the one on `PATH` differs.

```bash
docs/build_site.sh --serve     # then open http://localhost:8000
```

The CMake `docs` target builds the same pages into `build/html` with the Doxygen on `PATH` (avoid 1.17.0, which renders `[text](#section)` links with their text twice). Doxygen and Graphviz must be installed when CMake configures the build; the target only exists if Doxygen was found.

```bash
cmake -B build                 # any options
cmake --build build --target docs
xdg-open build/html/index.html
```

## Using spacetime from another CMake project

spacetime installs as a CMake package, so other projects (e.g. the paper reproductions in `papers/`) can build against it without depending on this repository's layout:

```bash
cmake -B build -DMarchNative=OFF
cmake --build build --config Release -j 8
cmake --install build --config Release --prefix <install-prefix>
```

This installs the headers to `<install-prefix>/include/spacetime`, the libraries to `<install-prefix>/lib`, and the package files to `<install-prefix>/lib/cmake/spacetime`. A downstream project then uses:

```cmake
find_package(spacetime 1.0 REQUIRED)
target_link_libraries(my_target PRIVATE spacetime::estimator)
# Every built interface (see "Selecting an interface" in Getting Started)
target_link_libraries(my_target PRIVATE spacetime::interfaces)
# The visualizer (window and video renderer)
target_link_libraries(my_target PRIVATE spacetime::visualizer)
```

and includes the whole library, as the targets it links provide it, with one package-level header (the C++ counterpart of Python's `import spacetime`):

```cpp
#include <spacetime>
```

Every folder under `spacetime/` also has an aggregation header named after it, to include only part of the library, e.g. `#include <spacetime/estimator/sensor_models/sensor_models>` or `#include <spacetime/estimator/continuum_robot_models/WNOA/WNOA>`.

When configuring it, put spacetime on the search path. This isn't needed if spacetime was installed to a default prefix such as `/usr/local`:

```bash
cmake -B build -DCMAKE_PREFIX_PATH=<install-prefix>
```

Notes:

- `spacetime::standalone` only exists if spacetime was built with `-DInterfaceStandalone=ON` (the default); the package sets `spacetime_INTERFACE_STANDALONE` accordingly. Likewise, `spacetime::ros2` and `spacetime::rviz` only exist with `-DInterfaceROS2=ON`.
- `find_package(spacetime)` also finds VTK, so it must be findable downstream too (e.g. `-DCMAKE_PREFIX_PATH="<install-prefix>;<vtk-prefix>"`).
- The package sets `spacetime_MARCH_NATIVE` to how spacetime was built. Downstream projects should add `-march=native` exactly when it is true.
- Headers are included as `#include <spacetime/...>`, e.g. `<spacetime/estimator/Estimator.hpp>`.

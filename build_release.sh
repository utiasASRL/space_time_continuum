#!/bin/bash
# Usage: [JOBS=n] ./build_release.sh [--python] [-D<cmake option>...]
#   --python  Also build the Python bindings (python/) and pip-install the spacetime package into the
#             current Python environment: the python3 (or python) first on PATH, e.g. an activated venv,
#             conda or pyenv environment. Set $PYTHON to use another interpreter.
#   -D...     Passed on to cmake, e.g. -DCMAKE_PREFIX_PATH=$HOME/vtk-9.7 for a VTK (or GTSAM)
#             installed outside the default search path, or -DMarchNative=OFF.
#   JOBS      Parallel compile jobs; by default one per core minus two, capped at one per ~3 GB of free memory.

python_flags=(-DPython=OFF)
cmake_flags=()
build_python=0
for arg in "$@"; do
    case "$arg" in
        --python) build_python=1 ;;
        -D*) cmake_flags+=("$arg") ;;
        *) echo "Unknown option: $arg (usage: $0 [--python] [-D<cmake option>...])"; exit 1 ;;
    esac
done
if [ $build_python -eq 1 ]; then
    if [ -z "$PYTHON" ]; then
        PYTHON=$(command -v python3 || command -v python) # python only, e.g. on Windows
        [ -n "$PYTHON" ] || { echo "No python3 (or python) on PATH: activate a Python environment, or set PYTHON."; exit 1; }
    fi
    # The interpreter's real path, not a shim's (e.g. pyenv's ~/.pyenv/shims/python3, whose path stays the
    # same when the version behind it changes, so CMake would keep the previous version's cached headers).
    PYTHON=$("$PYTHON" -c 'import sys; print(sys.executable)') || exit 1
    echo "Python bindings for: $PYTHON"
    python_flags=(-DPython=ON -DPython_EXECUTABLE="$PYTHON")
fi

mkdir -p build
cd build
cmake -DDebug=OFF -DBuildTests=ON -DMarchNative=ON -DInterfaceROS2=ON "${python_flags[@]}" "${cmake_flags[@]}" .. || exit 1

# Parallel jobs, leaving the machine usable: $JOBS if set, else one per core minus two, and no more than
# the available memory allows at ~3 GB per job (the GTSAM- and pybind11-heavy files peak near that; running
# out of memory gets compilers and other programs killed). nproc: Linux and Git Bash; sysctl: macOS.
cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
jobs=$((cores > 3 ? cores - 2 : 1))
available_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
if [ -n "$available_kb" ]; then
    memory_jobs=$((available_kb / (3 * 1024 * 1024)))
    [ "$memory_jobs" -lt "$jobs" ] && jobs=$memory_jobs
fi
[ "$jobs" -lt 1 ] && jobs=1
jobs=${JOBS:-$jobs}
echo "Building with $jobs parallel jobs (set JOBS to change)"

# At low priority, so interactive programs stay responsive. --config: multi-config generators (Visual Studio, Xcode).
nice_cmd=()
command -v nice > /dev/null && nice_cmd=(nice -n 10)
"${nice_cmd[@]}" cmake --build . --config Release -j "$jobs" || exit 1
if [ $build_python -eq 1 ]; then
    "${nice_cmd[@]}" cmake --build . --config Release --target python-install || exit 1
fi
cd ..

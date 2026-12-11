#!/usr/bin/env bash
# Builds the browser demo (the live estimator in the README's title figure): spacetime's estimator,
# GTSAM and jsoncpp compiled to WebAssembly with Emscripten, plus the page, into web/dist/.
#
#   web/build.sh            build web/dist/ (index.html, worker.js, spacetime_demo.{js,wasm,data})
#   web/build.sh --serve    then serve it on http://localhost:8000
#
# Emscripten: `emcc` on PATH, or a pinned emsdk installed into local_testing/tools/emsdk.
# Dependencies are built once into local_testing/web_deps/ (delete it to rebuild them).
# JOBS=n overrides the build parallelism (default: one per core minus two, at most one per ~3 GB).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEB="$ROOT/web"
DEPS="$ROOT/local_testing/web_deps"
EMSDK_DIR="$ROOT/local_testing/tools/emsdk"
EMSDK_VERSION="4.0.10"
GTSAM_VERSION="4.3.0"    # as ci/build_deps.py
JSONCPP_VERSION="1.9.6"  # as ci/build_deps.py

# The trial: papers/<paper>/configs/trials/fast_contact_fused.json (data/video7, 10-20 s).
PAPER="$ROOT/papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots"

if [[ -z "${JOBS:-}" ]]; then
    cores=$(nproc)
    mem_jobs=$(awk '/MemAvailable/ {print int($2 / 3000000)}' /proc/meminfo)
    JOBS=$(( cores > 3 ? cores - 2 : 1 ))
    (( mem_jobs >= 1 && mem_jobs < JOBS )) && JOBS=$mem_jobs
fi

if ! command -v emcc >/dev/null; then
    if [[ ! -d "$EMSDK_DIR" ]]; then
        git clone --depth 1 https://github.com/emscripten-core/emsdk.git "$EMSDK_DIR"
    fi
    "$EMSDK_DIR/emsdk" install "$EMSDK_VERSION"
    "$EMSDK_DIR/emsdk" activate "$EMSDK_VERSION" >/dev/null
    # shellcheck disable=SC1091
    source "$EMSDK_DIR/emsdk_env.sh" >/dev/null 2>&1
fi
echo "emcc: $(emcc --version | head -1)"

# Native wasm exceptions (GTSAM and spacetime throw), everywhere, so every object agrees.
FLAGS="-O3 -fwasm-exceptions"
mkdir -p "$DEPS/src"
PREFIX="$DEPS/install"

# jsoncpp
if [[ ! -f "$PREFIX/lib/libjsoncpp.a" ]]; then
    [[ -d "$DEPS/src/jsoncpp" ]] || git clone --depth 1 --branch "$JSONCPP_VERSION" https://github.com/open-source-parsers/jsoncpp.git "$DEPS/src/jsoncpp"
    emcmake cmake -S "$DEPS/src/jsoncpp" -B "$DEPS/build/jsoncpp" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DCMAKE_CXX_FLAGS="$FLAGS" -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_OBJECT_LIBS=OFF \
        -DJSONCPP_WITH_TESTS=OFF -DJSONCPP_WITH_POST_BUILD_UNITTEST=OFF -DJSONCPP_WITH_EXAMPLE=OFF -DJSONCPP_WITH_PKGCONFIG_SUPPORT=OFF
    nice cmake --build "$DEPS/build/jsoncpp" -j"$JOBS" --target install
fi

# GTSAM: no Boost, TBB or METIS (the fixed-lag smoother orders with COLAMD), its bundled Eigen,
# and the same Pose3/Rot3 retractions as the native build.
if [[ ! -f "$PREFIX/lib/libgtsam.a" ]]; then
    [[ -d "$DEPS/src/gtsam" ]] || git clone --depth 1 --branch "$GTSAM_VERSION" https://github.com/borglab/gtsam.git "$DEPS/src/gtsam"
    emcmake cmake -S "$DEPS/src/gtsam" -B "$DEPS/build/gtsam" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
        -DCMAKE_CXX_FLAGS="$FLAGS" -DCMAKE_C_FLAGS="$FLAGS" -DBUILD_SHARED_LIBS=OFF \
        -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF -DGTSAM_BUILD_DOCS=OFF \
        -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_INSTALL_MATLAB_TOOLBOX=OFF \
        -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF -DGTSAM_BUILD_WITH_WERROR=OFF -DGTSAM_WITH_TBB=OFF \
        -DGTSAM_USE_BOOST_FEATURES=OFF -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF -DGTSAM_SUPPORT_NESTED_DISSECTION=OFF \
        -DGTSAM_USE_SYSTEM_EIGEN=OFF -DGTSAM_WITH_EIGEN_UNSUPPORTED=ON -DGTSAM_USE_QUATERNIONS=OFF \
        -DGTSAM_POSE3_EXPMAP=ON -DGTSAM_ROT3_EXPMAP=ON -DGTSAM_INSTALL_CPPUNITLITE=OFF
    nice cmake --build "$DEPS/build/gtsam" -j"$JOBS" --target install
fi

# The trial's files, cut to its window (with a margin), for the wasm module's file system.
ASSETS="$WEB/dist/assets"
# Each sensor gets a folder of its own (so the page can leave any one out); vicon* is the ground truth.
rm -rf "$ASSETS" && mkdir -p "$ASSETS/ground_truth"
cp "$PAPER/configs/experiment_base.json" "$PAPER/configs/trials/fast_contact_fused.json" "$ASSETS/"
for f in "$PAPER"/data/video7/*.csv; do
    name="$(basename "$f" .csv)"
    case "$name" in
        vicon*) out="$ASSETS/ground_truth/$name.csv" ;;
        *) mkdir -p "$ASSETS/sensors/$name"; out="$ASSETS/sensors/$name/$name.csv" ;;
    esac
    awk -F, 'NR <= 3 || ($1 >= 9.5 && $1 <= 20.5)' "$f" > "$out"
done

emcmake cmake -S "$WEB" -B "$WEB/build" -DCMAKE_BUILD_TYPE=Release -DGTSAM_DIR="$PREFIX/lib/cmake/GTSAM" -Djsoncpp_DIR="$PREFIX/lib/cmake/jsoncpp" \
    -DWEB_ASSETS="$ASSETS" -DWEB_FLAGS="$FLAGS"
nice cmake --build "$WEB/build" -j"$JOBS"

cp "$WEB/build/spacetime_demo.js" "$WEB/build/spacetime_demo.wasm" "$WEB/build/spacetime_demo.data" "$WEB/dist/"
cp "$WEB/page/index.html" "$WEB/page/worker.js" "$WEB/dist/"
echo "Built $WEB/dist/:"
ls -la "$WEB/dist/"

if [[ "${1:-}" == "--serve" ]]; then
    python3 -m http.server 8000 --directory "$WEB/dist"
fi

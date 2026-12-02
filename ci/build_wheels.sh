#!/bin/bash
# Builds the spacetime-continuum wheel(s) in Docker with cibuildwheel, using the
# [tool.cibuildwheel] settings of pyproject.toml (which runs ci/build_deps.py in the
# manylinux container to build Eigen, jsoncpp and GTSAM). One Python version per cibuildwheel
# run, because GTSAM's Python module is built for that version in before-all.
#
# Usage: ci/build_wheels.sh [python version...]   (default: 3.13, Google Colab's)
#   e.g. ci/build_wheels.sh 3.10 3.11 3.12 3.13 3.14 3.15
# Needs: Docker, git, and a Python >= 3.11 with venv for cibuildwheel itself (see below).
# Environment: CIBW_HOST_PYTHON (optional) the Python to run cibuildwheel with; WORK_DIR (default: <repo>/local_testing, gitignored) holds the outputs;
#   CIBW_JOBS (default: nproc) build parallelism; GTSAM_JOBS / GTSAM_WRAP_JOBS override the number
#   of parallel libgtsam / GTSAM wrapper compiles (otherwise picked from the available memory, see
#   ci/build_deps.py), and CMAKE_BUILD_PARALLEL_LEVEL bounds the extension's.
# The same build runs on GitHub (Linux, macOS, Windows) when a release is published: see
# .github/workflows/wheels.yml.
# Output: $WORK_DIR/wheelhouse/spacetime_continuum-*.whl, logs in $WORK_DIR/logs.
#
# The build runs on a clean copy of the repository (tracked + untracked-but-not-ignored files,
# i.e. what a fresh clone with your working-tree changes would contain) in $WORK_DIR/src, so
# local build/ directories never leak into the container. Upload the wheels to a GitHub release
# by hand; ci/test_fresh.sh tests one in a fresh Colab-like container first.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${WORK_DIR:-$REPO/local_testing}"
VERSIONS=("$@")
[ ${#VERSIONS[@]} -eq 0 ] && VERSIONS=(3.13)
mkdir -p "$WORK_DIR"
WORK_DIR="$(cd "$WORK_DIR" && pwd)"

# cibuildwheel in its own venv.
# cibuildwheel 4.x itself needs Python >= 3.11 on the host (the wheels' Python versions come from
# the manylinux container, so any of 3.10-3.15 can be built from it). Use $CIBW_HOST_PYTHON if
# set, else the first Python >= 3.11 found: python3, python3.15 ... python3.11 on PATH, then pyenv's.
# Upgraded on every run, so an existing venv does not keep an older cibuildwheel (each release
# only knows the Python versions and manylinux images of its time).
is_host_python() { "$1" -c 'import sys, venv; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; }
if [ ! -x "$WORK_DIR/.venv/bin/python" ] || ! is_host_python "$WORK_DIR/.venv/bin/python"; then
    candidates=(${CIBW_HOST_PYTHON:-} python3 python3.15 python3.14 python3.13 python3.12 python3.11)
    if command -v pyenv >/dev/null; then
        for v in $(pyenv versions --bare --skip-aliases 2>/dev/null | sort -rV); do
            candidates+=("$(pyenv root)/versions/$v/bin/python3")
        done
    fi
    host_python=""
    for candidate in "${candidates[@]}"; do
        if command -v "$candidate" >/dev/null && is_host_python "$candidate"; then host_python="$candidate"; break; fi
    done
    if [ -z "$host_python" ]; then
        echo "cibuildwheel needs Python >= 3.11 (with venv) on the host: install one or set CIBW_HOST_PYTHON." >&2
        exit 1
    fi
    echo "cibuildwheel venv: $("$host_python" -c 'import sys; print(sys.executable, sys.version.split()[0])')"
    rm -rf "$WORK_DIR/.venv"
    "$host_python" -m venv "$WORK_DIR/.venv"
    "$WORK_DIR/.venv/bin/pip" install -q --upgrade pip
fi
"$WORK_DIR/.venv/bin/pip" install -q --upgrade "cibuildwheel>=4.3,<5"

# Clean source snapshot.
rm -rf "$WORK_DIR/src"
mkdir -p "$WORK_DIR/src"
(cd "$REPO" && git ls-files -co --exclude-standard | while IFS= read -r f; do [ -e "$f" ] && printf '%s\n' "$f"; done \
    | tar -cf - -T -) | tar -xf - -C "$WORK_DIR/src"

mkdir -p "$WORK_DIR/wheelhouse" "$WORK_DIR/logs"
for version in "${VERSIONS[@]}"; do
    tag="cp${version/./}"
    echo "=== Building ${tag}-manylinux_x86_64 (log: $WORK_DIR/logs/build_${tag}.log)"
    # cibuildwheel's project directory is the current directory: run it from the snapshot.
    CIBW_BUILD="${tag}-manylinux_x86_64" CIBW_PYTHON="$version" CIBW_JOBS="${CIBW_JOBS:-$(nproc)}" \
        bash -c 'cd "$1/src" && "$1/.venv/bin/cibuildwheel" --platform linux --output-dir "$1/wheelhouse" .' _ "$WORK_DIR" \
        2>&1 | tee "$WORK_DIR/logs/build_${tag}.log"
done
ls -la "$WORK_DIR/wheelhouse"

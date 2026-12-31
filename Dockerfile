# Image for the paper "A Stochastic Framework for Continuous-Time State Estimation of Continuum Robots" (TRO 2026).
#
# Builds GTSAM 4.3.0, the spacetime library (no ROS) and the paper's runner, then runs
# docker/demo.py: every estimate of Tables V and VI, compared with the values printed in the paper.
#
#   docker build -t stcontinuum:demo .
#   docker run --rm --init stcontinuum:demo
#
# Keep the results:  -e OSRR_OUT=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)"
# Other steps (runtime sweep, independent check): see docker/README.md.

FROM debian:trixie-slim AS build
ARG JOBS=2
# ON: -march=native for GTSAM, spacetime and the runner alike (the image then needs the same kind of CPU).
ARG MARCH_NATIVE=OFF
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl libeigen3-dev libjsoncpp-dev libvtk9-dev \
    && rm -rf /var/lib/apt/lists/*
# Same version and options as ci/build_deps.py, without the Python wrapper.
RUN mkdir /src && curl -fsSL https://github.com/borglab/gtsam/archive/refs/tags/4.3.0.tar.gz | tar xz -C /src \
    && cmake -S /src/gtsam-4.3.0 -B /src/gtsam-build -DCMAKE_BUILD_TYPE=Release \
        -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF -DGTSAM_BUILD_TIMING_ALWAYS=OFF \
        -DGTSAM_BUILD_DOCS=OFF -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE="$MARCH_NATIVE" \
        -DGTSAM_BUILD_WITH_WERROR=OFF -DGTSAM_WITH_TBB=OFF -DGTSAM_USE_BOOST_FEATURES=OFF \
        -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF -DGTSAM_USE_SYSTEM_EIGEN=ON -DGTSAM_USE_QUATERNIONS=OFF \
        -DGTSAM_SLOW_BUT_CORRECT_BETWEENFACTOR=ON -DGTSAM_SLOW_BUT_CORRECT_EXPMAP=ON \
    && cmake --build /src/gtsam-build --target install -j "$JOBS" \
    && rm -rf /src/gtsam-build && ldconfig
# Debian's VTK refers to MPI::MPI_C, which CMake finds only when C is enabled; both projects enable only C++.
RUN echo 'enable_language(C)' > /src/enable_c.cmake
ENV CMAKE_ARGS_C=-DCMAKE_PROJECT_INCLUDE=/src/enable_c.cmake
COPY CMakeLists.txt Config.cmake.in LICENSE README.md /src/spacetime/
COPY cmake /src/spacetime/cmake
COPY docs /src/spacetime/docs
COPY spacetime /src/spacetime/spacetime
RUN cmake -S /src/spacetime -B /src/spacetime-build -DBuildTests=OFF -DBuildExamples=OFF -DMarchNative="$MARCH_NATIVE" "$CMAKE_ARGS_C" \
    && cmake --build /src/spacetime-build --target install -j "$JOBS"
COPY papers /src/papers
RUN cd /src/papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots \
    && cmake -S runner -B runner/build -DCMAKE_BUILD_TYPE=Release "$CMAKE_ARGS_C" \
    && cmake --build runner/build -j "$JOBS"

FROM debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjsoncpp26 python3 python3-matplotlib python3-numpy python3-scipy \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home demo
COPY --from=build /usr/local/lib/ /usr/local/lib/
RUN ldconfig
COPY --from=build /src/papers/a-stochastic-framework-for-continuous-time-estimation-of-continuum-robots /opt/paper
COPY LICENSE /opt/paper/LICENSE
COPY docker /opt/docker
ENV PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
USER demo
WORKDIR /home/demo
CMD ["python3", "/opt/docker/demo.py"]

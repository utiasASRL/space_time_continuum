# The browser demo's WebAssembly module (see build.sh, which builds its dependencies first).
cmake_minimum_required(VERSION 3.20)
project(spacetime_web_demo CXX)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "Build this project with emcmake (see web/build.sh).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXECUTABLE_SUFFIX ".js")

find_package(GTSAM REQUIRED)
find_package(jsoncpp REQUIRED)

set(REPO "${CMAKE_CURRENT_SOURCE_DIR}/..")
file(GLOB_RECURSE ESTIMATOR_SOURCES "${REPO}/spacetime/estimator/*.cpp")
add_executable(spacetime_demo src/demo.cpp ${ESTIMATOR_SOURCES})
target_include_directories(spacetime_demo PRIVATE "${REPO}" "${REPO}/spacetime")
target_compile_definitions(spacetime_demo PRIVATE SPACETIME_ENABLE_DEBUG_LOG=0)
separate_arguments(WEB_FLAG_LIST UNIX_COMMAND "${WEB_FLAGS}")
target_compile_options(spacetime_demo PRIVATE ${WEB_FLAG_LIST})
target_link_libraries(spacetime_demo PRIVATE gtsam jsoncpp_static)
target_link_options(spacetime_demo PRIVATE
    ${WEB_FLAG_LIST}
    -lembind
    -sMODULARIZE=1
    -sEXPORT_NAME=createSpacetimeDemo
    -sENVIRONMENT=worker,node
    -sALLOW_MEMORY_GROWTH=1
    -sDYNAMIC_EXECUTION=0 # no eval or new Function: the artifact page runs under a CSP
    -sINITIAL_MEMORY=64MB
    -sSTACK_SIZE=4MB
    "--preload-file=${WEB_ASSETS}@/assets")

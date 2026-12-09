### Example programs: one executable per demo source (each has its own main()).
# The demos are written against the default visualizer backend.
if(NOT VisualizerBackend STREQUAL "default")
    message(FATAL_ERROR "The demos require VisualizerBackend=default (got '${VisualizerBackend}').")
endif()

function(add_demo target source)
    add_executable(${target} ${source})
    # build/examples/<demo> on every generator: $<1:...> stops multi-config generators (Visual
    # Studio, Xcode) from adding a per-config subfolder (python/tests/test_demo_regression.py looks here).
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY $<1:${CMAKE_CURRENT_BINARY_DIR}>)

    target_include_directories(${target} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
        PRIVATE
        ${gtsam_INCLUDE_DIRS}
    )

    target_link_libraries(${target}
        PRIVATE
        estimator
        interfaces
        Eigen3::Eigen
        JsonCpp::JsonCpp
        gtsam
        visualizer
    )
    # Where the shipped example files (meshes, the rviz config) are; a demo may take another on its command line.
    target_compile_definitions(${target} PRIVATE SPACETIME_EXAMPLE_ASSETS="${PROJECT_SOURCE_DIR}/assets/examples")
endfunction()

add_demo(robot_joining robot_joining.cpp)
add_demo(stewart_gough stewart_gough.cpp)
add_demo(robot_joining_parallel robot_joining_parallel.cpp)
add_demo(bucky_ball bucky_ball.cpp)

# The tutorials (docs/tutorials.md): one idea each, numbered in reading order.
foreach(n 1 2 3 4 5 6 8 9 10 11 12 13 14)
    add_demo(tutorial${n} tutorials/tutorial${n}.cpp)
endforeach()
if(InterfaceROS2) # the ROS2 tutorial
    add_demo(tutorial7 tutorials/tutorial7.cpp)
    target_link_libraries(tutorial7 PRIVATE rviz) # the snapshot publisher for RViz
endif()

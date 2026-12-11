#include <gtest/gtest.h>
#include <spacetime/interface/ros2/Interface.hpp>

// The ROS2 interface's tests share one rclcpp context for the whole run, started with the
// interface's own init (which a second call leaves running).
int main(int argc, char **argv)
{
    testing::InitGoogleTest(&argc, argv);
    Spacetime::Interface::Ros2::init(argc, argv);
    Spacetime::Interface::Ros2::init(); // a second call does nothing while ROS2 runs
    const int result = Spacetime::Interface::Ros2::ok() ? RUN_ALL_TESTS() : 1;
    Spacetime::Interface::Ros2::shutdown();
    return result;
}

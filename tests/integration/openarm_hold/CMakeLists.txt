# Builds the vendor OpenArm plugin and CAN library from source, with only the kernel's CAN
# socket replaced (fake_can_bus.cpp). Driven by tests/integration/test_openarm_holds_on_activate.py.
cmake_minimum_required(VERSION 3.22)
project(openarm_hold CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(OPENARM_ROS2 "" CACHE PATH "openarm_ros2 checkout")
set(OPENARM_CAN "" CACHE PATH "openarm_can checkout")

find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

file(GLOB_RECURSE CAN_SOURCES "${OPENARM_CAN}/src/*.cpp")
list(FILTER CAN_SOURCES EXCLUDE REGEX "can_socket\\.cpp$")

add_executable(openarm_hold
  fake_can_bus.cpp
  main.cpp
  "${OPENARM_ROS2}/openarm_hardware/src/openarm_simple_hardware.cpp"
  ${CAN_SOURCES})
target_include_directories(openarm_hold PRIVATE
  "${OPENARM_ROS2}/openarm_hardware/include" "${OPENARM_CAN}/include")
target_link_libraries(openarm_hold
  hardware_interface::hardware_interface pluginlib::pluginlib rclcpp::rclcpp
  rclcpp_lifecycle::rclcpp_lifecycle)

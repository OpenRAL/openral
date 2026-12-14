cmake_minimum_required(VERSION 3.8)
project(openral_nav2_bringup)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

# DockGoalChecker (issue #846): the goal checker a differential base docks with
# (nav2.launch._dock_differential). controller_server loads it by name through pluginlib.
# It subclasses nav2_controller's StoppedGoalChecker. A host without Nav2 (an arm-only cell)
# still builds this package, without the plugin; a differential-base bringup there fails when
# controller_server cannot load the class it names. It never falls back to another checker.
find_package(nav2_controller QUIET)
if(nav2_controller_FOUND)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  find_package(angles REQUIRED)
  find_package(geometry_msgs REQUIRED)
  find_package(nav2_core REQUIRED)
  find_package(nav2_util REQUIRED)
  find_package(pluginlib REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_lifecycle REQUIRED)
  find_package(tf2 REQUIRED)

  add_library(openral_nav2_dock_goal_checker SHARED src/dock_goal_checker.cpp)
  target_compile_options(openral_nav2_dock_goal_checker PRIVATE
    -Wall -Wextra -Wpedantic -Werror)
  target_include_directories(openral_nav2_dock_goal_checker PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  )
  ament_target_dependencies(openral_nav2_dock_goal_checker PUBLIC
    angles geometry_msgs nav2_controller nav2_core nav2_util pluginlib rclcpp rclcpp_lifecycle
    tf2)
  pluginlib_export_plugin_description_file(nav2_core dock_goal_checker_plugin.xml)
  install(TARGETS openral_nav2_dock_goal_checker LIBRARY DESTINATION lib)
  install(DIRECTORY include/ DESTINATION include)
else()
  message(STATUS "nav2_controller not found: DockGoalChecker is not built "
    "(a differential base cannot dock with this build)")
endif()

# Node modules install AS programs (not setuptools console_scripts) so they keep their own
# `#!/usr/bin/env python3` — same pattern as other node-bearing packages (cf. openral_perception_ros).
#
# These sources MUST be committed mode 100755: `just ros2-build` passes --symlink-install, which
# SYMLINKS them into lib/${PROJECT_NAME} rather than copying, and PROGRAMS' "+x on install" only
# applies to a copy. A 0644 source yields a 0644 libexec entry, `shutil.which()` inside launch_ros
# returns None, and launch abandons the whole launch description with "executable '…' not found on
# the libexec directory". Enforced by test/test_nav2_launch.py and tests/unit/test_ros_node_exec_bits.py.
install(PROGRAMS
  ${PROJECT_NAME}/payload_scan_filter_node.py
  ${PROJECT_NAME}/twist_to_action_relay_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_nav2_launch test/test_nav2_launch.py
    TIMEOUT 30
  )
  ament_add_pytest_test(test_payload_scan_filter test/test_payload_scan_filter.py
    TIMEOUT 60
  )
  if(nav2_controller_FOUND)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_dock_goal_checker test/test_dock_goal_checker.cpp)
    target_link_libraries(test_dock_goal_checker openral_nav2_dock_goal_checker)
    ament_target_dependencies(test_dock_goal_checker pluginlib)
  endif()
endif()

ament_package()

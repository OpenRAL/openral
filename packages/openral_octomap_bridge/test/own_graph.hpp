// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>

#include <rclcpp/rclcpp.hpp>

/// `rclcpp::init` for a test: its nodes find each other and nothing outside this process.
///
/// ctest runs in the shell of whoever started it, often one that a robot runs in. These tests
/// start real nodes under the names and topics of a deploy, so without this the peer test's grid
/// reached the robot's kernel, which then refuses to move. `range` LOCALHOST is for a test with two
/// domains, which then has to pick them itself.
inline void init_own_graph(const char* range = "OFF") {
  setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", range, 1);
  // Each of these reaches past the range.
  for (const char* name :
       {"ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER", "CYCLONEDDS_URI",
        "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE"}) {
    unsetenv(name);
  }
  rclcpp::init(0, nullptr);
}

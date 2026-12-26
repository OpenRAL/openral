// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdlib>
#include <string>

#include <rclcpp/rclcpp.hpp>

/// `rclcpp::init` for a test: its nodes find each other and nothing outside this process.
///
/// ctest runs in the shell of whoever started it, often one that a robot runs in. These tests
/// start real nodes under the names and topics of a deploy, so without this the peer test's grid
/// reached the robot's kernel, which then refuses to move. `range` LOCALHOST is for a test with two
/// domains, which then has to pick them itself. Every package has its own copy of this file, all
/// the same (tests/unit/test_runs_off_the_robots_graph.py).
inline void init_own_graph(const char* range = "OFF") {
  setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", range, 1);
  // Cleared as in the root conftest.py, which says why.
  for (const char* name :
       {"ROS_LOCALHOST_ONLY", "ROS_STATIC_PEERS", "ROS_DISCOVERY_SERVER", "CYCLONEDDS_URI",
        "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE",
        "FASTDDS_ENVIRONMENT_FILE", "ZENOH_SESSION_CONFIG_URI", "ZENOH_ROUTER_CONFIG_URI",
        "ZENOH_CONFIG_OVERRIDE", "ROS_SECURITY_ENABLE", "ROS_SECURITY_STRATEGY",
        "ROS_SECURITY_KEYSTORE", "ROS_SECURITY_ENCLAVE_OVERRIDE"}) {
    unsetenv(name);
  }
  // It knows no range; it is read when the first ROS call loads the middleware.
  const char* rmw = std::getenv("RMW_IMPLEMENTATION");
  if (rmw != nullptr && std::string(rmw) == "rmw_zenoh_cpp") {
    unsetenv("RMW_IMPLEMENTATION");
  }
  rclcpp::init(0, nullptr);
}

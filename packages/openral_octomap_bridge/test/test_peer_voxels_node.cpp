// SPDX-License-Identifier: Apache-2.0
// The peer producer, in-process: the REAL `PeerVoxels` node reading a peer's
// `/joint_states` and `/tf` on the peer's own ROS domain over real DDS, and
// publishing `/openral/peer_voxels` on this robot's.
//
// #848: a peer that stands still while its joint reports a velocity it does not
// have. Every grid the node publishes must hold the cells the peer was measured in,
// however old the sample is when the timer fires.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <gtest/gtest.h>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

#include <openral_msgs/msg/occupancy_voxels.hpp>
#include <rclcpp/rclcpp.hpp>

#include "own_graph.hpp"
#include "peer_voxels.hpp"

namespace bridge = openral_octomap_bridge;
using namespace std::chrono_literals;

namespace {

// The two graphs of this test, on this machine alone: OFF would also part the peer from the
// producer's reader of it. Two of the domains reserved for tests (50-99), by process, and
// neither the simulator's (77) nor the shell's, which may be a robot's.
struct Domains {
  std::size_t own;
  std::size_t peer;
};

Domains own_domains() {
  const char* env = std::getenv("ROS_DOMAIN_ID");
  // As ROS reads it: 0x33 and +51 are 51 too.
  const auto shell = std::strtoul(env != nullptr ? env : "", nullptr, 0);
  std::vector<std::size_t> free;
  for (std::size_t domain = 50; domain < 100; ++domain) {
    if (domain != 77 && domain != shell) {
      free.push_back(domain);
    }
  }
  const auto pid = static_cast<std::size_t>(getpid());
  return {free[pid % free.size()], free[(pid + 1) % free.size()]};
}

geometry_msgs::msg::TransformStamped identity(const std::string& child) {
  geometry_msgs::msg::TransformStamped tf;
  tf.header.frame_id = "world";
  tf.child_frame_id = child;
  tf.transform.rotation.w = 1.0;
  return tf;
}

bool occupied(const openral_msgs::msg::OccupancyVoxels& g, double x, double y, double z) {
  const auto i = [&](double v, double o) {
    return static_cast<std::int64_t>(std::floor((v - o) / g.resolution));
  };
  const std::int64_t ix = i(x, g.origin.x);
  const std::int64_t iy = i(y, g.origin.y);
  const std::int64_t iz = i(z, g.origin.z);
  if (ix < 0 || iy < 0 || iz < 0 || ix >= g.size_x || iy >= g.size_y || iz >= g.size_z) {
    return false;
  }
  return g.occupancy[static_cast<std::size_t>(ix + g.size_x * (iy + g.size_y * iz))] != 0;
}

}  // namespace

TEST(PeerVoxelsNode, APeerWithAPhantomJointVelocityStaysInEveryPublishedGrid) {
  const auto [own_domain, domain] = own_domains();
  setenv("ROS_DOMAIN_ID", std::to_string(own_domain).c_str(), 1);
  init_own_graph("LOCALHOST");

  // The peer's graph, on its own domain: a static base pose and joint states at 5 Hz, so
  // a sample is up to 0.2 s old when the producer's 20 Hz timer reads it. The joint
  // stands at 0 rad and reports 4.5 rad/s: extrapolated over 0.2 s that is 0.9 rad,
  // 0.43 m from where the sphere (0.5 m out on x) is.
  rclcpp::InitOptions init;
  init.set_domain_id(domain);
  init.auto_initialize_logging(false);
  auto peer_context = std::make_shared<rclcpp::Context>();
  peer_context->init(0, nullptr, init);
  rclcpp::NodeOptions peer_options;
  peer_options.context(peer_context);
  auto peer = std::make_shared<rclcpp::Node>("peer_voxels_test_peer", peer_options);
  tf2_ros::StaticTransformBroadcaster peer_tf(peer);
  peer_tf.sendTransform(identity("peer_base"));
  auto joints_pub = peer->create_publisher<sensor_msgs::msg::JointState>("/joint_states",
                                                                         rclcpp::SensorDataQoS());
  auto joints_timer = peer->create_wall_timer(200ms, [&] {
    sensor_msgs::msg::JointState msg;
    msg.header.stamp = peer->now();
    msg.name = {"j"};
    msg.position = {0.0};
    msg.velocity = {4.5};
    joints_pub->publish(msg);
  });
  rclcpp::ExecutorOptions peer_executor_options;
  peer_executor_options.context = peer_context;
  rclcpp::executors::SingleThreadedExecutor peer_executor(peer_executor_options);
  peer_executor.add_node(peer);
  std::thread peer_spin([&] { peer_executor.spin(); });

  // This robot's graph: its own static base pose, the producer, and the kernel's side
  // of `/openral/peer_voxels`.
  auto own = std::make_shared<rclcpp::Node>("peer_voxels_test_own");
  tf2_ros::StaticTransformBroadcaster own_tf(own);
  own_tf.sendTransform(identity("own_base"));
  int grids = 0;
  int holding_the_measured_pose = 0;
  auto sub = own->create_subscription<openral_msgs::msg::OccupancyVoxels>(
      "/openral/peer_voxels", rclcpp::QoS(rclcpp::KeepLast(1)).reliable(),
      [&](const openral_msgs::msg::OccupancyVoxels::SharedPtr msg) {
        ++grids;
        holding_the_measured_pose += occupied(*msg, 0.5, 0.0, 0.0) ? 1 : 0;
      });

  rclcpp::NodeOptions options;
  options.parameter_overrides({
      {"base_frame", "own_base"},
      {"world_frame", "world"},
      {"coverage_center_z", 0.0},
      {"coverage_radius_m", 1.0},
      {"resolution", 0.025},
      {"pad_m", 0.0},
      {"peer_names", std::vector<std::string>{"b"}},
      {"peer_domains", std::vector<std::int64_t>{static_cast<std::int64_t>(domain)}},
      {"peer_b.base_frame", "peer_base"},
      // One link turning about z, a 50 mm sphere 0.5 m out on x.
      {"peer_b.collision_n_links", 1},
      {"peer_b.collision_parent", std::vector<std::int64_t>{-1}},
      {"peer_b.collision_joint_kind", std::vector<std::int64_t>{1}},
      {"peer_b.collision_dof_index", std::vector<std::int64_t>{0}},
      {"peer_b.collision_origin_xyzrpy", std::vector<double>{0, 0, 0, 0, 0, 0}},
      {"peer_b.collision_axis", std::vector<double>{0, 0, 1}},
      {"peer_b.collision_link_names", std::vector<std::string>{"link"}},
      {"peer_b.collision_capsule_link", std::vector<std::int64_t>{0}},
      {"peer_b.collision_capsule_radius", std::vector<double>{0.05}},
      {"peer_b.collision_capsule_half_length", std::vector<double>{0.0}},
      {"peer_b.collision_capsule_origin_xyzrpy", std::vector<double>{0.5, 0, 0, 0, 0, 0}},
      {"peer_b.collision_joint_names", std::vector<std::string>{"j"}},
  });
  auto producer = std::make_shared<bridge::PeerVoxels>(options);

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(own);
  executor.add_node(producer);
  const auto deadline = std::chrono::steady_clock::now() + 20s;
  while (grids < 40 && std::chrono::steady_clock::now() < deadline) {
    executor.spin_some(20ms);
  }

  executor.remove_node(producer);
  producer.reset();
  peer_executor.cancel();
  peer_context->shutdown("test done");
  peer_spin.join();
  rclcpp::shutdown();

  RecordProperty("grids", grids);
  RecordProperty("grids_holding_the_measured_pose", holding_the_measured_pose);
  ASSERT_GE(grids, 40) << "the producer published too few grids to judge";
  EXPECT_EQ(holding_the_measured_pose, grids)
      << "a published grid left out the cells the peer was measured in";
}

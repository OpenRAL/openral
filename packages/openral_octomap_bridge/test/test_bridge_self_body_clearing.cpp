// SPDX-License-Identifier: Apache-2.0
// The world grid never holds the robot's own body (MoveIt's occupancy-map convention).
//
// The self-filter removes the robot's own returns, so octomap never ray-clears the
// robot's own volume: a cell marked beside the robot before the hand arrived (q5090
// two-robot aisle: ~15 cells within 5 cm of `openarm_left_ee_link1`, the base having
// turned in place at spawn) stayed for the whole skill and latched a false world
// collision. With `self_clear_enabled` the bridge drops every occupied cell the kernel's
// world-voxel check would stop the robot's collision primitives on (the cell cube within
// `self_clear_margin_m`, the kernel's margin), posed from the measured joint state — and
// clears nothing when it cannot pose the body. Nothing further out: a cell the kernel has not
// reached is world (#868, #869).
//
// These run the REAL node in-process against a real `octomap::OcTree`, real static TF
// and real DDS topics.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <gtest/gtest.h>
#include <octomap/OcTree.h>
#include <octomap_msgs/conversions.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <octomap_msgs/srv/bounding_box_query.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include <openral_msgs/msg/attached_collision_object.hpp>
#include <openral_msgs/msg/attached_collision_primitive.hpp>
#include <openral_msgs/msg/occupancy_voxels.hpp>
#include <openral_msgs/msg/world_state_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include "octomap_voxel_bridge.hpp"
#include "own_graph.hpp"

namespace bridge = openral_octomap_bridge;
using namespace std::chrono_literals;

namespace {

// Octree cell centres (0.05 m lattice, so 25 mm half cells). One capsule rides l1 (revolute
// about z at the base origin): at q = 0 its centre is cell A, its axis +z, radius 35 mm.
const octomap::point3d kA(0.225F, 0.025F, 0.525F);  // the capsule's centre: inside the body
// The capsule's surface reaches 10 mm into B's cube (centre 15 mm off the surface).
const octomap::point3d kB(0.225F, 0.075F, 0.525F);
// C's near face is 40 mm off the surface: the kernel trips on it only at a margin >= 40 mm.
const octomap::point3d kC(0.225F, 0.125F, 0.525F);
const octomap::point3d kD(-0.175F, -0.175F, 0.525F);  // a real obstacle far away
const octomap::point3d kE(-0.025F, 0.225F, 0.525F);   // the capsule's centre at q = pi/2
// F is diagonal to A: its nearest CORNER is 25*sqrt(2) = 35.36 mm from the axis, 0.36 mm off
// the surface, while its centre is 35.7 mm off it. A margin of 1 mm reaches the corner.
const octomap::point3d kF(0.275F, 0.075F, 0.525F);
constexpr double kHalfPi = 1.5707963267948966;

class BridgeSelfBodyClearing : public ::testing::Test {
protected:
  static void SetUpTestSuite() { init_own_graph(); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  void start(const std::vector<rclcpp::Parameter>& extra = {}) {
    const std::string suffix = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    octomap_topic_ = "/test_octomap_" + suffix;
    voxel_topic_ = "/test_world_voxels_" + suffix;
    world_state_topic_ = "/test_world_state_" + suffix;
    js_topic_ = "/test_joint_states_" + suffix;

    const std::vector<rclcpp::Parameter> overrides{
        {"base_frame", "base_link"},
        {"octomap_topic", octomap_topic_},
        {"output_topic", voxel_topic_},
        {"world_state_topic", world_state_topic_},
        {"coverage_radius_m", 0.4},
        {"publish_rate_hz", 20.0},
        {"self_clear_enabled", true},
        {"self_clear_margin_m", 0.0},
        {"joint_states_topic", js_topic_},
        // root (fixed) -> l1 (revolute about z), the self-filter's parameters.
        {"collision_n_links", std::int64_t{2}},
        {"collision_parent", std::vector<std::int64_t>{-1, 0}},
        {"collision_joint_kind", std::vector<std::int64_t>{0, 1}},
        {"collision_dof_index", std::vector<std::int64_t>{-1, 0}},
        {"collision_origin_xyzrpy", std::vector<double>(12, 0.0)},
        {"collision_axis", std::vector<double>{0, 0, 1, 0, 0, 1}},
        {"collision_link_names", std::vector<std::string>{"root", "l1"}},
        {"collision_joint_names", std::vector<std::string>{"j1"}},
        {"collision_capsule_link", std::vector<std::int64_t>{1}},
        {"collision_capsule_radius", std::vector<double>{0.035}},
        {"collision_capsule_half_length", std::vector<double>{0.02}},
        {"collision_capsule_origin_xyzrpy",
         std::vector<double>{kA.x(), kA.y(), kA.z(), 0.0, 0.0, 0.0}},
    };
    std::vector<rclcpp::Parameter> params(overrides);
    params.insert(params.end(), extra.begin(), extra.end());
    rclcpp::NodeOptions options;
    options.parameter_overrides(params);
    bridge_ = std::make_shared<bridge::OctomapVoxelBridge>(options);
    peer_ = std::make_shared<rclcpp::Node>("bridge_self_body_peer_" + suffix);

    tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(peer_);
    geometry_msgs::msg::TransformStamped base;
    base.header.stamp = peer_->now();
    base.header.frame_id = "map";
    base.child_frame_id = "base_link";
    base.transform.rotation.w = 1.0;
    // The hand frame a held payload is attached to, at cell A.
    geometry_msgs::msg::TransformStamped hand = base;
    hand.header.frame_id = "base_link";
    hand.child_frame_id = "l1_hand";
    hand.transform.translation.x = kA.x();
    hand.transform.translation.y = kA.y();
    hand.transform.translation.z = kA.z();
    tf_->sendTransform({base, hand});

    octomap_pub_ = peer_->create_publisher<octomap_msgs::msg::Octomap>(octomap_topic_,
                                                                       rclcpp::QoS(1).reliable());
    world_state_pub_ = peer_->create_publisher<openral_msgs::msg::WorldStateStamped>(
        world_state_topic_, rclcpp::QoS(1).reliable());
    js_pub_ = peer_->create_publisher<sensor_msgs::msg::JointState>(js_topic_, rclcpp::QoS(10));
    voxel_sub_ = peer_->create_subscription<openral_msgs::msg::OccupancyVoxels>(
        voxel_topic_, rclcpp::QoS(1).reliable(),
        [this](openral_msgs::msg::OccupancyVoxels::SharedPtr msg) {
          const std::lock_guard<std::mutex> lock(mutex_);
          last_ = *msg;
          ++grids_;
        });

    executor_.add_node(bridge_);
    executor_.add_node(peer_);
    spin_for(300ms);  // discovery
  }

  void TearDown() override {
    executor_.remove_node(peer_);
    executor_.remove_node(bridge_);
  }

  void spin_for(std::chrono::milliseconds d) {
    const auto end = std::chrono::steady_clock::now() + d;
    while (std::chrono::steady_clock::now() < end) {
      executor_.spin_some(10ms);
      std::this_thread::sleep_for(2ms);
    }
  }

  void send_octree() {
    octomap::OcTree tree(0.05);
    for (const auto& p : {kA, kB, kC, kD, kE, kF}) {
      tree.updateNode(p, true);
      tree.updateNode(p, true);
    }
    octomap_msgs::msg::Octomap msg;
    ASSERT_TRUE(octomap_msgs::binaryMapToMsg(tree, msg));
    msg.header.frame_id = "map";
    msg.header.stamp = peer_->now();
    octomap_pub_->publish(msg);
  }

  void send_world_state(bool holding, bool tracked_at_a = false) {
    openral_msgs::msg::WorldStateStamped state;
    state.header.stamp = peer_->now();
    if (tracked_at_a) {
      // A tracked object resting against the link at A (review of #796: a real object the
      // clear would erase). Its box is a keep-out, as for every other clear.
      state.tracked_objects_valid = true;
      state.tracked_objects.frame_id = "base_link";
      openral_msgs::msg::TrackedObject track;
      track.object_id = "trk:1";
      track.box.frame_id = "base_link";
      track.box.pose.position.x = kA.x();
      track.box.pose.position.y = kA.y();
      track.box.pose.position.z = kA.z();
      track.box.pose.orientation.w = 1.0;
      track.box.half_extents.x = track.box.half_extents.y = track.box.half_extents.z = 0.01;
      state.tracked_objects.objects.push_back(track);
    }
    if (holding) {
      // A 2 cm sphere held at the hand (geometry-only evidence: identity clearing
      // keeps it mapped, and the self-body clear must not take it either).
      openral_msgs::msg::AttachedCollisionObject object;
      object.object_id = "box";
      object.attach_link = "l1_hand";
      object.pose_in_link.orientation.w = 1.0;
      openral_msgs::msg::AttachedCollisionPrimitive sphere;
      sphere.shape_type = openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_SPHERE;
      sphere.shape_dimensions = {0.02};
      sphere.pose_in_object.orientation.w = 1.0;
      object.primitives.push_back(sphere);
      state.attached_objects.push_back(object);
      state.attachment_revision = 1;
    }
    world_state_pub_->publish(state);
  }

  void send_joint_state(double q, const rclcpp::Time& stamp) {
    sensor_msgs::msg::JointState js;
    js.header.stamp = stamp;
    js.name = {"j1"};
    js.position = {q};
    js_pub_->publish(js);
  }

  /// ~1 s of live octrees and world states, and (unless `q` is NaN) a 50 Hz joint-state
  /// stream stamped `joint_age` ago.
  void run(double q, bool holding = false, rclcpp::Duration joint_age = rclcpp::Duration(0, 0),
           bool tracked_at_a = false) {
    for (int i = 0; i < 6; ++i) {
      send_octree();
      send_world_state(holding, tracked_at_a);
      for (int k = 0; k < 8; ++k) {
        if (!std::isnan(q)) {
          send_joint_state(q, peer_->now() - joint_age);
        }
        spin_for(20ms);
      }
    }
    ASSERT_GT(grids_.load(), 0) << "no grid published";
  }

  /// Is the last grid's cell holding `p` (base frame == map here) occupied?
  bool occupied(const octomap::point3d& p) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto& g = last_;
    EXPECT_NEAR(g.orientation.w, 1.0, 1e-9);
    const auto ix = static_cast<long>(std::floor((p.x() - g.origin.x) / g.resolution));
    const auto iy = static_cast<long>(std::floor((p.y() - g.origin.y) / g.resolution));
    const auto iz = static_cast<long>(std::floor((p.z() - g.origin.z) / g.resolution));
    if (ix < 0 || iy < 0 || iz < 0 || ix >= g.size_x || iy >= g.size_y || iz >= g.size_z) {
      ADD_FAILURE() << "point outside the grid";
      return false;
    }
    return g.occupancy[static_cast<std::size_t>(ix + g.size_x * (iy + g.size_y * iz))] != 0;
  }

  std::string octomap_topic_;
  std::string voxel_topic_;
  std::string world_state_topic_;
  std::string js_topic_;
  std::shared_ptr<bridge::OctomapVoxelBridge> bridge_;
  std::shared_ptr<rclcpp::Node> peer_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> tf_;
  rclcpp::Publisher<octomap_msgs::msg::Octomap>::SharedPtr octomap_pub_;
  rclcpp::Publisher<openral_msgs::msg::WorldStateStamped>::SharedPtr world_state_pub_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr js_pub_;
  rclcpp::Subscription<openral_msgs::msg::OccupancyVoxels>::SharedPtr voxel_sub_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::mutex mutex_;
  openral_msgs::msg::OccupancyVoxels last_;
  std::atomic<int> grids_{0};
};

TEST_F(BridgeSelfBodyClearing, ACellTheBodyOverlapsIsClearedOneClearOfItIsKept) {
  start();
  run(0.0);
  EXPECT_FALSE(occupied(kA)) << "a cell inside a link primitive is the robot";
  EXPECT_FALSE(occupied(kB)) << "a cell the body reaches into is the robot";
  EXPECT_TRUE(occupied(kC)) << "40 mm clear of the body: world the kernel has not reached";
  EXPECT_TRUE(occupied(kF)) << "0.36 mm clear at its corner: still world at margin 0";
  EXPECT_TRUE(occupied(kD));
  EXPECT_TRUE(occupied(kE));
}

TEST_F(BridgeSelfBodyClearing, TheMarginIsMeasuredToTheCellCubeNotItsCentre) {
  // At a 1 mm margin the kernel stops on F by its corner (0.36 mm), though F's centre is
  // 35.7 mm off the surface: it is cleared. C's face is 40 mm off: kept.
  start({{"self_clear_margin_m", 0.001}});
  run(0.0);
  EXPECT_FALSE(occupied(kF)) << "a cell the kernel trips on by its corner is the robot";
  EXPECT_FALSE(occupied(kB));
  EXPECT_TRUE(occupied(kC));
}

TEST_F(BridgeSelfBodyClearing, ALinkTheKernelNeverChecksAgainstTheWorldClearsNothing) {
  start({{"self_clear_unchecked_links", std::vector<std::string>{"l1"}}});
  run(0.0);
  EXPECT_TRUE(occupied(kA)) << "a carrier link latches nothing, so it claims no cell";
  EXPECT_TRUE(occupied(kB));
}

TEST_F(BridgeSelfBodyClearing, AnUnknownUncheckedLinkClearsNothing) {
  start({{"self_clear_unchecked_links", std::vector<std::string>{"no_such_link"}}});
  run(0.0);
  EXPECT_TRUE(occupied(kA)) << "a model the bridge cannot match to the kernel's fails closed";
}

TEST_F(BridgeSelfBodyClearing, TheBodyIsPosedFromTheMeasuredJointState) {
  start();
  run(kHalfPi);
  EXPECT_FALSE(occupied(kE)) << "the capsule is at E with the joint at pi/2";
  EXPECT_TRUE(occupied(kA)) << "where the capsule is not, nothing is cleared";
  EXPECT_TRUE(occupied(kB));
  EXPECT_TRUE(occupied(kD));
}

TEST_F(BridgeSelfBodyClearing, NoJointStateClearsNothing) {
  start();
  run(std::nan(""));
  for (const auto& p : {kA, kB, kC, kD, kE}) {
    EXPECT_TRUE(occupied(p)) << "a body that cannot be posed claims no cell";
  }
}

TEST_F(BridgeSelfBodyClearing, AStaleJointStateClearsNothing) {
  start();
  run(0.0, false, rclcpp::Duration::from_seconds(0.5));  // the default bound is 0.1 s
  for (const auto& p : {kA, kB, kC, kD, kE}) {
    EXPECT_TRUE(occupied(p)) << "a body posed from a stale joint state claims no cell";
  }
}

TEST_F(BridgeSelfBodyClearing, AHeldPayloadsCellsAreNeverClearedAsTheBody) {
  start();
  run(0.0, true);
  EXPECT_TRUE(occupied(kA)) << "the payload's cell, inside the hand, stays";
  EXPECT_FALSE(occupied(kB)) << "the rest of the body is still cleared";
  EXPECT_TRUE(occupied(kC));
}

TEST_F(BridgeSelfBodyClearing, ATrackedObjectsCellsAreNeverClearedAsTheBody) {
  start();
  run(0.0, false, rclcpp::Duration(0, 0), true);
  // (Without the track, A is cleared: ACellTheBodyOverlapsIsClearedOneClearOfItIsKept.)
  EXPECT_TRUE(occupied(kA)) << "a tracked object's cell, inside the link, stays";
}

}  // namespace

TEST_F(BridgeSelfBodyClearing, DeclaredMapFrameGeometryTheBodyReachesIsNeverCleared) {
  // A map-fixed rack cell at B (the body reaches into it): declared geometry adds
  // occupancy and is never cleared, whichever frame it was declared in.
  const std::string path = ::testing::TempDir() + "map_static_points.txt";
  {
    std::ofstream out(path);
    out << kB.x() << " " << kB.y() << " " << kB.z() << "\n";
  }
  start({{"map_static_points_file", path}, {"map_static_frame", "map"}});
  run(0.0);
  EXPECT_FALSE(occupied(kA)) << "the body is still cleared";
  EXPECT_TRUE(occupied(kB)) << "the declared map-frame cell survives the self-body clear";
  std::remove(path.c_str());
}

// The declared geometry is placed at the base's map pose, so a map transform that stopped
// (a dead localiser) would leave the racks where the robot was. TF answers with it for its
// whole buffer (10 s), so the bridge itself bounds the age, both ways.
class BridgeMapStaticAge : public BridgeSelfBodyClearing {
protected:
  void start_racks(const std::vector<rclcpp::Parameter>& extra = {}) {
    path_ = ::testing::TempDir() + "map_static_age_points.txt";
    std::ofstream(path_) << kD.x() << " " << kD.y() << " " << kD.z() << "\n";
    std::vector<rclcpp::Parameter> params{{"map_static_points_file", path_},
                                          {"map_static_frame", "site_map"}};
    params.insert(params.end(), extra.begin(), extra.end());
    start(params);
    localiser_ = std::make_unique<tf2_ros::TransformBroadcaster>(peer_);
    // The octree stays in `map` (static on the base here); `site_map` is the localiser's.
  }
  void localise(rclcpp::Duration age) {
    geometry_msgs::msg::TransformStamped t;
    t.header.stamp = peer_->now() - age;
    t.header.frame_id = "map";
    t.child_frame_id = "site_map";
    t.transform.rotation.w = 1.0;
    localiser_->sendTransform(t);
  }
  /// Grids published in `d` of live octrees, localised at 20 Hz `age` ago (NaN: not at all).
  int grids_in(std::chrono::milliseconds d, double age_s) {
    const int before = grids_.load();
    const auto end = std::chrono::steady_clock::now() + d;
    while (std::chrono::steady_clock::now() < end) {
      send_octree();
      if (!std::isnan(age_s)) {
        localise(rclcpp::Duration::from_seconds(age_s));
      }
      spin_for(50ms);
    }
    return grids_.load() - before;
  }
  void TearDown() override {
    std::remove(path_.c_str());
    BridgeSelfBodyClearing::TearDown();
  }
  static constexpr double kNone = std::numeric_limits<double>::quiet_NaN();
  std::string path_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> localiser_;
};

TEST_F(BridgeMapStaticAge, AStoppedLocaliserStopsTheGridsUntilItIsBack) {
  start_racks();
  // 0.6 s old is a healthy slow localiser (slam_toolbox on a 1 Hz scan reads up to 0.5 s).
  EXPECT_GT(grids_in(1000ms, 0.6), 5);
  EXPECT_TRUE(occupied(kD));
  grids_in(700ms, kNone);  // past the 1 s bound
  EXPECT_EQ(grids_in(1000ms, kNone), 0) << "racks placed with a transform over 1 s old";
  EXPECT_GT(grids_in(1000ms, 0.0), 5) << "localised again: grids are back";
}

TEST_F(BridgeMapStaticAge, ATransformFromTheFuturePlacesNothing) {
  start_racks();
  EXPECT_EQ(grids_in(1000ms, -5.0), 0);
}

TEST_F(BridgeMapStaticAge, TheBoundIsAParameterWithACap) {
  start_racks({{"max_map_transform_age_s", 0.3}});
  EXPECT_EQ(grids_in(1000ms, 0.6), 0);
}

TEST_F(BridgeMapStaticAge, ABoundPastTheCapPublishesNothing) {
  start_racks({{"max_map_transform_age_s", 30.0}});
  EXPECT_EQ(grids_in(1000ms, 0.0), 0);
}

// ── Carrier strand clear (issue #844) ───────────────────────────────────────
// The carrier is l1 itself: a contents box at A (2 cm half extents) rides it. Turning the
// joint to pi/2 moves the box to E, so what was mapped at A is what the contents left.

namespace {

using BBox = octomap_msgs::srv::BoundingBoxQuery;

class BridgeCarrierStrand : public BridgeSelfBodyClearing {
protected:
  void start_strand(double history_s, bool serve) {
    start({{"carrier_contents_links", std::vector<std::string>{"l1"}},
           {"carrier_contents_boxes",
            std::vector<double>{kA.x(), kA.y(), kA.z(), 0, 0, 0, 0.02, 0.02, 0.02}},
           {"carrier_contents_above_m", std::vector<double>{0.0}},
           {"carrier_strand_clear_service", "/test_strand_clear_" + suffix()},
           {"carrier_strand_history_s", history_s}});
    if (serve) {
      this->serve();
    }
  }
  void serve() {
    server_ = peer_->create_service<BBox>(
        "/test_strand_clear_" + suffix(),
        [this](const std::shared_ptr<BBox::Request> req, std::shared_ptr<BBox::Response>) {
          const std::lock_guard<std::mutex> lock(mutex_);
          requests_.push_back(*req);
        });
    spin_for(300ms);
  }
  static std::string suffix() {
    return ::testing::UnitTest::GetInstance()->current_test_info()->name();
  }
  /// How many clear_bbox requests contain `p`.
  int requested(const octomap::point3d& p) {
    const std::lock_guard<std::mutex> lock(mutex_);
    int n = 0;
    for (const auto& r : requests_) {
      n += (p.x() >= r.min.x && p.x() <= r.max.x && p.y() >= r.min.y && p.y() <= r.max.y &&
            p.z() >= r.min.z && p.z() <= r.max.z)
               ? 1
               : 0;
    }
    return n;
  }
  rclcpp::Service<BBox>::SharedPtr server_;
  std::vector<BBox::Request> requests_;
};

}  // namespace

TEST_F(BridgeCarrierStrand, WhatTheContentsLeftIsClearedFromTheOctreeAndThisGrid) {
  start_strand(2.0, true);
  run(0.0);
  EXPECT_EQ(requested(kA), 0) << "parked: the contents are where they were";
  run(kHalfPi);
  EXPECT_GT(requested(kA), 0) << "the cell the contents left goes to clear_bbox";
  EXPECT_FALSE(occupied(kA)) << "and leaves this grid before the octree catches up";
  EXPECT_EQ(requested(kB), 0) << "past the old box: world";
  EXPECT_EQ(requested(kD), 0);
  EXPECT_TRUE(occupied(kB));
  EXPECT_TRUE(occupied(kD));
}

TEST_F(BridgeCarrierStrand, ATrackedObjectInTheOldBoxIsKept) {
  start_strand(2.0, true);
  run(0.0, false, rclcpp::Duration(0, 0), true);
  run(kHalfPi, false, rclcpp::Duration(0, 0), true);
  EXPECT_EQ(requested(kA), 0) << "a tracked object's cell is never cleared";
  EXPECT_TRUE(occupied(kA));
}

TEST_F(BridgeCarrierStrand, BoxesThatExpireBeforeAPassWaitForIt) {
  // History 0.3 s and no clear_bbox server for the first second after the turn: the old box
  // leaves the history unhandled and is kept until a pass can send it.
  start_strand(0.3, false);
  run(0.0);
  run(kHalfPi);
  EXPECT_FALSE(occupied(kA)) << "this grid is still cleared without the server";
  serve();
  run(kHalfPi);
  EXPECT_GT(requested(kA), 0) << "the expired box is sent once the server is up";
}

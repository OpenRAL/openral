// SPDX-License-Identifier: Apache-2.0
// OctoMap → OccupancyVoxels bridge node.
//
// The node class lives in this private header (not `include/`) so the gtests
// can run the real node in-process; `octomap_voxel_bridge_node.cpp` is its
// `main`.
//
// Subscribes an octomap_msgs/Octomap (the 3-D world map, typically in `map` /
// `odom`), deserializes it with octomap_msgs::msgToMap, looks up the transform
// from the robot base frame into the octree frame via tf2, rasterizes a bounded
// local volume around the robot into a dense base-frame occupancy grid, and
// publishes it on /openral/world_voxels for the C++ safety kernel's
// allocation-free capsule-vs-voxel check.
//
// This keeps the octomap dependency entirely out of the real-time safety kernel
// ("perception proposes, the kernel disposes").
//
// It also clears tracked attachments by identity. The bridge removes occupancy
// only for an unambiguous tracked-object binding with a usable tracker record;
// attachment geometry, support witnesses, and link transforms alone do not
// prove that nearby occupied cells belong to the payload.
//
// The timer re-rasterizes the LAST octree, so the grid follows the robot
// through TF and the payload clearing follows its live pose between octrees.
// That republish is bounded by `max_octree_age_s`: `octomap_server` publishes
// only when it inserts a cloud, so a dead camera is a silent octree, and a
// frozen map republished on time would never let the kernel's
// `world_voxel_deadline_ms` fire. Past the bound this node publishes nothing —
// not even a payload-cleared grid — and the kernel fails closed with
// `DROP_VOXEL_UNAVAILABLE` (hazard log Entry 033).
//
// With `self_clear_enabled`, the robot's own body is never world (MoveIt's
// occupancy-map convention): every published grid drops the occupied cells whose
// centre lies inside the robot's collision primitives ⊕ the self-filter's padding,
// posed from the latest measured joint state. The self-filter removes the robot's own
// returns, so octomap never ray-clears the robot's own volume: a cell marked there
// before the arm arrived (a base turning in place, a return the hand occludes) would
// otherwise stay forever and latch the kernel's world check against the arm itself.
// Fail closed: a missing or stale joint state, an unusable model, no fresh world
// state, or a held payload that cannot be placed clears nothing. A held payload's own
// cells are never cleared here (identity clearing owns them). Safety-relevant (it
// removes occupancy): Safety-WG review and a hazard-log row are owed.

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <deque>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <octomap/OcTree.h>
#include <octomap_msgs/conversions.h>
#include <octomap_msgs/msg/octomap.hpp>
#include <octomap_msgs/srv/bounding_box_query.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2/LinearMath/Transform.h>
#include <tf2/time.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <openral_msgs/msg/world_state_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include "openral_octomap_bridge/identity_clearing.hpp"
#include "openral_octomap_bridge/octree_freshness.hpp"
#include "openral_octomap_bridge/octree_to_grid.hpp"
#include "openral_octomap_bridge/payload_clearing.hpp"
#include "openral_octomap_bridge/peer_grid.hpp"
#include "openral_octomap_bridge/self_filter.hpp"
#include "self_model_params.hpp"

namespace openral_octomap_bridge {

/// Joint samples further apart than this do not pose one configuration (self-body clear).
inline constexpr double kSelfClearMaxSkewS = 0.05;

class OctomapVoxelBridge : public rclcpp::Node {
public:
  explicit OctomapVoxelBridge(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
      : rclcpp::Node("openral_octomap_voxel_bridge", options) {
    base_frame_ = this->declare_parameter<std::string>("base_frame", "base_link");
    // The grid's resolution is the OCTREE's — the two lattices are one now, so
    // there is nothing left to choose. This parameter is retained for launch
    // compatibility; `on_timer` warns if the map disagrees.
    resolution_ = this->declare_parameter<double>("resolution", 0.05);
    // The volume covered: a BALL, because the grid's axes are the map's and so
    // turn relative to `base_frame`. See GridSpec — a base-frame box would need
    // its rotated bounding box covered, costing up to 2x the cells at 45
    // degrees and making the cell count depend on the robot's heading.
    coverage_center_[0] = this->declare_parameter<double>("coverage_center_x", 0.0);
    coverage_center_[1] = this->declare_parameter<double>("coverage_center_y", 0.0);
    coverage_center_[2] = this->declare_parameter<double>("coverage_center_z", 0.5);
    // No default that publishes. The radius must cover wherever the kernel's
    // checked geometry can reach, which is a property of the ROBOT — this node
    // cannot derive it, and a guessed one is a grid that is silently blind
    // where the arm actually goes. Unset means publish nothing.
    coverage_radius_m_ = this->declare_parameter<double>("coverage_radius_m", 0.0);
    const auto octomap_topic =
        this->declare_parameter<std::string>("octomap_topic", "/octomap_binary");
    const auto output_topic =
        this->declare_parameter<std::string>("output_topic", "/openral/world_voxels");
    const double rate_hz = this->declare_parameter<double>("publish_rate_hz", 10.0);
    // How long the last octree may keep being republished after it arrived.
    // Must exceed octomap's normal inter-publish gap with margin (0.25-0.31 s on
    // the Thor ZED path at 3.2-4.0 Hz, ~0.45 s at 2.2 Hz; ~0.1-0.33 s in sim) and
    // not exceed the kernel's `world_voxel_deadline_ms`, which is what turns the
    // resulting silence into a fail-closed drop. `deploy_e2e.launch.py` sets it
    // equal to that deadline (1.0 s); worst case from the last cloud to the drop
    // is bound + deadline, 2.0 s (hazard log Entry 033). Receipt time, on this
    // node's clock: the clock the kernel times voxel freshness on, immune to a
    // sensor stamping on another clock domain.
    max_octree_age_s_ = this->declare_parameter<double>("max_octree_age_s", 1.0);

    // Identity-based attached-object clearing. On by default; geometric attachment
    // primitives without a validated tracked-object binding leave occupancy intact.
    // Declared static geometry (docs/reference/manipulation-workspace-contact.md
    // §3.1): base-frame surface points of the scene's fixtures, marked occupied in
    // every published grid whatever the camera has seen. Only adds occupancy.
    // Empty = off. A file that does not load is fatal: a deploy that declared its
    // walls must not run without them.
    static_points_file_ = this->declare_parameter<std::string>("static_points_file", "");
    if (!static_points_file_.empty()) {
      std::string error;
      if (!load_points_file(static_points_file_, static_points_, error)) {
        throw std::runtime_error("static_points_file: " + error);
      }
      RCLCPP_WARN(this->get_logger(),
                  "declared static geometry: %zu base-frame surface points from %s are marked "
                  "occupied in every published grid",
                  static_points_.size(), static_points_file_.c_str());
    }
    // The same, fixed in `map_static_frame` (the SLAM map) instead of the base: a mobile
    // robot's racks. Moved into the base frame through TF on every grid; no grid goes out
    // while that transform is unavailable, so declared racks are never silently missing.
    map_static_points_file_ = this->declare_parameter<std::string>("map_static_points_file", "");
    map_static_frame_ = this->declare_parameter<std::string>("map_static_frame", "map");
    // Read once here, so read-only: a runtime set would report a value the gate ignores.
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only = true;
    // How old the base's pose in the octree's frame (a mobile base's odometry) may be.
    max_odom_transform_age_s_ =
        this->declare_parameter<double>("max_odom_transform_age_s", 0.5, startup_only);
    // How old the localiser's transform may be when that geometry is placed.
    max_map_transform_age_s_ =
        this->declare_parameter<double>("max_map_transform_age_s", 1.0, startup_only);
    if (!map_static_points_file_.empty()) {
      std::string error;
      if (!load_points_file(map_static_points_file_, map_static_points_, error)) {
        throw std::runtime_error("map_static_points_file: " + error);
      }
      RCLCPP_WARN(this->get_logger(),
                  "declared static geometry: %zu %s-frame surface points from %s are marked "
                  "occupied in every published grid",
                  map_static_points_.size(), map_static_frame_.c_str(),
                  map_static_points_file_.c_str());
    }
    attached_clear_enabled_ = this->declare_parameter<bool>("attached_clear_enabled", true);
    attached_state_timeout_s_ = this->declare_parameter<double>("attached_state_timeout_s", 0.5);
    // Track-driven clearing (identity clear of a `tracked_object` binding, the released-box
    // window, the carry sweep / vacated box). Default OFF, fail closed: the launch turns it on
    // whenever the object tracker runs (`object_tracking: tracking` or `on`). In `off` no
    // track drives any clear, so a carried payload stays a mapped obstacle.
    tracked_clear_enabled_ =
        this->declare_parameter<bool>("tracked_clear_enabled", false, startup_only);
    // Optional octree clearing is used only by the identity-validated tracker path below.
    const auto sweep_service =
        this->declare_parameter<std::string>("payload_sweep_clear_service", "");
    sweep_period_s_ = this->declare_parameter<double>("payload_sweep_clear_period_s", 0.2);
    if (!sweep_service.empty()) {
      sweep_client_ = this->create_client<octomap_msgs::srv::BoundingBoxQuery>(sweep_service);
      RCLCPP_WARN(this->get_logger(), "tracked identity sweep clearing ON (every %.2f s) via %s",
                  sweep_period_s_, sweep_service.c_str());
    }
    // Release window (issue #418 F2): how long a just-RELEASED track's box may be cleared.
    // MUST equal the safety kernel's `tracked_release_timeout_s` (K5, default 3.0 s):
    // longer clears the object's cells after the kernel's window closed; shorter re-marks
    // them under the frozen payload while the hand is still exempt against it. Same
    // bound as the kernel's, (0, 10]; anything else refuses to start.
    released_clear_timeout_s_ =
        this->declare_parameter<double>("released_clear_timeout_s", kReleasedClearTimeoutS);
    if (!(released_clear_timeout_s_ > 0.0) ||
        !(released_clear_timeout_s_ <= kReleasedClearTimeoutMaxS)) {
      throw std::invalid_argument("released_clear_timeout_s must be in (0, 10]");
    }
    const auto world_state_topic =
        this->declare_parameter<std::string>("world_state_topic", "/openral/world_state_fast");
    // Manifest attach link -> the frame the live TF tree names that body
    // ("link=frame"; the scene's `vision_attachment.tf_frames`, the same strings
    // the HAL gets). Empty: every attach link is looked up by its own name.
    const auto tf_frame_entries = this->declare_parameter<std::vector<std::string>>(
        "attach_link_tf_frames", std::vector<std::string>{});
    std::string tf_frames_error;
    if (!parse_attach_link_tf_frames(tf_frame_entries, attach_link_tf_frames_, tf_frames_error)) {
      // Identity for every link: a renamed hand then fails its lookup and its
      // payload stays in the map — fail closed, never cleared through a misread.
      RCLCPP_ERROR(this->get_logger(),
                   "attach_link_tf_frames: %s — ignoring the whole mapping; a held payload whose "
                   "attach link is not itself a TF frame stays in the map",
                   tf_frames_error.c_str());
    }

    tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    // The robot's own body cleared from every grid (see the file comment). Read once.
    self_clear_enabled_ = this->declare_parameter<bool>("self_clear_enabled", false, startup_only);
    if (self_clear_enabled_) {
      setup_self_clear();
    }

    octomap_sub_ = this->create_subscription<octomap_msgs::msg::Octomap>(
        octomap_topic, rclcpp::QoS(1).reliable(),
        std::bind(&OctomapVoxelBridge::on_octomap, this, std::placeholders::_1));
    voxel_pub_ = this->create_publisher<openral_msgs::msg::OccupancyVoxels>(
        output_topic, rclcpp::QoS(1).reliable());
    if (attached_clear_enabled_ || self_clear_enabled_) {
      // Matches the kernel's own subscription to this topic (RELIABLE,
      // VOLATILE, KEEP_LAST=1 at 30 Hz), so bridge and kernel act on the same
      // attachment set.
      world_state_sub_ = this->create_subscription<openral_msgs::msg::WorldStateStamped>(
          world_state_topic, rclcpp::QoS(1).reliable(),
          [this](openral_msgs::msg::WorldStateStamped::SharedPtr msg) {
            world_state_ = std::move(msg);
          });
    }
    timer_ = this->create_wall_timer(std::chrono::duration<double>(1.0 / std::max(rate_hz, 1.0)),
                                     std::bind(&OctomapVoxelBridge::on_timer, this));

    if (!(coverage_radius_m_ > 0.0)) {
      RCLCPP_ERROR(this->get_logger(),
                   "coverage_radius_m is unset (%g): publishing NOTHING. Set it to cover the "
                   "robot's kernel-checked geometry — a smaller grid is one the safety kernel "
                   "is blind outside of.",
                   coverage_radius_m_);
    }
    if (!map_static_points_.empty() && !valid_max_map_transform_age(max_map_transform_age_s_)) {
      RCLCPP_ERROR(this->get_logger(),
                   "max_map_transform_age_s must be in (0, %g] (got %g): publishing NOTHING, "
                   "because the declared %s-frame geometry could be placed from a stopped "
                   "localiser",
                   kMaxMapTransformAgeS, max_map_transform_age_s_, map_static_frame_.c_str());
    }
    if (!valid_max_map_transform_age(max_odom_transform_age_s_)) {
      RCLCPP_ERROR(this->get_logger(),
                   "max_odom_transform_age_s must be in (0, %g] (got %g): publishing NOTHING "
                   "while the octree's frame moves against the base, because the map could be "
                   "placed from stopped odometry",
                   kMaxMapTransformAgeS, max_odom_transform_age_s_);
    }
    if (!valid_max_octree_age(max_octree_age_s_)) {
      RCLCPP_ERROR(this->get_logger(),
                   "max_octree_age_s must be in (0, %g] (got %g): publishing NOTHING — a "
                   "bound that cannot be applied, or one past the kernel's deadline cap, is a "
                   "map of unknown age.",
                   kMaxOctreeAgeS, max_octree_age_s_);
    }
    RCLCPP_INFO(this->get_logger(),
                "octomap→voxel bridge: %s → %s, base=%s, covering r=%g m @[%g %g %g], "
                "lattice=the octree's",
                octomap_topic.c_str(), output_topic.c_str(), base_frame_.c_str(),
                coverage_radius_m_, coverage_center_[0], coverage_center_[1], coverage_center_[2]);
  }

private:
  void on_octomap(const octomap_msgs::msg::Octomap::SharedPtr msg) {
    // octomap_msgs::msgToMap handles both binary and full encodings and returns
    // a heap-allocated AbstractOcTree the caller owns.
    octomap::AbstractOcTree* abstract = octomap_msgs::msgToMap(*msg);
    if (abstract == nullptr) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "failed to deserialize octomap message");
      return;
    }
    auto* octree = dynamic_cast<octomap::OcTree*>(abstract);
    if (octree == nullptr) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "octomap is not an OcTree (id=%s); only OcTree is supported",
                           msg->id.c_str());
      delete abstract;
      return;
    }
    octree_.reset(octree);  // takes ownership
    octomap_frame_ = msg->header.frame_id;
    octree_received_ = this->now();
    // `octomap_server` stamps the octree with the capture stamp of the cloud it
    // inserted; carried into every grid built from it as `source_stamp`, so the
    // kernel can budget the age of the WORLD the grid describes, which the
    // receipt-based liveness bound above cannot see.
    octree_stamp_ = rclcpp::Time(msg->header.stamp, this->get_clock()->get_clock_type());
  }

  /// Union every declared static point back into `grid` after a clear: the base-fixed
  /// geometry and this tick's map-fixed geometry (`map_static_in_base_`).
  void remark_static_points(openral_msgs::msg::OccupancyVoxels& grid) {
    mark_base_points(grid, static_points_);
    mark_base_points(grid, map_static_in_base_);
  }

  /// Is `tf_msg` within `max_age_s` of now, either way? TF keeps answering with the last
  /// transform a stopped source sent. False logs why, and the grid must not go out: the
  /// kernel's `world_voxel_deadline_ms` then drops chunks (DROP_VOXEL_UNAVAILABLE) until the
  /// source is back.
  bool transform_is_current(const geometry_msgs::msg::TransformStamped& tf_msg, double max_age_s,
                            const char* param) {
    // The stamp is the newest time every link of the chain has. Zero: every link is static
    // (a fixed base), which has no age.
    const rclcpp::Time stamp(tf_msg.header.stamp, this->get_clock()->get_clock_type());
    if (stamp.nanoseconds() == 0) {
      return true;
    }
    const double age_s = (this->now() - stamp).seconds();
    if (valid_max_map_transform_age(max_age_s) && within_age(age_s, max_age_s)) {
      return true;
    }
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                         "TF %s <- %s is %.3f s old (%s %g): publishing nothing until it is "
                         "current, so the kernel's world_voxel_deadline_ms fails closed "
                         "(DROP_VOXEL_UNAVAILABLE)",
                         tf_msg.header.frame_id.c_str(), tf_msg.child_frame_id.c_str(), age_s,
                         param, max_age_s);
    return false;
  }

  /// Mark the map-fixed declared geometry in `grid` at the base's current map pose.
  /// False (and the grid must not go out) while `map_static_frame` -> base is unavailable,
  /// or older (or newer) than `max_map_transform_age_s`: TF keeps answering with the last
  /// pose a stopped localiser sent, and a moving robot would carry the racks along with it.
  bool mark_map_static_points(openral_msgs::msg::OccupancyVoxels& grid) {
    geometry_msgs::msg::TransformStamped tf_msg;
    try {
      tf_msg = tf_buffer_->lookupTransform(base_frame_, map_static_frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "TF %s <- %s unavailable: %s; publishing nothing until the declared "
                           "%s-frame geometry can be placed",
                           base_frame_.c_str(), map_static_frame_.c_str(), ex.what(),
                           map_static_frame_.c_str());
      return false;
    }
    // Asked also when both frames are the same: on a moving base such a map drives along with it.
    if (!transform_is_current(tf_msg, max_map_transform_age_s_, "max_map_transform_age_s")) {
      return false;
    }
    tf2::Transform map_to_base;
    tf2::fromMsg(tf_msg.transform, map_to_base);
    // Only points within the grid's reach of its centre are moved: the centre in the map
    // frame, a squared-distance test per point (an aisle's racks are mostly far away).
    const tf2::Vector3 centre_base(coverage_center_[0], coverage_center_[1], coverage_center_[2]);
    const tf2::Vector3 centre_map = map_to_base.inverse() * centre_base;
    const double reach = coverage_radius_m_ * std::sqrt(3.0) + resolution_;
    const double reach2 = reach * reach;
    map_static_in_base_.clear();
    for (const auto& p : map_static_points_) {
      if ((p - centre_map).length2() <= reach2) {
        map_static_in_base_.push_back(map_to_base * p);
      }
    }
    const std::size_t added = mark_base_points(grid, map_static_in_base_);
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                         "declared %s-frame geometry added %zu cells the camera map lacked",
                         map_static_frame_.c_str(), added);
    return true;
  }

  void on_timer() {
    if (octree_ == nullptr || octomap_frame_.empty()) {
      return;
    }
    // Before anything else, so a stale octree reaches no grid — a
    // payload-cleared one included.
    const double octree_age_s = (this->now() - octree_received_).seconds();
    if (!octree_is_fresh(octree_age_s, max_octree_age_s_)) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "last octree is %.3f s old (max_octree_age_s %g): publishing nothing "
                           "until the next one, so the kernel's world_voxel_deadline_ms fails "
                           "closed (DROP_VOXEL_UNAVAILABLE) instead of trusting a frozen map",
                           octree_age_s, max_octree_age_s_);
      octree_stale_ = true;
      return;
    }
    if (octree_stale_) {
      RCLCPP_INFO(this->get_logger(), "fresh octree (%.3f s old): publishing again", octree_age_s);
      octree_stale_ = false;
    }
    geometry_msgs::msg::TransformStamped tf_msg;
    try {
      tf_msg = tf_buffer_->lookupTransform(octomap_frame_, base_frame_, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "TF %s <- %s unavailable: %s", octomap_frame_.c_str(),
                           base_frame_.c_str(), ex.what());
      return;
    }
    // A map kept in the base's own frame is moved by nothing, whatever that base rides on.
    if (octomap_frame_ != base_frame_ &&
        !transform_is_current(tf_msg, max_odom_transform_age_s_, "max_odom_transform_age_s")) {
      return;
    }
    tf2::Transform base_to_octomap;
    tf2::fromMsg(tf_msg.transform, base_to_octomap);

    if (!(coverage_radius_m_ > 0.0)) {
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                            "coverage_radius_m is unset: publishing nothing");
      return;
    }
    if (std::fabs(octree_->getResolution() - resolution_) > 1e-9) {
      // Not fatal — the grid takes the octree's lattice regardless. The
      // resolution parameter is retained for launch compatibility only.
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                           "octree resolution %g != `resolution` parameter %g; the grid uses the "
                           "octree's",
                           octree_->getResolution(), resolution_);
    }

    GridSpec spec;
    spec.center[0] = coverage_center_[0];
    spec.center[1] = coverage_center_[1];
    spec.center[2] = coverage_center_[2];
    spec.radius = coverage_radius_m_;

    auto grid = rasterize_octree_to_grid(*octree_, base_to_octomap, spec, base_frame_);
    if (grid.occupancy.empty()) {
      // The lattice could not be placed (an unusable radius, or a spec larger
      // than the rasterizer will allocate). Publishing the empty grid would be
      // worse than publishing nothing: a zero-cell grid reads downstream as a
      // world with no obstacles in it, while silence is what the kernel's
      // staleness watchdog exists to catch.
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                            "could not place a grid lattice for radius %g m at the octree's %g m "
                            "resolution: publishing nothing",
                            coverage_radius_m_, octree_->getResolution());
      return;
    }
    if (!static_points_.empty()) {
      // Declared geometry can add occupancy, never authorize removal.
      const std::size_t added = mark_base_points(grid, static_points_);
      RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                           "declared static geometry added %zu cells the camera map lacked", added);
    }
    if (!map_static_points_.empty() && !mark_map_static_points(grid)) {
      return;
    }
    clearing_complete_ = true;
    clear_by_identity(grid, base_to_octomap);
    clear_self_body(grid, base_to_octomap);
    const rclcpp::Time produced = this->now();
    grid.header.stamp = produced;
    grid.source_stamp = octree_stamp_;
    grid.attachment_revision = certified_attachment_revision();
    voxel_pub_->publish(grid);
    // The one number that says how far behind the world this grid is: capture
    // of the newest cloud in it to now. Throttled; the kernel carries the same
    // age on every check span as `safety.world_voxel_data_age_ms`.
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                         "world_voxels data age %.0f ms at publish (octree received %.0f ms ago)",
                         (produced - octree_stamp_).seconds() * 1e3, octree_age_s * 1e3);
  }

  /// Declare and build the self model (the self-filter's `collision_*` parameters,
  /// `self_model_params.hpp`) and subscribe the joint states that pose it. Any
  /// problem leaves `self_clear_ok_` false: every grid is then published uncleared.
  void setup_self_clear() {
    const DeclaredSelfModel declared = declare_self_model(*this);
    std::vector<std::size_t> base_dofs;
    for (const auto d : this->declare_parameter<std::vector<std::int64_t>>(
             "collision_base_dofs", std::vector<std::int64_t>{})) {
      base_dofs.push_back(static_cast<std::size_t>(d));
    }
    // Read once here: a later `ros2 param set` would report a value the node ignores.
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only = true;
    // The kernel's `world_voxel_margin_m`: a cell is cleared exactly when the kernel's
    // world-voxel check would stop the body on it (`clear_self_body_cells`).
    self_clear_margin_m_ =
        this->declare_parameter<double>("self_clear_margin_m", 0.0, startup_only);
    // The kernel's `collision_carrier_links`: never checked against the world, so a cell
    // beside one latches nothing and is not cleared.
    const auto unchecked_links = this->declare_parameter<std::vector<std::string>>(
        "self_clear_unchecked_links", std::vector<std::string>{}, startup_only);
    // How old the newest AND the oldest required joint sample may be (either way: a
    // future stamp is a disagreeing clock). The body is posed where it was measured,
    // never extrapolated.
    self_clear_max_age_s_ =
        this->declare_parameter<double>("self_clear_max_joint_state_age_s", 0.1, startup_only);
    const auto joint_states_topic =
        this->declare_parameter<std::string>("joint_states_topic", "/joint_states");
    const auto& names = declared.joint_names;
    std::string error;
    if (!build_self_model(declared.params, self_model_, error)) {
      RCLCPP_ERROR(this->get_logger(),
                   "self-body clear: no usable collision model (%s): clearing NOTHING",
                   error.c_str());
      return;
    }
    const bool base_dof_out_of_range = std::any_of(
        base_dofs.begin(), base_dofs.end(), [&](std::size_t d) { return d >= names.size(); });
    if (names.size() < self_model_.required_dof || base_dof_out_of_range ||
        !valid_self_filter_padding(self_clear_margin_m_) ||
        !(self_clear_max_age_s_ > 0.0 && self_clear_max_age_s_ <= 1.0)) {
      RCLCPP_ERROR(this->get_logger(),
                   "self-body clear: %zu collision_joint_names for %zu dofs, a base dof out of "
                   "range, self_clear_margin_m=%g outside [0, %g] or "
                   "self_clear_max_joint_state_age_s=%g outside (0, 1]: clearing NOTHING",
                   names.size(), self_model_.required_dof, self_clear_margin_m_,
                   kMaxSelfFilterPaddingM, self_clear_max_age_s_);
      return;
    }
    std::vector<std::uint8_t> unchecked_link(self_model_.link_names.size(), 0);
    for (const auto& name : unchecked_links) {
      const int link = self_model_.link_index(name);
      if (link < 0) {
        RCLCPP_ERROR(this->get_logger(),
                     "self-body clear: self_clear_unchecked_links names %s, which is not a "
                     "collision link: clearing NOTHING",
                     name.c_str());
        return;
      }
      unchecked_link[static_cast<std::size_t>(link)] = 1;
    }
    self_unchecked_.clear();
    for (const auto link : self_model_.primitive_link) {
      self_unchecked_.push_back(unchecked_link[static_cast<std::size_t>(link)]);
    }
    const auto is_base = [&](std::size_t d) {
      return std::find(base_dofs.begin(), base_dofs.end(), d) != base_dofs.end();
    };
    // As the self-filter: base dofs held at zero (never read), aliases never override.
    for (std::size_t d = 0; d < names.size(); ++d) {
      if (!is_base(d)) {
        self_dof_of_.emplace(names[d], static_cast<int>(d));
      }
    }
    for (std::size_t d = 0; d < declared.joint_aliases.size() && d < names.size(); ++d) {
      if (!is_base(d) && !declared.joint_aliases[d].empty()) {
        self_dof_of_.emplace(declared.joint_aliases[d], static_cast<int>(d));
      }
    }
    for (const int d : self_model_.dof_index) {
      const auto dof = static_cast<std::size_t>(d);
      if (d >= 0 && !is_base(dof) &&
          std::find(self_required_.begin(), self_required_.end(), dof) == self_required_.end()) {
        self_required_.push_back(dof);
      }
    }
    self_joints_ = std::make_unique<PeerJoints>(names.size());
    self_joint_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        joint_states_topic, rclcpp::SensorDataQoS().keep_last(10),
        [this](sensor_msgs::msg::JointState::SharedPtr msg) { on_self_joint_state(*msg); });
    self_clear_ok_ = true;
    setup_carrier_strand_clear();
    RCLCPP_WARN(
        this->get_logger(),
        "self-body clear ON: %zu primitives (%zu unchecked), cells the kernel trips on "
        "at margin %.3f m, posed from %s (age <= %.3f s); Safety-WG review + "
        "hazard-log row owed",
        self_model_.primitives.size(),
        static_cast<std::size_t>(std::count(self_unchecked_.begin(), self_unchecked_.end(), 1)),
        self_clear_margin_m_, joint_states_topic.c_str(), self_clear_max_age_s_);
  }

  void on_self_joint_state(const sensor_msgs::msg::JointState& msg) {
    if (msg.header.stamp.sec < 0) {
      return;  // not a time
    }
    // A zero stamp reads as never measured (PeerJoints): it poses nothing.
    const std::int64_t stamp_ns =
        rclcpp::Time(msg.header.stamp, this->get_clock()->get_clock_type()).nanoseconds();
    self_msg_dof_.assign(msg.name.size(), -1);
    for (std::size_t i = 0; i < msg.name.size(); ++i) {
      const auto it = self_dof_of_.find(msg.name[i]);
      if (it != self_dof_of_.end()) {
        self_msg_dof_[i] = it->second;
      }
    }
    self_joints_->update(self_msg_dof_, msg.position, {}, stamp_ns);
  }

  /// Clear the robot's own padded body from `grid` (file comment). Every failure clears
  /// nothing and says why, throttled; a clear logs its count and the running total.
  void clear_self_body(openral_msgs::msg::OccupancyVoxels& grid,
                       const tf2::Transform& base_to_octomap) {
    if (!self_clear_enabled_) {
      return;
    }
    const rclcpp::Time now = this->now();
    const auto state = world_state_;
    const auto age_s = [&](std::int64_t stamp_ns) {
      return static_cast<double>(now.nanoseconds() - stamp_ns) * 1e-9;
    };
    const char* why = nullptr;
    if (!self_clear_ok_) {
      why = "no usable self model";
    } else if (!self_joints_->complete(self_required_)) {
      why = "not every joint measured yet";
    } else if (!self_required_.empty() &&
               (!within_age(age_s(self_joints_->oldest_ns(self_required_)),
                            self_clear_max_age_s_) ||
                !within_age(age_s(self_joints_->newest_ns(self_required_)),
                            self_clear_max_age_s_))) {
      why = "joint state stale or from the future";
    } else if (!self_required_.empty() &&
               static_cast<double>(self_joints_->newest_ns(self_required_) -
                                   self_joints_->oldest_ns(self_required_)) *
                       1e-9 >
                   kSelfClearMaxSkewS) {
      // Joints sampled far apart pose distal links where the arm never was.
      why = "joint samples too far apart to pose one configuration";
    } else if (state == nullptr || !within_age((now - rclcpp::Time(state->header.stamp)).seconds(),
                                               attached_state_timeout_s_)) {
      why = "no fresh world state, so a held payload is unknown";
    }
    if (why == nullptr && state->tracked_objects_valid &&
        !tracked_set_usable(*state, base_frame_)) {
      why = "the tracked set is not in the grid's frame";
    }
    if (why == nullptr) {
      // Every tracked object's box is kept, as every other clear keeps them: a real object
      // resting against a link is never erased by it.
      self_keep_out_ = IdentityKeepOut{};
      self_keep_out_.floor_point = tf2::Vector3(0.0, 0.0, -1e9);  // no floor plane here
      if (state->tracked_objects_valid) {
        for (const auto& track : state->tracked_objects.objects) {
          PayloadPrimitive box;
          if (!track_box(track, box)) {
            why = "a tracked object's box cannot be placed";
            break;
          }
          self_keep_out_.boxes.push_back(box);
        }
      }
    }
    if (why == nullptr) {
      // The body's pose: the model's root is `base_frame` (the self-filter's convention, base
      // dofs at zero), the grid's own frame, so no transform between them. Computed first:
      // a held payload is posed from the same joint sample as the body (CodeRabbit on #796).
      const std::vector<double>& q = self_joints_->q();
      self_forward_kinematics(self_model_, q.data(), q.size(), self_link_world_);
      const rclcpp::Time sample(self_joints_->newest_ns(self_required_),
                                this->get_clock()->get_clock_type());
      self_keep_.clear();
      for (const auto& object : state->attached_objects) {
        tf2::Transform base_from_link;
        const int link = self_model_.link_index(object.attach_link);
        if (link >= 0) {
          base_from_link = self_link_world_[static_cast<std::size_t>(link)];
        } else {
          // Not a model link: its TF at the same joint sample, never a later one.
          const std::string& link_frame = tf_frame_for(attach_link_tf_frames_, object.attach_link);
          try {
            tf2::fromMsg(tf_buffer_->lookupTransform(base_frame_, link_frame, sample).transform,
                         base_from_link);
          } catch (const tf2::TransformException&) {
            why = "a held payload's attach link has no TF at the joint sample";
            break;
          }
        }
        if (!place_identity_pieces(object, base_from_link, self_pieces_)) {
          why = "a held payload's geometry cannot be placed";
          break;
        }
        self_keep_.insert(self_keep_.end(), self_pieces_.begin(), self_pieces_.end());
      }
    }
    if (why != nullptr) {
      ++self_clear_refused_;
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                           "self-body clear: %s: clearing nothing (self_body_refused_ticks=%lu)",
                           why, static_cast<unsigned long>(self_clear_refused_));
      return;
    }
    clear_stranded_contents(grid, base_to_octomap);
    self_body_.clear();
    self_hulls_.clear();
    place_self_primitives(self_model_, self_link_world_, tf2::Transform::getIdentity(), self_body_,
                          &self_hulls_);
    const std::size_t cleared =
        clear_self_body_cells(grid, self_body_, self_hulls_, self_unchecked_, self_clear_margin_m_,
                              self_keep_, self_keep_out_);
    if (cleared > 0) {
      // Declared static geometry is never cleared.
      remark_static_points(grid);
      self_cleared_total_ += cleared;
      RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "self-body clear: self_body_cells_cleared=%zu "
                           "self_body_cells_cleared_total=%lu",
                           cleared, static_cast<unsigned long>(self_cleared_total_));
    }
  }

  /// `carrier_contents_*` (the self-filter's): boxes, in a scene carrier link's frame, holding
  /// what it carries (#773). Parked, the self-filter maps the contents (the object tracker
  /// measures the cartons there); moving, it drops them. The cells mapped while parked stay
  /// where the carrier stood once the base turns or creeps, beside the robot and out of the
  /// cameras' view, where an arm then reaches (issue #844: every move home refused).
  /// `carrier_strand_clear_service` (octomap_server's `~/clear_bbox`) set: each new octree,
  /// the occupied cells the contents boxes held over the last `carrier_strand_history_s`
  /// that they no longer hold are cleared from the octree (`stranded_contents_cell`) and from
  /// the grid being published, never a held payload's, a tracked object's or declared static
  /// geometry; over the carrier's rim (`carrier_contents_above_m`), only an object the tracker
  /// placed in the carrier. Any carrier motion counts (the base, or a lift carrying it). A
  /// pass that cannot finish (service down, truncated, no octree in the window) keeps the old
  /// boxes until one does. Needs the self model.
  /// Sim only (scene carriers); removes occupancy: Safety-WG review + hazard-log row owed.
  void setup_carrier_strand_clear() {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only = true;
    const auto links = this->declare_parameter<std::vector<std::string>>(
        "carrier_contents_links", std::vector<std::string>{}, startup_only);
    const auto boxes = this->declare_parameter<std::vector<double>>(
        "carrier_contents_boxes", std::vector<double>{}, startup_only);
    const auto above = this->declare_parameter<std::vector<double>>(
        "carrier_contents_above_m", std::vector<double>{}, startup_only);
    const auto service =
        this->declare_parameter<std::string>("carrier_strand_clear_service", "", startup_only);
    strand_history_s_ =
        this->declare_parameter<double>("carrier_strand_history_s", 2.0, startup_only);
    if (links.empty() || service.empty()) {
      return;
    }
    if (boxes.size() != 9 * links.size() || above.size() != links.size() ||
        !(strand_history_s_ > 0.0) || !(strand_history_s_ <= 10.0)) {
      RCLCPP_ERROR(this->get_logger(),
                   "carrier strand clear: %zu links, %zu box values (9 each), %zu rim heights "
                   "(1 each), history %g s outside (0, 10]: clearing NOTHING",
                   links.size(), boxes.size(), above.size(), strand_history_s_);
      return;
    }
    using Wire = openral_msgs::msg::AttachedCollisionPrimitive;
    for (std::size_t i = 0; i < links.size(); ++i) {
      const int link = self_model_.link_index(links[i]);
      const double* b = &boxes[9 * i];
      if (link < 0 || !(b[6] > 0.0 && b[7] > 0.0 && b[8] > 0.0) ||
          !(above[i] >= 0.0 && above[i] <= 2.0 * b[8])) {
        RCLCPP_ERROR(this->get_logger(),
                     "carrier strand clear: %s is no model link, its box is empty or its rim "
                     "height is outside the box: clearing NOTHING",
                     links[i].c_str());
        strand_links_.clear();
        strand_prims_.clear();
        return;
      }
      ContentsBox prim;
      prim.above_m = above[i];
      prim.box.shape_type = Wire::SHAPE_BOX;
      tf2::Quaternion q;
      q.setRPY(b[3], b[4], b[5]);
      prim.box.pose = tf2::Transform(q, tf2::Vector3(b[0], b[1], b[2]));
      prim.box.half_extents = tf2::Vector3(b[6], b[7], b[8]);
      strand_links_.push_back(link);
      strand_prims_.push_back(prim);
    }
    strand_client_ = this->create_client<octomap_msgs::srv::BoundingBoxQuery>(service);
    RCLCPP_WARN(this->get_logger(),
                "carrier strand clear ON: %zu contents box(es), %.1f s history, via %s; "
                "Safety-WG review + hazard-log row owed",
                strand_prims_.size(), strand_history_s_, service.c_str());
  }

  /// Clear what the carrier contents left in the octree and in `grid`
  /// (`setup_carrier_strand_clear`). Called from `clear_self_body` with the body posed and the
  /// keeps built (a refused self clear clears nothing here either). Once per octree.
  void clear_stranded_contents(openral_msgs::msg::OccupancyVoxels& grid,
                               const tf2::Transform& base_to_octomap) {
    if (strand_prims_.empty() || strand_client_ == nullptr) {
      return;
    }
    StrandEntry entry;
    entry.ns = this->now().nanoseconds();
    for (std::size_t i = 0; i < strand_prims_.size(); ++i) {
      ContentsBox prim = strand_prims_[i];
      prim.box.pose = base_to_octomap *
                      self_link_world_[static_cast<std::size_t>(strand_links_[i])] * prim.box.pose;
      entry.boxes.push_back(prim);
    }
    // The tracked objects inside the carrier now (centre at or under a rim): its contents.
    for (const auto& track : self_keep_out_.boxes) {
      PayloadPrimitive t = track;
      t.pose = base_to_octomap * track.pose;
      const bool inside = std::any_of(entry.boxes.begin(), entry.boxes.end(), [&](const auto& b) {
        const tf2::Vector3 local = b.box.pose.inverse() * t.pose.getOrigin();
        return primitive_surface_distance(b.box, local) <= 0.0 &&
               local.z() <= b.box.half_extents.z() - b.above_m;
      });
      if (inside) {
        entry.carried.push_back(t);
      }
    }
    std::vector<PayloadPrimitive> now;
    for (const auto& b : entry.boxes) {
      now.push_back(b.box);
    }
    const double res = octree_->getResolution();
    // Moved at all: no point of the box within half a cell of where it is now.
    const auto moved = [&](const PayloadPrimitive& was, const PayloadPrimitive& is) {
      return (was.pose.getOrigin() - is.pose.getOrigin()).length() +
                 was.pose.getRotation().angleShortestPath(is.pose.getRotation()) *
                     primitive_bounding_radius(was) >
             0.5 * res;
    };
    const auto keep_pending = [&](const StrandEntry& e) {
      for (std::size_t i = 0; i < e.boxes.size(); ++i) {
        const bool known =
            std::any_of(strand_pending_.begin(), strand_pending_.end(),
                        [&](const ContentsBox& p) { return !moved(p.box, e.boxes[i].box); });
        if (moved(e.boxes[i].box, now[i]) && !known) {
          strand_pending_.push_back(e.boxes[i]);
        }
      }
      strand_pending_carried_.insert(strand_pending_carried_.end(), e.carried.begin(),
                                     e.carried.end());
    };
    const std::int64_t now_ns = entry.ns;
    strand_history_.push_back(std::move(entry));
    const auto horizon_ns = static_cast<std::int64_t>(strand_history_s_ * 1e9);
    while (!strand_history_.empty() && now_ns - strand_history_.front().ns > horizon_ns) {
      if (strand_history_.front().ns > strand_cleared_ns_) {
        keep_pending(strand_history_.front());  // expiring before a pass cleared it
      }
      strand_history_.pop_front();
    }
    if (strand_pending_.size() > kMaxStrandPending ||
        strand_pending_carried_.size() > kMaxStrandPending) {
      // ponytail: drops the oldest; a carrier that keeps moving with no octree for this long
      // has bigger problems, and the warning says what stays.
      RCLCPP_WARN(this->get_logger(),
                  "carrier strand clear: %zu boxes waiting for a pass: the oldest are dropped and "
                  "their cells may stay in the octree",
                  strand_pending_.size());
      const auto trim = [](auto& v) {
        if (v.size() > kMaxStrandPending) {
          v.erase(v.begin(), v.end() - static_cast<std::ptrdiff_t>(kMaxStrandPending));
        }
      };
      trim(strand_pending_);
      trim(strand_pending_carried_);
    }
    std::vector<ContentsBox> past = strand_pending_;
    std::vector<PayloadPrimitive> carried = strand_pending_carried_;
    for (const auto& e : strand_history_) {
      for (std::size_t i = 0; i < e.boxes.size(); ++i) {
        if (moved(e.boxes[i].box, now[i])) {
          past.push_back(e.boxes[i]);
        }
      }
      carried.insert(carried.end(), e.carried.begin(), e.carried.end());
    }
    const auto done = [&] {  // every cell the old boxes left is gone or asked to go
      strand_pending_.clear();
      strand_pending_carried_.clear();
      strand_cleared_ns_ = now_ns;
    };
    const bool new_octree = octree_stamp_.nanoseconds() != last_strand_octree_ns_;
    if (past.empty()) {
      if (new_octree) {
        last_strand_octree_ns_ = octree_stamp_.nanoseconds();
        done();
      }
      return;
    }
    std::vector<PayloadPrimitive> past_boxes;
    for (const auto& p : past) {
      past_boxes.push_back(p.box);
    }
    SweptBox window;
    for (const auto& b : payload_primitive_boxes(past_boxes, tf2::Transform::getIdentity())) {
      window.add(b.lo - tf2::Vector3(res, res, res));
      window.add(b.hi + tf2::Vector3(res, res, res));
    }
    const tf2::Transform octomap_to_base = base_to_octomap.inverse();
    const auto clear = [&](const tf2::Vector3& c) {
      if (!stranded_contents_cell(c, past, carried, now, res) || is_static_cell(c)) {
        return false;
      }
      const tf2::Vector3 in_base = octomap_to_base * c;
      return !identity_covers(self_keep_, in_base, 0.5 * res) &&
             !identity_keeps(self_keep_out_, in_base, res);
    };
    // This grid too: the octree's clear lands with the next octree.
    std::vector<PayloadPrimitive> past_in_base = past_boxes;
    for (auto& b : past_in_base) {
      b.pose = octomap_to_base * b.pose;
    }
    const std::size_t grid_cleared =
        clear_cells_within(grid, past_in_base, 0.5 * res,
                           [&](const tf2::Vector3& c) { return clear(base_to_octomap * c); });
    if (!new_octree) {
      return;  // every grid is cleared; the octree once (a clear in flight would be resent)
    }
    last_strand_octree_ns_ = octree_stamp_.nanoseconds();
    bool truncated = false;
    const auto boxes =
        octree_clear_boxes(*octree_, window, clear, kIdentityMaxClearBoxes, truncated);
    if (boxes.empty()) {
      done();
      return;
    }
    if (!strand_client_->service_is_ready()) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                           "carrier strand clear: %s not available; the stranded cells stay "
                           "until it is (cleared from this grid: %zu)",
                           strand_client_->get_service_name(), grid_cleared);
      return;
    }
    strand_client_->prune_requests_older_than(std::chrono::system_clock::now() -
                                              kSweepRequestTimeout);
    for (const auto& box : boxes) {
      auto req = std::make_shared<octomap_msgs::srv::BoundingBoxQuery::Request>();
      req->min.x = box.lo.x();
      req->min.y = box.lo.y();
      req->min.z = box.lo.z();
      req->max.x = box.hi.x();
      req->max.y = box.hi.y();
      req->max.z = box.hi.z();
      strand_client_->async_send_request(req);
    }
    if (!truncated) {
      done();
    } else {
      // Keep every old box until a pass covers them all.
      strand_pending_ = std::move(past);
      strand_pending_carried_ = std::move(carried);
    }
    strand_boxes_total_ += boxes.size();
    RCLCPP_INFO_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "carrier strand clear: %zu clear_bbox cell box(es) in %s, %zu grid cell(s) (total %lu)%s",
        boxes.size(), octomap_frame_.c_str(), grid_cleared,
        static_cast<unsigned long>(strand_boxes_total_),
        truncated ? "; TRUNCATED, the rest on the next octree" : "");
  }

  /// The attachment revision this grid certifies (`OccupancyVoxels.attachment_revision`):
  /// the revision of the fresh attachment state the identity-clearing pass processed,
  /// provided every bound identity it had to clear was handled (a missing TF or unusable
  /// tracker set withholds it: 0). This is a processing acknowledgement, not proof that every
  /// attached object's cells disappeared or that an asynchronous octree clear completed.
  /// Attachments without an unambiguous tracked-object binding remain obstacles and do not
  /// withhold it.
  std::uint64_t certified_attachment_revision() const {
    const auto state = world_state_;
    if (!attached_clear_enabled_ || state == nullptr || !clearing_complete_) {
      return 0;
    }
    const double age_s = (this->now() - rclcpp::Time(state->header.stamp)).seconds();
    return within_age(age_s, attached_state_timeout_s_) ? state->attachment_revision : 0;
  }

  struct IdentityCarry {
    std::vector<tf2::Transform> pending;  ///< octomap <- link, not yet cleared
    bool has_last{false};
    std::int64_t last_ns{0};
    tf2::Transform last{tf2::Transform::getIdentity()};
    double reach_m{0.0};  ///< furthest geometry point from the link origin
  };
  struct IdentityHome {
    std::uint32_t epoch{0};
    PayloadPrimitive box;  ///< last confirmed box, octomap frame
  };

  /// Clearing by identity (issue #418, `identity_clearing.hpp`). On the grid, each
  /// unambiguous tracker binding's cells at its live pose. On the octree (with
  /// `payload_sweep_clear_service` set), every pose since `t_attach` — backfilled from
  /// TF history, interpolated half a cell apart — and, once, the box a tracked object
  /// has left. Every failure (stale or unusable set, missing TF, geometry the bridge
  /// will not place) clears less, never more.
  void clear_by_identity(openral_msgs::msg::OccupancyVoxels& grid,
                         const tf2::Transform& base_to_octomap) {
    const auto state = world_state_;
    if (!attached_clear_enabled_ || state == nullptr) {
      return;
    }
    if (!tracked_clear_enabled_) {
      // Nothing is cleared, so nothing is pending: the revision is still acknowledged.
      identity_carries_.clear();
      identity_homes_.clear();
      identity_was_bound_.clear();
      release_clears_.clear();
      return;
    }
    const double age_s = (this->now() - rclcpp::Time(state->header.stamp)).seconds();
    if (!within_age(age_s, attached_state_timeout_s_) || !tracked_set_usable(*state, base_frame_)) {
      // Pending poses and remembered boxes dropped: less is cleared, and a box is never
      // vacated across a gap in which nobody watched it.
      for (const auto& object : state->attached_objects) {
        if (object.evidence_kind == kTrackedObjectEvidence) {
          clearing_complete_ = false;  // a tracker binding this tick could not clear
        }
      }
      identity_carries_.clear();
      identity_homes_.clear();
      identity_was_bound_.clear();
      release_clears_.clear();
      return;
    }
    const auto& set = state->tracked_objects;
    const rclcpp::Time now = this->now();
    const bool octree_work = sweep_client_ != nullptr && octree_ != nullptr;
    const bool flush = octree_work && (last_identity_flush_.nanoseconds() == 0 ||
                                       (now - last_identity_flush_).seconds() >= sweep_period_s_);
    if (octree_work) {
      static_keys_.clear();
      std::vector<tf2::Vector3> declared(static_points_);
      declared.insert(declared.end(), map_static_in_base_.begin(), map_static_in_base_.end());
      for (const auto& p : declared) {
        const tf2::Vector3 w = base_to_octomap * p;
        octomap::OcTreeKey key;
        if (octree_->coordToKeyChecked(octomap::point3d(static_cast<float>(w.x()),
                                                        static_cast<float>(w.y()),
                                                        static_cast<float>(w.z())),
                                       key)) {
          static_keys_.insert(key);
        }
      }
    }
    if (flush) {
      last_identity_flush_ = now;
    }
    // Before this tick's bindings replace the last tick's: a window opens on the tick a
    // track the bridge was clearing turns up RELEASED.
    const auto released =
        advance_release_clears(release_clears_, identity_was_bound_, *state, base_frame_,
                               now.nanoseconds(), released_clear_timeout_s_);
    IdentityKeys was_bound;
    std::map<std::pair<std::string, std::uint32_t>, IdentityCarry> carries;
    std::map<std::string, std::vector<PayloadPrimitive>> live;  // bound, octomap frame
    std::size_t grid_cleared = 0;
    for (const auto& object : state->attached_objects) {
      const char* why = "";
      const auto* track = identity_clearing_track(object, *state, base_frame_, &why);
      if (track == nullptr) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                             "identity clear: attachment %s evidence '%s' has no unique valid "
                             "tracked-object binding (reason=%s); occupancy stays mapped",
                             object.object_id.c_str(), object.evidence_kind.c_str(), why);
        continue;
      }
      const std::string& link_frame = tf_frame_for(attach_link_tf_frames_, object.attach_link);
      geometry_msgs::msg::TransformStamped tf_msg;
      try {
        tf_msg = tf_buffer_->lookupTransform(base_frame_, link_frame, tf2::TimePointZero);
      } catch (const tf2::TransformException& ex) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "identity clear: TF %s <- %s unavailable (%s): %s stays in the map",
                             base_frame_.c_str(), link_frame.c_str(), ex.what(),
                             object.object_id.c_str());
        clearing_complete_ = false;
        continue;
      }
      tf2::Transform base_from_link;
      tf2::fromMsg(tf_msg.transform, base_from_link);
      std::vector<IdentityPiece> pieces;
      IdentityKeepOut keep;
      if (!place_identity_pieces(object, base_from_link, pieces) ||
          !identity_keep_out(set, *track, tf2::Transform::getIdentity(), false, keep)) {
        RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                             "identity clear: %s carries geometry or a track set this bridge "
                             "cannot place: clearing nothing for it",
                             object.object_id.c_str());
        clearing_complete_ = false;
        continue;
      }
      grid_cleared += clear_identity_cells(grid, pieces, keep);
      was_bound.emplace(object.object_id, object.epoch);
      if (!octree_work) {
        continue;
      }
      const tf2::Transform octomap_from_link = base_to_octomap * base_from_link;
      for (const auto& piece : pieces) {
        PayloadPrimitive placed = piece.prim;
        placed.pose = base_to_octomap * placed.pose;
        live[object.object_id].push_back(placed);
      }
      const auto key = std::make_pair(object.object_id, object.epoch);
      const std::int64_t t_ns = rclcpp::Time(tf_msg.header.stamp).nanoseconds();
      auto found = identity_carries_.find(key);
      IdentityCarry carry;
      if (found != identity_carries_.end()) {
        carry = std::move(found->second);
      } else {
        carry = start_carry(object, link_frame, t_ns, grid.resolution);
      }
      add_carry_pose(carry, t_ns, octomap_from_link, grid.resolution);
      if (flush) {
        flush_carry(carry, object, *track, set, base_to_octomap, grid.resolution);
      }
      carries.emplace(key, std::move(carry));
    }
    identity_carries_ = std::move(carries);
    identity_was_bound_ = std::move(was_bound);
    for (const auto* track : released) {
      grid_cleared += clear_released_box(grid, *track, set, base_to_octomap, flush);
    }
    if (grid_cleared > 0) {
      // Declared static geometry is unioned AFTER the clear, so it is never cleared.
      remark_static_points(grid);
      RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                           "identity clear: %zu grid cell(s) of tracked bindings cleared",
                           grid_cleared);
    }
    if (octree_work) {
      vacate_left_boxes(set, base_to_octomap, live, grid.resolution);
    }
  }

  /// Release window (issue #418 F2): the RELEASED track's box ⊕ half a cell, on the grid
  /// every tick and (on a flush) in the octree, with the identity exclusions. While it is
  /// open the kernel's frozen payload (K5) stands in for the object; without this its
  /// own re-marked cells meet that payload and stop the robot. Returns grid cells cleared.
  std::size_t clear_released_box(openral_msgs::msg::OccupancyVoxels& grid,
                                 const openral_msgs::msg::TrackedObject& track,
                                 const openral_msgs::msg::TrackedObjectSet& set,
                                 const tf2::Transform& base_to_octomap, bool flush) {
    std::vector<IdentityPiece> pieces;
    IdentityKeepOut keep;
    if (!released_clear_pieces(set, track, tf2::Transform::getIdentity(), pieces, keep)) {
      return 0;
    }
    const std::size_t cleared = clear_identity_cells(grid, pieces, keep);
    RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                         "identity clear (released): %s epoch %u, %zu grid cell(s) of its "
                         "release box cleared",
                         track.object_id.c_str(), track.epoch, cleared);
    if (!flush || !released_clear_pieces(set, track, base_to_octomap, pieces, keep)) {
      return cleared;
    }
    const double res = grid.resolution;
    const PayloadPrimitive& box = pieces.front().prim;
    const double r = primitive_bounding_radius(box) + 0.5 * res;
    SweptBox window;
    window.add(box.pose.getOrigin() - tf2::Vector3(r, r, r));
    window.add(box.pose.getOrigin() + tf2::Vector3(r, r, r));
    send_identity_clears(track, "released", window, [&](const tf2::Vector3& c) {
      return identity_covers(pieces, c, 0.5 * res) && !identity_keeps(keep, c, res) &&
             !is_static_cell(c);
    });
    return cleared;
  }

  /// A new binding's carry: its reach about the link, and its poses from `t_attach`
  /// (the attachment's `stamp_ns` on first sight; at most `kIdentityBackfillMaxS`
  /// back) up to `now_ns` from TF history. A pose TF cannot give is skipped.
  IdentityCarry start_carry(const openral_msgs::msg::AttachedCollisionObject& object,
                            const std::string& link_frame, std::int64_t now_ns, double res) {
    IdentityCarry carry;
    std::vector<IdentityPiece> at_link;
    if (place_identity_pieces(object, tf2::Transform::getIdentity(), at_link)) {
      for (const auto& p : at_link) {
        carry.reach_m = std::max(carry.reach_m, p.prim.pose.getOrigin().length() +
                                                    primitive_bounding_radius(p.prim));
      }
    }
    if (object.stamp_ns <= 0 || object.stamp_ns >= now_ns) {
      return carry;
    }
    const auto max_ns = static_cast<std::int64_t>(kIdentityBackfillMaxS * 1e9);
    const auto step_ns = static_cast<std::int64_t>(kIdentityBackfillStepS * 1e9);
    for (std::int64_t t = std::max(object.stamp_ns, now_ns - max_ns); t < now_ns; t += step_ns) {
      try {
        const auto msg = tf_buffer_->lookupTransform(octomap_frame_, link_frame,
                                                     tf2::TimePoint(std::chrono::nanoseconds(t)));
        tf2::Transform pose;
        tf2::fromMsg(msg.transform, pose);
        add_carry_pose(carry, t, pose, res);
      } catch (const tf2::TransformException&) {
        continue;
      }
    }
    return carry;
  }

  /// Queue `pose` (octomap <- link at `t_ns`), interpolated from the last one when the
  /// two are at most `kIdentityMaxInterpGapS` apart.
  static void add_carry_pose(IdentityCarry& carry, std::int64_t t_ns, const tf2::Transform& pose,
                             double res) {
    if (carry.has_last && t_ns == carry.last_ns) {
      return;
    }
    const double gap_s = static_cast<double>(t_ns - carry.last_ns) * 1e-9;
    if (carry.has_last && gap_s > 0.0 && gap_s <= kIdentityMaxInterpGapS) {
      append_swept_poses(carry.pending, carry.last, pose, carry.reach_m, 0.5 * res);
    } else {
      carry.pending.push_back(pose);
    }
    carry.has_last = true;
    carry.last_ns = t_ns;
    carry.last = pose;
  }

  /// Clear from the octree every cell the bound geometry covers at a queued pose.
  void flush_carry(IdentityCarry& carry, const openral_msgs::msg::AttachedCollisionObject& object,
                   const openral_msgs::msg::TrackedObject& track,
                   const openral_msgs::msg::TrackedObjectSet& set,
                   const tf2::Transform& base_to_octomap, double res) {
    std::vector<std::vector<IdentityPiece>> poses;
    SweptBox window;
    for (const auto& pose : carry.pending) {
      std::vector<IdentityPiece> pieces;
      if (!place_identity_pieces(object, pose, pieces)) {
        continue;
      }
      for (const auto& p : pieces) {
        const double r = primitive_bounding_radius(p.prim) + 0.5 * res;
        window.add(p.prim.pose.getOrigin() - tf2::Vector3(r, r, r));
        window.add(p.prim.pose.getOrigin() + tf2::Vector3(r, r, r));
      }
      poses.push_back(std::move(pieces));
    }
    carry.pending.clear();
    IdentityKeepOut keep;
    if (poses.empty() || !identity_keep_out(set, track, base_to_octomap, false, keep)) {
      return;
    }
    send_identity_clears(track, "sweep", window, [&](const tf2::Vector3& c) {
      if (identity_keeps(keep, c, res) || is_static_cell(c)) {
        return false;
      }
      return std::any_of(poses.begin(), poses.end(),
                         [&](const auto& pieces) { return identity_covers(pieces, c, 0.5 * res); });
    });
  }

  /// Vacated cells: a track that has left its last confirmed box — free and confirmed
  /// clear of it, or bound and carried clear of it — gets that box's cells cleared
  /// once, as of now. A re-associated (`identity_inferred`) track vacates nothing.
  void vacate_left_boxes(const openral_msgs::msg::TrackedObjectSet& set,
                         const tf2::Transform& base_to_octomap,
                         const std::map<std::string, std::vector<PayloadPrimitive>>& live,
                         double res) {
    std::map<std::string, IdentityHome> homes;
    for (const auto& track : set.objects) {
      PayloadPrimitive box;
      if (!track_box(track, box)) {
        continue;
      }
      box.pose = base_to_octomap * box.pose;
      const auto home = identity_homes_.find(track.object_id);
      const bool known = home != identity_homes_.end() && home->second.epoch == track.epoch;
      if (track.status == "confirmed") {
        if (known && !track.identity_inferred && clear_of(home->second.box, {box}, res)) {
          vacate(set, track, home->second.box, base_to_octomap, true, res);
        }
        homes[track.object_id] = IdentityHome{track.epoch, box};
        continue;
      }
      if (!known) {
        continue;
      }
      const auto carried = live.find(track.object_id);
      if (track.status == "bound" && carried != live.end() &&
          clear_of(home->second.box, carried->second, res)) {
        vacate(set, track, home->second.box, base_to_octomap, false, res);
        continue;  // spent
      }
      homes.emplace(track.object_id, home->second);
    }
    identity_homes_ = std::move(homes);
  }

  /// Is every primitive more than a cell clear of `home`?
  static bool clear_of(const PayloadPrimitive& home, const std::vector<PayloadPrimitive>& prims,
                       double res) {
    const tf2::Transform local = home.pose.inverse();
    return std::all_of(prims.begin(), prims.end(), [&](const PayloadPrimitive& p) {
      return primitive_surface_distance(home, local * p.pose.getOrigin()) >
             primitive_bounding_radius(p) + res;
    });
  }

  void vacate(const openral_msgs::msg::TrackedObjectSet& set,
              const openral_msgs::msg::TrackedObject& track, const PayloadPrimitive& home,
              const tf2::Transform& base_to_octomap, bool keep_own_box, double res) {
    IdentityKeepOut keep;
    if (!identity_keep_out(set, track, base_to_octomap, keep_own_box, keep)) {
      return;
    }
    SweptBox window;
    add_payload_to_swept_box(window, {home}, tf2::Transform::getIdentity());
    const tf2::Transform local = home.pose.inverse();
    send_identity_clears(track, "vacated", window, [&](const tf2::Vector3& c) {
      return primitive_surface_distance(home, local * c) <= 0.0 && !identity_keeps(keep, c, res) &&
             !is_static_cell(c);
    });
  }

  bool is_static_cell(const tf2::Vector3& c) const {
    return static_keys_.count(octree_->coordToKey(octomap::point3d(
               static_cast<float>(c.x()), static_cast<float>(c.y()), static_cast<float>(c.z())))) !=
           0;
  }

  void send_identity_clears(const openral_msgs::msg::TrackedObject& track, const char* what,
                            const SweptBox& window,
                            const std::function<bool(const tf2::Vector3&)>& clear) {
    bool truncated = false;
    const auto boxes =
        octree_clear_boxes(*octree_, window, clear, kIdentityMaxClearBoxes, truncated);
    if (boxes.empty()) {
      return;
    }
    if (!sweep_client_->service_is_ready()) {
      RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                           "identity clear: %s not available; %s's cells stay in the octree",
                           sweep_client_->get_service_name(), track.object_id.c_str());
      return;
    }
    sweep_client_->prune_requests_older_than(std::chrono::system_clock::now() -
                                             kSweepRequestTimeout);
    for (const auto& box : boxes) {
      auto req = std::make_shared<octomap_msgs::srv::BoundingBoxQuery::Request>();
      req->min.x = box.lo.x();
      req->min.y = box.lo.y();
      req->min.z = box.lo.z();
      req->max.x = box.hi.x();
      req->max.y = box.hi.y();
      req->max.z = box.hi.z();
      sweep_client_->async_send_request(req);
    }
    RCLCPP_INFO(this->get_logger(),
                "identity clear (%s): %s epoch %u, %zu clear_bbox cell box(es) in %s%s", what,
                track.object_id.c_str(), track.epoch, boxes.size(), octomap_frame_.c_str(),
                truncated ? "; TRUNCATED, the rest stay in the octree" : "");
  }

  std::string base_frame_;
  std::string octomap_frame_;
  double resolution_{0.05};
  double coverage_center_[3]{0.0, 0.0, 0.5};
  double coverage_radius_m_{0.0};
  std::string static_points_file_;
  std::vector<tf2::Vector3> static_points_;
  std::string map_static_points_file_;
  std::string map_static_frame_;
  double max_map_transform_age_s_{1.0};
  double max_odom_transform_age_s_{0.5};
  std::vector<tf2::Vector3> map_static_points_;
  std::vector<tf2::Vector3> map_static_in_base_;  // reused buffer
  bool attached_clear_enabled_{true};
  bool tracked_clear_enabled_{false};
  double attached_state_timeout_s_{0.5};
  double max_octree_age_s_{1.0};
  rclcpp::Time octree_received_;
  rclcpp::Time octree_stamp_;
  bool octree_stale_{false};
  rclcpp::Client<octomap_msgs::srv::BoundingBoxQuery>::SharedPtr sweep_client_;
  // Carrier strand clear (issue #844, `setup_carrier_strand_clear`).
  struct StrandEntry {
    std::int64_t ns{0};
    std::vector<ContentsBox> boxes;         ///< octomap frame
    std::vector<PayloadPrimitive> carried;  ///< tracked objects inside the carrier, octomap frame
  };
  static constexpr std::size_t kMaxStrandPending = 256;
  std::vector<int> strand_links_;
  std::vector<ContentsBox> strand_prims_;  ///< in each carrier link's frame
  std::deque<StrandEntry> strand_history_;
  std::vector<ContentsBox> strand_pending_;  ///< expired or truncated, not yet cleared
  std::vector<PayloadPrimitive> strand_pending_carried_;
  std::int64_t strand_cleared_ns_{-1};  ///< entries up to here were covered by a pass
  double strand_history_s_{2.0};
  std::int64_t last_strand_octree_ns_{-1};
  std::uint64_t strand_boxes_total_{0};
  rclcpp::Client<octomap_msgs::srv::BoundingBoxQuery>::SharedPtr strand_client_;
  static constexpr std::chrono::seconds kSweepRequestTimeout{5};
  double sweep_period_s_{0.2};
  std::map<std::pair<std::string, std::uint32_t>, IdentityCarry> identity_carries_;
  std::map<std::string, IdentityHome> identity_homes_;
  IdentityKeys identity_was_bound_;  ///< bindings cleared by identity on the last tick
  ReleaseClears release_clears_;
  double released_clear_timeout_s_{kReleasedClearTimeoutS};
  octomap::KeySet static_keys_;
  rclcpp::Time last_identity_flush_{0, 0, RCL_ROS_TIME};
  AttachLinkTfFrames attach_link_tf_frames_;
  std::unordered_set<std::string> unmapped_links_warned_;  ///< one hint per link, not per tick

  std::unique_ptr<octomap::OcTree> octree_;
  openral_msgs::msg::WorldStateStamped::SharedPtr world_state_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Subscription<octomap_msgs::msg::Octomap>::SharedPtr octomap_sub_;
  rclcpp::Subscription<openral_msgs::msg::WorldStateStamped>::SharedPtr world_state_sub_;
  // Self-body clearing (setup_self_clear / clear_self_body). Scratch reused every tick.
  bool self_clear_enabled_{false};
  bool self_clear_ok_{false};
  double self_clear_margin_m_{0.0};
  std::vector<std::uint8_t> self_unchecked_;  ///< per model primitive: a carrier link's
  double self_clear_max_age_s_{0.1};
  SelfModel self_model_;
  std::unordered_map<std::string, int> self_dof_of_;
  std::vector<std::size_t> self_required_;
  std::unique_ptr<PeerJoints> self_joints_;
  std::vector<int> self_msg_dof_;
  std::vector<tf2::Transform> self_link_world_;
  std::vector<PayloadPrimitive> self_body_;
  std::vector<const SelfHull*> self_hulls_;
  std::vector<IdentityPiece> self_pieces_;
  std::vector<IdentityPiece> self_keep_;
  IdentityKeepOut self_keep_out_;  ///< every tracked object's box (self-body clear)
  std::uint64_t self_cleared_total_{0};
  std::uint64_t self_clear_refused_{0};
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr self_joint_sub_;

  /// False once any clearing step of the grid being built withheld what it owed.
  bool clearing_complete_{true};
  rclcpp::Publisher<openral_msgs::msg::OccupancyVoxels>::SharedPtr voxel_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace openral_octomap_bridge

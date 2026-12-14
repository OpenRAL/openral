// Copyright 2026 OpenRAL Contributors
// SPDX-License-Identifier: Apache-2.0
#ifndef OPENRAL_NAV2_BRINGUP__DOCK_GOAL_CHECKER_HPP_
#define OPENRAL_NAV2_BRINGUP__DOCK_GOAL_CHECKER_HPP_

#include <memory>
#include <optional>
#include <string>

#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav2_controller/plugins/stopped_goal_checker.hpp"
#include "rclcpp/clock.hpp"
#include "rclcpp/logger.hpp"
#include "rclcpp/time.hpp"

namespace openral_nav2_bringup {

/// Nav2's StoppedGoalChecker for a dock: the position latch survives a replan,
/// and the final approach has a time budget (issue #846).
///
/// Upstream (Jazzy 1.3) clears the "position reached" latch on every new path:
/// the controller server calls reset() from setPlannerPath, and
/// RotationShimController resets its own position checker in setPlan. Under the
/// navigate-to-pose tree's 1 Hz replan a base that reached the xy tolerance and
/// then moved a little past it (a differential base's in-place turn shifts
/// base_footprint) loses its in-place turn once a second and is handed back to
/// the path follower, which cannot strafe it in; the goal never ends.
///
/// This checker:
///  - keeps the latch through reset(). It is dropped only when the goal moves
///    more than `goal_changed_xy`, or the base is more than
///    `xy_goal_tolerance + latch_release_margin` from the goal;
///  - reports `xy_goal_tolerance + latch_release_margin` from getTolerances()
///    while latched. RotationShimController reads its position tolerance
///    there on every cycle, so its own checker, reset by the replan, latches
///    again at once and the in-place turn continues;
///  - throws nav2_core::FailedToMakeProgress when one FollowPath has not ended
///    `final_approach_budget` seconds (node clock) after the base first came
///    within `final_approach_radius` of the goal. The controller server stops
///    the base and fails the action with FAILED_TO_MAKE_PROGRESS, so the tree's
///    recovery runs instead of a goal that hangs.
///
/// Parameters, under the plugin's name (besides StoppedGoalChecker's):
///  - `latch_release_margin` (m, default 0.02)
///  - `goal_changed_xy` (m, default 0.01)
///  - `final_approach_radius` (m, default 0.10)
///  - `final_approach_budget` (s, default 20.0, must be > 0)
class DockGoalChecker : public nav2_controller::StoppedGoalChecker {
public:
  DockGoalChecker() = default;

  void initialize(const rclcpp_lifecycle::LifecycleNode::WeakPtr &parent,
                  const std::string &plugin_name,
                  const std::shared_ptr<nav2_costmap_2d::Costmap2DROS>
                      costmap_ros) override;

  /// Keeps the position latch: isGoalReached() decides, from its goal.
  void reset() override;

  /// @throws nav2_core::FailedToMakeProgress a final approach over its budget.
  bool isGoalReached(const geometry_msgs::msg::Pose &query_pose,
                     const geometry_msgs::msg::Pose &goal_pose,
                     const geometry_msgs::msg::Twist &velocity) override;

  bool getTolerances(geometry_msgs::msg::Pose &pose_tolerance,
                     geometry_msgs::msg::Twist &vel_tolerance) override;

protected:
  /// A pause this long (s) between two checks means a new FollowPath: the
  /// controller server checks at its control rate, and the settle tree waits
  /// 1 s between its FollowPaths.
  static constexpr double kNewActionGapS = 0.5;

  double latch_release_margin_{0.02};
  double goal_changed_xy_{0.01};
  double final_approach_radius_{0.10};
  double final_approach_budget_{20.0};

  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_{rclcpp::get_logger("DockGoalChecker")};
  std::optional<geometry_msgs::msg::Point> last_goal_;
  std::optional<rclcpp::Time> last_check_;
  std::optional<rclcpp::Time> approach_start_;
};

} // namespace openral_nav2_bringup

#endif // OPENRAL_NAV2_BRINGUP__DOCK_GOAL_CHECKER_HPP_

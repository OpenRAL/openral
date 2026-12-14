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

/// Nav2's StoppedGoalChecker for a dock: the position latch survives a replan, and the final
/// approach has a time budget (issue #846).
///
/// Upstream (Jazzy 1.3) clears the "position reached" latch on every new path: the controller
/// server calls reset() from setPlannerPath, and RotationShimController resets its own position
/// checker in setPlan. Under the navigate-to-pose tree's 1 Hz replan a base that reached the xy
/// tolerance and then moved a little past it (a differential base's in-place turn shifts
/// base_footprint) loses its in-place turn once a second and is handed back to the path
/// follower, which cannot strafe it in; the goal never ends.
///
/// This checker:
///  - keeps the latch through reset(). It is dropped when the base is more than
///    `xy_goal_tolerance + latch_release_margin` from the goal, when the goal moves more than
///    `goal_changed_xy` between two checks, or when no check ran for `latch_idle_expiry`
///    seconds (a later navigation to the same pose checks the position again);
///  - reports `xy_goal_tolerance + latch_release_margin` from getTolerances() while latched.
///    RotationShimController reads its position tolerance there on every cycle, so its own
///    checker, reset by the replan, latches again at once and the in-place turn continues;
///  - throws nav2_core::FailedToMakeProgress when the goal has not been reached
///    `final_approach_budget` seconds (node clock) after the base first came within
///    `final_approach_radius` of it. The controller server stops the base and fails the action
///    with FAILED_TO_MAKE_PROGRESS, so the tree's recovery runs instead of a goal that hangs.
///    The budget starts again for a FollowPath that starts (reset()) more than 0.5 s after the
///    last check, and for a goal moved more than `goal_changed_xy` or turned more than 0.1 rad.
///
/// The goal is given in the local costmap's frame (odom), so it steps when the localization
/// corrects map -> odom. `goal_changed_xy` is therefore the size of the xy tolerance, not of a
/// correction: the release distance is what bounds the latch.
///
/// Parameters, under the plugin's name (besides StoppedGoalChecker's):
///  - `latch_release_margin` (m, default 0.02)
///  - `latch_idle_expiry` (s, default 3.0)
///  - `goal_changed_xy` (m, default 0.03)
///  - `final_approach_radius` (m, default 0.10; at least the tolerance plus the margin)
///  - `final_approach_budget` (s, default 20.0, must be > 0)
class DockGoalChecker : public nav2_controller::StoppedGoalChecker {
public:
  DockGoalChecker() = default;

  /// @throws std::invalid_argument a budget, radius, margin or expiry that removes the bound.
  void initialize(const rclcpp_lifecycle::LifecycleNode::WeakPtr& parent,
                  const std::string& plugin_name,
                  const std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;

  /// Keeps the position latch: isGoalReached() decides, from its goal.
  void reset() override;

  /// @throws nav2_core::FailedToMakeProgress a final approach over its budget.
  bool isGoalReached(const geometry_msgs::msg::Pose& query_pose,
                     const geometry_msgs::msg::Pose& goal_pose,
                     const geometry_msgs::msg::Twist& velocity) override;

  bool getTolerances(geometry_msgs::msg::Pose& pose_tolerance,
                     geometry_msgs::msg::Twist& vel_tolerance) override;

protected:
  /// A reset() this long (s) after the last check is a new FollowPath, not a replan inside one:
  /// a replan's reset() comes within one control period of a check.
  static constexpr double kNewActionGapS = 0.5;
  /// A goal turned more than this (rad) between two checks is another goal, for the budget.
  static constexpr double kGoalChangedYawRad = 0.1;

  double latch_release_margin_{0.02};
  double latch_idle_expiry_{3.0};
  double goal_changed_xy_{0.03};
  double final_approach_radius_{0.10};
  double final_approach_budget_{20.0};

  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_{rclcpp::get_logger("DockGoalChecker")};
  bool reset_pending_{true};
  std::optional<geometry_msgs::msg::Pose> last_goal_;
  std::optional<rclcpp::Time> last_check_;
  std::optional<rclcpp::Time> approach_start_;
};

}  // namespace openral_nav2_bringup

#endif  // OPENRAL_NAV2_BRINGUP__DOCK_GOAL_CHECKER_HPP_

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
///  - succeeds only with the base inside `xy_goal_tolerance`, on the heading and stopped, as
///    upstream does. The latch never widens what is accepted;
///  - keeps the latch through reset(), so the turn to the goal heading is not interrupted. While
///    latched it reports `xy_goal_tolerance + latch_release_margin` from getTolerances():
///    RotationShimController reads its position tolerance there on every cycle, so its own
///    checker, reset by the replan, latches again at once and the in-place turn continues;
///  - releases the latch when the turn ends (on the heading, stopped) outside the tolerance, or
///    carries the base past the margin, so the path follower corrects the position. The latch is
///    then set again only within `xy_goal_tolerance` less 1.25 times how far the base moved while
///    latched (never under `min_latch_radius`), so the same turn ends inside the tolerance instead
///    of repeating. Unlatched, getTolerances() reports that radius, which is where the shim starts
///    its turn. The latch, and what was learned, are also dropped when the goal moves more than
///    `goal_changed_xy` between two checks or no check ran for `latch_idle_expiry` seconds (a
///    later navigation to the same pose starts afresh);
///  - throws nav2_core::FailedToMakeProgress when the goal has not been reached
///    `final_approach_budget` seconds (node clock) after the base first came within
///    `final_approach_radius` of it. The controller server stops the base and fails the action
///    with FAILED_TO_MAKE_PROGRESS, so the tree's recovery runs instead of a goal that hangs.
///    The budget starts again for a FollowPath that starts (reset()) more than 0.5 s after the
///    last check, and for a goal moved more than `goal_changed_xy` or turned more than 0.1 rad.
///
/// The goal is given in the local costmap's frame (odom), so it steps when the localization
/// corrects map -> odom. `goal_changed_xy` is therefore the size of the xy tolerance, not of a
/// correction.
///
/// Parameters, under the plugin's name (besides StoppedGoalChecker's):
///  - `latch_release_margin` (m, default 0.02)
///  - `latch_idle_expiry` (s, default 3.0)
///  - `min_latch_radius` (m, default 0.01; over 0, at most the tolerance)
///  - `goal_changed_xy` (m, default 0.03)
///  - `final_approach_radius` (m, default 0.10; at least the tolerance plus the margin)
///  - `final_approach_budget` (s, default 30.0, must be > 0)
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
  /// Drop the latch with the base at (dx, dy) from the goal, and set it closer next time.
  void release(double dx, double dy, const char* why);

  /// A reset() this long (s) after the last check is a new FollowPath, not a replan inside one:
  /// a replan's reset() comes within one control period of a check.
  static constexpr double kNewActionGapS = 0.5;
  /// The next turn is taken to move the base this many times what the last one did: a turn
  /// does not repeat exactly (1.2 cm, then 1.4 cm, live against a base with a pivot offset).
  static constexpr double kCarryMargin = 1.25;
  /// A goal turned more than this (rad) between two checks is another goal, for the budget.
  static constexpr double kGoalChangedYawRad = 0.1;

  double latch_release_margin_{0.02};
  double latch_idle_expiry_{3.0};
  double min_latch_radius_{0.01};
  double goal_changed_xy_{0.03};
  double final_approach_radius_{0.10};
  double final_approach_budget_{30.0};

  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_{rclcpp::get_logger("DockGoalChecker")};
  bool reset_pending_{true};
  /// The radius the latch is set at: the tolerance, less what a turn of this dock carried.
  double set_radius_{0.25};
  /// Where the base was, from the goal, when the latch was set, and the most it moved while
  /// latched in this dock.
  double latched_dx_{0.0};
  double latched_dy_{0.0};
  double carried_{0.0};
  std::optional<geometry_msgs::msg::Pose> last_goal_;
  std::optional<rclcpp::Time> last_check_;
  std::optional<rclcpp::Time> approach_start_;
};

}  // namespace openral_nav2_bringup

#endif  // OPENRAL_NAV2_BRINGUP__DOCK_GOAL_CHECKER_HPP_

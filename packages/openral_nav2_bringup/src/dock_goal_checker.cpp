// SPDX-License-Identifier: Apache-2.0
// See dock_goal_checker.hpp for what this changes in StoppedGoalChecker and why.

#include "openral_nav2_bringup/dock_goal_checker.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

#include "angles/angles.h"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"
#include "tf2/utils.h"

namespace openral_nav2_bringup {

void DockGoalChecker::initialize(const rclcpp_lifecycle::LifecycleNode::WeakPtr& parent,
                                 const std::string& plugin_name,
                                 const std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) {
  StoppedGoalChecker::initialize(parent, plugin_name, costmap_ros);
  auto node = parent.lock();
  clock_ = node->get_clock();
  logger_ = node->get_logger();

  const auto param = [&](const std::string& name, double& value) {
    nav2_util::declare_parameter_if_not_declared(node, plugin_name + "." + name,
                                                 rclcpp::ParameterValue(value));
    node->get_parameter(plugin_name + "." + name, value);
  };
  param("latch_release_margin", latch_release_margin_);
  param("latch_idle_expiry", latch_idle_expiry_);
  param("min_latch_radius", min_latch_radius_);
  param("goal_changed_xy", goal_changed_xy_);
  param("final_approach_radius", final_approach_radius_);
  param("final_approach_budget", final_approach_budget_);
  // A dock without a bound is the defect this plugin exists for: there is no "off". The budget
  // starts inside the radius, so a radius the latched base can sit outside of is one.
  if (!stateful_ || !(final_approach_budget_ > 0.0) || latch_release_margin_ < 0.0 ||
      !(latch_idle_expiry_ > 0.0) || goal_changed_xy_ < 0.0 || !(min_latch_radius_ > 0.0) ||
      min_latch_radius_ > xy_goal_tolerance_ ||
      final_approach_radius_ < xy_goal_tolerance_ + latch_release_margin_) {
    throw std::invalid_argument(
        plugin_name +
        ": needs stateful true, final_approach_budget > 0, latch_idle_expiry > 0, "
        "latch_release_margin >= 0, goal_changed_xy >= 0, 0 < min_latch_radius <= "
        "xy_goal_tolerance and final_approach_radius >= xy_goal_tolerance + latch_release_margin");
  }
  set_radius_ = xy_goal_tolerance_;
}

void DockGoalChecker::reset() {
  // Deliberately not StoppedGoalChecker::reset(): the controller server calls this on every
  // replanned path, and whether that is the same dock is only known in isGoalReached().
  reset_pending_ = true;
}

bool DockGoalChecker::isGoalReached(const geometry_msgs::msg::Pose& query_pose,
                                    const geometry_msgs::msg::Pose& goal_pose,
                                    const geometry_msgs::msg::Twist& velocity) {
  const rclcpp::Time now = clock_->now();
  const double dx = query_pose.position.x - goal_pose.position.x;
  const double dy = query_pose.position.y - goal_pose.position.y;
  const double dist = std::hypot(dx, dy);
  // No check yet, or a clock that went back (a sim reset): nothing carries over.
  const bool first = !last_check_ || !last_goal_ || now < *last_check_;
  const double idle_s = first ? 0.0 : (now - *last_check_).seconds();
  const bool goal_moved =
      first || std::hypot(goal_pose.position.x - last_goal_->position.x,
                          goal_pose.position.y - last_goal_->position.y) > goal_changed_xy_;
  const bool goal_turned =
      first || std::fabs(angles::shortest_angular_distance(tf2::getYaw(last_goal_->orientation),
                                                           tf2::getYaw(goal_pose.orientation))) >
                   kGoalChangedYawRad;
  const bool new_action = first || (reset_pending_ && idle_s > kNewActionGapS);
  reset_pending_ = false;
  last_goal_ = goal_pose;
  last_check_ = now;

  if (goal_moved || idle_s > latch_idle_expiry_) {
    // Another dock: nothing learned from the last one applies.
    check_xy_ = true;
    carried_ = 0.0;
  }
  set_radius_ = std::max(min_latch_radius_, xy_goal_tolerance_ - kCarryMargin * carried_);
  if (check_xy_) {
    if (dist <= set_radius_) {
      check_xy_ = false;
      latched_dx_ = dx;
      latched_dy_ = dy;
    }
  } else if (dist > xy_goal_tolerance_ + latch_release_margin_) {
    release(dx, dy, "carried past the release limit");
  }
  if (goal_moved || goal_turned || new_action) {
    approach_start_.reset();
  }
  if (!approach_start_ && dist <= final_approach_radius_) {
    approach_start_ = now;
  }

  // Latched, upstream skips the position and answers "on the heading, and stopped". Success is
  // that with the base inside the tolerance itself, never the latch's wider limit.
  if (!check_xy_ && StoppedGoalChecker::isGoalReached(query_pose, goal_pose, velocity)) {
    if (dist <= xy_goal_tolerance_) {
      const double took_s = approach_start_ ? (now - *approach_start_).seconds() : 0.0;
      if (took_s > 0.0) {
        RCLCPP_INFO(logger_, "dock: final approach took %.2f s (budget %.1f s)", took_s,
                    final_approach_budget_);
      }
      approach_start_.reset();
      return true;
    }
    release(dx, dy, "the turn ended outside the tolerance");
  }
  if (approach_start_ && (now - *approach_start_).seconds() > final_approach_budget_) {
    approach_start_.reset();
    check_xy_ = true;
    char why[200];
    std::snprintf(why, sizeof(why),
                  "dock final approach over budget: not stopped on the goal %.1f s after coming "
                  "within %.2f m of it (now %.3f m away)",
                  final_approach_budget_, final_approach_radius_, dist);
    throw nav2_core::FailedToMakeProgress(why);
  }
  return false;
}

void DockGoalChecker::release(double dx, double dy, const char* why) {
  // How far the base moved, relative to the goal, since the latch was set. A latch set that much
  // (and kCarryMargin) inside the tolerance keeps the next turn inside it (triangle
  // inequality), so one correction is enough instead of the same turn repeating.
  carried_ = std::max(carried_, std::hypot(dx - latched_dx_, dy - latched_dy_));
  check_xy_ = true;
  set_radius_ = std::max(min_latch_radius_, xy_goal_tolerance_ - kCarryMargin * carried_);
  RCLCPP_INFO(logger_,
              "dock: position latch released, %s: base %.3f m from the goal (tolerance %.3f m), "
              "moved %.3f m since it was set; it is set again within %.3f m",
              why, std::hypot(dx, dy), xy_goal_tolerance_, carried_, set_radius_);
}

bool DockGoalChecker::getTolerances(geometry_msgs::msg::Pose& pose_tolerance,
                                    geometry_msgs::msg::Twist& vel_tolerance) {
  const bool ok = StoppedGoalChecker::getTolerances(pose_tolerance, vel_tolerance);
  // RotationShimController starts and keeps its turn to the goal heading by this tolerance, read
  // on every cycle: while latched, the limit its own checker (reset by each replan) must latch
  // again at; otherwise the radius this checker sets its latch at.
  const double xy = check_xy_ ? set_radius_ : xy_goal_tolerance_ + latch_release_margin_;
  pose_tolerance.position.x = xy;
  pose_tolerance.position.y = xy;
  return ok;
}

}  // namespace openral_nav2_bringup

PLUGINLIB_EXPORT_CLASS(openral_nav2_bringup::DockGoalChecker, nav2_core::GoalChecker)

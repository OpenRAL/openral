// SPDX-License-Identifier: Apache-2.0
// See dock_goal_checker.hpp for what this changes in StoppedGoalChecker and
// why.

#include "openral_nav2_bringup/dock_goal_checker.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

#include "nav2_core/controller_exceptions.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace openral_nav2_bringup {

void DockGoalChecker::initialize(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr &parent,
    const std::string &plugin_name,
    const std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) {
  StoppedGoalChecker::initialize(parent, plugin_name, costmap_ros);
  auto node = parent.lock();
  clock_ = node->get_clock();
  logger_ = node->get_logger();

  const auto param = [&](const std::string &name, double &value) {
    nav2_util::declare_parameter_if_not_declared(node, plugin_name + "." + name,
                                                 rclcpp::ParameterValue(value));
    node->get_parameter(plugin_name + "." + name, value);
  };
  param("latch_release_margin", latch_release_margin_);
  param("goal_changed_xy", goal_changed_xy_);
  param("final_approach_radius", final_approach_radius_);
  param("final_approach_budget", final_approach_budget_);
  // A dock without a bound is the defect this plugin exists for: there is no
  // "off".
  if (!(final_approach_budget_ > 0.0) || !(final_approach_radius_ > 0.0) ||
      latch_release_margin_ < 0.0 || goal_changed_xy_ < 0.0) {
    throw std::invalid_argument(
        plugin_name +
        ": final_approach_budget and final_approach_radius must be > 0, "
        "latch_release_margin and goal_changed_xy >= 0");
  }
}

void DockGoalChecker::reset() {
  // Deliberately not StoppedGoalChecker::reset(): the controller server calls
  // this on every replanned path, and the goal it carries is only known in
  // isGoalReached().
}

bool DockGoalChecker::isGoalReached(const geometry_msgs::msg::Pose &query_pose,
                                    const geometry_msgs::msg::Pose &goal_pose,
                                    const geometry_msgs::msg::Twist &velocity) {
  const rclcpp::Time now = clock_->now();
  const double dist = std::hypot(query_pose.position.x - goal_pose.position.x,
                                 query_pose.position.y - goal_pose.position.y);
  const bool goal_changed =
      !last_goal_ ||
      std::hypot(goal_pose.position.x - last_goal_->x,
                 goal_pose.position.y - last_goal_->y) > goal_changed_xy_;
  // A pause between checks, or a clock that went back (sim reset), is another
  // FollowPath.
  const bool new_action = !last_check_ || now < *last_check_ ||
                          (now - *last_check_).seconds() > kNewActionGapS;
  last_goal_ = goal_pose.position;
  last_check_ = now;

  if (goal_changed) {
    check_xy_ = true;
  } else if (!check_xy_ && dist > xy_goal_tolerance_ + latch_release_margin_) {
    RCLCPP_INFO(logger_,
                "dock: position latch released, base %.3f m from the goal "
                "(limit %.3f m)",
                dist, xy_goal_tolerance_ + latch_release_margin_);
    check_xy_ = true;
  }
  if (goal_changed || new_action) {
    approach_start_.reset();
  }
  if (!approach_start_ && dist <= final_approach_radius_) {
    approach_start_ = now;
  }

  if (StoppedGoalChecker::isGoalReached(query_pose, goal_pose, velocity)) {
    if (approach_start_) {
      RCLCPP_INFO(logger_, "dock: final approach took %.2f s (budget %.1f s)",
                  (now - *approach_start_).seconds(), final_approach_budget_);
    }
    approach_start_.reset();
    return true;
  }
  if (approach_start_ &&
      (now - *approach_start_).seconds() > final_approach_budget_) {
    approach_start_.reset();
    check_xy_ = true;
    char why[200];
    std::snprintf(why, sizeof(why),
                  "dock final approach over budget: not stopped on the goal "
                  "%.1f s after coming within "
                  "%.2f m of it (now %.3f m away)",
                  final_approach_budget_, final_approach_radius_, dist);
    throw nav2_core::FailedToMakeProgress(why);
  }
  return false;
}

bool DockGoalChecker::getTolerances(geometry_msgs::msg::Pose &pose_tolerance,
                                    geometry_msgs::msg::Twist &vel_tolerance) {
  const bool ok =
      StoppedGoalChecker::getTolerances(pose_tolerance, vel_tolerance);
  if (stateful_ && !check_xy_) {
    // Latched: what RotationShimController's own position checker must re-latch
    // at.
    pose_tolerance.position.x += latch_release_margin_;
    pose_tolerance.position.y += latch_release_margin_;
  }
  return ok;
}

} // namespace openral_nav2_bringup

PLUGINLIB_EXPORT_CLASS(openral_nav2_bringup::DockGoalChecker,
                       nav2_core::GoalChecker)

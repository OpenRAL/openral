// SPDX-License-Identifier: Apache-2.0
// DockGoalChecker (issue #846) on a real lifecycle node, loaded through
// pluginlib, next to upstream's StoppedGoalChecker for the behaviour it
// changes.

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_core/goal_checker.hpp"
#include "pluginlib/class_loader.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "gtest/gtest.h"

namespace {

// nav2.launch._dock_differential's values.
constexpr double kXyTol = 0.03;
constexpr double kYawTol = 0.0087;
constexpr double kMargin = 0.02;
constexpr double kBudgetS = 0.3; // short, so the test runs on the wall clock

geometry_msgs::msg::Pose pose(double x, double y, double yaw = 0.0) {
  geometry_msgs::msg::Pose p;
  p.position.x = x;
  p.position.y = y;
  p.orientation.z = std::sin(yaw / 2.0);
  p.orientation.w = std::cos(yaw / 2.0);
  return p;
}

class DockGoalCheckerTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  std::shared_ptr<nav2_core::GoalChecker> make(const std::string &type) {
    static int count = 0;
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        {"dock.xy_goal_tolerance", kXyTol},
        {"dock.yaw_goal_tolerance", kYawTol},
        {"dock.trans_stopped_velocity", 0.01},
        {"dock.rot_stopped_velocity", 0.02},
        {"dock.latch_release_margin", kMargin},
        {"dock.final_approach_budget", kBudgetS},
    });
    node_ = std::make_shared<rclcpp_lifecycle::LifecycleNode>(
        "dock_goal_checker_test_" + std::to_string(count++), options);
    std::shared_ptr<nav2_core::GoalChecker> checker =
        loader_.createSharedInstance(type);
    checker->initialize(node_, "dock", nullptr);
    return checker;
  }

  pluginlib::ClassLoader<nav2_core::GoalChecker> loader_{
      "nav2_core", "nav2_core::GoalChecker"};
  rclcpp_lifecycle::LifecycleNode::SharedPtr node_;
  const geometry_msgs::msg::Twist still_;
  const geometry_msgs::msg::Pose goal_ = pose(0.0, 0.0);
};

// The base reaches the xy tolerance off heading, the in-place turn carries it
// just past the tolerance, and a replan to the same goal arrives (the
// controller server's reset()).
bool reachedAfterAReplanAtTheEdge(nav2_core::GoalChecker &checker) {
  const geometry_msgs::msg::Twist still;
  EXPECT_FALSE(
      checker.isGoalReached(pose(0.029, 0.0, 0.3), pose(0.0, 0.0), still));
  checker.reset();
  return checker.isGoalReached(pose(0.035, 0.0), pose(0.0, 0.0), still);
}

TEST_F(DockGoalCheckerTest, TheLatchSurvivesAReplanToAnUnchangedGoal) {
  // Upstream drops the latch, so the base at 3.5 cm is "not there" again: the
  // hang's cause.
  EXPECT_FALSE(reachedAfterAReplanAtTheEdge(
      *make("nav2_controller::StoppedGoalChecker")));
  EXPECT_TRUE(reachedAfterAReplanAtTheEdge(
      *make("openral_nav2_bringup::DockGoalChecker")));
}

TEST_F(DockGoalCheckerTest, TheDockEndsUnderOneHertzReplansAtTheEdge) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  // 20 Hz checks, a replan every 4th: the base turns in from 0.3 rad while
  // sitting at 3.4 cm.
  ASSERT_FALSE(checker->isGoalReached(pose(0.029, 0.0, 0.3), goal_, still_));
  bool reached = false;
  for (int i = 1; i <= 10 && !reached; ++i) {
    if (i % 4 == 0) {
      checker->reset();
    }
    reached =
        checker->isGoalReached(pose(0.034, 0.0, 0.3 - 0.03 * i), goal_, still_);
  }
  EXPECT_TRUE(reached);
}

TEST_F(DockGoalCheckerTest, TheShimIsToldTheWiderToleranceOnlyWhileLatched) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  geometry_msgs::msg::Pose tolerance;
  geometry_msgs::msg::Twist velocity;
  ASSERT_TRUE(checker->getTolerances(tolerance, velocity));
  EXPECT_DOUBLE_EQ(tolerance.position.x, kXyTol);
  ASSERT_FALSE(checker->isGoalReached(pose(0.029, 0.0, 0.3), goal_, still_));
  ASSERT_TRUE(checker->getTolerances(tolerance, velocity));
  EXPECT_DOUBLE_EQ(tolerance.position.x, kXyTol + kMargin);
  EXPECT_DOUBLE_EQ(tolerance.position.y, kXyTol + kMargin);
}

TEST_F(DockGoalCheckerTest, AChangedGoalResetsTheLatch) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  ASSERT_FALSE(checker->isGoalReached(pose(0.029, 0.0, 0.3), goal_, still_));
  checker->reset();
  // The new goal is 1.5 cm from the old one; the base is 4.4 cm from it, inside
  // the latch's release limit but outside the tolerance, on heading and still.
  EXPECT_FALSE(
      checker->isGoalReached(pose(0.029, 0.0), pose(-0.015, 0.0), still_));
}

TEST_F(DockGoalCheckerTest, ABaseCarriedPastTheMarginLosesTheLatch) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  ASSERT_FALSE(checker->isGoalReached(pose(0.029, 0.0, 0.3), goal_, still_));
  EXPECT_FALSE(checker->isGoalReached(pose(0.06, 0.0), goal_, still_));
  // Back inside the margin but not the tolerance: it has to reach the tolerance
  // again.
  EXPECT_FALSE(checker->isGoalReached(pose(0.04, 0.0), goal_, still_));
  EXPECT_TRUE(checker->isGoalReached(pose(0.02, 0.0), goal_, still_));
}

TEST_F(DockGoalCheckerTest, AMovingBaseIsNotOnTheGoal) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  geometry_msgs::msg::Twist turning;
  turning.angular.z = 0.05;
  EXPECT_FALSE(checker->isGoalReached(pose(0.0, 0.0), goal_, turning));
  EXPECT_TRUE(checker->isGoalReached(pose(0.0, 0.0), goal_, still_));
}

TEST_F(DockGoalCheckerTest, AFinalApproachOverItsBudgetFailsInsteadOfHanging) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  // The base wiggles just outside the tolerance under replans and never docks.
  const auto start = std::chrono::steady_clock::now();
  bool failed = false;
  for (int i = 0; i < 40 && !failed; ++i) {
    if (i % 4 == 0) {
      checker->reset();
    }
    try {
      EXPECT_FALSE(checker->isGoalReached(
          pose(0.031, 0.0, (i % 2) ? 0.3 : -0.3), goal_, still_));
    } catch (const nav2_core::FailedToMakeProgress &e) {
      failed = true;
      EXPECT_NE(std::string(e.what()).find("dock final approach over budget"),
                std::string::npos);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  const std::chrono::duration<double> took =
      std::chrono::steady_clock::now() - start;
  EXPECT_TRUE(failed);
  EXPECT_GT(took.count(), kBudgetS);
  // The next FollowPath (the tree's retry) gets its own budget: no failure on
  // its first check.
  EXPECT_NO_THROW(checker->isGoalReached(pose(0.031, 0.0, 0.3), goal_, still_));
}

TEST_F(DockGoalCheckerTest, TheBudgetRunsOnlyNearTheGoal) {
  auto checker = make("openral_nav2_bringup::DockGoalChecker");
  // A long drive: 0.5 m out for longer than the budget.
  for (int i = 0; i < 16; ++i) {
    EXPECT_NO_THROW(
        EXPECT_FALSE(checker->isGoalReached(pose(0.5, 0.0), goal_, still_)));
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
}

TEST_F(DockGoalCheckerTest, RefusesANonPositiveBudget) {
  rclcpp::NodeOptions options;
  options.parameter_overrides({{"dock.final_approach_budget", 0.0}});
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>(
      "dock_goal_checker_bad", options);
  auto checker =
      loader_.createSharedInstance("openral_nav2_bringup::DockGoalChecker");
  EXPECT_THROW(checker->initialize(node, "dock", nullptr),
               std::invalid_argument);
}

} // namespace

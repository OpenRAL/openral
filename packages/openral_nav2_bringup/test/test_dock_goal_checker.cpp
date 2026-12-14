// SPDX-License-Identifier: Apache-2.0
// DockGoalChecker (issue #846) on a real lifecycle node, next to upstream's StoppedGoalChecker
// for the behaviour it changes. Time is the checker's own ROS clock, set by the test.

#include "openral_nav2_bringup/dock_goal_checker.hpp"

#include <cmath>
#include <memory>
#include <string>

#include "geometry_msgs/msg/pose.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "gtest/gtest.h"
#include "nav2_controller/plugins/stopped_goal_checker.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_core/goal_checker.hpp"
#include "pluginlib/class_loader.hpp"
#include "rcl/time.h"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

namespace {

// nav2.launch._dock_differential's values.
constexpr double kXyTol = 0.03;
constexpr double kYawTol = 0.0087;
constexpr double kMargin = 0.02;
constexpr double kBudgetS = 20.0;
constexpr double kPeriodS = 0.05;  // controller_server's 20 Hz

geometry_msgs::msg::Pose pose(double x, double y, double yaw = 0.0) {
  geometry_msgs::msg::Pose p;
  p.position.x = x;
  p.position.y = y;
  p.orientation.z = std::sin(yaw / 2.0);
  p.orientation.w = std::cos(yaw / 2.0);
  return p;
}

rclcpp_lifecycle::LifecycleNode::SharedPtr node(double radius = 0.10, double budget = kBudgetS) {
  static int count = 0;
  rclcpp::NodeOptions options;
  options.parameter_overrides({
      {"dock.xy_goal_tolerance", kXyTol},
      {"dock.yaw_goal_tolerance", kYawTol},
      {"dock.trans_stopped_velocity", 0.01},
      {"dock.rot_stopped_velocity", 0.02},
      {"dock.latch_release_margin", kMargin},
      {"dock.final_approach_radius", radius},
      {"dock.final_approach_budget", budget},
  });
  return std::make_shared<rclcpp_lifecycle::LifecycleNode>(
      "dock_goal_checker_test_" + std::to_string(count++), options);
}

/// The plugin with its clock in the test's hands.
class Checker : public openral_nav2_bringup::DockGoalChecker {
public:
  Checker() {
    node_ = node();
    initialize(node_, "dock", nullptr);
    clock_ = std::make_shared<rclcpp::Clock>(RCL_ROS_TIME);
    EXPECT_EQ(rcl_enable_ros_time_override(clock_->get_clock_handle()), RCL_RET_OK);
    advance(100.0);
  }

  void advance(double seconds) {
    now_ns_ += static_cast<rcl_time_point_value_t>(seconds * 1e9);
    EXPECT_EQ(rcl_set_ros_time_override(clock_->get_clock_handle(), now_ns_), RCL_RET_OK);
  }

  /// One control cycle later: is `at` on `goal`, for a base standing still?
  bool check(const geometry_msgs::msg::Pose& at,
             const geometry_msgs::msg::Pose& goal = pose(0, 0)) {
    advance(kPeriodS);
    return isGoalReached(at, goal, geometry_msgs::msg::Twist());
  }

private:
  rclcpp_lifecycle::LifecycleNode::SharedPtr node_;
  rcl_time_point_value_t now_ns_{0};
};

class DockGoalCheckerTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }
  const geometry_msgs::msg::Twist still_;
  const geometry_msgs::msg::Pose goal_ = pose(0.0, 0.0);
};

TEST_F(DockGoalCheckerTest, UpstreamLosesTheLatchOnAReplanToTheSameGoal) {
  // The hang's cause, on Nav2's own checker: reached at 2.9 cm off heading, carried to 3.5 cm
  // by the turn, a replan (reset()), and the base is "not there" again.
  auto parent = node();
  nav2_controller::StoppedGoalChecker upstream;
  upstream.initialize(parent, "dock", nullptr);
  EXPECT_FALSE(upstream.isGoalReached(pose(0.029, 0.0, 0.3), goal_, still_));
  upstream.reset();
  EXPECT_FALSE(upstream.isGoalReached(pose(0.035, 0.0), goal_, still_));
}

/// The xy tolerance the checker reports, which RotationShimController turns by.
double reported(Checker& checker) {
  geometry_msgs::msg::Pose tolerance;
  geometry_msgs::msg::Twist velocity;
  EXPECT_TRUE(checker.getTolerances(tolerance, velocity));
  EXPECT_DOUBLE_EQ(tolerance.position.x, tolerance.position.y);
  return tolerance.position.x;
}

TEST_F(DockGoalCheckerTest, TheLatchSurvivesAReplanToAnUnchangedGoal) {
  Checker checker;
  EXPECT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  checker.reset();
  // Mid-turn at 3.5 cm: still latched, so the shim keeps turning...
  EXPECT_FALSE(checker.check(pose(0.035, 0.0, 0.2)));
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol + kMargin);
  // ...and a turn that ends inside the tolerance is the dock.
  checker.reset();
  EXPECT_TRUE(checker.check(pose(0.028, 0.0)));
}

TEST_F(DockGoalCheckerTest, ADockIsNeverAcceptedOutsideTheTolerance) {
  // On the heading and stopped, latched, anywhere between the tolerance and the latch's limit.
  for (double out = 0.0301; out < kXyTol + kMargin; out += 0.002) {
    Checker checker;
    ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
    EXPECT_FALSE(checker.check(pose(out, 0.0))) << out;
    EXPECT_FALSE(checker.check(pose(out, 0.0))) << out;
  }
}

TEST_F(DockGoalCheckerTest, ATurnThatEndsOutsideIsCorrectedFromCloserIn) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  // The turn carries the base 0.9 cm out: on the heading and stopped at 3.8 cm. Not the dock:
  // the latch goes, so the path follower corrects the position...
  EXPECT_FALSE(checker.check(pose(0.038, 0.0)));
  // ...and it is set again only 1.25 x 0.9 cm inside the tolerance, where the shim starts its
  // turn.
  const double closer = kXyTol - 1.25 * 0.009;
  EXPECT_NEAR(reported(checker), closer, 1e-9);
  EXPECT_FALSE(checker.check(pose(0.025, 0.0, 0.3)));
  EXPECT_NEAR(reported(checker), closer, 1e-9);
  EXPECT_FALSE(checker.check(pose(0.018, 0.0, 0.3)));
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol + kMargin);
  // The same turn now ends at 2.7 cm.
  EXPECT_TRUE(checker.check(pose(0.027, 0.0)));
}

TEST_F(DockGoalCheckerTest, TheLatchIsNeverSetUnderItsMinimumRadius) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  EXPECT_FALSE(checker.check(pose(0.049, 0.0)));  // moved 2 cm: 3 - 2.5 < 1 cm, the minimum
  EXPECT_DOUBLE_EQ(reported(checker), 0.01);
  ASSERT_FALSE(checker.check(pose(0.009, 0.0, 0.3)));
  EXPECT_FALSE(checker.check(pose(0.049, 0.0)));  // moved 4 cm
  EXPECT_DOUBLE_EQ(reported(checker), 0.01);
}

TEST_F(DockGoalCheckerTest, TheDockEndsUnderOneHertzReplansAtTheEdge) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  // 20 Hz checks and a replan every second while the base turns in: out at 3.4 cm mid-turn,
  // back at 2.9 cm as the heading arrives.
  bool reached = false;
  int checks = 0;
  for (; checks < 100 && !reached; ++checks) {
    if (checks % 20 == 0) {
      checker.reset();
    }
    const double yaw = std::max(0.0, 0.3 - 0.005 * checks);
    reached = checker.check(pose(yaw > 0.05 ? 0.034 : 0.029, 0.0, yaw));
  }
  EXPECT_TRUE(reached);
  EXPECT_NEAR(checks, 60, 2);  // when the heading arrives, three replans in
}

TEST_F(DockGoalCheckerTest, ALocalizationStepOfTheGoalKeepsTheLatchAndTheBudget) {
  // The goal is in odom: a map -> odom correction steps it. 1.2 cm steps, five a second, with
  // the base turning 3.4 cm from it and never arriving: still latched, and still bounded.
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  bool failed = false;
  int checks = 0;
  for (; checks < 500 && !failed; ++checks) {
    const double step = (checks / 4) % 2 ? 0.012 : 0.0;
    try {
      EXPECT_FALSE(checker.check(pose(0.034 + step, 0.0, 0.3), pose(step, 0.0)));
      EXPECT_DOUBLE_EQ(reported(checker), kXyTol + kMargin);
    } catch (const nav2_core::FailedToMakeProgress&) {
      failed = true;
    }
  }
  EXPECT_TRUE(failed);
  EXPECT_NEAR(checks * kPeriodS, kBudgetS, 0.2);
}

TEST_F(DockGoalCheckerTest, TheShimIsToldTheWiderToleranceOnlyWhileLatched) {
  Checker checker;
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol);
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol + kMargin);
}

TEST_F(DockGoalCheckerTest, AChangedGoalResetsTheLatch) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  checker.reset();
  // The new goal is 4 cm from the old one; the base is 4.9 cm from it, inside the latch's
  // release limit but outside the tolerance, on heading and still.
  EXPECT_FALSE(checker.check(pose(0.029, 0.0), pose(0.0, 0.04)));
}

TEST_F(DockGoalCheckerTest, ABaseCarriedPastTheMarginLosesTheLatch) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  EXPECT_FALSE(checker.check(pose(0.06, 0.0, 0.3)));  // mid-turn, 6 cm out
  EXPECT_DOUBLE_EQ(reported(checker), 0.01);
  // Back inside the tolerance is not enough: it was carried 3.1 cm.
  EXPECT_FALSE(checker.check(pose(0.02, 0.0)));
  EXPECT_TRUE(checker.check(pose(0.009, 0.0)));
}

TEST_F(DockGoalCheckerTest, TheLatchLastsThroughTheSettleWaitsButNotToALaterNavigation) {
  Checker checker;
  ASSERT_FALSE(checker.check(pose(0.029, 0.0, 0.3)));
  ASSERT_FALSE(checker.check(pose(0.036, 0.0)));  // the turn carried it out: corrected...
  ASSERT_FALSE(checker.check(pose(0.02, 0.0, 0.3)));
  ASSERT_TRUE(checker.check(pose(0.027, 0.0)));  // ...and docked
  // The settle tree's next FollowPath, after its 1 s wait: the same dock, still latched.
  checker.advance(1.0);
  checker.reset();
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol + kMargin);
  EXPECT_TRUE(checker.check(pose(0.027, 0.0)));
  // The same goal sent again later: a dock of its own, checked at the tolerance again.
  checker.advance(5.0);
  checker.reset();
  EXPECT_FALSE(checker.check(pose(0.035, 0.0)));
  EXPECT_DOUBLE_EQ(reported(checker), kXyTol);
  EXPECT_TRUE(checker.check(pose(0.029, 0.0)));
}

TEST_F(DockGoalCheckerTest, AMovingBaseIsNotOnTheGoal) {
  Checker checker;
  geometry_msgs::msg::Twist turning;
  turning.angular.z = 0.05;
  EXPECT_FALSE(checker.isGoalReached(pose(0.0, 0.0), goal_, turning));
  EXPECT_TRUE(checker.check(pose(0.0, 0.0)));
}

// The base wiggles just outside the tolerance under replans and never docks. Returns the
// seconds of checks until the checker fails the approach, or -1 after `limit_s` without it.
double secondsUntilOverBudget(Checker& checker, double limit_s,
                              const geometry_msgs::msg::Pose& goal = pose(0, 0)) {
  for (int i = 0; i * kPeriodS < limit_s; ++i) {
    if (i % 20 == 19) {
      checker.reset();
    }
    try {
      EXPECT_FALSE(checker.check(pose(0.031, 0.0, (i % 2) ? 0.3 : -0.3), goal));
    } catch (const nav2_core::FailedToMakeProgress& e) {
      EXPECT_NE(std::string(e.what()).find("dock final approach over budget"), std::string::npos);
      return (i + 1) * kPeriodS;
    }
  }
  return -1.0;
}

TEST_F(DockGoalCheckerTest, AFinalApproachOverItsBudgetFailsInsteadOfHanging) {
  Checker checker;
  EXPECT_NEAR(secondsUntilOverBudget(checker, 60.0), kBudgetS, 0.11);
  // The retry after the tree's recovery gets its own budget.
  checker.advance(1.0);
  checker.reset();
  EXPECT_NEAR(secondsUntilOverBudget(checker, 60.0), kBudgetS, 0.11);
}

TEST_F(DockGoalCheckerTest, APauseInsideOneFollowPathDoesNotRestartTheBudget) {
  Checker checker;
  EXPECT_LT(secondsUntilOverBudget(checker, 15.0), 0.0);
  checker.advance(2.0);  // the controller waits on a costmap; no new path, no reset()
  EXPECT_NEAR(secondsUntilOverBudget(checker, 60.0), kBudgetS - 17.0, 0.11);
}

TEST_F(DockGoalCheckerTest, AFollowPathStartedAfterAPauseGetsItsOwnBudget) {
  Checker checker;
  EXPECT_LT(secondsUntilOverBudget(checker, 15.0), 0.0);
  checker.advance(1.0);
  checker.reset();  // the next FollowPath's setPlannerPath
  EXPECT_NEAR(secondsUntilOverBudget(checker, 60.0), kBudgetS, 0.11);
}

TEST_F(DockGoalCheckerTest, AGoalTurnedInPlaceGetsItsOwnBudget) {
  Checker checker;
  EXPECT_LT(secondsUntilOverBudget(checker, 15.0), 0.0);
  // Replaced mid-approach by the same position, turned around: a full turn is still ahead.
  checker.reset();
  EXPECT_NEAR(secondsUntilOverBudget(checker, 60.0, pose(0.0, 0.0, M_PI)), kBudgetS, 0.11);
}

TEST_F(DockGoalCheckerTest, TheBudgetRunsOnlyNearTheGoal) {
  Checker checker;
  // A long drive: 0.5 m out for longer than the budget.
  for (int i = 0; i < 2 * kBudgetS / kPeriodS; ++i) {
    EXPECT_NO_THROW(EXPECT_FALSE(checker.check(pose(0.5, 0.0))));
  }
}

TEST_F(DockGoalCheckerTest, RefusesParametersThatRemoveTheBound) {
  openral_nav2_bringup::DockGoalChecker checker;
  EXPECT_THROW(checker.initialize(node(0.10, 0.0), "dock", nullptr), std::invalid_argument);
  // A radius the latched base can sit outside of never starts the budget.
  EXPECT_THROW(checker.initialize(node(0.04), "dock", nullptr), std::invalid_argument);
  rclcpp::NodeOptions no_minimum;
  no_minimum.parameter_overrides(
      {{"dock.min_latch_radius", 0.0}, {"dock.xy_goal_tolerance", kXyTol}});
  auto unbounded = std::make_shared<rclcpp_lifecycle::LifecycleNode>("dock_no_minimum", no_minimum);
  EXPECT_THROW(checker.initialize(unbounded, "dock", nullptr), std::invalid_argument);
  rclcpp::NodeOptions stateless;
  stateless.parameter_overrides({{"dock.stateful", false}, {"dock.xy_goal_tolerance", kXyTol}});
  auto parent = std::make_shared<rclcpp_lifecycle::LifecycleNode>("dock_stateless", stateless);
  EXPECT_THROW(checker.initialize(parent, "dock", nullptr), std::invalid_argument);
}

TEST_F(DockGoalCheckerTest, ControllerServerCanLoadItByName) {
  pluginlib::ClassLoader<nav2_core::GoalChecker> loader("nav2_core", "nav2_core::GoalChecker");
  auto parent = node();
  auto checker = loader.createSharedInstance("openral_nav2_bringup::DockGoalChecker");
  checker->initialize(parent, "dock", nullptr);
  EXPECT_TRUE(checker->isGoalReached(pose(0.0, 0.0), goal_, still_));
}

}  // namespace

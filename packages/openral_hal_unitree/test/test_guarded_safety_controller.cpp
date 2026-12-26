// SPDX-License-Identifier: Apache-2.0
// GuardedSafetyController against NVIDIA's real SafetyController (isaac_ros_deploy,
// built from the deps.repos pin). Built only where that package is installed.

#include "openral_hal_unitree/guarded_safety_controller.hpp"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <controller_interface/controller_interface_params.hpp>
#include <gtest/gtest.h>
#include <hardware_interface/handle.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <pluginlib/class_loader.hpp>

#include <rclcpp/rclcpp.hpp>

namespace {

// SafetyControllerTestAccess (guarded_safety_controller.hpp) reads the applied values:
// the only way to prove a refused set never reached the controller.

/// The guard, with the upstream policy's side of the chain reachable: what
/// inference_controller writes into the reference interfaces.
class ChainedGuard : public openral_hal_unitree::GuardedSafetyController {
public:
  void set_position_references(double value) {
    for (size_t i = 0; i < reference_interfaces_.size(); i += 5) {
      reference_interfaces_[i] = value;
    }
  }
  void set_position_reference(size_t joint, double value) {
    reference_interfaces_[joint * 5] = value;
  }
};

::testing::AssertionResult all_near(const std::vector<double>& values, double expected) {
  for (size_t i = 0; i < values.size(); ++i) {
    if (!(std::abs(values[i] - expected) <= 1e-6)) {
      return ::testing::AssertionFailure()
             << "joint " << i << " commanded " << values[i] << ", expected " << expected;
    }
  }
  return ::testing::AssertionSuccess();
}

using isaac_ros_deploy_ros2_control::controllers::SafetyControllerTestAccess;
using openral_hal_unitree::GuardedSafetyController;
using CallbackReturn = controller_interface::CallbackReturn;

constexpr size_t kInterfacesPerJoint = 5;
constexpr const char* kCommandInterfaces[kInterfacesPerJoint] = {"position", "velocity", "effort",
                                                                 "kp", "kd"};
const std::vector<std::string> kJoints = {"left_shoulder_pitch_joint",
                                          "right_shoulder_pitch_joint"};

TEST(BlendSpeedRefusal, AllowsOnlyAPositiveRampAtMostOnePerSecond) {
  EXPECT_FALSE(openral_hal_unitree::blend_speed_refusal(1.0).has_value());
  EXPECT_FALSE(openral_hal_unitree::blend_speed_refusal(0.25).has_value());
  for (const double bad :
       {0.0, -1.0, 1.0001, 10.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
    EXPECT_TRUE(openral_hal_unitree::blend_speed_refusal(bad).has_value()) << bad;
  }
}

TEST(RuntimeSetRefusal, RefusesTheBlendSpeedEvenInsideABatch) {
  EXPECT_FALSE(
      openral_hal_unitree::runtime_set_refusal({rclcpp::Parameter("blend_ratio", 1.0)}, false)
          .has_value());
  EXPECT_TRUE(
      openral_hal_unitree::runtime_set_refusal(
          {rclcpp::Parameter("blend_ratio", 1.0), rclcpp::Parameter("max_blend_ratio_speed", 0.5)},
          false)
          .has_value());
}

TEST(RuntimeSetRefusal, RefusesRaisingTheBlendWhileActivating) {
  // The window between the guard's reset and upstream's no-ramp copy of the target.
  EXPECT_TRUE(
      openral_hal_unitree::runtime_set_refusal({rclcpp::Parameter("blend_ratio", 1.0)}, true)
          .has_value());
  EXPECT_FALSE(
      openral_hal_unitree::runtime_set_refusal({rclcpp::Parameter("blend_ratio", 0.0)}, true)
          .has_value());
}

TEST(PositionLimitsRefusal, NeedsOneFiniteOrderedPairPerJoint) {
  using openral_hal_unitree::position_limits_refusal;
  EXPECT_FALSE(position_limits_refusal(2, {-1.0, -0.5}, {1.0, 0.5}).has_value());
  EXPECT_TRUE(position_limits_refusal(2, {}, {}).has_value());                   // absent
  EXPECT_TRUE(position_limits_refusal(2, {-1.0}, {1.0, 1.0}).has_value());       // short
  EXPECT_TRUE(position_limits_refusal(2, {-1.0, 1.0}, {1.0, 1.0}).has_value());  // lower == upper
  EXPECT_TRUE(position_limits_refusal(2, {-1.0, 2.0}, {1.0, 1.0}).has_value());  // inverted
  EXPECT_TRUE(position_limits_refusal(2, {-1.0, std::nan("")}, {1.0, 1.0}).has_value());
  EXPECT_TRUE(
      position_limits_refusal(2, {-1.0, -std::numeric_limits<double>::infinity()}, {1.0, 1.0})
          .has_value());
}

TEST(RuntimeSetRefusal, RefusesTheJointLimits) {
  EXPECT_TRUE(
      openral_hal_unitree::runtime_set_refusal(
          {rclcpp::Parameter("joint_position_limits.upper", std::vector<double>{9.0, 9.0})}, false)
          .has_value());
}

class GuardedSafetyControllerTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    // No other process sees these nodes: ctest runs in a shell that a robot may run in.
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF", 1);
    rclcpp::init(0, nullptr);
  }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  CallbackReturn init_and_configure(double max_blend_ratio_speed,
                                    std::vector<double> lower = {-1.0, -1.0},
                                    std::vector<double> upper = {1.0, 1.0}) {
    controller_interface::ControllerInterfaceParams params;
    params.controller_name = "safety_controller";
    params.controller_manager_update_rate = 200;
    params.update_rate = 200;
    std::vector<rclcpp::Parameter> overrides = {
        rclcpp::Parameter("joints", kJoints),
        rclcpp::Parameter("max_blend_ratio_speed", max_blend_ratio_speed)};
    if (!lower.empty()) {
      overrides.emplace_back("joint_position_limits.lower", lower);
    }
    if (!upper.empty()) {
      overrides.emplace_back("joint_position_limits.upper", upper);
    }
    params.node_options.parameter_overrides(overrides);
    EXPECT_EQ(controller_.init(params), controller_interface::return_type::OK);
    return controller_.on_configure(rclcpp_lifecycle::State());
  }

  bool set(const std::string& name, double value) {
    return controller_.get_node()->set_parameter(rclcpp::Parameter(name, value)).successful;
  }

  void assign_interfaces() {
    state_values_.assign(kJoints.size(), 0.1);
    command_values_.assign(kJoints.size() * kInterfacesPerJoint, 0.0);
    std::vector<hardware_interface::LoanedStateInterface> loaned_state;
    std::vector<hardware_interface::LoanedCommandInterface> loaned_command;
    for (size_t i = 0; i < kJoints.size(); ++i) {
      state_interfaces_.push_back(std::make_shared<hardware_interface::StateInterface>(
          kJoints[i], "position", &state_values_[i]));
      loaned_state.emplace_back(std::const_pointer_cast<const hardware_interface::StateInterface>(
          state_interfaces_.back()));
      for (size_t j = 0; j < kInterfacesPerJoint; ++j) {
        command_interfaces_.push_back(std::make_shared<hardware_interface::CommandInterface>(
            kJoints[i], kCommandInterfaces[j], &command_values_[i * kInterfacesPerJoint + j]));
        loaned_command.emplace_back(command_interfaces_.back(), [] {});
      }
    }
    controller_.assign_interfaces(std::move(loaned_command), std::move(loaned_state));
  }

  /// One control tick; returns the position each joint is commanded to.
  std::vector<double> tick(double period_s = 0.005) {
    EXPECT_EQ(controller_.update_and_write_commands(rclcpp::Time(0, 0),
                                                    rclcpp::Duration::from_seconds(period_s)),
              controller_interface::return_type::OK);
    std::vector<double> out;
    for (size_t i = 0; i < kJoints.size(); ++i) {
      out.push_back(command_values_[i * kInterfacesPerJoint]);
    }
    return out;
  }

  // In place: the state interfaces point into this buffer.
  void set_measured(double value) { std::fill(state_values_.begin(), state_values_.end(), value); }

  ChainedGuard controller_;
  std::vector<double> state_values_;
  std::vector<double> command_values_;
  std::vector<hardware_interface::StateInterface::SharedPtr> state_interfaces_;
  std::vector<hardware_interface::CommandInterface::SharedPtr> command_interfaces_;
};

TEST(GuardedSafetyControllerPlugin, LoadsUnderTheNameTheG1ConfigUses) {
  // controller_manager.yaml names this type; a mismatch is a bringup that cannot start.
  pluginlib::ClassLoader<controller_interface::ChainableControllerInterface> loader(
      "controller_interface", "controller_interface::ChainableControllerInterface");
  const auto controller =
      loader.createSharedInstance("openral_hal_unitree/GuardedSafetyController");
  EXPECT_NE(std::dynamic_pointer_cast<GuardedSafetyController>(controller), nullptr);
}

TEST_F(GuardedSafetyControllerTest, RefusesToConfigureWithAFastBlend) {
  EXPECT_EQ(init_and_configure(10.0), CallbackReturn::ERROR);
}

TEST_F(GuardedSafetyControllerTest, RefusesToConfigureWithAFrozenBlend) {
  EXPECT_EQ(init_and_configure(0.0), CallbackReturn::ERROR);
}

TEST_F(GuardedSafetyControllerTest, ARuntimeBlendSpeedSetNeverReachesTheController) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  for (const double speed : {10.0, 0.0, 0.5}) {
    EXPECT_FALSE(set("max_blend_ratio_speed", speed)) << speed;
    EXPECT_EQ(SafetyControllerTestAccess::max_blend_ratio_speed(controller_), 1.0) << speed;
  }
  EXPECT_EQ(controller_.get_node()->get_parameter("max_blend_ratio_speed").as_double(), 1.0);
}

TEST_F(GuardedSafetyControllerTest, TheGuardSurvivesAReconfigure) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  // Upstream re-registers its own callback on every configure; ours must still run first.
  ASSERT_EQ(controller_.on_configure(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_FALSE(set("max_blend_ratio_speed", 10.0));
  EXPECT_EQ(SafetyControllerTestAccess::max_blend_ratio_speed(controller_), 1.0);
}

TEST_F(GuardedSafetyControllerTest, TheOperatorBlendPathStillWorks) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  EXPECT_TRUE(set("blend_ratio", 0.5));
  EXPECT_EQ(SafetyControllerTestAccess::target_blend_ratio(controller_), 0.5);
  // Upstream's own range check still applies.
  EXPECT_FALSE(set("blend_ratio", 1.5));
  EXPECT_EQ(SafetyControllerTestAccess::target_blend_ratio(controller_), 0.5);
}

TEST_F(GuardedSafetyControllerTest, ActivationStartsBlendedOutEvenIfTheTargetWasRaised) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  assign_interfaces();
  // E.g. re-arming after an e-stop with the policy still blended in. Upstream would
  // apply 1.0 on the first tick; the guard must succeed (a refusal drops the swap's
  // freeze) with the policy blended out.
  ASSERT_TRUE(set("blend_ratio", 1.0));
  EXPECT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 0.0);
  EXPECT_EQ(SafetyControllerTestAccess::target_blend_ratio(controller_), 0.0);
  EXPECT_EQ(controller_.get_node()->get_parameter("blend_ratio").as_double(), 0.0);
  // The operator can blend in again once active (the activation window is closed); it
  // goes through the ramp.
  EXPECT_TRUE(set("blend_ratio", 1.0));
  EXPECT_EQ(SafetyControllerTestAccess::target_blend_ratio(controller_), 1.0);
  EXPECT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 0.0);
}

TEST_F(GuardedSafetyControllerTest, ActivatesBlendedOut) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  assign_interfaces();
  EXPECT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 0.0);
}

// Issue #565: the stale-input hold (isaac_ros_deploy v5.0 semantics on the v4.6 base).

TEST_F(GuardedSafetyControllerTest, AStaleReferenceHoldsThePoseCapturedAtOnsetNotTheSaggingOne) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_TRUE(set("blend_ratio", 1.0));
  tick(1.0);  // one 1 s tick ramps the blend fully in at 1.0 /s
  ASSERT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 1.0);

  // The policy tracks: the robot follows its references.
  set_measured(0.3);
  controller_.set_position_references(0.3);
  EXPECT_TRUE(all_near(tick(), 0.3));

  // The policy's input goes stale: GuardedInferenceController writes NaN.
  controller_.set_position_references(std::nan(""));
  EXPECT_TRUE(all_near(tick(), 0.3));
  // The robot sags. v4.6 alone commands the measured pose every tick (0.0 here): no
  // restoring force. The hold keeps commanding the pose captured at stale entry.
  set_measured(0.0);
  for (int i = 0; i < 10; ++i) {
    EXPECT_TRUE(all_near(tick(), 0.3)) << i;
  }

  // Fresh again: the policy's references drive the joints, and a later stale spell
  // captures the pose of that moment, not the old one.
  controller_.set_position_references(0.25);
  EXPECT_TRUE(all_near(tick(), 0.25));
  controller_.set_position_references(std::nan(""));
  EXPECT_TRUE(all_near(tick(), 0.0));
}

TEST_F(GuardedSafetyControllerTest, AStaleReferenceHoldsFullyWeightedEvenBlendedOut) {
  // v5.0 feeds the hold at blend 1.0: the robot stays where it was at stale entry rather
  // than moving toward the activation pose a partial blend would interpolate to.
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_TRUE(all_near(tick(), 0.1));  // activation pose
  set_measured(0.4);
  controller_.set_position_references(std::nan(""));
  EXPECT_TRUE(all_near(tick(), 0.4));
  EXPECT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 0.0);  // untouched
}

TEST_F(GuardedSafetyControllerTest, OneStaleJointHoldsEveryJoint) {
  ASSERT_EQ(init_and_configure(1.0), CallbackReturn::SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_TRUE(set("blend_ratio", 1.0));
  tick(1.0);
  set_measured(0.2);
  controller_.set_position_references(0.5);
  controller_.set_position_reference(0, std::nan(""));
  EXPECT_TRUE(all_near(tick(), 0.2));
}

// Hazard-log Entry 105, condition C1: every position command is bounded by the joint limits.

TEST_F(GuardedSafetyControllerTest, RefusesToConfigureWithoutJointLimits) {
  EXPECT_EQ(init_and_configure(1.0, {}, {}), CallbackReturn::ERROR);
}

TEST_F(GuardedSafetyControllerTest, RefusesToConfigureWithAJointLimitMissing) {
  EXPECT_EQ(init_and_configure(1.0, {-1.0}, {1.0, 1.0}), CallbackReturn::ERROR);
}

TEST_F(GuardedSafetyControllerTest, APolicyTargetPastAJointLimitIsCommandedAtTheLimit) {
  ASSERT_EQ(init_and_configure(1.0, {-1.0, -0.5}, {1.0, 0.5}), CallbackReturn::SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  ASSERT_TRUE(set("blend_ratio", 1.0));
  tick(1.0);
  ASSERT_EQ(SafetyControllerTestAccess::applied_blend_ratio(controller_), 1.0);

  // Inside the limits: untouched.
  controller_.set_position_references(0.3);
  EXPECT_TRUE(all_near(tick(), 0.3));
  // Past them (the AGILE ankle asks ~1.1 rad against 0.611): each joint at its own limit.
  controller_.set_position_references(2.0);
  auto out = tick();
  EXPECT_NEAR(out[0], 1.0, 1e-6);
  EXPECT_NEAR(out[1], 0.5, 1e-6);
  controller_.set_position_references(-2.0);
  out = tick();
  EXPECT_NEAR(out[0], -1.0, 1e-6);
  EXPECT_NEAR(out[1], -0.5, 1e-6);
}

TEST_F(GuardedSafetyControllerTest, TheStaleHoldIsBoundedToo) {
  // A pose measured past a limit (a joint pushed over its stop) is not held there.
  ASSERT_EQ(init_and_configure(1.0, {-0.5, -0.5}, {0.5, 0.5}), CallbackReturn::SUCCESS);
  assign_interfaces();
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  set_measured(0.8);
  controller_.set_position_references(std::nan(""));
  EXPECT_TRUE(all_near(tick(), 0.5));
}

TEST_F(GuardedSafetyControllerTest, BlendedOutTheActivationPoseIsBoundedToo) {
  ASSERT_EQ(init_and_configure(1.0, {-0.05, -0.05}, {0.05, 0.05}), CallbackReturn::SUCCESS);
  assign_interfaces();  // measured 0.1, past the 0.05 limit
  ASSERT_EQ(controller_.on_activate(rclcpp_lifecycle::State()), CallbackReturn::SUCCESS);
  EXPECT_TRUE(all_near(tick(), 0.05));
}

}  // namespace

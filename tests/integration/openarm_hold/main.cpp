// openarm_hold <case> <can_fd>: drives the real openarm_hardware plugin through
// its lifecycle and prints what the motors saw, one "key value" per line.
#include <cstdio>
#include <string>

#include "fake_can_bus.hpp"
#include "openarm_hardware/openarm_simple_hardware.hpp"

namespace {
// Arm joints in rad, then the pinch gripper.
const std::vector<double> kPose = {0.6, -0.4, 0.3, 1.2, -0.7, 0.2, -0.3, 0.8};

double max_travel() {
  double worst = 0.0;
  for (const auto &[id, m] : bus().motors)
    worst = std::max(worst, m.max_travel);
  return worst;
}
int enabled() {
  int n = 0;
  for (const auto &[id, m] : bus().motors)
    n += m.enabled;
  return n;
}
} // namespace

int main(int argc, char **argv) {
  const std::string which = argc > 1 ? argv[1] : "hold";
  hardware_interface::HardwareInfo info;
  info.name = "left";
  info.type = "system";
  info.hardware_parameters = {{"can_interface", "openarm_left"},
                              {"arm_prefix", "left_"},
                              {"hand", "true"},
                              {"ee_type", "pinch_gripper"},
                              {"can_fd", argc > 2 ? argv[2] : "true"}};
  bus().place(kPose);
  if (which == "never_answers")
    bus().motors[4].silent = true;

  openarm_hardware::OpenArmHW hw;
  const rclcpp_lifecycle::State state;
  const rclcpp::Time now(0);
  const auto period = rclcpp::Duration::from_seconds(0.001);
  const auto ok = hardware_interface::CallbackReturn::SUCCESS;
  if (hw.on_init(info) != ok || hw.on_configure(state) != ok)
    return 2;

  const auto cycle = [&](int n) {
    for (int i = 0; i < n; ++i) {
      hw.read(now, period);
      hw.write(now, period);
    }
  };
  if (which == "write_before_activate") {
    cycle(5);
    std::printf("mit_before_enable %d\n", bus().count("mit"));
    return 0;
  }
  if (which == "went_silent")
    bus().motors[4].silent = true; // it did answer on_configure
  if (which == "silent_after_enable")
    bus().motors[4].silent_after_enable = 3;

  if (which ==
      "enabled_before") { // the last run was killed while it held the pose
    bus().motors[3].enabled = true;
    bus().motors[4].silent = true;
  }
  if (which == "fault_beside_enabled") {
    bus().motors[3].enabled = true;
    bus().motors[4].fault = 13;
    bus().motors[4].ignores_enable = true;
  }
  if (which == "stays_disabled")
    bus().motors[4].ignores_enable = true;

  bool activated = hw.on_activate(state) == ok;
  if (which == "moved_by_hand") {
    cycle(20);
    hw.on_deactivate(state);
    std::vector<double> elsewhere = kPose;
    for (double &q : elsewhere)
      q -= 0.5;
    bus().place(elsewhere);
    activated = hw.on_activate(state) == ok;
  }
  if (activated)
    cycle(100);

  std::printf("activated %d\n", activated);
  std::printf("max_travel %.5f\n", max_travel());
  std::printf("enable_frames %d\n", bus().count("enable"));
  std::printf("mit_frames %d\n", bus().count("mit"));
  std::printf("motors_enabled %d\n", enabled());
  return 0;
}

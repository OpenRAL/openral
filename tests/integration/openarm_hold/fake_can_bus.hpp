// A CAN bus in memory, with the eight Damiao motors of one OpenArm arm on it.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct FakeMotor {
  double q = 0.0;        // rad
  double max_travel = 0; // furthest it has been from where it was placed
  double placed = 0.0;
  bool enabled = false;
  bool silent = false;
  bool ignores_enable =
      false;     // the enable frame got lost, or the motor has a fault
  int fault = 0; // a fault code from 8 up; no torque
  int silent_after_enable =
      0; // stop replying this many frames after enable (0: never)
  int frames_enabled = 0;
};

struct FakeBus {
  std::map<uint32_t, FakeMotor> motors; // by send CAN id, 1..8
  std::vector<std::string> log;         // "enable 3", "disable 3", "mit 3 0.52"
  void place(const std::vector<double> &pose);
  int count(const std::string &prefix) const;
};

FakeBus &bus();

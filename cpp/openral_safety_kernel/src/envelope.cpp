// SPDX-License-Identifier: Apache-2.0
// envelope.cpp: build the EnvelopeIntersection from per-field
// ROS parameters the Python launch populates from
// `robots/<id>/robot.yaml`. Single-shot (configure-time) so allocations
// are fine here; the hot validator path never touches this code.

#include "openral_safety_kernel/envelope.hpp"

#include <cmath>
#include <sstream>
#include <utility>
#include <vector>

#include <rclcpp_lifecycle/lifecycle_node.hpp>

namespace openral_safety_kernel {

namespace {

std::vector<double> read_double_array(rclcpp_lifecycle::LifecycleNode& node,
                                      const std::string& name) {
  return node.get_parameter(name).as_double_array();
}

bool read_xyz_array(rclcpp_lifecycle::LifecycleNode& node, const std::string& name,
                    std::array<double, 3>& out) {
  const auto values = read_double_array(node, name);
  if (values.size() != 3) {
    return false;
  }
  out[0] = values[0];
  out[1] = values[1];
  out[2] = values[2];
  return true;
}

// Why joint `j`'s limits cannot be enforced, or nullptr. Every limit is compared as
// `value > bound`, so a NaN bound passes everything. Infinity means "no bound declared".
const char* unusable_joint_limit(const EnvelopeIntersection& env, std::size_t j) {
  if (!(env.joint_position_min[j] <= env.joint_position_max[j])) {  // false on NaN too
    return "joint_position_min / _max";
  }
  if (!(env.joint_velocity_max[j] >= 0.0)) {
    return "joint_velocity_max";
  }
  if (!(env.joint_torque_max[j] >= 0.0)) {
    return "joint_torque_max";
  }
  return nullptr;
}

}  // namespace

EnvelopeLoadStatus load_envelope_from_ros_parameters(rclcpp_lifecycle::LifecycleNode& node,
                                                     EnvelopeIntersection& out,
                                                     std::string& error_message) {
  error_message.clear();
  out = EnvelopeIntersection{};

  const std::int64_t n_dof_signed = node.get_parameter("n_dof").as_int();
  if (n_dof_signed <= 0) {
    error_message = "n_dof is 0; no envelope supplied. Boot through "
                    "`openral deploy sim` so the launch forwards robots/<id>/robot.yaml "
                    "as ROS parameters on this node.";
    return EnvelopeLoadStatus::kUnconfigured;
  }
  out.n_dof = static_cast<std::size_t>(n_dof_signed);

  out.robot_name = node.get_parameter("robot_name").as_string();
  out.rskill_id = node.get_parameter("rskill_id").as_string();
  out.skill_revision = node.get_parameter("skill_revision").as_string();

  out.joint_position_min = read_double_array(node, "joint_position_min");
  out.joint_position_max = read_double_array(node, "joint_position_max");
  out.joint_velocity_max = read_double_array(node, "joint_velocity_max");
  out.joint_torque_max = read_double_array(node, "joint_torque_max");

  if (out.joint_position_min.size() != out.n_dof || out.joint_position_max.size() != out.n_dof ||
      out.joint_velocity_max.size() != out.n_dof || out.joint_torque_max.size() != out.n_dof) {
    std::ostringstream oss;
    oss << "joint_* parameter arrays disagree with n_dof=" << out.n_dof
        << " (min=" << out.joint_position_min.size() << " max=" << out.joint_position_max.size()
        << " vel=" << out.joint_velocity_max.size() << " tau=" << out.joint_torque_max.size()
        << ")";
    error_message = oss.str();
    return EnvelopeLoadStatus::kInvalidShape;
  }

  for (std::size_t j = 0; j < out.n_dof; ++j) {
    const char* bad = unusable_joint_limit(out, j);
    if (bad != nullptr) {
      std::ostringstream oss;
      oss << bad << " of joint " << j
          << " must not be NaN, needs min <= max and a limit >= 0; got ["
          << out.joint_position_min[j] << ", " << out.joint_position_max[j]
          << "] vel=" << out.joint_velocity_max[j] << " tau=" << out.joint_torque_max[j];
      error_message = oss.str();
      out = EnvelopeIntersection{};
      return EnvelopeLoadStatus::kInvalidValue;
    }
  }

  const bool have_min = read_xyz_array(node, "workspace_box_min_xyz", out.workspace_box.min_xyz);
  const bool have_max = read_xyz_array(node, "workspace_box_max_xyz", out.workspace_box.max_xyz);
  out.workspace_box.set = have_min && have_max;
  // Absent is "no box". One corner, or a corner that is not three values, is a box somebody
  // declared and the kernel would not enforce.
  if (!out.workspace_box.set && !(read_double_array(node, "workspace_box_min_xyz").empty() &&
                                  read_double_array(node, "workspace_box_max_xyz").empty())) {
    error_message = "workspace_box_min_xyz and workspace_box_max_xyz must both be set, with three "
                    "values each, or both be left out";
    out = EnvelopeIntersection{};
    return EnvelopeLoadStatus::kInvalidShape;
  }
  for (std::size_t i = 0; out.workspace_box.set && i < 3; ++i) {
    const double lo = out.workspace_box.min_xyz[i];
    const double hi = out.workspace_box.max_xyz[i];
    if (!(lo <= hi)) {  // false on NaN too
      std::ostringstream oss;
      oss << "workspace_box axis " << i << " needs min <= max; got [" << lo << ", " << hi << "]";
      error_message = oss.str();
      out = EnvelopeIntersection{};
      return EnvelopeLoadStatus::kInvalidValue;
    }
  }

  out.max_ee_speed_m_s = node.get_parameter("max_ee_speed_m_s").as_double();
  out.max_ee_accel_m_s2 = node.get_parameter("max_ee_accel_m_s2").as_double();
  out.max_ee_angular_speed_rad_s = node.get_parameter("max_ee_angular_speed_rad_s").as_double();
  out.max_force_n = node.get_parameter("max_force_n").as_double();
  out.max_torque_nm = node.get_parameter("max_torque_nm").as_double();
  out.contact_force_threshold_n = node.get_parameter("contact_force_threshold_n").as_double();
  out.max_base_linear_speed_m_s = node.get_parameter("max_base_linear_speed_m_s").as_double();
  out.max_base_angular_speed_rad_s = node.get_parameter("max_base_angular_speed_rad_s").as_double();
  out.max_cartesian_step_m = node.get_parameter("max_cartesian_step_m").as_double();
  out.max_cartesian_step_rad = node.get_parameter("max_cartesian_step_rad").as_double();
  out.deadman_required = node.get_parameter("deadman_required").as_bool();

  // The scalar bounds are compared as `magnitude > bound`, so a NaN bound
  // passes everything and a negative one refuses everything. +inf is the
  // "no bound declared" sentinel and stays legal. kernel_params_from_envelope
  // already refuses NaN; this guards a direct ROS-parameter override.
  const std::pair<const char*, double> scalar_bounds[] = {
      {"max_ee_speed_m_s", out.max_ee_speed_m_s},
      {"max_ee_accel_m_s2", out.max_ee_accel_m_s2},
      {"max_force_n", out.max_force_n},
      {"max_torque_nm", out.max_torque_nm},
      {"max_ee_angular_speed_rad_s", out.max_ee_angular_speed_rad_s},
      {"max_base_linear_speed_m_s", out.max_base_linear_speed_m_s},
      {"max_base_angular_speed_rad_s", out.max_base_angular_speed_rad_s},
      {"max_cartesian_step_m", out.max_cartesian_step_m},
      {"max_cartesian_step_rad", out.max_cartesian_step_rad},
      {"contact_force_threshold_n", out.contact_force_threshold_n},
  };
  for (const auto& [name, value] : scalar_bounds) {
    if (std::isnan(value) || value < 0.0) {
      std::ostringstream oss;
      oss << name << " must be >= 0 or +inf (unbounded); got " << value;
      error_message = oss.str();
      out = EnvelopeIntersection{};
      return EnvelopeLoadStatus::kInvalidValue;
    }
  }

  out.gripper_ee_names = node.get_parameter("gripper_ee_names").as_string_array();
  out.gripper_command_min = read_double_array(node, "gripper_command_min");
  out.gripper_command_max = read_double_array(node, "gripper_command_max");
  const std::size_t n_grippers = out.gripper_ee_names.size();
  if (out.gripper_command_min.size() != n_grippers ||
      out.gripper_command_max.size() != n_grippers) {
    std::ostringstream oss;
    oss << "gripper_* parameter arrays disagree: names=" << n_grippers
        << " min=" << out.gripper_command_min.size() << " max=" << out.gripper_command_max.size();
    error_message = oss.str();
    out = EnvelopeIntersection{};
    return EnvelopeLoadStatus::kInvalidShape;
  }
  for (std::size_t i = 0; i < n_grippers; ++i) {
    const double lo = out.gripper_command_min[i];
    const double hi = out.gripper_command_max[i];
    if (out.gripper_ee_names[i].empty() || !std::isfinite(lo) || !std::isfinite(hi) || lo >= hi) {
      std::ostringstream oss;
      oss << "gripper end effector " << i << " (" << out.gripper_ee_names[i]
          << ") needs a name and a finite command range with min < max; got [" << lo << ", " << hi
          << "]";
      error_message = oss.str();
      out = EnvelopeIntersection{};
      return EnvelopeLoadStatus::kInvalidValue;
    }
  }

  return EnvelopeLoadStatus::kOk;
}

}  // namespace openral_safety_kernel

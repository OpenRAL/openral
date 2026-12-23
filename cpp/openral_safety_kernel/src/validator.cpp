// SPDX-License-Identifier: Apache-2.0
// validator.cpp: the allocation-free hot path. Pinned by
// test_no_alloc.cpp via a counting allocator + mlockall assertion.

#include "openral_safety_kernel/validator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string_view>

namespace openral_safety_kernel {

namespace {

inline bool is_finite(double v) noexcept { return std::isfinite(v); }

Violation make_controller_violation(ControllerSubKind sub, std::string_view field) noexcept {
  Violation v{};
  v.kind = ViolationKind::kController;
  v.sub = sub;
  v.set_field(field);
  return v;
}

}  // namespace

Result<void, Violation> validate(const ChunkView& chunk,
                                 const EnvelopeIntersection& envelope) noexcept {
  // 1. Envelope must have been loaded; without n_dof we cannot bound-check.
  if (envelope.n_dof == 0) {
    return Result<void, Violation>::err(
        make_controller_violation(ControllerSubKind::kEnvelopeUnconfigured, "n_dof"));
  }

  // 2. Decide whether chunk.n_dof is a JOINT-COUNT (must match the
  // envelope) or a per-mode width (cartesian = 6, gripper = 1, etc.,
  // bounded per mode in step 6 below). Without this split, every
  // slot-dispatched per-mode chunk fails the n_dof equality check and
  // trips an estop — leaving openral unable to dispatch any RoboCasa pi0.5/rldx
  // rSkill in deploy_sim. (sim_run is unaffected: that path bypasses both
  // safety nodes and drives env.step directly.)
  const auto mode = static_cast<ControlMode>(chunk.control_mode);
  const bool is_joint_mode =
      (mode == ControlMode::kJointPosition || mode == ControlMode::kJointVelocity ||
       mode == ControlMode::kJointTorque || mode == ControlMode::kJointTrajectory);

  if (is_joint_mode) {
    // Joint chunks: n_dof must equal envelope.n_dof — every element is
    // a per-joint value, and the per-axis bound check below indexes
    // into envelope.joint_*_min/max[] by joint id.
    if (static_cast<std::size_t>(chunk.n_dof) != envelope.n_dof) {
      Violation v = make_controller_violation(ControllerSubKind::kNdofMismatch, "n_dof");
      v.offending_value = static_cast<double>(chunk.n_dof);
      v.limit_value = static_cast<double>(envelope.n_dof);
      return Result<void, Violation>::err(v);
    }
  }

  // 3. flat[] must have length horizon * <per-row width>. For joint
  // modes the width is envelope.n_dof; for per-mode chunks (cartesian,
  // twist, gripper) the chunk's own n_dof field declares the row width.
  const std::size_t per_row =
      is_joint_mode ? envelope.n_dof : static_cast<std::size_t>(chunk.n_dof);
  const std::size_t expected = static_cast<std::size_t>(chunk.horizon) * per_row;
  if (chunk.flat_size != expected || chunk.flat_data == nullptr) {
    Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "flat");
    v.offending_value = static_cast<double>(chunk.flat_size);
    v.limit_value = static_cast<double>(expected);
    return Result<void, Violation>::err(v);
  }

  // 4. Optional controller-native -> physical scale for CARTESIAN_DELTA.
  // Empty means identity (physical-unit policies and old publishers).
  if (chunk.cartesian_delta_scale_size > 0) {
    if (mode != ControlMode::kCartesianDelta || chunk.cartesian_delta_scale_size != per_row ||
        chunk.cartesian_delta_scale == nullptr) {
      Violation v =
          make_controller_violation(ControllerSubKind::kInvalidScale, "cartesian_delta_scale");
      v.offending_value = static_cast<double>(chunk.cartesian_delta_scale_size);
      v.limit_value = static_cast<double>(per_row);
      return Result<void, Violation>::err(v);
    }
    for (std::size_t i = 0; i < chunk.cartesian_delta_scale_size; ++i) {
      const double scale = chunk.cartesian_delta_scale[i];
      if (!is_finite(scale) || scale <= 0.0) {
        Violation v =
            make_controller_violation(ControllerSubKind::kInvalidScale, "cartesian_delta_scale");
        v.offending_value = scale;
        v.limit_value = 0.0;
        v.joint_index = static_cast<std::uint16_t>(i);
        return Result<void, Violation>::err(v);
      }
    }
  }

  // 5. NaN / Inf scan on the whole flat[].
  for (std::size_t i = 0; i < chunk.flat_size; ++i) {
    if (!is_finite(chunk.flat_data[i])) {
      Violation v = make_controller_violation(ControllerSubKind::kNanInAction, "flat");
      v.offending_value = chunk.flat_data[i];
      v.joint_index = per_row > 0 ? static_cast<std::uint16_t>(i % per_row) : 0;
      v.horizon_step = per_row > 0 ? static_cast<std::uint16_t>(i / per_row) : 0;
      return Result<void, Violation>::err(v);
    }
  }

  // 6. Per-step / per-joint enforcement keyed off control_mode.

  switch (mode) {
  case ControlMode::kJointPosition:
  case ControlMode::kJointTrajectory: {
    // JOINT_TRAJECTORY shares JOINT_POSITION's wire shape exactly (a
    // [horizon][n_dof] matrix of per-joint position targets --
    // ROSPublishingHAL._flatten_action_payload and
    // ManifestHALLifecycleNode._on_safe_action both already treat the two
    // modes identically) and the same per-joint position envelope applies
    // per waypoint.
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      for (std::size_t j = 0; j < envelope.n_dof; ++j) {
        const double v = chunk.flat_data[s * envelope.n_dof + j];
        if (v < envelope.joint_position_min[j] || v > envelope.joint_position_max[j]) {
          Violation viol{};
          viol.kind = ViolationKind::kWorkspace;
          viol.joint_index = static_cast<std::uint16_t>(j);
          viol.horizon_step = s;
          viol.offending_value = v;
          viol.limit_value = (v < envelope.joint_position_min[j]) ? envelope.joint_position_min[j]
                                                                  : envelope.joint_position_max[j];
          viol.set_field("joint_position");
          return Result<void, Violation>::err(viol);
        }
      }
    }
    break;
  }
  case ControlMode::kJointVelocity: {
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      for (std::size_t j = 0; j < envelope.n_dof; ++j) {
        const double v = chunk.flat_data[s * envelope.n_dof + j];
        const double cap = envelope.joint_velocity_max[j];
        if (std::abs(v) > cap) {
          Violation viol{};
          viol.kind = ViolationKind::kWorkspace;
          viol.joint_index = static_cast<std::uint16_t>(j);
          viol.horizon_step = s;
          viol.offending_value = v;
          viol.limit_value = cap;
          viol.set_field("joint_velocity");
          return Result<void, Violation>::err(viol);
        }
      }
    }
    break;
  }
  case ControlMode::kJointTorque: {
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      for (std::size_t j = 0; j < envelope.n_dof; ++j) {
        const double v = chunk.flat_data[s * envelope.n_dof + j];
        const double cap = std::min(envelope.joint_torque_max[j], envelope.max_torque_nm);
        if (std::abs(v) > cap) {
          Violation viol{};
          viol.kind = ViolationKind::kForce;
          viol.joint_index = static_cast<std::uint16_t>(j);
          viol.horizon_step = s;
          viol.offending_value = v;
          viol.limit_value = cap;
          viol.set_field("joint_torque");
          return Result<void, Violation>::err(viol);
        }
      }
    }
    break;
  }
  case ControlMode::kCartesianPose: {
    // Each step encodes (xyzw quaternion, xyz position) — 7 floats.
    // For v1 we only check the position against the workspace AABB
    // when it's set; quaternion bounds are out of scope.
    if (!envelope.workspace_box.set) {
      break;
    }
    // The cartesian flat layout is one 7-vec per step; chunk.n_dof
    // carries that row width (per_row), never the robot's joint count.
    const std::size_t per_step = per_row;
    if (per_step < 7) {
      // Not a well-formed Cartesian chunk — fall through to dim-mismatch.
      Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "cartesian_pose");
      return Result<void, Violation>::err(v);
    }
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      const double* p = chunk.flat_data + s * per_step + 4;  // skip xyzw
      for (std::size_t axis = 0; axis < 3; ++axis) {
        if (p[axis] < envelope.workspace_box.min_xyz[axis] ||
            p[axis] > envelope.workspace_box.max_xyz[axis]) {
          Violation viol{};
          viol.kind = ViolationKind::kWorkspace;
          viol.joint_index = static_cast<std::uint16_t>(axis);
          viol.horizon_step = s;
          viol.offending_value = p[axis];
          viol.limit_value = (p[axis] < envelope.workspace_box.min_xyz[axis])
                                 ? envelope.workspace_box.min_xyz[axis]
                                 : envelope.workspace_box.max_xyz[axis];
          viol.set_field("workspace_xyz");
          return Result<void, Violation>::err(viol);
        }
      }
    }
    break;
  }
  case ControlMode::kCartesianTwist: {
    // Each step encodes (vx, vy, vz, wx, wy, wz). Bound linear speed
    // against max_ee_speed_m_s and angular speed against
    // max_ee_angular_speed_rad_s.
    const std::size_t per_step = per_row;
    if (per_step != 6) {  // a wider row would carry columns nothing below bounds
      Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "cartesian_twist");
      v.offending_value = static_cast<double>(per_step);
      v.limit_value = 6.0;
      return Result<void, Violation>::err(v);
    }
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      const double* p = chunk.flat_data + s * per_step;
      const double linear_speed = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      if (linear_speed > envelope.max_ee_speed_m_s) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;  // speed-induced
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = linear_speed;
        viol.limit_value = envelope.max_ee_speed_m_s;
        viol.set_field("ee_speed");
        return Result<void, Violation>::err(viol);
      }
      const double angular_speed = std::sqrt(p[3] * p[3] + p[4] * p[4] + p[5] * p[5]);
      if (angular_speed > envelope.max_ee_angular_speed_rad_s) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = angular_speed;
        viol.limit_value = envelope.max_ee_angular_speed_rad_s;
        viol.set_field("ee_angular_speed");
        return Result<void, Violation>::err(viol);
      }
    }
    break;
  }
  case ControlMode::kBodyTwist: {
    // Each step encodes (vx, vy, vz, wx, wy, wz) for the mobile base.
    // Bound linear speed against max_base_linear_speed_m_s and angular
    // speed against max_base_angular_speed_rad_s. Both default to
    // kPosInfinity (no bound declared) so a robot.yaml that never sets
    // them behaves exactly as before this check existed.
    const std::size_t per_step = per_row;
    if (per_step != 6) {  // a wider row would carry columns nothing below bounds
      Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "body_twist");
      v.offending_value = static_cast<double>(per_step);
      v.limit_value = 6.0;
      return Result<void, Violation>::err(v);
    }
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      const double* p = chunk.flat_data + s * per_step;
      const double linear_speed = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
      if (linear_speed > envelope.max_base_linear_speed_m_s) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;  // speed-induced
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = linear_speed;
        viol.limit_value = envelope.max_base_linear_speed_m_s;
        viol.set_field("base_linear_speed");
        return Result<void, Violation>::err(viol);
      }
      const double angular_speed = std::sqrt(p[3] * p[3] + p[4] * p[4] + p[5] * p[5]);
      if (angular_speed > envelope.max_base_angular_speed_rad_s) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = angular_speed;
        viol.limit_value = envelope.max_base_angular_speed_rad_s;
        viol.set_field("base_angular_speed");
        return Result<void, Violation>::err(viol);
      }
    }
    break;
  }
  case ControlMode::kCartesianDelta: {
    // Each step encodes (dx, dy, dz, rx, ry, rz): a per-step Cartesian
    // translation delta + axis-angle rotation delta. Bound the Euclidean
    // magnitude of each triplet against max_cartesian_step_m /
    // max_cartesian_step_rad, applying the clip(raw, -1, 1) * scale
    // physical-unit derivation when cartesian_delta_scale is set (step 4
    // above already validated its shape/positivity) -- the same formula
    // lifecycle_kernel.cpp's apply path uses, so the magnitude checked
    // here matches what actually reaches the HAL.
    const std::size_t per_step = per_row;
    if (per_step != 6) {  // a wider row would carry columns nothing below bounds
      Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "cartesian_delta");
      v.offending_value = static_cast<double>(per_step);
      v.limit_value = 6.0;
      return Result<void, Violation>::err(v);
    }
    const bool scaled = chunk.cartesian_delta_scale_size > 0;
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      const double* p = chunk.flat_data + s * per_step;
      double d[6];
      for (std::size_t i = 0; i < 6; ++i) {
        const double raw = p[i];
        d[i] = scaled ? std::clamp(raw, -1.0, 1.0) * chunk.cartesian_delta_scale[i] : raw;
      }
      const double mag_xyz = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
      if (mag_xyz > envelope.max_cartesian_step_m) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = mag_xyz;
        viol.limit_value = envelope.max_cartesian_step_m;
        viol.set_field("cartesian_step");
        return Result<void, Violation>::err(viol);
      }
      const double mag_rot = std::sqrt(d[3] * d[3] + d[4] * d[4] + d[5] * d[5]);
      if (mag_rot > envelope.max_cartesian_step_rad) {
        Violation viol{};
        viol.kind = ViolationKind::kForce;
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = mag_rot;
        viol.limit_value = envelope.max_cartesian_step_rad;
        viol.set_field("cartesian_step_rot");
        return Result<void, Violation>::err(viol);
      }
    }
    break;
  }
  case ControlMode::kCompositeMode: {
    // Single scalar per step: a robosuite-specific multiplexer flag,
    // fixed protocol contract [-1, +1] (sim-only) -- not a manifest-
    // derived bound like the others in this switch, so there is no
    // envelope field to read; an out-of-range flag would silently
    // confuse the downstream robosuite controller instead of being
    // caught here.
    const std::size_t per_step = per_row;
    if (per_step < 1) {
      Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "composite_mode");
      return Result<void, Violation>::err(v);
    }
    for (std::uint16_t s = 0; s < chunk.horizon; ++s) {
      const double flag = chunk.flat_data[s * per_step];
      if (flag < -1.0 || flag > 1.0) {
        Violation viol{};
        viol.kind = ViolationKind::kWorkspace;
        viol.joint_index = 0xFFFF;
        viol.horizon_step = s;
        viol.offending_value = flag;
        viol.limit_value = (flag < -1.0) ? -1.0 : 1.0;
        viol.set_field("composite_mode_range");
        return Result<void, Violation>::err(viol);
      }
    }
    break;
  }
  case ControlMode::kGripperBinary:
  case ControlMode::kGripperPosition: {
    // Every value is bounded by the addressed end effector's command range,
    // in that end effector's own convention (a [0,1] fraction, a [-1,1]
    // symmetric command, jaw radians, ...). The skill's convention was
    // matched to it at load time, so the value here is in that unit. An
    // unnamed chunk binds to the robot's only gripper; anything else that
    // resolves to no declared end effector is refused.
    const std::string_view ee(chunk.ee_name == nullptr ? "" : chunk.ee_name, chunk.ee_name_size);
    const std::size_t n_grippers = envelope.gripper_ee_names.size();
    std::size_t idx = n_grippers;
    if (ee.empty()) {
      if (n_grippers == 1) {
        idx = 0;
      }
    } else {
      for (std::size_t i = 0; i < n_grippers; ++i) {
        if (envelope.gripper_ee_names[i] == ee) {
          idx = i;
          break;
        }
      }
    }
    if (idx == n_grippers) {
      Violation v = make_controller_violation(ControllerSubKind::kGripperUnresolved, "gripper_ee");
      v.offending_value = static_cast<double>(n_grippers);
      return Result<void, Violation>::err(v);
    }
    const double lo = envelope.gripper_command_min[idx];
    const double hi = envelope.gripper_command_max[idx];
    for (std::size_t i = 0; i < chunk.flat_size; ++i) {
      const double w = chunk.flat_data[i];
      if (w < lo || w > hi) {
        Violation viol{};
        viol.kind = ViolationKind::kWorkspace;
        viol.joint_index = static_cast<std::uint16_t>(idx);
        viol.horizon_step = per_row > 0 ? static_cast<std::uint16_t>(i / per_row) : 0;
        viol.offending_value = w;
        viol.limit_value = (w < lo) ? lo : hi;
        viol.set_field("gripper_range");
        return Result<void, Violation>::err(viol);
      }
    }
    break;
  }
  case ControlMode::kFootPlacement:
  case ControlMode::kDexHandJoint: {
    // No openral_safety validator wired for these yet; reject until
    // either the C++ kernel or the Python supervisor implements
    // bounds. Surfaces as kDimMismatch so the operator sees a clear
    // "unimplemented" rather than a silent pass-through.
    Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "control_mode");
    v.offending_value = static_cast<double>(chunk.control_mode);
    return Result<void, Violation>::err(v);
  }
  default: {
    // Unknown control_mode — refuse rather than silently passing.
    Violation v = make_controller_violation(ControllerSubKind::kDimMismatch, "control_mode");
    v.offending_value = static_cast<double>(chunk.control_mode);
    return Result<void, Violation>::err(v);
  }
  }

  return Result<void, Violation>::ok();
}

}  // namespace openral_safety_kernel

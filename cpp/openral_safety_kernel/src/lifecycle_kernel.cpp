// SPDX-License-Identifier: Apache-2.0
// SafetyKernelLifecycleNode source.

#include "openral_safety_kernel/lifecycle_kernel.hpp"

#include "openral_safety_kernel/otel.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include <opentelemetry/common/attribute_value.h>
#include <opentelemetry/context/runtime_context.h>
#include <opentelemetry/trace/scope.h>
#include <opentelemetry/trace/span.h>
#include <opentelemetry/trace/tracer.h>
#include <rmw/rmw.h>

#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <lifecycle_msgs/msg/state.hpp>
#include <openral_msgs/msg/attached_collision_primitive.hpp>
#include <rclcpp/qos.hpp>

namespace openral_safety_kernel {

namespace {

// Largest per-component difference (m for translation and half-extents, unit
// rotation-matrix entries) between a re-measured grasp region and the one
// latched at handover that still counts as the same box: float noise only.
constexpr double kGraspRegionLatchNoise = 1e-6;
constexpr double kTwoPi = 6.283185307179586;  // a base yaw delta wraps on it

/// A wire quaternion the kernel may turn into a rotation: finite and unit to
/// 1e-6. `transform_from_translation_quat` reads the all-zero (unset) quaternion
/// as identity, so a box or grid posed by one would sit on the wrong axes —
/// fail-OPEN wherever that geometry exempts or clears anything. Templated on the
/// wire type (`geometry_msgs` Quaternion, reached through `openral_msgs`).
template <typename Quaternion>
bool is_unit_quaternion(const Quaternion& q) noexcept {
  const double norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
  return std::isfinite(norm2) && std::fabs(norm2 - 1.0) <= 1e-6;
}

/// Can the kernel read `msg` as geometry? Each dimension and the cell count fit
/// `max_cells` without wrapping (2^22 * 2^21 * 2^21 is 0 in size_t, and an empty
/// occupancy would then "match" a grid indexed far past its storage), the occupancy
/// matches the shape, and the resolution, origin and orientation are usable: an unset
/// orientation is the all-zero quaternion, which read as identity would put every cell
/// where the robot is not (fail-OPEN). Shared by the world and peer grids.
bool occupancy_grid_usable(const openral_msgs::msg::OccupancyVoxels& msg,
                           std::size_t max_cells) noexcept {
  std::size_t cells = 0;
  const bool shape_ok =
      msg.size_x > 0 && msg.size_y > 0 && msg.size_z > 0 && msg.size_x <= max_cells &&
      msg.size_y <= max_cells && msg.size_z <= max_cells &&
      !__builtin_mul_overflow(static_cast<std::size_t>(msg.size_x), msg.size_y, &cells) &&
      !__builtin_mul_overflow(cells, msg.size_z, &cells);
  return shape_ok && msg.occupancy.size() == cells && cells <= max_cells &&
         std::isfinite(msg.resolution) && msg.resolution > 0.0 && std::isfinite(msg.origin.x) &&
         std::isfinite(msg.origin.y) && std::isfinite(msg.origin.z) &&
         is_unit_quaternion(msg.orientation);
}

/// A distance span attribute, omitted when nothing was measured (the contact-force
/// gate's +infinity): a non-finite number reaches OTLP consumers that JSON cannot carry.
template <typename SpanPtr>
void set_distance_attribute(const SpanPtr& span, const char* key, double value) {
  if (std::isfinite(value)) {
    span->SetAttribute(key, value);
  }
}

/// A distance for a `%g` log field: `nan` when nothing was measured (the contact-force
/// gate's +infinity, no geometric pair), never `inf`. An offline reader parsing the line
/// would take `inf` for a huge clearance (a stop with nothing near it); `nan` says "not
/// evaluated", and a quiet NaN prints without a sign.
double log_distance(double value) noexcept {
  return std::isfinite(value) ? value : std::numeric_limits<double>::quiet_NaN();
}

/// Shortest `estop_reset_cooldown_s` configure accepts: the period at which the E-stop sources
/// repeat an unconfirmed stop (`stop_repeater.REPEAT_PERIOD_S`). Below it a reset is accepted
/// between two repeats, and the next one stops the robot again.
constexpr double kMinEstopResetCooldownS = 0.2;
/// Longest: a day.
constexpr double kMaxEstopResetCooldownS = 86400.0;

bool collision_scalars_usable(const rclcpp_lifecycle::LifecycleNode& node, std::string& error) {
  // Each of these is compared as `distance <= margin` or `age > deadline`: a NaN (and an
  // infinite deadline) switches its check off, a negative margin lets a link reach into what it
  // must clear. `self_collision_margin_m` may be negative and is checked with the model.
  for (const char* name :
       {"world_voxel_margin_m", "attached_collision_margin_m", "attached_contact_tolerance_m",
        "support_witness_max_patch_radius_m", "support_witness_max_penetration_m",
        "collision_seed_dt_s", "collision_predict_lambda", "collision_predict_margin_growth_m"}) {
    const double value = node.get_parameter(name).as_double();
    if (!std::isfinite(value) || value < 0.0) {
      error = std::string(name) + " must be finite and >= 0, got " + std::to_string(value);
      return false;
    }
  }
  for (const char* name : {"collision_state_deadline_ms", "attached_collision_deadline_ms"}) {
    const double value = node.get_parameter(name).as_double();
    if (!std::isfinite(value) || value <= 0.0) {
      error = std::string(name) + " must be finite and > 0, got " + std::to_string(value);
      return false;
    }
  }
  return true;
}

/// Every rotation entry and translation component finite. A wire pose with a
/// non-finite translation or quaternion component decodes to NaN entries here,
/// and NaN geometry yields NaN distances, which a `d <= margin` reads as clear.
bool transform_is_finite(const Transform& x) noexcept {
  return std::all_of(std::begin(x.r), std::end(x.r), [](double v) { return std::isfinite(v); }) &&
         std::isfinite(x.t.x) && std::isfinite(x.t.y) && std::isfinite(x.t.z);
}

/// Escape a string for a JSON string literal (quotes, backslashes, control chars).
std::string json_escape(std::string_view in) {
  std::string out;
  out.reserve(in.size());
  for (const char c : in) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
        out += buf;
      } else {
        out += c;
      }
    }
  }
  return out;
}

bool has_calibration_name(const std::string& reference) noexcept {
  return reference.find_first_not_of(" \t\n\r\f\v") != std::string::npos;
}

const char* workspace_denial_reason(int code) noexcept {
  switch (code) {
  case 0:
    return "not_applicable_or_exempt";
  case 1:
    return "not_hand_link";
  case 2:
    return "hand_speed_over_limit_or_unknown";
  case 3:
    return "hand_lead_over_limit_or_unknown";
  case 4:
    return "cell_center_outside_workspace";
  case 5:
    return "cell_unexplained";
  default:
    return nullptr;
  }
}

rclcpp::QoS chunk_qos() {
  // openral slot dispatcher publishes N chunks/tick on /openral/candidate_action
  // (arm CARTESIAN_DELTA + gripper GRIPPER_POSITION + optional base
  // BODY_TWIST). KEEP_LAST=1 would coalesce back-to-back publishes in one
  // callback batch to only the last slot (arm freezes in deploy_sim while
  // the gripper keeps streaming, since gripper is the LAST slot per tick).
  // Four-slot mobile manipulation + predictive collision can backlog past
  // ten samples; 50 holds twelve complete ticks while staying bounded.
  rclcpp::QoS q(rclcpp::KeepLast(50));
  q.reliable();
  q.durability_volatile();
  return q;
}

rclcpp::QoS estop_qos() {
  rclcpp::QoS q(rclcpp::KeepLast(10));
  q.reliable();
  q.durability_volatile();
  return q;
}

rclcpp::QoS failure_qos() {
  rclcpp::QoS q(rclcpp::KeepLast(50));
  q.reliable();
  q.durability_volatile();
  return q;
}

rclcpp::QoS safety_status_qos() {
  // ADR-0096 — the LATCHED status topic. RELIABLE + TRANSIENT_LOCAL +
  // KEEP_LAST=1 is CLAUDE.md §2's "description/static" profile, deliberately
  // NOT the "safety/e-stop" profile estop_qos()/failure_qos() use above:
  // /openral/safety_status answers "what is true right now", which a
  // late-joining subscriber (a dashboard opened mid-mission, a runner
  // reconnecting after a crash) must be able to read without having
  // witnessed the transition. VOLATILE cannot deliver that by construction.
  rclcpp::QoS q(rclcpp::KeepLast(1));
  q.reliable();
  q.transient_local();
  return q;
}

// Correlation ids for transitions with no chunk behind them (activation,
// external e-stop, operator reset). Named rather than a bare temporary so the
// intent — "we genuinely do not know which skill" — is on the page.
const std::string kNoCorrelationId;  // NOLINT(cert-err58-cpp)

const char* violation_kind_field(ViolationKind k) {
  switch (k) {
  case ViolationKind::kForce:
    return "force";
  case ViolationKind::kWorkspace:
    return "workspace";
  case ViolationKind::kPerception:
    return "perception";
  case ViolationKind::kController:
    return "controller";
  case ViolationKind::kCollision:
    return "collision";
  }
  return "unknown";
}

std::uint8_t violation_kind_constant(ViolationKind k) {
  // Mirrors openral_msgs/FailureTrigger constants.
  switch (k) {
  case ViolationKind::kForce:
    return 1;  // KIND_FORCE
  case ViolationKind::kWorkspace:
    return 2;  // KIND_WORKSPACE
  case ViolationKind::kPerception:
    return 3;  // KIND_PERCEPTION
  case ViolationKind::kController:
    return 5;  // KIND_CONTROLLER
  case ViolationKind::kCollision:
    return 10;  // KIND_COLLISION
  }
  return 5;
}

/// Rigid-transform algebra for the #418 K4 union (ingest path only).
Transform rigid_compose(const Transform& a, const Transform& b) noexcept {
  Transform out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.r[i * 3 + j] =
          a.r[i * 3] * b.r[j] + a.r[i * 3 + 1] * b.r[3 + j] + a.r[i * 3 + 2] * b.r[6 + j];
    }
  }
  out.t = Vec3{a.t.x + a.r[0] * b.t.x + a.r[1] * b.t.y + a.r[2] * b.t.z,
               a.t.y + a.r[3] * b.t.x + a.r[4] * b.t.y + a.r[5] * b.t.z,
               a.t.z + a.r[6] * b.t.x + a.r[7] * b.t.y + a.r[8] * b.t.z};
  return out;
}
Transform rigid_inverse(const Transform& x) noexcept {
  Transform out;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out.r[i * 3 + j] = x.r[j * 3 + i];
    }
  }
  out.t = Vec3{-(out.r[0] * x.t.x + out.r[1] * x.t.y + out.r[2] * x.t.z),
               -(out.r[3] * x.t.x + out.r[4] * x.t.y + out.r[5] * x.t.z),
               -(out.r[6] * x.t.x + out.r[7] * x.t.y + out.r[8] * x.t.z)};
  return out;
}

/// Same shape, dimensions and pose to 1e-9: one primitive, not two (#418 K4).
bool same_primitive(const AttachedPrimitiveInput& a, const AttachedPrimitiveInput& b) noexcept {
  const auto near = [](double x, double y) { return std::abs(x - y) <= 1e-9; };
  bool same = a.kind == b.kind && near(a.radius, b.radius) && near(a.half_length, b.half_length) &&
              near(a.half_extents.x, b.half_extents.x) &&
              near(a.half_extents.y, b.half_extents.y) &&
              near(a.half_extents.z, b.half_extents.z) &&
              near(a.pose_in_object.t.x, b.pose_in_object.t.x) &&
              near(a.pose_in_object.t.y, b.pose_in_object.t.y) &&
              near(a.pose_in_object.t.z, b.pose_in_object.t.z);
  for (int k = 0; k < 9 && same; ++k) {
    same = near(a.pose_in_object.r[k], b.pose_in_object.r[k]);
  }
  return same;
}

/// Decode one wire `AttachedCollisionPrimitive` into the kernel's input record.
///
/// Shared by attached-payload ingest and the declared place target's geometry
/// (ADR-0098) so both interpret the same wire shape identically. Returns
/// false (fail-closed) on an unknown SHAPE_* tag or too few dimensions for
/// the tag given.
/// Copy a primitive's optional stage-2 refinement off the wire (#266).
///
/// Shape only — nothing here is interpreted. `ingest_attached_objects` proves
/// the refinement is inside the primitive's own box before any of it is used,
/// and silently drops what it cannot prove. A malformed refinement therefore
/// leaves `has_tight` false and the primitive is checked as the plain box, so
/// a producer publishing nonsense cannot make the kernel's broad-phase window
/// skip a cell.
///
/// It cannot prove the refinement bounds the real payload — the kernel never
/// sees a mesh — but that is not a trust this decode adds: `shape_dimensions`
/// is producer-supplied on the same message under the same trust, so a
/// producer able to lie here could already lie there. See `accept_tight`.
void decode_tight_geometry(const openral_msgs::msg::AttachedCollisionPrimitive& prim,
                           AttachedPrimitiveInput& out) {
  out.has_tight = false;
  out.hull_vertices.clear();
  if (prim.tight_dop_lo.size() != static_cast<std::size_t>(kDopAxes) ||
      prim.tight_dop_hi.size() != static_cast<std::size_t>(kDopAxes) ||
      prim.tight_hull_vertices.size() % 3 != 0) {
    return;
  }
  for (int i = 0; i < kDopAxes; ++i) {
    out.dop_lo[i] = prim.tight_dop_lo[static_cast<std::size_t>(i)];
    out.dop_hi[i] = prim.tight_dop_hi[static_cast<std::size_t>(i)];
  }
  // Bounded before a byte is reserved: `tight_hull_vertices` is an unbounded
  // `float64[]` and this runs inside the safety node's subscriber. Past the
  // budget the vertices are worthless anyway (`accept_tight` keeps the slabs
  // and runs stage 1), so decoding them would be an unbounded allocation in
  // exchange for nothing.
  const std::size_t n = prim.tight_hull_vertices.size() / 3;
  if (n > static_cast<std::size_t>(kMaxTightHullVertices)) {
    out.has_tight = true;  // the slabs above still stand; stage 1 only
    return;
  }
  out.hull_vertices.reserve(n);
  for (std::size_t v = 0; v < n; ++v) {
    out.hull_vertices.push_back(Vec3{prim.tight_hull_vertices[3 * v],
                                     prim.tight_hull_vertices[3 * v + 1],
                                     prim.tight_hull_vertices[3 * v + 2]});
  }
  out.has_tight = true;
}

bool decode_attached_primitive(const openral_msgs::msg::AttachedCollisionPrimitive& prim,
                               AttachedPrimitiveInput& out) {
  const std::size_t n_dims = prim.shape_dimensions.size();
  if (prim.shape_type == openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_SPHERE) {
    if (n_dims < 1) {
      return false;
    }
    out.kind = AttachedShapeKind::kSphere;
    out.radius = prim.shape_dimensions[0];
    out.half_length = 0.0;
  } else if (prim.shape_type == openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_CAPSULE) {
    if (n_dims < 2) {
      return false;
    }
    out.kind = AttachedShapeKind::kCapsule;
    out.radius = prim.shape_dimensions[0];
    // The wire carries the full central-segment length; the kernel capsule uses
    // the half-length convention.
    out.half_length = 0.5 * prim.shape_dimensions[1];
  } else if (prim.shape_type == openral_msgs::msg::AttachedCollisionPrimitive::SHAPE_BOX) {
    if (n_dims < 3) {
      return false;
    }
    out.kind = AttachedShapeKind::kBox;
    out.half_extents =
        Vec3{prim.shape_dimensions[0], prim.shape_dimensions[1], prim.shape_dimensions[2]};
  } else {
    return false;
  }
  out.pose_in_object = transform_from_translation_quat(
      prim.pose_in_object.position.x, prim.pose_in_object.position.y,
      prim.pose_in_object.position.z, prim.pose_in_object.orientation.x,
      prim.pose_in_object.orientation.y, prim.pose_in_object.orientation.z,
      prim.pose_in_object.orientation.w);
  if (!transform_is_finite(out.pose_in_object)) {
    return false;
  }
  decode_tight_geometry(prim, out);
  // Issue #418 OT-10 amendment: the evidence behind the primitive. 0 and every code this kernel
  // does not know is FALLBACK, which explains nothing.
  out.source = prim.geometry_source == 1   ? PrimitiveSource::kMeasured
               : prim.geometry_source == 2 ? PrimitiveSource::kGrown
                                           : PrimitiveSource::kFallback;
  return true;
}

}  // namespace

// Log lines made during a check and written when the check is over, so that a stop found by
// the same check never waits for them. Allocates nothing.
class LateLines {
public:
  explicit LateLines(rclcpp::Logger logger) : logger_(std::move(logger)) {}
  ~LateLines() {
    for (std::size_t i = 0; i < n_; ++i) {
      const char* const text = lines_[i].text.data();
      if (lines_[i].warn) {
        RCLCPP_WARN(logger_, "%s", text);
      } else {
        RCLCPP_INFO(logger_, "%s", text);
      }
    }
    if (lost_ > 0) {
      RCLCPP_WARN(logger_, "safety.lines_lost n=%zu: too many in one check", lost_);
    }
  }
  LateLines(const LateLines&) = delete;
  LateLines& operator=(const LateLines&) = delete;
  LateLines(LateLines&&) = delete;
  LateLines& operator=(LateLines&&) = delete;

  __attribute__((format(printf, 2, 3))) void info(const char* format, ...) noexcept {
    va_list args;
    va_start(args, format);
    add(false, format, args);
    va_end(args);
  }
  __attribute__((format(printf, 2, 3))) void warn(const char* format, ...) noexcept {
    va_list args;
    va_start(args, format);
    add(true, format, args);
    va_end(args);
  }

private:
  struct Line {
    std::array<char, 512> text;
    bool warn;
  };

  void add(bool warn, const char* format, va_list args) noexcept {
    if (n_ == lines_.size()) {
      ++lost_;
      return;
    }
    Line& line = lines_[n_++];
    std::vsnprintf(line.text.data(), line.text.size(), format, args);
    line.warn = warn;
  }

  rclcpp::Logger logger_;
  std::array<Line, 16> lines_;  // left unset on purpose: made once per chunk
  std::size_t n_{0};
  std::size_t lost_{0};
};

SafetyKernelLifecycleNode::SafetyKernelLifecycleNode(const std::string& node_name,
                                                     const rclcpp::NodeOptions& options)
    : rclcpp_lifecycle::LifecycleNode(node_name, options) {
  // CLAUDE.md §1.4: declare parameters at construction; don't depend on
  // launch-file presence.
  this->declare_parameter<double>("estop_reset_cooldown_s", kDefaultEstopResetCooldownSec);
  // Where a stop outlives this process (stop_record.hpp). Empty: only a restart of the node
  // inside this process keeps it. The launch names a file on real hardware.
  this->declare_parameter<std::string>("stop_record_file", "");
  // The same robot's records under its other name (with its serial, or without): a path, `*`
  // allowed in the file name. One that does not say "clear" starts this process latched too,
  // until a reset. Read only with a `stop_record_file`.
  this->declare_parameter<std::string>("other_stop_records", "");
  // What earlier deploys of this robot left behind that did not end as a person asked
  // (openral_core.start_record.UnplannedEndRecord). Each one that still exists starts this kernel
  // latched, with the reason in it. A reset deletes them.
  this->declare_parameter<std::vector<std::string>>("unplanned_end_records",
                                                    std::vector<std::string>{});
  // #847 operator jog: a person moves one joint at a time out of a latched stop,
  // every step through every open check, a refused step dropped without a latch.
  // Off by default; sim and real. `jog_control_period_s` is the HAL's row period
  // (the jog speed cap is per row) and is required when enabled.
  this->declare_parameter<bool>("jog_enabled", false);
  this->declare_parameter<double>("jog_max_step_rad", 0.02);
  this->declare_parameter<double>("jog_max_speed_rad_s", 0.1);
  this->declare_parameter<double>("jog_control_period_s", 0.0);
  // How long one joint-position row lasts at the HAL (the launch passes 1 /
  // `control_freq_hz`). Only measures each row's step against `joint_velocity_max`
  // (`measure_steps`); no row is refused or changed. 0 = off.
  this->declare_parameter<double>("step_row_period_s", 0.0);
  this->declare_parameter<double>("jog_idle_timeout_s", 60.0);
  // Joints a jog row holds within their last published command's rows, not at measured:
  // the grippers (the launch passes every `role: gripper` joint). A jaw closed on an object
  // measures open of its command; holding it at measured would let go of the object.
  this->declare_parameter<std::vector<std::string>>("jog_hold_command_joints",
                                                    std::vector<std::string>{});
  this->declare_parameter<std::int64_t>("chunk_validation_deadline_us",
                                        kDefaultChunkValidationDeadlineUs);

  // Parameter-based envelope source (2026-05-24). The
  // Python `deploy_e2e.launch.py` unpacks `robots/<id>/robot.yaml` via
  // Pydantic, calls
  // `openral_safety.envelope_loader.kernel_params_from_envelope`, and
  // forwards each field as a ROS parameter here. There is exactly one
  // transport: ROS parameters. The flat-YAML `envelope_file:=PATH`
  // path the kernel had before this is gone.
  this->declare_parameter<std::int64_t>("n_dof", 0);
  this->declare_parameter<std::string>("robot_name", "");
  this->declare_parameter<std::string>("rskill_id", "");
  this->declare_parameter<std::string>("skill_revision", "");
  this->declare_parameter<std::vector<double>>("joint_position_min", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("joint_position_max", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("joint_velocity_max", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("joint_torque_max", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("workspace_box_min_xyz", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("workspace_box_max_xyz", std::vector<double>{});
  this->declare_parameter<double>("max_ee_speed_m_s", kPosInfinity);
  this->declare_parameter<double>("max_ee_accel_m_s2", kPosInfinity);
  this->declare_parameter<double>("max_ee_angular_speed_rad_s", kPosInfinity);
  this->declare_parameter<double>("max_force_n", kPosInfinity);
  this->declare_parameter<double>("max_torque_nm", kPosInfinity);
  this->declare_parameter<double>("contact_force_threshold_n", kPosInfinity);
  this->declare_parameter<double>("max_base_linear_speed_m_s", kPosInfinity);
  this->declare_parameter<double>("max_base_angular_speed_rad_s", kPosInfinity);
  this->declare_parameter<double>("max_cartesian_step_m", kPosInfinity);
  this->declare_parameter<double>("max_cartesian_step_rad", kPosInfinity);
  this->declare_parameter<bool>("deadman_required", false);
  this->declare_parameter<std::vector<std::string>>("gripper_ee_names", std::vector<std::string>{});
  this->declare_parameter<std::vector<double>>("gripper_command_min", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("gripper_command_max", std::vector<double>{});

  // Self-collision model. Disabled unless the launch emits a
  // populated model (openral_safety.envelope_loader.collision_params_from_*).
  // Flat parallel arrays mirror the per-joint envelope arrays above.
  this->declare_parameter<bool>("self_collision_enabled", false);
  this->declare_parameter<double>("self_collision_margin_m", 0.0);
  this->declare_parameter<std::int64_t>("collision_n_links", 0);
  this->declare_parameter<std::vector<std::int64_t>>("collision_parent",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_joint_kind",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_dof_index",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_origin_xyzrpy", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_axis", std::vector<double>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_capsule_link",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_capsule_radius", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_capsule_half_length",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_capsule_origin_xyzrpy",
                                               std::vector<double>{});
  // OBB primitive for blocky links (e.g. SO-ARM base; issue #84).
  this->declare_parameter<std::vector<std::int64_t>>("collision_box_link",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_box_half_extents", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_box_origin_xyzrpy",
                                               std::vector<double>{});
  // Tight geometry refining a subset of those OBBs for the world-voxel check
  // only (a 26-DOP, plus an exact convex hull when it fits the kernel's vertex
  // budget). CSR-shaped: `collision_box_hull` is parallel to
  // `collision_box_link`; the `collision_hull_*` arrays are indexed by it.
  // Empty means every box keeps the shipped `box_box_distance` narrow phase.
  this->declare_parameter<std::vector<std::int64_t>>("collision_box_hull",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_hull_dop_lo", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_hull_dop_hi", std::vector<double>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_hull_vertex_first",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_hull_vertex_count",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_hull_vertices", std::vector<double>{});
  // Mimic joints (`RobotDescription.mimic_joints`, the URDF `<mimic>`): a link
  // of `collision_joint_kind` 3/4 reads the column `collision_dof_index` names
  // and moves by `multiplier * q + offset`. Per link, parallel to
  // `collision_parent`; empty = no mimic link (identity for every link).
  this->declare_parameter<std::vector<double>>("collision_mimic_multiplier", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("collision_mimic_offset", std::vector<double>{});
  // Gripper calibration curves (`JointSpec.urdf_curve`, issue #533): link i reads
  // its column through the curve of `collision_curve_point_count[i]` flat
  // (value, urdf value) pairs from pair `collision_curve_point_first[i]` (-1 =
  // none) of `collision_curve_points`, before any mimic relation. Empty = no curve.
  this->declare_parameter<std::vector<std::int64_t>>("collision_curve_point_first",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_curve_point_count",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<double>>("collision_curve_points", std::vector<double>{});
  this->declare_parameter<std::vector<std::int64_t>>("collision_allowed_pairs",
                                                     std::vector<std::int64_t>{});
  this->declare_parameter<std::vector<std::string>>("collision_link_names",
                                                    std::vector<std::string>{});
  // A scene's carrier links (e.g. a tote on the lift). What it carries rests in it by
  // design, so neither the WORLD grid (its contents) nor an attached payload, held or
  // frozen after release (lifted out of it, or released into it), is checked against them.
  // The arms (self-collision) and the peer grid still are. An unknown name, or any name
  // with hal_mode != "sim" (until Safety-WG review), is refused at configure.
  this->declare_parameter<std::vector<std::string>>("collision_carrier_links",
                                                    std::vector<std::string>{});

  // Issue #373 — external joint-torque observer (collision tier). Off unless
  // the launch emits a model (openral_safety.envelope_loader
  // .collision_params_from_description, from RobotDescription.force_observer).
  // Per-link arrays are parallel to `collision_parent`; the joint arrays
  // describe the joint INTO that link. `joint_external_torque_max` is the
  // envelope's per-dof ceiling (N·m, 0 = not monitored).
  this->declare_parameter<bool>("force_observer_enabled", false);
  this->declare_parameter<double>("force_observer_gain_per_s", 50.0);
  this->declare_parameter<double>("force_observer_coulomb_velocity_rad_s", 0.05);
  this->declare_parameter<double>("force_observer_limit_margin_rad", 0.02);
  this->declare_parameter<std::vector<double>>("force_observer_gravity",
                                               std::vector<double>{0.0, 0.0, -9.81});
  this->declare_parameter<std::vector<double>>("force_observer_link_mass", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_link_com", std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_link_inertia",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_joint_armature",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_joint_viscous",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_joint_coulomb",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("force_observer_joint_offset",
                                               std::vector<double>{});
  this->declare_parameter<std::vector<double>>("joint_external_torque_max", std::vector<double>{});

  // Voxel phase — dense occupancy-grid world check (octomap path).
  this->declare_parameter<bool>("world_voxel_enabled", false);
  this->declare_parameter<double>("world_voxel_margin_m", 0.0);
  this->declare_parameter<double>("world_voxel_deadline_ms", 500.0);
  // How old the sensor data behind the grid may be at check time, from the
  // grid's `source_stamp` (the capture stamp of the newest cloud in the
  // octree). The deadline above is measured from receipt and cannot see the
  // pipeline's latency; this one can. A grid with no `source_stamp` is stale.
  // There is no "off": with the world check enabled, configure refuses a
  // budget outside (0, kMaxWorldVoxelDataAgeBudgetMs] and a deadline outside
  // (0, kMaxWorldVoxelDeadlineMs], so a node launched directly (not through
  // `openral deploy`) is held to DeployRuntime's caps too.
  this->declare_parameter<double>("world_voxel_data_age_budget_ms",
                                  kDefaultWorldVoxelDataAgeBudgetMs);
  // Sized by the ROBOT, not by taste: must cover wherever the kernel-checked
  // geometry can reach — a ball on a lattice-aligned grid (axes are the
  // map's, turn relative to base, so a base-aligned box isn't invariant).
  // panda_mobile's checked arm reaches 1016 mm from grid centre; deploy
  // launch covers 1.05 m, 85^3 = 614125 cells at sim's 25 mm resolution
  // (includes the one lattice-snap cell per axis).
  //
  // Previous cap 262144 (1.6 m at 25 mm = 64^3) was sized to the sim box, not
  // the robot — left the arm reaching 124 mm outside the published grid,
  // unchecked.
  //
  // Cost is dominated by the attached-contact baseline, not occupancy:
  // attached_contact_distance_ is attached_max_objects x 8 B/cell vs
  // occupancy's 1 B/cell — this default reserves ~40 MB, 39 MB of it that
  // baseline. Sparse storage is the lever if that ever binds.
  this->declare_parameter<std::int64_t>("world_voxel_max_cells", 614125);
  // Peer phase (ADR-0137): the other robots of the workcell on /openral/peer_voxels,
  // checked with no exemption. Needs the world grid (same lattice cap and frame).
  this->declare_parameter<bool>("peer_voxel_enabled", false);
  this->declare_parameter<double>("peer_voxel_deadline_ms", kDefaultPeerVoxelDeadlineMs);
  this->declare_parameter<double>("peer_voxel_data_age_budget_ms",
                                  kDefaultPeerVoxelDataAgeBudgetMs);

  // Attached-payload phase — grasped objects carried on
  // /openral/world_state_fast (ADR-0092). Each object leaves world occupancy
  // (openral_octomap_bridge clears its own cells from /openral/world_voxels
  // off this same message; the kernel exempts nothing itself) and is
  // re-checked as collision-active robot geometry (vs world, voxels, and the
  // robot's own links except attach link + touch links). Fixed-capacity
  // caps: over-capacity, unknown-link, or malformed attachment fails closed
  // (next candidate dropped until a clean message lands). Each object owns
  // one identity/attach link/touch-link set but may carry several
  // primitives; object/primitive/touch-link caps enforce independently.
  this->declare_parameter<bool>("attached_collision_enabled", false);
  this->declare_parameter<double>("attached_collision_margin_m", 0.0);
  // Consecutive advisory refusals (#176) before the kernel treats the next
  // one as an ordinary latched stop. 0 disables the band entirely (exact
  // pre-#176 behaviour) — set that if a deployment wants no part of it.
  //
  // 3 is small on purpose: the band exists so an ARRIVED place is not an
  // operator-reset event, not to let a skill push repeatedly. A skill that
  // can't clear the band in three attempts isn't grazing the receptacle;
  // the fourth refusal latches.
  this->declare_parameter<std::int64_t>("place_advisory_max_consecutive", 3);
  // A carried payload touching the world refuses the chunk, never latches: the e-stop is
  // for the robot's own links. Off (false) keeps every world contact a latched stop.
  this->declare_parameter<bool>("payload_world_contact_refuses", false);

  // Distance-graded velocity scaling (#188). Width of the band ABOVE each
  // check's own gate margin where an accepted chunk is slowed, not passed at
  // full rate. 0 (default) disables the mechanism entirely, reproducing
  // today's behaviour bit-for-bit — the A/B five-round battery earns a
  // non-zero value, not this parameter's existence.
  //
  // scale = exp(k * (slack - proximity)): 1.0 at the band's top,
  // exp(-k * proximity) at the margin. Suggested 0.05 m / 20.0 -> 1.00 to
  // 0.37 across the band.
  this->declare_parameter<double>("collision_scale_proximity_m", 0.0);
  this->declare_parameter<double>("collision_scale_k", 20.0);
  // Floor on the scale. A band that can reach zero does not slow the robot,
  // it stops it without saying so — the deadlock the literature does not
  // settle in either direction (survey §10). The floor is what keeps "graded"
  // from becoming an unlogged stop; the latch below the margin is still the
  // only thing that stops the robot.
  this->declare_parameter<double>("collision_scale_min", 0.1);

  this->declare_parameter<double>("attached_collision_deadline_ms", 500.0);
  // Physical slack added to an ATTESTED support-contact depth (ADR-0092 D6) —
  // FK and pose noise, not voxel quantisation, which the witness predicate
  // accounts for geometrically. 1 mm is the honest physical figure; there is no
  // longer any reason to raise it to the voxel size in simulation.
  this->declare_parameter<double>("attached_contact_tolerance_m", 0.001);
  // Bounds on what a layer-2 attestation may claim. A witness beyond these
  // fails the whole attachment message closed.
  this->declare_parameter<double>("support_witness_max_patch_radius_m", 0.5);
  this->declare_parameter<double>("support_witness_max_penetration_m", 0.01);
  this->declare_parameter<std::int64_t>("attached_max_objects", 8);
  this->declare_parameter<std::int64_t>("attached_max_primitives", 16);
  this->declare_parameter<std::int64_t>("attached_max_touch_links", 32);
  // Grasp-target exemption (ADR-0115 draft, hazard HZ-0115; Safety-WG review
  // pending). Default OFF: nothing is exempt and the world-voxel check is
  // unchanged. When on, `grasp_contact_links` is the launch-derived allowlist
  // (the manifest's `role: gripper` joints' child links); a declaration may
  // exempt only links on it, and an unknown name fails configure.
  this->declare_parameter<bool>("grasp_allowance_enabled", false);
  this->declare_parameter<std::vector<std::string>>("grasp_contact_links",
                                                    std::vector<std::string>{});
  // How old a producer-measured region (`region.stamp_ns`) may be and still
  // exempt anything — grasp target and place target respectively. Regions are
  // perceived from the voxel map, so the declaration's own `timeout_s` (up to
  // 120 s) is no bound on the measurement. 0 = derive 2 x world_voxel_deadline;
  // configure refuses a resolved value outside (0, kMaxRegionMeasurementAgeS]
  // while the matching allowance is enabled.
  this->declare_parameter<double>("grasp_region_max_age_s", 0.0);
  // Issue #418 (hazard OT-6 amendment; Safety-WG review pending): fixed jaws that
  // are body links (the manifest's `fixed_jaw_link`, the SO-101's `gripper`). Read
  // ONLY into the hands handed to a loaded ADR-0121 exemption provider (whose tracked
  // grasp rule may exempt them like the hand's fingers); the open kernel never exempts
  // by them, and `grasp_contact_links` is unchanged. Configure refuses a name that is
  // no collision link, a hand of these alone, or any name without a provider.
  this->declare_parameter<std::vector<std::string>>("tracked_grasp_extra_contact_links",
                                                    std::vector<std::string>{});
  // The declared static geometry as base-frame surface points, one `x y z` per
  // line — the SAME file the octomap bridge marks into every grid
  // (`static_points_file`). The kernel marks it on each grid and hands the cells to a
  // loaded exemption provider, so its rules know which cells are a declared static
  // collider. "" = none declared.
  this->declare_parameter<std::string>("static_points_file", "");
  this->declare_parameter<double>("place_region_max_age_s", 0.0);
  // Manipulation-workspace contact (issue #349, draft; Safety-WG review
  // pending). Default OFF. When on: a hand link (`workspace_contact_links`, the
  // launch-derived hand links — gripper leaders, mimic followers and the link
  // carrying them) inside the live grasp declaration's producer-confirmed
  // `workspace_region` does not trip the world-voxel check while the hand's
  // speed is at most `workspace_contact_max_speed_mps` AND its lead over the
  // measured pose is at most `workspace_contact_max_lead_m`. The speed is the
  // MEASURED hand speed (/joint_states velocity over one
  // `workspace_contact_control_period_s`); without a fresh measured velocity,
  // the commanded speed (row spacing, row 0 from the previously accepted
  // command while fresh) is the fallback.
  // No default the kernel would silently use: enabled with a speed, lead or
  // period that is not finite and > 0 (lead also <= kMaxWorkspaceContactLeadM)
  // refuses configure, as does enabled without `grasp_allowance_enabled`.
  this->declare_parameter<bool>("workspace_contact_enabled", false);
  // The HAL mode the graph runs (`sim` | `real`). The workspace rule is sim-only until
  // Safety-WG review, and the kernel enforces that itself rather than trusting every
  // launch to (#349 review). Defaults to real: an unset mode never arms a sim-only rule.
  this->declare_parameter<std::string>("hal_mode", "real");
  // ADR-0121: the exemption provider (a pluginlib class deriving
  // `openral_safety_kernel::ExemptionProvider`). Empty = none, today's verdicts. Sim only.
  // `exemption_provider_links` is the kernel's own relaxable-link mask (the manifest's hand
  // links, derived by the launch); the provider is never asked about any other link.
  this->declare_parameter<std::string>("exemption_provider", "");
  this->declare_parameter<std::vector<std::string>>("exemption_provider_links",
                                                    std::vector<std::string>{});
  this->declare_parameter<std::vector<std::string>>("workspace_contact_links",
                                                    std::vector<std::string>{});
  this->declare_parameter<double>("workspace_contact_max_speed_mps", 0.0);
  // The window a reported joint velocity is corroborated over by its measured positions
  // (`JointRateWindow`); 0 (default) = the previous message only. Less conservative than 0:
  // the launch sets it only with the sim-only workspace contact rule. Safety-WG review owed.
  this->declare_parameter<double>("workspace_speed_window_s", 0.0);
  this->declare_parameter<double>("workspace_contact_max_lead_m", 0.0);
  // The gripper (jaw) joints, from the manifest's `role: gripper` joints: the lead
  // is taken with them at their measured value, so it bounds the ARM's push and
  // not a closing jaw's remaining stroke (a grasp squeeze is bounded by the
  // gripper's own effort limit). Empty = every joint counts (the stricter reading).
  this->declare_parameter<std::vector<std::string>>("workspace_contact_jaw_joints",
                                                    std::vector<std::string>{});
  // Issue #418 K5, the release window of a TRACKED_OBJECT payload a loaded exemption
  // provider decided to release (NOT monotone, hazard OT-7; Safety-WG review pending):
  // the kernel freezes it and keeps the hand exempt against it until it is this far
  // clear by FK or this long has passed. The release DECISION (the jaw-open rule) lives
  // in OpenRAL Pro's provider; without one the kernel never releases.
  this->declare_parameter<double>("tracked_release_clear_m", 0.04);
  this->declare_parameter<double>("tracked_release_timeout_s", 3.0);
  // #349 workspace brake: with the workspace rule on, a position chunk whose only
  // reason to stop is the measured hand speed holds the measured pose instead.
  this->declare_parameter<bool>("workspace_contact_brake_enabled", false);
  // ... and, up to this many consecutive chunks, a command the relaxed check still
  // refuses while the measured pose passes is held too (MoveIt Servo's halt: the
  // command is never executed, the arm stays where it is clear); past it, today's
  // latched stop. 0 = off.
  this->declare_parameter<std::int64_t>("workspace_contact_hold_max_consecutive", 0);
  this->declare_parameter<double>("workspace_contact_control_period_s", 0.0);

  // Measured joint-state seed for non-position collision checks.
  // `collision_joint_names` is the actuated joint order (length n_dof) the
  // launch forwards from the robot manifest; it maps /joint_states names to the
  // action's dof index. `collision_seed_dt_s` is the velocity-integration step
  // (the control period); 0 disables the predictive look-ahead but the reactive
  // measured-config check still runs. `collision_state_deadline_ms` bounds how
  // stale the measured seed may be before a seed-requiring chunk is rejected.
  this->declare_parameter<std::vector<std::string>>("collision_joint_names",
                                                    std::vector<std::string>{});
  this->declare_parameter<double>("collision_seed_dt_s", 0.0);
  this->declare_parameter<double>("collision_state_deadline_ms", 200.0);
  // Dof indices of the planar mobile-base joints (description
  // base_joints). They are zeroed before the base-relative geometric FK so the
  // arm is placed in the base_link frame the world/voxel grid lives in;
  // otherwise FK applies the base's world pose and the arm sits metres outside
  // the local map. Empty for fixed-base arms (no-op).
  this->declare_parameter<std::vector<std::int64_t>>("collision_base_dofs",
                                                     std::vector<std::int64_t>{});
  // Station mode (`update_station`): the base displacement past which every
  // base-frame allowance is retired. Bounded (0, cap]; never off.
  this->declare_parameter<double>("station_motion_translation_m", kDefaultStationTranslationM);
  this->declare_parameter<double>("station_motion_rotation_rad", kDefaultStationRotationRad);

  // Phase 3 — predictive Cartesian look-ahead. EE collision-link index lets
  // the kernel build the arm Jacobian and reconstruct where a CARTESIAN_DELTA
  // chunk's EE deltas drive the arm; <0 (default) disables predictive
  // Cartesian (reactive measured-config check only). Launch derives the
  // index from the robot's EE frame; lambda damps the DLS solve near
  // singularities; margin_growth inflates the collision margin per
  // additional look-ahead step to bound accumulated linearization/DLS
  // residual (first predicted step uses the configured margin); max_steps
  // caps the look-ahead (0 = every row, last step always included).
  this->declare_parameter<std::int64_t>("collision_ee_link_index", -1);
  this->declare_parameter<double>("collision_predict_lambda", 0.05);
  this->declare_parameter<double>("collision_predict_margin_growth_m", 0.01);
  this->declare_parameter<std::int64_t>("collision_predict_max_steps", 0);

  // Registered after every declaration (declare_parameter runs these callbacks,
  // and launch overrides arrive through it). Refuses any change to an existing
  // parameter once the node has left UNCONFIGURED, or ever after a cleanup: a
  // limit loaded from the manifest must not be relaxable over the ROS graph.
  param_guard_ =
      this->add_on_set_parameters_callback([this](const std::vector<rclcpp::Parameter>& params) {
        rcl_interfaces::msg::SetParametersResult result;
        // A declaration adds a parameter and cannot relax one: rclcpp runs this callback before
        // the parameter exists, so `has_parameter` is false. The exemption provider declares its
        // own in `initialize`, which the real state machine runs in CONFIGURING.
        const bool declarations_only =
            std::none_of(params.begin(), params.end(), [this](const rclcpp::Parameter& p) {
              return this->has_parameter(p.get_name());
            });
        result.successful =
            declarations_only ||
            (!params_locked_ && this->get_current_state().id() ==
                                    lifecycle_msgs::msg::State::PRIMARY_STATE_UNCONFIGURED);
        if (!result.successful) {
          result.reason =
              "openral_safety_kernel parameters are fixed after configure; relaunch with new "
              "values instead";
          RCLCPP_WARN(this->get_logger(), "refused runtime change of %zu parameter(s)%s%s",
                      params.size(), params.empty() ? "" : ", first: ",
                      params.empty() ? "" : params.front().get_name().c_str());
        }
        return result;
      });
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::on_configure(const rclcpp_lifecycle::State& state) {
  const CallbackReturn result = configure_from_params(state);
  // A configure that does not succeed leaves the node UNCONFIGURED without running
  // on_cleanup, where the parameter guard would admit sets again: latch, so a peer
  // cannot relax a limit for the retry. New values need a relaunch.
  if (result != CallbackReturn::SUCCESS) {
    params_locked_ = true;
  }
  return result;
}

bool SafetyKernelLifecycleNode::mark_record_running(const std::string& stopped_by,
                                                    std::string& why) {
  const std::string path = this->get_parameter("stop_record_file").as_string();
  std::string error;
  if (!path.empty() && !stop_record_.is_open() && !stop_record_.open(path, error)) {
    why = "the stop record cannot be kept: " + error;
    return false;
  }
  if (!path.empty() && !stop_record_.mark_running(stopped_by)) {
    why = "the stop record cannot be written: '" + path + "': " + std::strerror(errno);
    return false;
  }
  return true;
}

bool SafetyKernelLifecycleNode::restore_stop() {
  const std::string path = this->get_parameter("stop_record_file").as_string();
  if (path.empty()) {
    if (this->get_parameter("hal_mode").as_string() != "sim") {
      RCLCPP_WARN(this->get_logger(), "safety.stop_record off: `stop_record_file` is empty, so a "
                                      "kernel that is restarted forgets a latched stop");
      ever_stopped_ = true;  // the last kernel may have been: `never_stopped` would be a guess
    }
    return true;
  }
  const bool first = !stop_record_.is_open();  // from then on the latch itself knows
  std::string error;
  const bool opened = !first || stop_record_.open(path, error);
  if (!opened && stop_record_.is_busy()) {
    RCLCPP_ERROR(this->get_logger(),
                 "safety.stop_record: %s. Another safety kernel of this robot is running. For a "
                 "second robot of the same model, give each its serial",
                 error.c_str());
    return false;
  }
  // Why this process starts stopped, for the operator (`why`) and, short, for the record of the
  // next one (`by`): the first reason stays through any number of restarts without a reset.
  std::string why;
  std::string by;
  if (first && opened && stop_record_.was_stopped()) {
    by = stop_record_.reason();
    if (stop_record_.was_missing()) {
      why = "no stop record (a first start on this machine, or the file was lost)";
      by = "first start";
    } else if (stop_record_.was_damaged()) {
      why = "the stop record is damaged";
      by = "damaged record";
    } else if (!stop_record_.was_running()) {
      why = "the last safety kernel exited stopped: " + by;
    } else if (by.empty()) {
      why = "the last safety kernel did not exit cleanly";
      by = "unclean exit";
    } else {
      why = "the last safety kernel did not exit cleanly, and had started stopped: " + by;
    }
  }
  if (latched_by_.empty()) {
    latched_by_ = by;
  }
  // Never opened again here: a record that opens only now would go unread.
  std::string unwritable = "the stop record cannot be kept: " + error;
  if (!opened || !mark_record_running(latched_by_, unwritable)) {
    why = unwritable + " (no reset is accepted until it can)" + (why.empty() ? "" : "; " + why);
    if (latched_by_.empty()) {
      latched_by_ = "unwritable record";
    }
  }
  // Looked at here, not at the launch, and only now that this record says "running": of two
  // kernels that start or end at the same time under two names, one sees the other.
  const std::string others = this->get_parameter("other_stop_records").as_string();
  other_stops_ = others.empty() ? std::vector<std::string>{} : records_not_clear(others);
  if (!other_stops_.empty() && !fault_latch_ && why.empty()) {
    why = "this robot may have been stopped when it last ran under another name: '" +
          other_stops_.front() + "' does not say that it ended clean";
    latched_by_ = "another record";
    std::string ignored;  // written a moment ago, and "running" starts the next kernel latched
    mark_record_running(latched_by_, ignored);
  }
  // Oldest first. The first crash says most: a supervisor may have restarted it since.
  std::string unplanned;
  std::size_t later = 0;
  const std::vector<std::string> notes =
      this->get_parameter("unplanned_end_records").as_string_array();
  for (const std::string& note : notes) {
    std::string reason;
    if (!note.empty() && note_exists(note, reason)) {
      other_stops_.push_back(note);
      if (reason.empty()) {
        reason = "nothing readable was noted in '" + note + "'";
      }
      if (unplanned.empty()) {
        unplanned = reason;
      } else {
        ++later;
      }
    }
  }
  if (later > 0) {
    unplanned += " (and " + std::to_string(later) + " later)";
  }
  if (!unplanned.empty() && !fault_latch_) {
    if (why.empty()) {
      latched_by_ = "unplanned end";
      std::string ignored;
      mark_record_running(latched_by_, ignored);
    } else {
      why += "; ";
    }
    why += "a deploy did not end as planned: " + unplanned;
  }
  if (why.empty()) {
    return true;
  }
  fault_latch_ = true;
  last_estop_at_ = std::chrono::steady_clock::now();
  last_drop_reason_ = "restart";
  restored_detail_ = "latched at start: " + why + "; check the robot, then reset";
  RCLCPP_WARN(this->get_logger(),
              "safety.stop_restored %s with `openral estop reset` or /openral/estop_reset",
              restored_detail_.c_str());
  return true;
}

void SafetyKernelLifecycleNode::record_stop_at_exit() {
  const std::string path = this->get_parameter("stop_record_file").as_string();
  if (path.empty()) {
    return;
  }
  std::string error;
  if (!stop_record_.is_open() && (!fault_latch_ || !stop_record_.open(path, error))) {
    if (fault_latch_) {
      RCLCPP_ERROR(this->get_logger(),
                   "safety.stop_record: %s. The next start may not know that this one was stopped",
                   error.c_str());
    }
    return;
  }
  const bool written =
      fault_latch_
          ? stop_record_.mark_stopped(latched_by_.empty() ? last_drop_reason_ : latched_by_)
          : stop_record_.mark_clear();
  if (!written) {
    RCLCPP_ERROR(this->get_logger(), "safety.stop_record: cannot write '%s': %s", path.c_str(),
                 std::strerror(errno));
  }
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::configure_from_params(const rclcpp_lifecycle::State& /*state*/) {
  estop_reset_cooldown_s_ = this->get_parameter("estop_reset_cooldown_s").as_double();
  // NaN, a negative or a value past the clock's nanosecond range makes the cooldown read as
  // already elapsed.
  if (!(estop_reset_cooldown_s_ >= kMinEstopResetCooldownS &&
        estop_reset_cooldown_s_ <= kMaxEstopResetCooldownS)) {
    RCLCPP_ERROR(this->get_logger(), "estop_reset_cooldown_s=%g is outside [%g, %g]",
                 estop_reset_cooldown_s_, kMinEstopResetCooldownS, kMaxEstopResetCooldownS);
    return CallbackReturn::FAILURE;
  }
  if (!restore_stop()) {
    return CallbackReturn::FAILURE;
  }

  // Stand up the OTel TracerProvider before we start handling chunks so
  // the very first ``safety.check`` span lands on the collector. The
  // initializer is idempotent across lifecycle restarts — same-process
  // re-configure returns false and reuses the existing provider.
  otel::initialize_tracing();

  // Load envelope from ROS parameters. The Python
  // `deploy_e2e.launch.py` populates each field from
  // `robots/<id>/robot.yaml` via Pydantic +
  // `openral_safety.envelope_loader.kernel_params_from_envelope`.
  // CLAUDE.md §1.4 — explicit failure, no fallback: when `n_dof=0` the
  // loader returns kUnconfigured and we refuse to leave UNCONFIGURED
  // so a misboot never lets unvalidated chunks reach the HAL.
  envelope_loaded_ = false;
  std::string err;
  const EnvelopeLoadStatus rc = load_envelope_from_ros_parameters(*this, envelope_, err);
  if (rc != EnvelopeLoadStatus::kOk) {
    RCLCPP_ERROR(this->get_logger(), "envelope load failed (%d): %s", static_cast<int>(rc),
                 err.c_str());
    return CallbackReturn::FAILURE;
  }
  envelope_loaded_ = true;
  jog_envelope_ = envelope_;
  RCLCPP_INFO(this->get_logger(), "envelope loaded from ROS params: robot=%s rskill=%s n_dof=%zu",
              envelope_.robot_name.c_str(), envelope_.rskill_id.c_str(), envelope_.n_dof);

  // Load the optional self-collision model. A malformed model when
  // the feature is enabled is a configuration error: refuse to leave
  // UNCONFIGURED rather than run with a broken safety check (§1.4 fail-closed).
  std::string coll_err;
  if (!load_collision_model(coll_err)) {
    RCLCPP_ERROR(this->get_logger(), "self-collision model load failed: %s", coll_err.c_str());
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  if (!load_force_observer(coll_err)) {
    RCLCPP_ERROR(this->get_logger(), "force observer load failed: %s", coll_err.c_str());
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  // Grasp-target exemption allowlist (ADR-0115 draft). Resolved against the
  // loaded collision link names; a name the model does not know is a
  // misconfiguration of a safety surface and refuses configure rather than
  // silently exempting nothing (or, worse, the wrong index).
  grasp_allowance_enabled_ = this->get_parameter("grasp_allowance_enabled").as_bool();
  grasp_allowlist_.reset();
  if (grasp_allowance_enabled_) {
    const auto names = this->get_parameter("grasp_contact_links").as_string_array();
    if (names.empty()) {
      RCLCPP_ERROR(this->get_logger(),
                   "grasp_allowance_enabled with an empty grasp_contact_links allowlist");
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    for (const auto& name : names) {
      const auto it = std::find(collision_link_names_.begin(), collision_link_names_.end(), name);
      const auto index = static_cast<std::size_t>(it - collision_link_names_.begin());
      if (it == collision_link_names_.end() || index >= kMaxGraspMaskLinks) {
        RCLCPP_ERROR(this->get_logger(),
                     "grasp_contact_links names '%s', which is not a collision link of this "
                     "model (or is past the %zu-link mask)",
                     name.c_str(), kMaxGraspMaskLinks);
        envelope_loaded_ = false;
        return CallbackReturn::FAILURE;
      }
      grasp_allowlist_.set(index);
    }
    RCLCPP_WARN(this->get_logger(),
                "safety.grasp_allowance enabled (ADR-0115 draft, Safety-WG review pending): "
                "%zu allowlisted contact link(s); a live grasp declaration exempts them from "
                "the world-voxel check inside its measured region",
                grasp_allowlist_.count());
  }
  // ADR-0121 step 3: the tracker-based rules (K2, K5's release decision, K7, OT-10) moved to
  // OpenRAL Pro's exemption provider and their switches are no longer declared here. A stale
  // launch that still turns one ON fails configure rather than silently running without it:
  // K7 narrowed the #349 workspace, so dropping it quietly would widen what the kernel tolerates.
  {
    const auto& overrides = this->get_node_parameters_interface()->get_parameter_overrides();
    for (const char* name : {"tracked_grasp_exemption_enabled", "workspace_explained_cells_enabled",
                             "payload_own_cells_enabled", "pinch_payload_own_cells_enabled",
                             "tracked_release_jaw_joints"}) {
      const auto it = overrides.find(name);
      if (it == overrides.end()) {
        continue;
      }
      const rclcpp::ParameterValue& v = it->second;
      const bool on = (v.get_type() == rclcpp::ParameterType::PARAMETER_BOOL && v.get<bool>()) ||
                      (v.get_type() == rclcpp::ParameterType::PARAMETER_STRING_ARRAY &&
                       !v.get<std::vector<std::string>>().empty());
      if (on) {
        RCLCPP_ERROR(this->get_logger(),
                     "%s refused: the rule moved to an ADR-0121 exemption provider (OpenRAL Pro); "
                     "the open kernel no longer runs it. Set it under the provider's parameters "
                     "and load the provider with exemption_provider",
                     name);
        envelope_loaded_ = false;
        return CallbackReturn::FAILURE;
      }
    }
  }
  // Issue #418: the extra fixed jaws are hand geometry for a loaded exemption provider's hands
  // (ADR-0121: the tracked grasp rule, K2, lives in OpenRAL Pro's provider). The open kernel
  // never exempts by them, so set without a provider the parameter has no reader: refused.
  const auto extra_names =
      this->get_parameter("tracked_grasp_extra_contact_links").as_string_array();
  const bool provider_requested = !this->get_parameter("exemption_provider").as_string().empty();
  if (!extra_names.empty() && !provider_requested) {
    RCLCPP_ERROR(this->get_logger(),
                 "tracked_grasp_extra_contact_links is set but no exemption_provider reads it "
                 "(the tracked grasp rule lives in an ADR-0121 exemption provider)");
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  grasp_extra_links_.reset();
  for (const auto& name : extra_names) {
    const auto it = std::find(collision_link_names_.begin(), collision_link_names_.end(), name);
    const auto index = static_cast<std::size_t>(it - collision_link_names_.begin());
    if (it == collision_link_names_.end() || index >= kMaxGraspMaskLinks) {
      RCLCPP_ERROR(this->get_logger(),
                   "exemption_provider refused: a tracked_grasp_extra_contact_links name is not a "
                   "collision link");
      grasp_extra_links_.reset();
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    grasp_extra_links_.set(index);
  }
  // Issue #418 K5: the bounds of the release window the kernel opens on a release decision.
  // The open kernel opens one too (a producer-declared release, #481), so the bounds are
  // checked here, not only at a provider's load: a NaN or huge timeout would never close the
  // window. Same range as `load_exemption_provider`; refused, never clamped.
  release_clear_m_ = this->get_parameter("tracked_release_clear_m").as_double();
  release_timeout_s_ = this->get_parameter("tracked_release_timeout_s").as_double();
  if (!std::isfinite(release_clear_m_) || release_clear_m_ <= 0.0 || release_clear_m_ > 0.1 ||
      !std::isfinite(release_timeout_s_) || release_timeout_s_ <= 0.0 ||
      release_timeout_s_ > 10.0) {
    RCLCPP_ERROR(this->get_logger(),
                 "tracked_release_clear_m must be in (0, 0.1] and tracked_release_timeout_s in "
                 "(0, 10]");
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  // Region measurement age bounds (kernel-region-age). Resolved after the
  // collision model so `attached_collision_enabled_` (the place allowance's
  // switch) and the voxel deadline are both known. Refused, never clamped.
  {
    const double derived_s = 2.0 * world_voxel_deadline_s_;
    const auto resolve = [derived_s](double v) { return v == 0.0 ? derived_s : v; };
    grasp_region_max_age_s_ = resolve(this->get_parameter("grasp_region_max_age_s").as_double());
    place_region_max_age_s_ = resolve(this->get_parameter("place_region_max_age_s").as_double());
    const auto in_range = [](double v) {
      return std::isfinite(v) && v > 0.0 && v <= kMaxRegionMeasurementAgeS;
    };
    const auto refused = [&](bool enabled, double value, const char* name) {
      if (!enabled || in_range(value)) {
        return false;
      }
      RCLCPP_ERROR(this->get_logger(),
                   "%s resolves to %g s, outside (0, %g]: a region measured that long ago "
                   "would still exempt links from the world-voxel check",
                   name, value, kMaxRegionMeasurementAgeS);
      return true;
    };
    if (refused(grasp_allowance_enabled_, grasp_region_max_age_s_, "grasp_region_max_age_s") ||
        refused(attached_collision_enabled_, place_region_max_age_s_, "place_region_max_age_s")) {
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    RCLCPP_INFO(this->get_logger(), "safety.region_max_age grasp_s=%g place_s=%g",
                grasp_region_max_age_s_, place_region_max_age_s_);
  }
  // Manipulation-workspace contact (#349). Every refusal is a misconfiguration
  // of a safety surface: configure fails rather than running with a rule whose
  // bound or scope it cannot state.
  workspace_contact_enabled_ = this->get_parameter("workspace_contact_enabled").as_bool();
  workspace_brake_enabled_ = this->get_parameter("workspace_contact_brake_enabled").as_bool();
  workspace_brakes_ = 0;
  workspace_command_holds_.clear();
  {
    const std::int64_t cap = this->get_parameter("workspace_contact_hold_max_consecutive").as_int();
    if (cap < 0 || (cap > 0 && !workspace_brake_enabled_)) {
      RCLCPP_ERROR(this->get_logger(),
                   "workspace_contact_hold_max_consecutive refused: must be >= 0 and needs "
                   "workspace_contact_brake_enabled, got %lld",
                   static_cast<long long>(cap));
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    workspace_hold_max_consecutive_ = static_cast<std::uint64_t>(cap);
  }
  if (workspace_brake_enabled_ && !workspace_contact_enabled_) {
    RCLCPP_ERROR(this->get_logger(),
                 "workspace_contact_brake_enabled refused: it requires workspace_contact_enabled");
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  workspace_links_.reset();
  workspace_link_index_.clear();
  workspace_region_ = WorkspaceContactRegion{};
  voxel_grid_.workspace_region = WorkspaceContactRegion{};
  if (this->get_parameter("payload_world_contact_refuses").as_bool() &&
      this->get_parameter("hal_mode").as_string() != "sim") {
    // The launch refuses this too; the kernel does not rely on whoever started it.
    RCLCPP_ERROR(this->get_logger(),
                 "payload_world_contact_refuses refused: sim-only until Safety-WG review, "
                 "hal_mode=%s",
                 this->get_parameter("hal_mode").as_string().c_str());
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  if (workspace_contact_enabled_ && this->get_parameter("hal_mode").as_string() != "sim") {
    RCLCPP_ERROR(this->get_logger(),
                 "workspace_contact_enabled refused: sim-only until Safety-WG review "
                 "(docs/reference/manipulation-workspace-contact.md), hal_mode=%s",
                 this->get_parameter("hal_mode").as_string().c_str());
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  if (workspace_contact_enabled_) {
    const auto refuse = [this](const std::string& why) {
      RCLCPP_ERROR(this->get_logger(), "workspace_contact_enabled refused: %s", why.c_str());
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    };
    if (!grasp_allowance_enabled_) {
      return refuse("it requires grasp_allowance_enabled (the workspace rides the grasp "
                    "declaration)");
    }
    workspace_max_speed_mps_ = this->get_parameter("workspace_contact_max_speed_mps").as_double();
    workspace_control_period_s_ =
        this->get_parameter("workspace_contact_control_period_s").as_double();
    if (!std::isfinite(workspace_max_speed_mps_) || workspace_max_speed_mps_ <= 0.0) {
      return refuse("workspace_contact_max_speed_mps must be finite and > 0, got " +
                    std::to_string(workspace_max_speed_mps_));
    }
    if (!std::isfinite(workspace_control_period_s_) || workspace_control_period_s_ <= 0.0) {
      return refuse("workspace_contact_control_period_s must be finite and > 0, got " +
                    std::to_string(workspace_control_period_s_));
    }
    workspace_max_lead_m_ = this->get_parameter("workspace_contact_max_lead_m").as_double();
    if (!std::isfinite(workspace_max_lead_m_) || workspace_max_lead_m_ <= 0.0 ||
        workspace_max_lead_m_ > kMaxWorkspaceContactLeadM) {
      return refuse("workspace_contact_max_lead_m must be finite, > 0 and <= " +
                    std::to_string(kMaxWorkspaceContactLeadM) + ", got " +
                    std::to_string(workspace_max_lead_m_));
    }
    const auto names = this->get_parameter("workspace_contact_links").as_string_array();
    std::string listed;
    const std::string why = configure_workspace_measurement(names, listed);
    if (!why.empty()) {
      return refuse(why);
    }
    clear_workspace_commands(ResetReason::kConfigure);
    RCLCPP_WARN(this->get_logger(),
                "safety.workspace_contact enabled (issue #349 draft, Safety-WG review pending): "
                "hand links [%s] inside a live grasp declaration's map-confirmed workspace do "
                "not trip the world-voxel check while BOTH the hand's speed is <= %g m/s "
                "(the larger of the /joint_states velocity over one %g s period and the "
                "commanded row-to-row speed, row 0 from the previously accepted command while "
                "it is fresh, %g periods, else from the measured state) AND its lead over the "
                "measured pose is <= %g m (the push bound; no per-row allowance while the "
                "measured hand touches); arm links, contact outside the "
                "workspace and a fast or far-leading hand stop as before",
                listed.c_str(), workspace_max_speed_mps_, workspace_control_period_s_,
                kWorkspaceCommandFreshPeriods, workspace_max_lead_m_);
  }
  // Issue #418: the declared static colliders and the untracked holds' floors are loaded and
  // kept for a loaded exemption provider only (`load_exemption_provider`).
  static_points_.clear();
  static_cells_.clear();
  static_cells_marked_ = 0;
  static_cells_for_ = VoxelGrid{};
  static_cells_for_valid_ = false;
  static_cells_lattice_ok_ = false;
  pinch_floor_ = {};
  if (self_collision_enabled_) {
    RCLCPP_INFO(this->get_logger(), "self-collision check enabled: %zu links, margin=%g m",
                collision_model_.n_links, self_collision_margin_m_);
    // Disclosure, never a decision (§1.4): a reader of the log must be able to
    // tell which links the world-voxel check tightened and how far each one
    // got, without inferring it from the manifest.
    if (!collision_model_.box_hull.empty()) {
      std::size_t staged = 0;
      std::size_t exact = 0;
      for (std::size_t b = 0; b < collision_model_.box_hull.size(); ++b) {
        const int h = collision_model_.box_hull[b];
        if (h < 0) {
          continue;
        }
        ++staged;
        if (collision_model_.hulls[static_cast<std::size_t>(h)].vertex_count > 0) {
          ++exact;
        }
      }
      RCLCPP_INFO(this->get_logger(),
                  "world-voxel tight geometry: %zu of %zu boxed links staged (26-DOP), "
                  "%zu of those also exact (convex hull, <= %d vertices); "
                  "the rest keep box_box_distance",
                  staged, collision_model_.box_hull.size(), exact, kMaxTightHullVertices);
    }
  }

  if (!collision_model_.mimic_multiplier.empty()) {
    std::size_t n_mimic = 0;
    for (const JointKind kind : collision_model_.joint_kind) {
      if (is_mimic(kind)) {
        ++n_mimic;
      }
    }
    RCLCPP_INFO(this->get_logger(),
                "collision model: %zu mimic link(s) posed from another joint's column "
                "(multiplier * q + offset), rigid, checked at the commanded value",
                n_mimic);
  }
  if (!collision_model_.curve_point_first.empty()) {
    std::size_t n_curved = 0;
    for (const int first : collision_model_.curve_point_first) {
      n_curved += first >= 0 ? 1U : 0U;
    }
    RCLCPP_INFO(this->get_logger(),
                "collision model: %zu link(s) posed through a gripper calibration curve "
                "(JointSpec.urdf_curve), the URDF value the sim drives",
                n_curved);
  }

  // Set up the measured joint-state seed used to reconstruct
  // non-position chunks (Phase 1) for the velocity check (Phase 2). Sized to
  // n_dof; the name→dof map lets /joint_states (named) fill q_meas_ in the
  // action's dof order. `collision_fk_dofs_` is the set of dof indices FK
  // actually consumes (links with a movable joint) — the freshness gate
  // requires every one of them to have been observed before a velocity chunk is
  // checked, so a missing joint feed fails closed instead of FK-ing a zero pose.
  collision_joint_names_ = this->get_parameter("collision_joint_names").as_string_array();
  collision_seed_dt_s_ = this->get_parameter("collision_seed_dt_s").as_double();
  collision_state_deadline_s_ =
      this->get_parameter("collision_state_deadline_ms").as_double() / 1000.0;
  const std::size_t ndof = envelope_.n_dof;
  q_meas_.assign(ndof, 0.0);
  q_meas_seen_.assign(ndof, false);
  jog_cmd_lo_.assign(ndof, 0.0);
  jog_cmd_hi_.assign(ndof, 0.0);
  jog_cmd_set_.assign(ndof, 0);
  dq_meas_.assign(ndof, 0.0);
  dq_meas_seen_.assign(ndof, 0);
  dq_meas_stamp_ns_.assign(ndof, 0);
  q_meas_src_ns_.assign(ndof, 0);
  {
    const double window_s = this->get_parameter("workspace_speed_window_s").as_double();
    // A negative or non-finite window is a misconfiguration: read as 0, the narrower check.
    workspace_speed_window_ns_ =
        std::isfinite(window_s) && window_s > 0.0 ? static_cast<std::int64_t>(window_s * 1e9) : 0;
    q_rate_window_.assign(workspace_speed_window_ns_ > 0 ? ndof : 0, JointRateWindow{});
  }
  q_check_.assign(ndof, 0.0);
  q_fk_.assign(ndof, 0.0);
  ws_trip_q_.assign(ndof, 0.0);
  slot_commanded_.assign(ndof, 0);
  tick_target_.assign(ndof, 0.0);
  tick_target_set_.assign(ndof, 0);
  tick_target_session_ = 0;
  tick_target_tick_ = 0;
  q_meas_received_ = false;
  collision_base_dofs_.clear();
  // NB: bind the parameter's array to a NAMED local first. Iterating directly
  // over `get_parameter(...).as_integer_array()` dangles — `as_integer_array()`
  // returns a reference into the temporary `rclcpp::Parameter`, which the
  // range-based for does NOT lifetime-extend, so the loop would read freed
  // stack memory (ASAN: stack-use-after-scope). This silently left the
  // mobile-base dofs un-zeroed → base-relative FK broken → world collisions on
  // a mobile base were never caught.
  const std::vector<std::int64_t> base_dofs =
      this->get_parameter("collision_base_dofs").as_integer_array();
  for (const std::int64_t d : base_dofs) {
    if (d >= 0 && static_cast<std::size_t>(d) < ndof) {
      collision_base_dofs_.push_back(static_cast<int>(d));
    }
  }
  // Station mode. Validated whatever the robot (a fixed base never reads them).
  station_translation_m_ = this->get_parameter("station_motion_translation_m").as_double();
  station_rotation_rad_ = this->get_parameter("station_motion_rotation_rad").as_double();
  if (!(std::isfinite(station_translation_m_) && station_translation_m_ > 0.0 &&
        station_translation_m_ <= kMaxStationTranslationM) ||
      !(std::isfinite(station_rotation_rad_) && station_rotation_rad_ > 0.0 &&
        station_rotation_rad_ <= kMaxStationRotationRad)) {
    RCLCPP_ERROR(this->get_logger(),
                 "station_motion_translation_m=%g must be in (0, %g] and "
                 "station_motion_rotation_rad=%g in (0, %g]: past the cap a moved base would "
                 "keep allowances declared at its previous pose",
                 station_translation_m_, kMaxStationTranslationM, station_rotation_rad_,
                 kMaxStationRotationRad);
    envelope_loaded_ = false;
    return CallbackReturn::FAILURE;
  }
  // Per base dof: revolute (yaw, radians) or prismatic (metres), from the joint
  // that dof drives in the collision model. Unknown reads as prismatic (metres):
  // the tighter of the two for a yaw, since both caps are equal numbers.
  base_dof_angular_.assign(collision_base_dofs_.size(), 0);
  for (std::size_t k = 0; k < collision_base_dofs_.size(); ++k) {
    for (std::size_t l = 0; l < collision_model_.n_links; ++l) {
      if (collision_model_.dof_index[l] == collision_base_dofs_[k]) {
        const JointKind kind = collision_model_.joint_kind[l];
        base_dof_angular_[k] =
            (kind == JointKind::kRevolute || kind == JointKind::kMimicRevolute) ? 1 : 0;
      }
    }
  }
  // Peer phase (ADR-0137): the robot as the peer check sees it, without the links no
  // chunk moves (fixed to the root or moved only by base dofs, which FK holds at zero).
  // A peer against those is base clearance, Nav2's (hazard HZ-0137-14), and a peer
  // reaching into them is refused by the peer's own kernel: refusing this robot's arm
  // for it would stop a motion that is not moving toward anything.
  peer_unchecked_links_.assign(collision_model_.n_links, 0);
  {
    std::vector<std::uint8_t> moves(collision_model_.n_links, 0);
    for (std::size_t l = 0; l < collision_model_.n_links; ++l) {
      const int dof = collision_model_.dof_index[l];
      const bool own =
          dof >= 0 && std::find(collision_base_dofs_.begin(), collision_base_dofs_.end(), dof) ==
                          collision_base_dofs_.end();
      const int parent = collision_model_.parent[l];
      moves[l] = own || (parent >= 0 && moves[static_cast<std::size_t>(parent)] != 0) ? 1 : 0;
      peer_unchecked_links_[l] = moves[l] != 0 ? 0 : 1;
    }
  }
  carrier_links_.clear();
  {
    const auto names = this->get_parameter("collision_link_names").as_string_array();
    const auto unchecked = this->get_parameter("collision_carrier_links").as_string_array();
    if (!unchecked.empty() && this->get_parameter("hal_mode").as_string() != "sim") {
      RCLCPP_ERROR(this->get_logger(),
                   "collision_carrier_links refused: sim-only until Safety-WG review, "
                   "hal_mode=%s",
                   this->get_parameter("hal_mode").as_string().c_str());
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    if (!unchecked.empty()) {
      carrier_links_.assign(collision_model_.n_links, 0);
      for (const auto& name : unchecked) {
        const auto it = std::find(names.begin(), names.end(), name);
        if (it == names.end() ||
            static_cast<std::size_t>(it - names.begin()) >= collision_model_.n_links) {
          RCLCPP_ERROR(this->get_logger(),
                       "collision_carrier_links names %s, which is not a collision link",
                       name.c_str());
          envelope_loaded_ = false;
          return CallbackReturn::FAILURE;
        }
        carrier_links_[static_cast<std::size_t>(it - names.begin())] = 1;
        RCLCPP_WARN(this->get_logger(),
                    "carrier link %s: not checked against the world grid or an attached payload",
                    name.c_str());
      }
    }
  }
  station_anchor_.assign(collision_base_dofs_.size(), 0.0);
  station_anchor_set_ = false;
  station_allowance_live_ = false;
  station_last_ns_ = 0;
  base_moved_ns_ = 0;

  // Phase 3 — predictive Cartesian scratch + params. dof_blocked_ marks
  // the base dofs so the arm Jacobian never realises an EE delta by "moving the
  // base" (which the collision FK zeroes anyway).
  q_predict_.assign(ndof, 0.0);
  dq_.assign(ndof, 0.0);
  dof_blocked_.assign(ndof, 0);
  for (const int d : collision_base_dofs_) {
    dof_blocked_[static_cast<std::size_t>(d)] = 1;
  }
  collision_ee_link_ = static_cast<int>(this->get_parameter("collision_ee_link_index").as_int());
  collision_predict_lambda_ = this->get_parameter("collision_predict_lambda").as_double();
  collision_predict_margin_growth_m_ =
      this->get_parameter("collision_predict_margin_growth_m").as_double();
  collision_predict_max_steps_ =
      static_cast<std::size_t>(this->get_parameter("collision_predict_max_steps").as_int());
  if (collision_ee_link_ >= 0 &&
      static_cast<std::size_t>(collision_ee_link_) >= collision_model_.n_links) {
    collision_ee_link_ = -1;  // out of range → disable predictive (fail-safe to reactive)
  }
  // The EE Jacobian walks root -> ee and gives a mimic link no column of its
  // own (`jacobian_dls_step`); a mimic ON that chain would move the EE without
  // a column, so the prediction would be wrong. No finger is on it (both jaws
  // are leaves); refuse rather than predict wrongly.
  for (int l = collision_ee_link_; l >= 0;
       l = collision_model_.parent[static_cast<std::size_t>(l)]) {
    const auto li = static_cast<std::size_t>(l);
    if (is_mimic(collision_model_.joint_kind[li]) ||
        (li < collision_model_.curve_point_first.size() &&
         collision_model_.curve_point_first[li] >= 0)) {
      RCLCPP_ERROR(this->get_logger(),
                   "collision_ee_link_index %d has a mimic or curved link on its chain; the EE "
                   "Jacobian cannot predict through it",
                   collision_ee_link_);
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
  }

  // A link FK never moves: no joint dof on its chain to the root, or only the mobile-base dofs
  // the collision FK zeroes. Only such a link may hold a producer-released (frozen) payload.
  link_static_.assign(collision_model_.n_links, 1);
  for (std::size_t i = 0; i < collision_model_.n_links; ++i) {
    for (int l = static_cast<int>(i); l >= 0;
         l = collision_model_.parent[static_cast<std::size_t>(l)]) {
      const int d = collision_model_.dof_index[static_cast<std::size_t>(l)];
      if (d >= 0 && std::find(collision_base_dofs_.begin(), collision_base_dofs_.end(), d) ==
                        collision_base_dofs_.end()) {
        link_static_[i] = 0;
        break;
      }
    }
  }
  released_records_.assign(attached_max_objects_, ReleasedRecord{});  // one per attachable object
  attached_released_by_.assign(attached_max_objects_, -1);

  joint_name_to_dof_.clear();
  for (std::size_t i = 0; i < collision_joint_names_.size() && i < ndof; ++i) {
    joint_name_to_dof_.emplace(collision_joint_names_[i], static_cast<int>(i));
  }
  collision_fk_dofs_.clear();
  for (const int d : collision_model_.dof_index) {
    // Once per column: a mimic link shares its leader's column.
    if (d >= 0 && static_cast<std::size_t>(d) < ndof &&
        std::find(collision_fk_dofs_.begin(), collision_fk_dofs_.end(), d) ==
            collision_fk_dofs_.end()) {
      collision_fk_dofs_.push_back(d);
    }
  }
  const bool seed_ready = !collision_joint_names_.empty() && !collision_fk_dofs_.empty();
  if (self_collision_enabled_ || world_voxel_enabled_) {
    RCLCPP_INFO(this->get_logger(),
                "velocity+cartesian collision: %s (joint_names=%zu, fk_dofs=%zu, dt=%gs, "
                "state_deadline=%gs)",
                seed_ready ? "armed"
                           : "INACTIVE (no collision_joint_names — velocity/cartesian "
                             "chunks will be passed by geometry; plumb the param to cover)",
                collision_joint_names_.size(), collision_fk_dofs_.size(), collision_seed_dt_s_,
                collision_state_deadline_s_);
  }

  // ADR-0121: last, once every open surface (collision model, grasp allowlist, #349) is
  // configured. Never fails configure.
  load_exemption_provider();
  workspace_ingest_enabled_ = workspace_contact_enabled_ || provider_ != nullptr;

  safe_pub_ =
      this->create_publisher<openral_msgs::msg::ActionChunk>("/openral/safe_action", chunk_qos());
  estop_pub_ = this->create_publisher<std_msgs::msg::Empty>("/openral/estop", estop_qos());
  failure_pub_ = this->create_publisher<openral_msgs::msg::FailureTrigger>(
      "/openral/failure/safety", failure_qos());
  // ADR-0096 — additive observability publisher. It gates nothing: every
  // enforcement decision below is taken exactly as it was before, and this
  // only reports the decision that was already made.
  status_pub_ = this->create_publisher<openral_msgs::msg::SafetyStatus>("/openral/safety_status",
                                                                        safety_status_qos());
  estop_cleared_pub_ = this->create_publisher<openral_msgs::msg::EstopCleared>(
      "/openral/estop_cleared", estop_qos());
  // max: a kept latch's count must not go back when the wall clock did.
  stop_epoch_ =
      std::max(stop_epoch_,
               static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::system_clock::now().time_since_epoch())
                                              .count()));
  diagnostics_pub_ = this->create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
      "/diagnostics", rclcpp::QoS(rclcpp::KeepLast(1)));

  // The candidate subscription is live from here, before on_activate: age a
  // never-received input from configure until activation restamps it.
  activated_stamp_ = this->now();
  candidate_sub_ = this->create_subscription<openral_msgs::msg::ActionChunk>(
      "/openral/candidate_action", chunk_qos(),
      std::bind(&SafetyKernelLifecycleNode::on_candidate_action, this, std::placeholders::_1));
  estop_sub_ = this->create_subscription<std_msgs::msg::Empty>(
      "/openral/estop", estop_qos(),
      [this](const std_msgs::msg::Empty::SharedPtr msg, const rclcpp::MessageInfo& info) {
        on_estop_message(msg, info);
      });
  stop_held_sub_ = this->create_subscription<std_msgs::msg::UInt64>(
      "/openral/stop_held", estop_qos(),
      std::bind(&SafetyKernelLifecycleNode::on_stop_held, this, std::placeholders::_1));

  // Subscribe /joint_states only when a geometric check (or the #847 jog, whose rows are
  // built from the measured pose) is enabled and the joint-name map is plumbed (otherwise
  // there is nothing to seed).
  if ((self_collision_enabled_ || world_voxel_enabled_ || attached_collision_enabled_ ||
       force_observer_enabled_ || this->get_parameter("jog_enabled").as_bool()) &&
      !collision_joint_names_.empty()) {
    rclcpp::QoS js_qos(rclcpp::KeepLast(1));
    js_qos.best_effort();
    js_qos.durability_volatile();
    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", js_qos,
        std::bind(&SafetyKernelLifecycleNode::on_joint_state, this, std::placeholders::_1));
  }

  if (world_voxel_enabled_) {
    rclcpp::QoS voxel_qos(rclcpp::KeepLast(1));
    voxel_qos.reliable();
    voxel_qos.durability_volatile();
    voxel_sub_ = this->create_subscription<openral_msgs::msg::OccupancyVoxels>(
        "/openral/world_voxels", voxel_qos,
        std::bind(&SafetyKernelLifecycleNode::on_world_voxels, this, std::placeholders::_1));
  }
  if (peer_voxel_enabled_) {
    rclcpp::QoS peer_qos(rclcpp::KeepLast(1));
    peer_qos.reliable();
    peer_qos.durability_volatile();
    peer_voxel_sub_ = this->create_subscription<openral_msgs::msg::OccupancyVoxels>(
        "/openral/peer_voxels", peer_qos,
        std::bind(&SafetyKernelLifecycleNode::on_peer_voxels, this, std::placeholders::_1));
  }
  if (attached_collision_enabled_ || grasp_allowance_enabled_) {
    // WorldStateStamped is published RELIABLE+VOLATILE+KL=1 at 30 Hz; the kernel
    // consumes the bounded attached_objects array (grasped payloads) and the
    // declarations riding beside it. The grasp exemption needs it even with
    // attached checking off: its region and handover payload live there.
    rclcpp::QoS world_state_qos(rclcpp::KeepLast(1));
    world_state_qos.reliable();
    world_state_qos.durability_volatile();
    world_state_sub_ = this->create_subscription<openral_msgs::msg::WorldStateStamped>(
        "/openral/world_state_fast", world_state_qos,
        std::bind(&SafetyKernelLifecycleNode::on_world_state, this, std::placeholders::_1));
  }
  if (attached_collision_enabled_) {
    rclcpp::QoS attachment_ack_qos(rclcpp::KeepLast(1));
    attachment_ack_qos.reliable();
    attachment_ack_qos.transient_local();
    attachment_applied_pub_ = this->create_publisher<std_msgs::msg::UInt64>(
        "/openral/attachment_state_applied", attachment_ack_qos);
  }

  if (force_observer_enabled_) {
    // Disclosure, not a gate: the estimate the collision tier judges, for
    // calibration (#373 load-cell go/no-go) and incident review. Sensor QoS.
    rclcpp::QoS ext_qos(rclcpp::KeepLast(5));
    ext_qos.best_effort();
    ext_qos.durability_volatile();
    external_torque_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
        "/openral/safety/external_torque", ext_qos);
  }

  estop_reset_srv_ = this->create_service<std_srvs::srv::Trigger>(
      "/openral/estop_reset", std::bind(&SafetyKernelLifecycleNode::on_estop_reset, this,
                                        std::placeholders::_1, std::placeholders::_2));

  // #847 operator jog. Every bound is refused outside its range, never clamped.
  jog_enabled_ = this->get_parameter("jog_enabled").as_bool();
  jog_max_step_rad_ = this->get_parameter("jog_max_step_rad").as_double();
  jog_max_speed_rad_s_ = this->get_parameter("jog_max_speed_rad_s").as_double();
  step_row_period_s_ = this->get_parameter("step_row_period_s").as_double();
  if (!(step_row_period_s_ > 0.0) || !std::isfinite(step_row_period_s_)) {
    step_row_period_s_ = 0.0;
  }
  step_prev_.assign(envelope_.n_dof, 0.0);
  step_prev_set_.assign(envelope_.n_dof, std::uint8_t{0});
  step_ratio_by_joint_.assign(envelope_.n_dof, 0.0);
  step_start_by_joint_.assign(envelope_.n_dof, 0.0);
  steps_over_limit_ = 0;
  step_starts_over_limit_ = 0;
  jog_control_period_s_ = this->get_parameter("jog_control_period_s").as_double();
  jog_idle_timeout_s_ = this->get_parameter("jog_idle_timeout_s").as_double();
  jog_active_ = false;
  jog_in_flight_ = false;
  if (jog_enabled_) {
    std::string why;
    const auto in = [](double v, double lo_excl, double hi) {
      return std::isfinite(v) && v > lo_excl && v <= hi;
    };
    if (!in(jog_max_step_rad_, 0.0, kJogMaxStepCapRad)) {
      why = "jog_max_step_rad must be in (0, " + std::to_string(kJogMaxStepCapRad) + "]";
    } else if (!in(jog_max_speed_rad_s_, 0.0, kJogMaxSpeedCapRadS)) {
      why = "jog_max_speed_rad_s must be in (0, " + std::to_string(kJogMaxSpeedCapRadS) + "]";
    } else if (!in(jog_control_period_s_, 0.0, 1.0)) {
      why = "jog_control_period_s must be in (0, 1] (the HAL's row period)";
    } else if (std::ceil(jog_max_step_rad_ / (jog_max_speed_rad_s_ * jog_control_period_s_)) *
                   jog_control_period_s_ >
               kJogMaxRampS - kJogRampHeadroomS + 1e-9) {
      // The same interval count a full step's ramp is built with (on_jog_step): its last row
      // is due that many periods after admission.
      why = "a full jog step's last row, ceil(jog_max_step_rad / (jog_max_speed_rad_s * "
            "jog_control_period_s)) periods after admission, is due later than " +
            std::to_string(kJogMaxRampS - kJogRampHeadroomS) +
            " s (a ramp's rows are checked once, at admission, and none plays after " +
            std::to_string(kJogMaxRampS) + " s)";
    } else if (jog_max_step_rad_ / (jog_max_speed_rad_s_ * jog_control_period_s_) > kJogMaxRows) {
      why = "jog_max_step_rad / (jog_max_speed_rad_s * jog_control_period_s) exceeds " +
            std::to_string(static_cast<int>(kJogMaxRows)) + " rows";
    } else if (!in(jog_idle_timeout_s_, 0.0, kJogIdleTimeoutCapS)) {
      why = "jog_idle_timeout_s must be in (0, " + std::to_string(kJogIdleTimeoutCapS) + "]";
    } else if (joint_name_to_dof_.empty()) {
      why = "it needs collision_joint_names (a jog step names its joint)";
    } else if (!collision_base_dofs_.empty()) {
      // A jog row commands every dof; a base column is not a hold on every HAL (a base
      // that takes only twists refuses the row). Base and mobile-arm jog: #847 follow-up.
      why = "a robot with base dofs (collision_base_dofs) cannot be jogged yet";
    }
    jog_hold_dofs_.clear();
    // A named copy: range-for over the temporary Parameter's array would dangle (see
    // collision_base_dofs above).
    const std::vector<std::string> hold_names =
        this->get_parameter("jog_hold_command_joints").as_string_array();
    for (const auto& name : hold_names) {
      const auto it = joint_name_to_dof_.find(name);
      if (it == joint_name_to_dof_.end() || it->second < 0 ||
          static_cast<std::size_t>(it->second) >= envelope_.n_dof) {
        if (why.empty()) {
          why = "jog_hold_command_joints names " + name + ", not a collision joint";
        }
        break;
      }
      jog_hold_dofs_.push_back(it->second);
    }
    if (!why.empty()) {
      RCLCPP_ERROR(this->get_logger(), "jog_enabled refused: %s", why.c_str());
      envelope_loaded_ = false;
      return CallbackReturn::FAILURE;
    }
    jog_start_srv_ = this->create_service<openral_msgs::srv::JogSession>(
        "/openral/jog_start", std::bind(&SafetyKernelLifecycleNode::on_jog_start, this,
                                        std::placeholders::_1, std::placeholders::_2));
    jog_stop_srv_ = this->create_service<openral_msgs::srv::JogSession>(
        "/openral/jog_stop", std::bind(&SafetyKernelLifecycleNode::on_jog_stop, this,
                                       std::placeholders::_1, std::placeholders::_2));
    // Control-class QoS: one step is one command, never replayed late.
    rclcpp::QoS jog_qos(rclcpp::KeepLast(1));
    jog_qos.reliable();
    jog_qos.durability_volatile();
    jog_step_sub_ = this->create_subscription<openral_msgs::msg::JogStep>(
        "/openral/jog_step", jog_qos,
        std::bind(&SafetyKernelLifecycleNode::on_jog_step, this, std::placeholders::_1));
    jog_play_timer_ =
        this->create_wall_timer(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::duration<double>(jog_control_period_s_)),
                                std::bind(&SafetyKernelLifecycleNode::play_jog_row, this));
    jog_play_timer_->cancel();
    RCLCPP_INFO(this->get_logger(),
                "safety.jog_enabled max_step_rad=%g max_speed_rad_s=%g period_s=%g "
                "idle_timeout_s=%g",
                jog_max_step_rad_, jog_max_speed_rad_s_, jog_control_period_s_,
                jog_idle_timeout_s_);
  }

  diagnostics_timer_ = this->create_wall_timer(
      std::chrono::seconds(1), std::bind(&SafetyKernelLifecycleNode::publish_diagnostics, this));
  output_timer_ = this->create_wall_timer(
      std::chrono::milliseconds(500), std::bind(&SafetyKernelLifecycleNode::watch_output, this));

  return CallbackReturn::SUCCESS;
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::on_activate(const rclcpp_lifecycle::State& state) {
  // rclcpp_lifecycle::LifecycleNode::on_activate() default activates all
  // registered managed publishers; we still call it via the base.
  if (!safe_pub_) {  // not configured: only a direct call gets here, ROS refuses it
    RCLCPP_ERROR(this->get_logger(), "safety.activate_refused: the kernel is not configured");
    return CallbackReturn::FAILURE;
  }
  clear_workspace_commands(ResetReason::kActivate);
  activated_stamp_ = this->now();
  safe_pub_->on_activate();
  estop_pub_->on_activate();
  failure_pub_->on_activate();
  diagnostics_pub_->on_activate();
  status_pub_->on_activate();
  estop_cleared_pub_->on_activate();
  // Hazard-log HZ-0096-1 mitigation 1 — publish a fresh SafetyStatus on
  // EVERY activation, not only on the next fault. TRANSIENT_LOCAL means a
  // consumer that was already connected before this process restarted keeps
  // trusting the value the *previous* publisher left behind; an
  // activation-time publish overwrites that stale sample within one
  // activation cycle instead of waiting for the next real event. A latch
  // that survived a deactivate→activate cycle is reported as it stands —
  // recovery is never implied by activation.
  status_msg_.latched = fault_latch_;
  if (!fault_latch_) {
    status_msg_.drop_reason = openral_msgs::msg::SafetyStatus::DROP_NONE;
    status_msg_.detail = "kernel activated";
    status_msg_.rskill_id.clear();
    status_msg_.trace_id.clear();
  } else if (!restored_detail_.empty()) {
    // The stop of an earlier process: what latched it is in the detail, not a code this
    // kernel saw.
    status_msg_.drop_reason = openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP;
    status_msg_.detail = restored_detail_;
  }
  publish_safety_status_now();
  return rclcpp_lifecycle::LifecycleNode::on_activate(state);
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::on_deactivate(const rclcpp_lifecycle::State& state) {
  if (!safe_pub_) {  // as in on_activate
    return CallbackReturn::FAILURE;
  }
  // #847: an open jog session ends latched, while the estop and status publishers can still
  // tell the HAL; an inactive kernel publishes nothing a jog step could move.
  end_jog("deactivated", true);
  safe_pub_->on_deactivate();
  estop_pub_->on_deactivate();
  estop_cleared_pub_->on_deactivate();
  failure_pub_->on_deactivate();
  diagnostics_pub_->on_deactivate();
  status_pub_->on_deactivate();
  return rclcpp_lifecycle::LifecycleNode::on_deactivate(state);
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::on_cleanup(const rclcpp_lifecycle::State& /*state*/) {
  params_locked_ = true;
  // A stop may still wait unread: a signal ended the spinning, or this transition ran first. It
  // counts, or the record would say "clear". Bounded, against a source that never pauses.
  std_msgs::msg::Empty waiting;
  rclcpp::MessageInfo info;
  for (int i = 0; i < 100 && estop_sub_ != nullptr && estop_sub_->take(waiting, info); ++i) {
    on_estop_message(nullptr, info);
  }
  // A restart is not a reset: the latch, its time and its reason stay. A jog session still
  // open here (shutdown skips deactivate) began from a stop, so it ends stopped.
  if (jog_active_ && !fault_latch_) {
    fault_latch_ = true;
    last_estop_at_ = std::chrono::steady_clock::now();
    last_drop_reason_ = "jog_idle";
  }
  diagnostics_timer_.reset();
  output_timer_.reset();
  voxel_grid_.provider_gate = ProviderGate{};
  provider_replaces_region_ = false;
  if (jog_active_) {
    jog_provider_session(false);  // shutdown skips deactivate: the provider hears the end first
  }
  provider_.reset();
  provider_links_.clear();
  provider_status_ = "none";
  estop_reset_srv_.reset();
  jog_start_srv_.reset();
  jog_stop_srv_.reset();
  jog_step_sub_.reset();
  stop_jog_playback();
  jog_play_timer_.reset();
  jog_active_ = false;
  jog_in_flight_ = false;
  jog_provider_session(false);
  candidate_sub_.reset();
  estop_sub_.reset();
  stop_held_sub_.reset();
  voxel_sub_.reset();
  peer_voxel_sub_.reset();
  world_state_sub_.reset();
  joint_state_sub_.reset();
  external_torque_pub_.reset();
  q_meas_received_ = false;
  safe_pub_.reset();
  estop_pub_.reset();
  failure_pub_.reset();
  status_pub_.reset();
  estop_cleared_pub_.reset();
  attachment_applied_pub_.reset();
  diagnostics_pub_.reset();
  envelope_loaded_ = false;
  chunks_passed_ = 0;
  chunks_dropped_ = 0;
  // Must reset with the other two: `scaled` is documented as a subset of
  // `passed`, and carrying it across a cleanup while they restart at 0 makes
  // `scaled > passed` reachable on /diagnostics.
  chunks_scaled_ = 0;
  last_logged_scale_ = 1.0;
  if (!fault_latch_) {
    last_drop_reason_.clear();
  }
  grasp_allowance_enabled_ = false;
  grasp_allowlist_.reset();
  grasp_region_ = GraspTargetRegion{};
  voxel_grid_.grasp_region = GraspTargetRegion{};
  grasp_declaration_stamp_ns_ = 0;
  grasp_declaration_timeout_s_ = 0.0;
  grasp_declaration_target_.clear();
  grasp_retired_.clear();
  grasp_retired_overflow_logged_ = false;
  tracked_retired_.clear();
  tracked_n_ = 0;
  cover_pass_n_ = 0;
  tracked_have_revision_ = false;
  tracked_revision_ = 0;
  tracked_refusal_reason_.clear();
  tracked_set_frame_.clear();
  tracked_cover_dirty_ = true;
  tracked_decl_active_ = false;
  tracked_decl_key_.clear();
  static_cells_marked_ = 0;
  static_cells_for_ = VoxelGrid{};
  static_cells_for_valid_ = false;
  static_cells_lattice_ok_ = false;
  bound_.fill(BoundPayload{});
  grasp_latched_tracked_ = false;
  grasp_latched_epoch_ = 0;
  grasp_wrong_claim_ = false;
  grasp_region_refusal_reason_.clear();
  grasp_region_refusal_target_.clear();
  grasp_latched_region_ = GraspTargetRegion{};
  grasp_latched_target_.clear();
  grasp_latched_stamp_ns_ = 0;
  grasp_latched_ = false;
  grasp_latched_moved_warned_ = false;
  workspace_contact_enabled_ = false;
  workspace_ingest_enabled_ = false;
  workspace_links_.reset();
  workspace_region_ = WorkspaceContactRegion{};
  voxel_grid_.workspace_region = WorkspaceContactRegion{};
  workspace_target_.clear();
  workspace_refusal_reason_.clear();
  workspace_pairs_total_ = 0;
  clear_workspace_commands(ResetReason::kCleanup);
  // Drop the remembered status so the next activation's publish is never
  // suppressed by the transition gate (HZ-0096-1 mitigation 1). A stop that is kept
  // keeps its reason.
  openral_msgs::msg::SafetyStatus next;
  if (fault_latch_) {
    next.latched = true;
    next.drop_reason = status_msg_.latched ? status_msg_.drop_reason
                                           : openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP;
    next.detail = status_msg_.latched ? status_msg_.detail : last_drop_reason_;
    next.rskill_id = status_msg_.rskill_id;
    next.trace_id = status_msg_.trace_id;
  }
  status_msg_ = std::move(next);
  // Last, so that a kernel that dies in the middle of the above has not said "clear" yet. Only
  // the telemetry comes after it: a dead collector holds that up for seconds, and the kernel
  // that is killed for it has nothing to hide from the next one.
  record_stop_at_exit();
  // Drain the BatchSpanProcessor before we release the node — anything
  // emitted during the final tick must reach the collector or the
  // dashboard's Safety ledger will show stale state on the next launch.
  otel::shutdown_tracing();
  return CallbackReturn::SUCCESS;
}

SafetyKernelLifecycleNode::CallbackReturn
SafetyKernelLifecycleNode::on_shutdown(const rclcpp_lifecycle::State& state) {
  return on_cleanup(state);
}

void SafetyKernelLifecycleNode::on_candidate_action(
    const openral_msgs::msg::ActionChunk::SharedPtr msg) {
  if (msg == nullptr) {
    return;
  }

  // Resume the producer's trace if the chunk carries a W3C traceparent
  // in `trace_id` ("OTel context is the truth; ROS fields
  // are set from it"). Empty / malformed values give us a root span,
  // which still flows to the dashboard's Safety card.
  auto parent_ctx = otel::extract_parent_context(msg->trace_id);
  auto ctx_scope = opentelemetry::context::RuntimeContext::Attach(parent_ctx);

  auto span_tracer = otel::tracer();
  opentelemetry::trace::StartSpanOptions span_opts;
  span_opts.kind = opentelemetry::trace::SpanKind::kInternal;
  auto span =
      span_tracer->StartSpan(otel::kSafetyCheckSpanName,
                             {
                                 {"safety.check_name", "envelope"},
                                 {"safety.kernel", otel::kSafetyKernelValue},
                                 // msg lives for the whole callback; its rskill_id storage
                                 // outlives span->End() below so the c_str() pointer is valid.
                                 // Key is `rskill.id` (semconv.RSKILL_ID) — the dashboard's
                                 // Identity card + _IDENTITY_KEYS latch this short-prefix form;
                                 // the legacy `openral.skill.id` is not read anywhere.
                                 {"rskill.id", msg->rskill_id.c_str()},
                             },
                             span_opts);
  auto span_scope = opentelemetry::trace::Scope(span);

  // #349: a refused chunk (any drop path, latching or not) since the last
  // candidate ends the previous-command chain — the robot's command is no
  // longer known to be the last accepted row. Checked here, once, so no drop
  // path can forget to do it.
  if (chunks_dropped_ != workspace_cmd_drops_seen_) {
    workspace_cmd_drops_seen_ = chunks_dropped_;
    clear_workspace_commands(ResetReason::kRefusal);
  }

  if (fault_latch_) {
    ++chunks_dropped_;
    last_drop_reason_ = "estop_latched";
    span->SetAttribute("safety.severity", "warn");
    span->SetAttribute("safety.drop_reason", "estop_latched");
    span->End();
    return;
  }
  // #847: while an operator jog session is open, the operator owns the robot. Any chunk
  // that is not a jog step (a policy, a homing skill) is dropped without a latch.
  if (jog_active_ && !jog_in_flight_) {
    ++chunks_dropped_;
    last_drop_reason_ = "jog_active";
    // A standing refusal is the operator's last verdict: a policy drop never hides it (#847
    // review). The next admitted step or played ramp puts DROP_JOG_ACTIVE back.
    if (status_msg_.drop_reason != openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED) {
      set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE,
                        "operator jog active: only /openral/jog_step moves the robot",
                        msg->rskill_id, msg->trace_id);
    }
    span->SetAttribute("safety.severity", "warn");
    span->SetAttribute("safety.drop_reason", "jog_active");
    span->End();
    return;
  }
  if (!envelope_loaded_) {
    // No envelope; every chunk is a failure but we treat it as a
    // configuration error rather than a runtime estop trigger — the
    // operator needs to know the kernel is not yet armed.
    ++chunks_dropped_;
    last_drop_reason_ = "envelope_unconfigured";
    // ADR-0096 — this path was silent end to end before: no
    // /openral/safe_action, no /openral/estop, no FailureTrigger, only a span
    // attribute and a /diagnostics key-value. The operator now sees WHY
    // nothing is moving.
    report_refusal(*msg, openral_msgs::msg::SafetyStatus::DROP_ENVELOPE_UNCONFIGURED,
                   "no envelope loaded; the kernel is not armed");
    span->SetAttribute("safety.severity", "warn");
    span->SetAttribute("safety.drop_reason", "envelope_unconfigured");
    span->End();
    return;
  }

  ChunkView view{};
  view.control_mode = msg->control_mode;
  view.horizon = msg->horizon;
  view.n_dof = msg->n_dof;
  view.flat_data = msg->flat.empty() ? nullptr : msg->flat.data();
  view.flat_size = msg->flat.size();
  view.cartesian_delta_scale =
      msg->cartesian_delta_scale.empty() ? nullptr : msg->cartesian_delta_scale.data();
  view.cartesian_delta_scale_size = msg->cartesian_delta_scale.size();
  view.ee_name = msg->ee_name.data();
  view.ee_name_size = msg->ee_name.size();

  const auto annotate_steps = [&] {  // after a publish: what `measure_steps` found
    if (step_ratio_ > 0.0 || step_start_ratio_ > 0.0) {
      span->SetAttribute("safety.step_ratio", step_ratio_);
      span->SetAttribute("safety.step_start_ratio", step_start_ratio_);
    }
  };
  const auto result = validate(view, jog_in_flight_ ? jog_envelope_ : envelope_);
  if (result) {
    // Geometric collision over the chunk horizon (self + world).
    // Runs only for absolute joint-position chunks (the rows are full joint
    // configs FK can place). Allocation-free: FK reuses the pre-sized scratch.
    const bool geom_enabled =
        self_collision_enabled_ || world_voxel_enabled_ || attached_collision_enabled_;
    const auto mode = static_cast<ControlMode>(view.control_mode);
    // pro#51: whether this candidate recorded the brake's hold anchor (an accepted position
    // chunk or a brake). An arm chunk published without one forgets it (below).
    bool hold_recorded = false;
    // Smallest clearance ABOVE its own gate margin anywhere in this chunk's
    // sweep (#188). Slack, not raw distance: every check carries a different
    // margin and predictive steps inflate theirs with look-ahead depth, so
    // slack is the only margin-agnostic comparison.
    //
    // Pairs BELOW their margin that didn't trip are excluded: not tripping
    // means the pair is exempted (attach-time contact baseline, ACM row,
    // live place allowance) — letting an exemption drive the scale would
    // make a robot resting a payload on a shelf crawl for as long as it
    // holds it.
    double collision_min_slack_m = std::numeric_limits<double>::infinity();
    // JOINT_TRAJECTORY waypoints are joint configurations with JOINT_POSITION's
    // exact wire shape (validator.cpp, the HAL decoders): same check, never a
    // mode that skips it.
    const bool is_position =
        mode == ControlMode::kJointPosition || mode == ControlMode::kJointTrajectory;
    // Non-position chunks carry velocities / EE deltas, not joint
    // configs FK can place; reconstruct from the latest measured joint state.
    // Active only once the joint-name map is plumbed (`collision_joint_names`),
    // otherwise we cannot order the measured seed.
    const bool have_seed_map = !joint_name_to_dof_.empty();
    // Phase 2 — joint-velocity: reactive (measured config) + predictive integration.
    const bool is_velocity = (mode == ControlMode::kJointVelocity) && have_seed_map;
    // Phase 3 — Cartesian/twist (the arm mode for LIBERO/SIMPLER/DROID + the
    // robocasa arm chunk): rows are EE deltas/twists, not joint configs, so they
    // are checked REACTIVELY against the measured configuration (catches an arm
    // already in/at an obstacle; conservative — predictive IK/Jacobian is a later
    // phase). GRIPPER_*/COMPOSITE_MODE carry no arm geometry (scalar) → not here,
    // they fall through to safe_action (the companion arm chunk is checked).
    const bool is_cartesian =
        (mode == ControlMode::kCartesianPose || mode == ControlMode::kCartesianDelta ||
         mode == ControlMode::kCartesianTwist || mode == ControlMode::kBodyTwist) &&
        have_seed_map;
    // Position + velocity need full-dof rows (FK-placeable / integrable);
    // Cartesian uses only the measured seed, so it does not require full rows.
    const bool rows_full_dof = view.n_dof >= collision_required_dof_ && view.flat_data != nullptr;
    if (geom_enabled &&
        ((is_position && rows_full_dof) || (is_velocity && rows_full_dof) || is_cartesian)) {
      LateLines late{this->get_logger()};  // written when this block is left: a stop is out by then
      // World/seed availability gate: a chunk we cannot verify against a fresh
      // world model — or, for a seed-requiring mode, a fresh+complete measured
      // state — is dropped (fail-closed) but NOT latched; motion resumes once a
      // fresh input lands.
      // `stale_input` set → the drop is reported as PerceptionStaleEvidence
      // (which input, its age, the limit it crossed); unset → ControllerEvidence
      // naming `reason` (an overflow is a capacity fault, not staleness).
      const auto unavailable = [&](const char* reason, std::uint8_t drop_code,
                                   const char* stale_input = nullptr, double age_ms = 0.0,
                                   double limit_ms = 0.0) {
        ++chunks_dropped_;
        last_drop_reason_ = reason;
        Violation v;
        v.kind = stale_input != nullptr ? ViolationKind::kPerception : ViolationKind::kController;
        v.set_field(stale_input != nullptr ? stale_input : reason);
        v.offending_value = age_ms;
        v.limit_value = limit_ms;
        // #847: a jog step's unavailable input is the operator's probe, not an autonomous
        // fault: nothing autonomous reacts to it (as on the collision and envelope paths).
        if (!jog_in_flight_) {
          publish_failure_trigger(*msg, v);
        }
        // ADR-0096 — the FailureTrigger above is VOLATILE, so a subscriber
        // that connects after the fact misses it entirely and it carries no
        // notion of current state. The latched status carries both, and its
        // DROP_* code says "an upstream input is unavailable", not "the
        // kernel is fault-latched" (it is not: no latch is set here).
        report_refusal(*msg, drop_code, reason);
        RCLCPP_WARN(this->get_logger(), "safety.world_unavailable reason=%s rskill_id=%s", reason,
                    msg->rskill_id.c_str());
        span->SetAttribute("safety.severity", "warn");
        span->SetAttribute("safety.drop_reason", reason);
        span->End();
      };
      // Velocity/Cartesian reconstruction needs a fresh, complete
      // measured seed; fail-closed otherwise.
      if ((is_velocity || is_cartesian) && !measured_state_fresh()) {
        unavailable("state_unavailable", openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE,
                    "/joint_states", measured_state_age_ms(), collision_state_deadline_s_ * 1e3);
        return;
      }
      // ADR-0102 slot row. A slot-dispatched JOINT_POSITION chunk (the real
      // OpenArm: left arm, right arm as separate chunks per tick) is zero-padded
      // to full dof at the joints it does not own, so FK-ing the row as-is
      // places the OTHER arm at a phantom all-zero pose: a target that hits the
      // other arm where it really is passes, and one clear of it can false-stop.
      // `joint_names` says which joints the row commands; every other FK dof
      // takes its measured value, which therefore must be fresh and complete.
      // A row naming a joint the kernel cannot place is refused outright.
      // Velocity slots need nothing here: their zero padding already means
      // "hold the measured pose" in the integration above.
      bool slot_row = false;
      bool tick_partner = false;
      if (is_position && !msg->joint_names.empty()) {
        std::fill(slot_commanded_.begin(), slot_commanded_.end(), std::uint8_t{0});
        for (const auto& name : msg->joint_names) {
          const auto it = joint_name_to_dof_.find(name);
          if (it == joint_name_to_dof_.end() ||
              static_cast<std::size_t>(it->second) >= slot_commanded_.size()) {
            unavailable("slot_joints_unmapped",
                        openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE);
            return;
          }
          slot_commanded_[static_cast<std::size_t>(it->second)] = 1;
        }
        for (const int d : collision_fk_dofs_) {
          if (slot_commanded_[static_cast<std::size_t>(d)] == 0) {
            slot_row = true;
            break;
          }
        }
        if (slot_row && !measured_state_fresh()) {
          unavailable("state_unavailable", openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE,
                      "/joint_states", measured_state_age_ms(), collision_state_deadline_s_ * 1e3);
          return;
        }
        // The HAL commits a tick's slots as ONE configuration, so a row is also
        // checked against the targets the tick's earlier (accepted) slots set
        // for the joints it leaves alone — both arms' targets at once. Keyed on
        // (runner_session_id, tick_index); an unstamped chunk gets the measured
        // check only.
        if (slot_row && msg->tick_index != 0) {
          if (msg->runner_session_id != tick_target_session_ ||
              msg->tick_index != tick_target_tick_) {
            std::fill(tick_target_set_.begin(), tick_target_set_.end(), std::uint8_t{0});
            tick_target_session_ = msg->runner_session_id;
            tick_target_tick_ = msg->tick_index;
          }
          for (std::size_t d = 0; d < tick_target_set_.size(); ++d) {
            if (tick_target_set_[d] != 0 && slot_commanded_[d] == 0) {
              tick_partner = true;
              break;
            }
          }
        }
      }
      if (world_voxel_enabled_) {
        const double voxel_receipt_s = (this->now() - voxel_stamp_).seconds();
        const bool fresh = voxel_received_ && !voxel_overflow_ && voxel_receipt_s >= 0.0 &&
                           voxel_receipt_s <= world_voxel_deadline_s_;
        if (!fresh) {
          if (voxel_overflow_) {
            unavailable("voxel_overflow", openral_msgs::msg::SafetyStatus::DROP_VOXEL_OVERFLOW);
          } else {
            unavailable("voxel_unavailable",
                        openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE,
                        "/openral/world_voxels", input_age_ms(voxel_received_, voxel_stamp_),
                        world_voxel_deadline_s_ * 1e3);
          }
          return;
        }
        // Data age: how old the WORLD in the grid is, not how long ago the grid
        // arrived. A grid received 10 ms ago can describe the cell as it was a
        // second ago; the receipt deadline above is blind to that.
        if (voxel_source_known_) {
          const double data_age_ms = (this->now() - voxel_source_stamp_).seconds() * 1e3;
          span->SetAttribute("safety.world_voxel_data_age_ms", data_age_ms);
          // Both ways, as the peer grid's: a world stamped further ahead than the
          // budget is from a clock that disagrees with this one and would never age.
          if (std::abs(data_age_ms) > world_voxel_data_age_budget_s_ * 1e3) {
            // The magnitude the gate used; the direction in the reason (the span keeps the sign).
            unavailable(data_age_ms < 0.0 ? "voxel_from_future" : "voxel_stale",
                        openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE,
                        "/openral/world_voxels", std::abs(data_age_ms),
                        world_voxel_data_age_budget_s_ * 1e3);
            RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                                 "safety.voxel_stale data_age_ms=%.0f budget_ms=%.0f", data_age_ms,
                                 world_voxel_data_age_budget_s_ * 1e3);
            return;
          }
        } else {
          // An unstamped grid is a producer wiring fault, not a stale world:
          // ControllerEvidence, as before.
          unavailable("voxel_stale", openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE);
          return;
        }
      }
      // Peer grid (ADR-0137): missing, malformed, late, stale or in another frame
      // than the world grid is a refusal. Where the peers are is never assumed.
      if (peer_voxel_enabled_) {
        // A negative receipt age is a clock that jumped back since the grid arrived:
        // the stored grid belongs to another timeline until a new one comes in.
        const double peer_receipt_s = (this->now() - peer_stamp_).seconds();
        const bool fresh = peer_received_ && !peer_overflow_ && peer_receipt_s >= 0.0 &&
                           peer_receipt_s <= peer_voxel_deadline_s_;
        if (!fresh) {
          if (peer_overflow_) {
            unavailable("peer_voxel_overflow",
                        openral_msgs::msg::SafetyStatus::DROP_VOXEL_OVERFLOW);
          } else {
            unavailable("peer_voxel_unavailable",
                        openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE,
                        "/openral/peer_voxels", input_age_ms(peer_received_, peer_stamp_),
                        peer_voxel_deadline_s_ * 1e3);
          }
          return;
        }
        if (!peer_source_known_) {
          unavailable("peer_voxel_stale", openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE);
          return;
        }
        const double peer_age_ms = (this->now() - peer_source_stamp_).seconds() * 1e3;
        span->SetAttribute("safety.peer_voxel_data_age_ms", peer_age_ms);
        // Both ways: a grid stamped further ahead than the budget comes from a clock that
        // disagrees with this one, and would otherwise never age (Entry 103, HZ-0137-11).
        if (std::abs(peer_age_ms) > peer_voxel_data_age_budget_s_ * 1e3) {
          // The magnitude the gate used; the direction in the reason (the span keeps the sign).
          unavailable(peer_age_ms < 0.0 ? "peer_voxel_from_future" : "peer_voxel_stale",
                      openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE,
                      "/openral/peer_voxels", std::abs(peer_age_ms),
                      peer_voxel_data_age_budget_s_ * 1e3);
          return;
        }
        if (peer_frame_id_ != voxel_frame_id_) {
          unavailable("peer_voxel_frame", openral_msgs::msg::SafetyStatus::DROP_VOXEL_UNAVAILABLE);
          return;
        }
      }
      if (attached_collision_enabled_) {
        // A grasped payload we cannot verify (never received, over-capacity /
        // unknown-link, or stale) is fail-closed: we do not know what the robot
        // is carrying, so we must not certify the motion. An empty-but-fresh
        // attachment set is valid (nothing carried).
        const double attached_age_s = (this->now() - attached_stamp_).seconds();
        const bool fresh = attached_received_ && !attached_overflow_ && attached_age_s >= 0.0 &&
                           attached_age_s <= attached_collision_deadline_s_;
        if (!fresh) {
          if (attached_overflow_) {
            unavailable("attached_overflow",
                        openral_msgs::msg::SafetyStatus::DROP_ATTACHED_OVERFLOW);
          } else {
            unavailable(
                "attached_unavailable", openral_msgs::msg::SafetyStatus::DROP_ATTACHED_UNAVAILABLE,
                "/openral/world_state_fast", input_age_ms(attached_received_, attached_stamp_),
                attached_collision_deadline_s_ * 1e3);
          }
          return;
        }
        if ((attached_contact_snapshot_mask_ != 0 || attached_contact_active_) &&
            !measured_state_fresh()) {
          unavailable("state_unavailable", openral_msgs::msg::SafetyStatus::DROP_STATE_UNAVAILABLE,
                      "/joint_states", measured_state_age_ms(), collision_state_deadline_s_ * 1e3);
          return;
        }
      }

      const auto link_name = [this](int idx) -> std::string {
        if (idx >= 0 && static_cast<std::size_t>(idx) < collision_link_names_.size()) {
          return collision_link_names_[static_cast<std::size_t>(idx)];
        }
        return std::string("link_") + std::to_string(idx);
      };
      const auto attached_label = [this](int idx) -> std::string {
        if (idx >= 0 && static_cast<std::size_t>(idx) < attached_labels_.size() &&
            !attached_labels_[static_cast<std::size_t>(idx)].empty()) {
          return std::string("attached:") + attached_labels_[static_cast<std::size_t>(idx)];
        }
        return std::string("attached_") + std::to_string(idx);
      };
      // A trip's named geometry as evidence text; only on a report or a log line.
      const auto name_str = [&](WsName n) -> std::string {
        switch (n.tag) {
        case 'a':
          return attached_label(n.idx);
        case 'v':
          return std::string("voxel_") + std::to_string(n.idx);
        case 'r':
          return std::string("peer_voxel_") + std::to_string(n.idx);
        case 'p':
          return "place:" + place_declaration_target_ + "#" + std::to_string(n.idx);
        case 'f':
          return "force:" + place_declaration_target_;
        default:
          return link_name(n.idx);
        }
      };
      const auto trip_str = [&](const WsTrip& t) -> std::string {
        // The pair's depth and why the workspace did not tolerate it (`workspace_denied`:
        // 1 not a hand link, 2 speed, 3 lead, 4 cell outside the box; 0 none or a provider
        // verdict), so a brake names the conjunct it failed.
        if (!t.set) {
          return std::string();
        }
        std::string out = std::string(t.kind) + " " + name_str(t.a) + " " + name_str(t.b) +
                          " d=" + std::to_string(t.hit.min_distance) +
                          " denied=" + std::to_string(t.hit.workspace_denied);
        const long long sx = voxel_grid_.sx;
        const long long sxy = sx * voxel_grid_.sy;
        if (t.b.tag == 'v' && t.b.idx >= 0 && sxy > 0 && t.b.idx < sxy * voxel_grid_.sz) {
          const long long idx = t.b.idx;
          const Vec3 c =
              voxel_center(voxel_grid_, static_cast<int>(idx % sx),
                           static_cast<int>((idx % sxy) / sx), static_cast<int>(idx / sxy));
          char buf[64];
          std::snprintf(buf, sizeof(buf), " cell=(%.3f,%.3f,%.3f)", c.x, c.y, c.z);
          out += buf;
        }
        return out;
      };
      // Report one collision hit. `hit` supplies BOTH identity and distance,
      // so E-stop evidence always describes a single geometry pair:
      // hit.min_distance is that pair's own surface distance, never the
      // sweep-wide minimum. The sweep minimum (may belong to an exempted
      // pair, e.g. an attached payload's attach-time contact baseline) is
      // logged separately under sweep_min_distance_m and its own span
      // attribute, and stays out of min_distance_m.
      //
      // Evidence also carries q_fk_, the configuration the hit was measured
      // at. `report` is reached only from check_config right after FK, so
      // this is the only geometry the verdict can be about. A predicted
      // step's configuration is reconstructible from no other artifact
      // (depends on the kernel's own DLS Jacobian, lambda, dt) — the
      // drawer-opening stop that opened this issue was adjudicated against
      // the *measured* joints, where the two named links sit 53 mm apart.
      const auto report = [&](const char* kind, WsName na, WsName nb, int step,
                              const CollisionHit& hit) {
        if (voxel_grid_.provider_gate.jog_phase == 1) {
          return;  // a jog session's latch pass collects pairs; it reports nothing
        }
        if (ws_dry_run_) {
          // #349 brake dry run: nothing is reported. The first trip of each pass is
          // recorded without allocating (#349 review F): the as-is pass's is the
          // verdict if the brake does not answer it, the relaxed pass's says why.
          WsTrip& t = ws_speed_override_ ? ws_refused_trip_ : ws_first_trip_;
          if (!t.set) {
            t = WsTrip{true,
                       kind,
                       na,
                       nb,
                       step,
                       hit,
                       voxel_grid_.workspace_region.hand_speed_mps,
                       voxel_grid_.workspace_region.hand_lead_m,
                       ws_speed_measured_row_};
            if (!ws_speed_override_) {
              std::copy(q_fk_.begin(), q_fk_.end(), ws_trip_q_.begin());
            }
          }
          return;
        }
        const std::string a = name_str(na);
        const std::string b = name_str(nb);
        if (jog_in_flight_) {
          // #847: a jog step that fails a collision check never moved anything, and
          // the operator owns the robot: dropped, logged, never latched. No
          // FailureTrigger: nothing autonomous should react to an operator's probe.
          ++chunks_dropped_;
          span->SetAttribute("safety.severity", "warn");
          span->SetAttribute("safety.drop_reason", "jog_refused");
          set_distance_attribute(span, "safety.violation_value", hit.min_distance);
          span->End();
          // A refused peer pair names the depth the provider judged, not only its cell's.
          refuse_jog_step(std::string(kind) + " " + a + " " + b + " step=" + std::to_string(step) +
                          " min_distance_m=" + std::to_string(hit.min_distance) +
                          (std::isfinite(hit.jog_refused_distance)
                               ? " judged_distance_m=" + std::to_string(hit.jog_refused_distance)
                               : std::string()));
          return;
        }
        ++chunks_dropped_;
        // Advisory band (#176): a declared payload's own receptacle contact is
        // refused, not latched — chunk dropped, skill may retry, instead of an
        // operator /openral/estop_reset over a contact measured in millimetres.
        //
        // Bounded three ways (any failing gives today's stop): hit.advisory
        // is set only for an attached payload inside its live declaration,
        // within one voxel of the approach allowance; refusals are capped;
        // every other check here reaches report with advisory == false.
        // A carried payload touching the world: the chunk is refused, the arm keeps its last
        // accepted command, nothing latches. The robot's own links (world, self, peer) and the
        // payload against the robot or a peer still stop below. Only a voxel contact ('v'):
        // the contact-force gate ('f') and a declared place target ('p') keep their own
        // verdicts, and an advisory hit keeps the advisory band's cap below.
        if (payload_world_refusal_applies(payload_world_refuses_, na.tag, nb.tag, hit.advisory,
                                          std::strcmp(kind, "world") == 0)) {
          ++payload_world_refusals_;
          last_drop_reason_ = "payload_world_contact";
          publish_collision_failure(*msg, kind, a, b, step, hit, q_fk_);
          report_refusal(*msg, openral_msgs::msg::SafetyStatus::DROP_PAYLOAD_WORLD,
                         "payload_world_contact");
          RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                               "safety.payload_world_contact a=%s b=%s step=%d min_distance_m=%g "
                               "consecutive=%llu (action refused, no latch)",
                               a.c_str(), b.c_str(), step, log_distance(hit.min_distance),
                               static_cast<unsigned long long>(payload_world_refusals_));
          span->SetAttribute("safety.severity", "advisory");
          span->SetAttribute("safety.drop_reason", "payload_world_contact");
          set_distance_attribute(span, "safety.violation_value", hit.min_distance);
          span->End();
          return;
        }
        if (hit.advisory && advisory_refusals_ < place_advisory_max_consecutive_) {
          ++advisory_refusals_;
          last_drop_reason_ = "collision_advisory";
          publish_collision_failure(*msg, kind, a, b, step, hit, q_fk_);
          // Typed and non-latching on the status topic like every other drop: a runner waiting
          // for this chunk's application learns it was refused instead of timing out on it.
          report_refusal(*msg, openral_msgs::msg::SafetyStatus::DROP_PLACE_ADVISORY,
                         "collision_advisory");
          RCLCPP_WARN(this->get_logger(),
                      "safety.collision_advisory kind=%s a=%s b=%s step=%d min_distance_m=%g "
                      "sweep_min_distance_m=%g place_target=%s consecutive=%llu/%llu "
                      "(action refused, no latch)",
                      kind, a.c_str(), b.c_str(), step, log_distance(hit.min_distance),
                      log_distance(hit.sweep_min_distance), place_declaration_target_.c_str(),
                      static_cast<unsigned long long>(advisory_refusals_),
                      static_cast<unsigned long long>(place_advisory_max_consecutive_));
          span->SetAttribute("safety.severity", "advisory");
          span->SetAttribute("safety.drop_reason", "collision_advisory");
          set_distance_attribute(span, "safety.violation_value", hit.min_distance);
          set_distance_attribute(span, "safety.sweep_min_distance_m", hit.sweep_min_distance);
          span->SetAttribute("safety.place_allowance_active", hit.place_allowance_active);
          span->SetAttribute("safety.advisory_consecutive",
                             static_cast<int64_t>(advisory_refusals_));
          span->End();
          return;
        }
        last_drop_reason_ = "collision";
        fault_latch_ = true;
        ++stop_epoch_;  // ADR-0140: the /openral/estop published below
        last_estop_at_ = std::chrono::steady_clock::now();
        publish_collision_failure(*msg, kind, a, b, step, hit, q_fk_);
        set_safety_status(true, openral_msgs::msg::SafetyStatus::KIND_COLLISION, kind,
                          msg->rskill_id, msg->trace_id);
        std_msgs::msg::Empty estop_msg;
        estop_pub_->publish(estop_msg);
        // `place_allowance_active` is disclosure, never justification: the stop
        // happened, and the distance quoted is the pair's true one. It says the
        // margin that pair was gated against had been reduced by a live place
        // declaration, so an incident review can tell that case apart from an
        // ordinary stop without re-deriving it (CLAUDE.md §1.4). With a region-replacing
        // provider, it, not the (cleared) legacy region, is the grasp exemption (as in the
        // FailureTrigger).
        const char* grasp_source = grasp_exemption_source();
        const bool grasp_active = std::strcmp(grasp_source, "none") != 0;
        const bool by_provider = std::strcmp(grasp_source, "provider") == 0;
        // The #349 workspace gate this candidate ran under, whoever owns the rule: the in-tree
        // region, else the provider's verdict region (ADR-0121 API v5), whose hand readings are
        // the same row's. `workspace_denied` reads the same gate (`workspace_denial`).
        const char* ws_gate = workspace_gate();
        RCLCPP_ERROR(
            this->get_logger(),
            "safety.collision kind=%s a=%s b=%s step=%d min_distance_m=%g "
            "sweep_min_distance_m=%g mode=%u rskill_id=%s place_allowance_active=%d "
            "place_target=%s depth_is_box_bound=%d grasp_exemption_active=%d "
            "grasp_target=%s grasp_exemption_source=%s%s%s "
            "workspace_gate_active=%d hand_speed_mps=%g "
            "hand_lead_m=%g hand_speed_source=%s workspace_denied=%d workspace_gate=%s "
            "task_box_live=%d",
            kind, a.c_str(), b.c_str(), step, log_distance(hit.min_distance),
            log_distance(hit.sweep_min_distance), static_cast<unsigned>(view.control_mode),
            msg->rskill_id.c_str(), static_cast<int>(hit.place_allowance_active),
            hit.place_allowance_active ? place_declaration_target_.c_str() : "",
            static_cast<int>(hit.depth_is_box_bound), static_cast<int>(grasp_active),
            grasp_active ? grasp_declaration_target_.c_str() : "", grasp_source,
            by_provider ? ":" : "", by_provider ? provider_->name() : "",
            static_cast<int>(std::strcmp(ws_gate, "none") != 0),
            voxel_grid_.workspace_region.hand_speed_mps, voxel_grid_.workspace_region.hand_lead_m,
            ws_speed_measured_row_ ? "measured" : "commanded", hit.workspace_denied, ws_gate,
            // The declared box the provider was handed for this candidate (it may have expired
            // since), whether or not #349 gates on it.
            static_cast<int>(provider_ != nullptr ? provider_task_box_live_ : workspace_live()));
        if (std::strcmp(ws_gate, "none") != 0) {
          span->SetAttribute("safety.workspace_hand_speed_mps",
                             voxel_grid_.workspace_region.hand_speed_mps);
          span->SetAttribute("safety.workspace_hand_speed_source",
                             ws_speed_measured_row_ ? "measured" : "commanded");
          span->SetAttribute("safety.workspace_hand_lead_m",
                             voxel_grid_.workspace_region.hand_lead_m);
        }
        span->SetAttribute("safety.severity", "violation");
        span->SetAttribute("safety.drop_reason", "collision");
        span->SetAttribute("safety.collision_mode", static_cast<int64_t>(view.control_mode));
        set_distance_attribute(span, "safety.violation_value", hit.min_distance);
        set_distance_attribute(span, "safety.sweep_min_distance_m", hit.sweep_min_distance);
        span->SetAttribute("safety.place_allowance_active", hit.place_allowance_active);
        // Disclosure, never a gate: the reported depth is the OBB's bound
        // rather than a measurement of the hulls the evidence names. An
        // adjudicator that subtracts this number from a mesh-level probe must
        // not read it as the hull depth (#191/#202, 2026-09-04 battery).
        span->SetAttribute("safety.depth_is_box_bound", hit.depth_is_box_bound);
        span->AddEvent(otel::kSafetyViolationEventName, {{"safety.kind", kind}});
        span->End();
      };

      // FK one configuration `q` (length n_dof) and run the enabled geometric
      // checks; report + estop and return true on the first hit. Shared by the
      // position and velocity paths so they can never diverge.
      const std::size_t robot_ndof = q_fk_.size();  // FK dof span (envelope n_dof)
      // FK a full robot-dof configuration `q` in the base_link frame: copy + zero
      // the mobile-base dofs so the arm capsules land in the same frame as the
      // base-relative world/voxel grid (otherwise the base's world pose pushes
      // the arm metres outside the local map). No-op for fixed-base arms. Leaves
      // the result in collision_scratch_ (reused by the predictive Jacobian).
      const auto fk_config = [&](const double* q) {
        std::copy(q, q + robot_ndof, q_fk_.begin());
        for (const int d : collision_base_dofs_) {
          q_fk_[static_cast<std::size_t>(d)] = 0.0;
        }
        forward_kinematics(collision_model_, q_fk_.data(), robot_ndof, collision_scratch_);
      };
      if (attached_contact_snapshot_mask_ != 0 || attached_contact_active_ ||
          support_witness_live_ != 0) {
        fk_config(q_meas_.data());
        if (attached_contact_snapshot_mask_ != 0 || attached_contact_active_) {
          attached_contact_active_ = update_attached_voxel_contacts(
              attached_model_, collision_scratch_, voxel_grid_, attached_contact_mask_.data(),
              attached_contact_distance_.data(), attached_contact_mask_.size(),
              attached_contact_distance_.size(), attached_contact_snapshot_mask_);
          attached_contact_snapshot_mask_ = 0;
        }
        // Refresh the witness latch against the MEASURED configuration only —
        // a predicted pose must never keep an exemption alive. Separation kills
        // it here, permanently, until World State attests a new contact.
        const std::uint8_t before = support_witness_live_;
        support_witness_live_ =
            update_support_contact_witnesses(attached_model_, collision_scratch_, voxel_grid_,
                                             support_witness_live_, attached_collision_margin_m_);
        if (support_witness_live_ != before) {
          late.info("safety.support_witness_separated live=0x%x was=0x%x",
                    static_cast<unsigned>(support_witness_live_), static_cast<unsigned>(before));
        }
      }
      voxel_grid_.support_witness_live = support_witness_live_;
      // Re-evaluated per candidate action, not only when a world state lands:
      // the declaration's own backstop is what stops an allowance outliving the
      // goal that justified it if the producer stalls (HZ-0097-3/4).
      voxel_grid_.place_region = place_declaration_live() ? place_region_ : PlaceApproachRegion{};
      // ADR-0115 draft: the grasp exemption, re-evaluated per candidate for the
      // same reason. During the handover (the declared object is attached) it
      // lives only while that payload's origin — FK of the MEASURED
      // configuration, never a predicted one — is inside the region; once it
      // leaves, the declaration retires for good. No fresh measured state means
      // no exemption for this candidate (not a retirement).
      bool grasp_live = grasp_allowance_enabled_ && grasp_declaration_live();
      if (grasp_live && grasp_region_.handover) {
        if (!measured_state_fresh() || grasp_region_.object_index >= attached_model_.n_objects ||
            attached_model_.objects[grasp_region_.object_index].attach_link < 0) {
          grasp_live = false;
        } else {
          fk_config(q_meas_.data());
          const AttachedObject& obj = attached_model_.objects[grasp_region_.object_index];
          const Transform& link =
              collision_scratch_.link_world[static_cast<std::size_t>(obj.attach_link)];
          const Vec3& p = obj.pose_in_link.t;
          const Vec3 origin{link.t.x + link.r[0] * p.x + link.r[1] * p.y + link.r[2] * p.z,
                            link.t.y + link.r[3] * p.x + link.r[4] * p.y + link.r[5] * p.z,
                            link.t.z + link.r[6] * p.x + link.r[7] * p.y + link.r[8] * p.z};
          if (!grasp_region_contains(grasp_region_, origin)) {
            retire_grasp_declaration("handover_exit", &late);
            grasp_live = false;
          }
        }
      }
      voxel_grid_.grasp_region = grasp_live ? grasp_region_ : GraspTargetRegion{};
      const bool region_live = grasp_live;  // ADR-0115's verdict, before a provider re-sources it
      if (provider_replaces_region_) {
        // ADR-0121: the provider is the grasp exemption source; the open region exempts nothing.
        voxel_grid_.grasp_region = GraspTargetRegion{};
      }
      span->SetAttribute("safety.grasp_exemption_active", grasp_live);
      // #349: the manipulation workspace, re-evaluated per candidate like the
      // grasp region. Its hand speed and lead are set per checked row below;
      // they are known only for a JOINT_POSITION chunk with a fresh measured
      // state (the lead's reference, and row 0's fallback). Every other mode
      // keeps them +inf, i.e. no exemption.
      const bool workspace_on = workspace_contact_enabled_ && workspace_live();
      voxel_grid_.workspace_region = workspace_on ? workspace_region_ : WorkspaceContactRegion{};
      // ADR-0121: hand the provider this candidate's read-only view. Every pointer is kernel-owned
      // and preallocated; the provider is asked about pairs only through the voxel check below.
      voxel_grid_.provider_gate.provider = provider_.get();
      voxel_grid_.provider_gate.links = provider_links_.empty() ? nullptr : provider_links_.data();
      voxel_grid_.provider_gate.links_n = provider_links_.size();
      voxel_grid_.provider_gate.carriers =
          carrier_links_.size() == provider_links_.size() ? carrier_links_.data() : nullptr;
      voxel_grid_.provider_gate.row = 0;
      const ProviderGate* const provider_gate =
          provider_ != nullptr ? &voxel_grid_.provider_gate : nullptr;
      if (provider_ != nullptr) {
        // The cover check first (once per grid; the provider's cover hold is decided in it), so
        // every view carries this grid's `cover_ok`.
        const bool tracked_frame_ok = tracked_n_ > 0 && refresh_tracked_cover(late);
        std::size_t n_view = 0;
        provider_view_index_.fill(-1);
        for (std::size_t i = 0; i < tracked_n_ && n_view < provider_tracked_.size(); ++i) {
          const TrackedEntry& e = tracked_[i];
          if (tracked_retired_.contains(e.id_hash, e.epoch)) {
            continue;
          }
          provider_view_index_[i] = static_cast<int>(n_view);
          provider_tracked_[n_view++] = tracked_view(e);
        }
        const bool fresh = measured_state_fresh();
        // The kernel's own FK at the measured state, base dofs zeroed as its checks do.
        const bool fk_meas = fresh && q_meas_.size() == provider_q_fk_.size() &&
                             !provider_meas_scratch_.link_world.empty();
        if (fk_meas) {
          std::copy(q_meas_.begin(), q_meas_.end(), provider_q_fk_.begin());
          for (const int d : collision_base_dofs_) {
            provider_q_fk_[static_cast<std::size_t>(d)] = 0.0;
          }
          forward_kinematics(collision_model_, provider_q_fk_.data(), provider_q_fk_.size(),
                             provider_meas_scratch_);
        }
        CandidateView pview;
        pview.model = &collision_model_;
        pview.grid = world_voxel_enabled_ ? &voxel_grid_ : nullptr;
        pview.q_measured = fresh && !q_meas_.empty() ? q_meas_.data() : nullptr;
        pview.dq_measured = fresh && dq_meas_.size() == q_meas_.size() && !dq_meas_.empty()
                                ? dq_meas_.data()
                                : nullptr;
        pview.n_dof = q_meas_.size();
        pview.tracked = provider_tracked_.data();
        pview.n_tracked = n_view;
        pview.relaxable_links = voxel_grid_.provider_gate.links;
        pview.now_ns = this->now().nanoseconds();
        pview.position_mode = is_position;
        pview.control_period_s = collision_seed_dt_s_;
        pview.measured = fk_meas ? &provider_meas_scratch_ : nullptr;
        pview.region_max_age_ns = static_cast<std::int64_t>(grasp_region_max_age_s_ * 1e9);
        pview.tracked_frame_ok = tracked_frame_ok;
        pview.tracked_stream_fresh = attached_received_ && tracked_stream_fresh();
        pview.grid_seq = voxel_grid_seq_;
        pview.workspace_period_s = workspace_control_period_s_;
        const bool static_ok = static_cells_marked_ > 0 && !voxel_overflow_;
        pview.static_cells = static_ok ? static_cells_.data() : nullptr;
        pview.static_points_declared = !static_points_.empty();
        pview.voxel_overflow = voxel_overflow_;
        std::size_t n_att = 0;
        for (std::size_t i = 0; i < attached_model_.n_objects && i < attached_binding_.size() &&
                                n_att < provider_attachments_.size();
             ++i) {
          const AttachedBinding& b = attached_binding_[i];
          AttachmentView& a = provider_attachments_[n_att++];
          a.object_id_hash = b.id_hash;
          a.epoch = b.epoch;
          a.attach_link = attached_model_.objects[i].attach_link;
          a.evidence = b.evidence;
          a.on_hand = b.tracked && b.off_hand == nullptr;
          a.bind_low_z = b.bind_low_z;
          a.track_index = b.track_k >= 0 && static_cast<std::size_t>(b.track_k) < tracked_n_
                              ? provider_view_index_[static_cast<std::size_t>(b.track_k)]
                              : -1;
        }
        pview.attached_model = &attached_model_;
        pview.attachments = provider_attachments_.data();
        pview.n_attachments = n_att;
        pview.static_cells_n = static_ok ? static_cast<std::size_t>(voxel_grid_.sx) *
                                               static_cast<std::size_t>(voxel_grid_.sy) *
                                               static_cast<std::size_t>(voxel_grid_.sz)
                                         : 0;
        DeclarationView& dv = pview.declaration;
        dv.live = region_live;
        dv.refused = grasp_declaration_refused_;
        dv.wrong_claim = grasp_wrong_claim_;
        dv.tracked_active = tracked_decl_active_;
        dv.key_hash = tracked_decl_active_ ? tracked_decl_key_hash_ : 0;
        dv.stamp_ns = grasp_declaration_stamp_ns_;
        dv.timeout_s = grasp_declaration_timeout_s_;
        dv.grasp_region = region_live && grasp_region_.valid ? &grasp_region_ : nullptr;
        provider_task_box_live_ = workspace_live();
        dv.workspace = provider_task_box_live_ ? &workspace_region_ : nullptr;
        dv.hands = provider_hands_valid_ ? &provider_hands_ : nullptr;
        provider_->begin_candidate(pview);
      }
      // ADR-0121: with a provider and the in-tree rule off, the kernel still MEASURES the hand
      // (the measurement stays open) and hands the values to the provider's queries.
      ws_provider_measure_ = provider_ != nullptr && !workspace_on && workspace_live() &&
                             !workspace_link_index_.empty() && workspace_control_period_s_ > 0.0;
      voxel_grid_.provider_gate.hand_speed_mps = std::numeric_limits<double>::infinity();
      voxel_grid_.provider_gate.hand_lead_m = std::numeric_limits<double>::infinity();
      voxel_grid_.provider_gate.hand_contact = false;
      // API v5: the #349 verdict the kernel quotes to the provider, on the provider's bounds and
      // the same live workspace the provider is handed (`DeclarationView::workspace`), with a grid.
      const bool provider_ws = provider_ != nullptr && provider_workspace_on_ && !workspace_on &&
                               world_voxel_enabled_ && workspace_live();
      provider_workspace_ = provider_ws ? workspace_region_ : WorkspaceContactRegion{};
      voxel_grid_.provider_gate.workspace = provider_ws ? &provider_workspace_ : nullptr;
      const bool workspace_speed_known =
          (workspace_on || ws_provider_measure_) && is_position && measured_state_fresh();
      workspace_speed_measured_ = false;  // set below for a position chunk with dq_meas_
      ws_hand_contact_ = false;
      ws_speed_measured_row_ = false;
      // Either owner's gate (`workspace_gate`): under a provider the in-tree rule is off.
      span->SetAttribute("safety.workspace_contact_active", workspace_on || provider_ws);
      span->SetAttribute("safety.workspace_gate", workspace_gate());
      std::uint64_t workspace_chunk_pairs = 0;
      std::int64_t provider_chunk_pairs = 0;  // ADR-0121, this candidate's tolerated pairs
      double workspace_chunk_min = std::numeric_limits<double>::infinity();
      // FK `q` then run the enabled checks at `margin + extra_margin` (extra>0 for
      // predictive steps, inflating with look-ahead depth). report + return true
      // on the first hit. `q` is a position row, the measured seed, or a
      // predicted Cartesian config.
      // Fold one check's sweep-wide minimum into the chunk's smallest slack
      // (#188). `m` is the margin THAT check was gated against, including the
      // predictive look-ahead inflation, so the comparison is like-for-like.
      //
      // A check that did not trip can still read a negative sweep minimum: an
      // EXEMPTED pair (live support witness, embedded attach-time residue, the
      // grasp target) sits inside the margin by construction and reaches the
      // sweep minimum at its true depth. The sweep keeps ONE minimum, so
      // discarding that negative would discard every non-exempt pair's graded
      // slack with it and send the chunk out at full rate beside a cell it must
      // not touch. Clamped to 0, an exempt contact reads as the band's slowest
      // rate: the most conservative reading short of a stop. A check that DID
      // trip reports and returns, so its clamped slack never scales anything.
      const auto note_slack = [&](const CollisionHit& h, double m) {
        const double slack = std::max(h.sweep_min_distance - m, 0.0);
        if (slack < collision_min_slack_m) {
          collision_min_slack_m = slack;
        }
      };
      // #349 disclosure of tolerated workspace pairs, never silent: count, tally,
      // WARN <= 1 Hz per link. `who` prefixes the link: "" for a hand link,
      // "payload@" for a payload carried by it.
      const auto disclose_workspace = [&](const CollisionHit& hit, int step, const char* who) {
        if (hit.workspace_pairs <= 0 || ws_quiet_) {
          return;
        }
        const double speed = voxel_grid_.workspace_region.hand_speed_mps;
        const double lead = voxel_grid_.workspace_region.hand_lead_m;
        workspace_chunk_pairs += static_cast<std::uint64_t>(hit.workspace_pairs);
        workspace_chunk_min = std::min(workspace_chunk_min, hit.workspace_min_distance);
        workspace_pairs_total_ += static_cast<std::uint64_t>(hit.workspace_pairs);
        workspace_min_distance_total_ =
            std::min(workspace_min_distance_total_, hit.workspace_min_distance);
        if (speed > workspace_speed_max_seen_) {
          workspace_speed_max_seen_ = speed;
          workspace_speed_max_measured_ = ws_speed_measured_row_;
        }
        workspace_lead_max_seen_ = std::max(workspace_lead_max_seen_, lead);
        const auto l = static_cast<std::size_t>(hit.workspace_link);
        const auto wall = std::chrono::steady_clock::now();
        if (l < workspace_last_warn_.size() &&
            wall - workspace_last_warn_[l] >= std::chrono::seconds(1)) {
          workspace_last_warn_[l] = wall;
          late.warn("safety.workspace_contact link=%s%s cell=%d depth_mm=%.1f "
                    "speed_mps=%.3f speed_source=%s max_mps=%g lead_m=%.4f "
                    "lead_allow_m=%.4f max_lead_m=%g pairs=%d step=%d target=%s",
                    who, link_name(hit.workspace_link).c_str(), hit.workspace_cell,
                    std::max(0.0, -hit.workspace_min_distance) * 1e3, speed,
                    ws_speed_measured_row_ ? "measured" : "commanded", workspace_max_speed_mps_,
                    lead, ws_lead_allow_m_, workspace_max_lead_m_, hit.workspace_pairs, step,
                    workspace_target_.c_str());
        }
        span->SetAttribute("safety.workspace_contact_pairs",
                           static_cast<int64_t>(workspace_chunk_pairs));
        span->SetAttribute("safety.workspace_contact_max_depth_m",
                           std::max(0.0, -workspace_chunk_min));
        span->SetAttribute("safety.workspace_hand_speed_mps", speed);
        span->SetAttribute("safety.workspace_hand_speed_source",
                           ws_speed_measured_row_ ? "measured" : "commanded");
        span->SetAttribute("safety.workspace_hand_lead_m", lead);
      };
      // ADR-0121: never silent. Every pair the provider tolerated is counted, the chunk's count is
      // a span attribute, and one WARN a second names the deepest.
      const auto disclose_provider = [&](const CollisionHit& hit, int step, const char* who) {
        if (hit.provider_pairs <= 0 || provider_ == nullptr || ws_quiet_) {
          return;
        }
        if (jog_in_flight_) {
          // 0 latch, 1 measured, 2 row 0, 3 a later row.
          const std::uint8_t phase = voxel_grid_.provider_gate.jog_phase;
          const std::size_t pass = phase == 1 ? 0 : phase == 3 ? 1 : step == 0 ? 2 : 3;
          jog_depth_m_[pass] = std::max(jog_depth_m_[pass], -hit.provider_min_distance);
        }
        provider_pairs_total_ += static_cast<std::uint64_t>(hit.provider_pairs);
        provider_chunk_pairs += static_cast<std::int64_t>(hit.provider_pairs);
        span->SetAttribute("safety.exemption_provider_pairs", provider_chunk_pairs);
        const auto wall = std::chrono::steady_clock::now();
        if (wall - provider_last_warn_ >= std::chrono::seconds(1)) {
          provider_last_warn_ = wall;
          late.warn("safety.exemption_provider_contact provider=%s link=%s%s other=%d "
                    "depth_mm=%.1f pairs=%d step=%d",
                    provider_->name(), who, link_name(hit.provider_link).c_str(), hit.provider_cell,
                    -hit.provider_min_distance * 1e3, hit.provider_pairs, step);
        }
      };
      // `workspace_prev`: the hand links' poses at the previous row of the same
      // construction (for row 0, the previously accepted command where fresh,
      // else the measured state); nullptr = speed and lead unknown.
      const auto check_config = [&](const double* q, int step, double extra_margin = 0.0,
                                    std::vector<Transform>* workspace_prev = nullptr) -> bool {
        if (voxel_grid_.workspace_region.valid || ws_provider_measure_) {
          const bool known = workspace_prev != nullptr;
          // The lead at `q` with the jaws held at measured: the arm's push only.
          if (known) {
            std::copy(q, q + q_lead_.size(), q_lead_.begin());
            for (const int d : workspace_jaw_cols_) {
              q_lead_[static_cast<std::size_t>(d)] = q_meas_[static_cast<std::size_t>(d)];
            }
            fk_config(q_lead_.data());
          }
          // Row `step` is executed `step` periods from now: by then a free hand may
          // have travelled `step` periods at the speed bound, so only the lead past
          // that allowance is a push (#349 r31: a chunk's last row 1.7 s out led
          // 0.48 m on a plain carry and braked every chunk). Row 0 (and the measured
          // state, step -1) gets no allowance: a blocked hand is re-judged against
          // the fresh measured pose at every chunk, so the executed push never
          // exceeds the lead bound plus one period. A hand already touching
          // (`ws_hand_contact_`) gets no allowance on any row (#349 review A: a blocked
          // hand does not travel with the command, and one open-loop chunk could push
          // it max_lead + s*v*T, ~0.18 m). A hand free now that meets something
          // mid-chunk keeps the allowance until the next chunk's re-check, which sees
          // it in contact: that push is bounded by one chunk's allowance.
          ws_lead_allow_m_ = step > 0 && !ws_hand_contact_
                                 ? workspace_max_speed_mps_ * workspace_control_period_s_ *
                                       static_cast<double>(step)
                                 : 0.0;
          const double raw_lead = !known               ? std::numeric_limits<double>::infinity()
                                  : ws_speed_override_ ? 0.0
                                                       : workspace_hand_lead();
          voxel_grid_.workspace_region.hand_lead_m =
              std::isfinite(raw_lead) ? std::max(0.0, raw_lead - ws_lead_allow_m_) : raw_lead;
          voxel_grid_.provider_gate.hand_lead_m = raw_lead;  // ADR-0121: before any allowance
          fk_config(q);
          // Row 0 with a fresh measured velocity: the measured speed only. Its
          // commanded step (from the previous command or the measured state) is the
          // chunk-boundary jump the arm smooths, already bounded by the lead (#349 r41:
          // reading it as speed held the arm still every chunk, 2013 brakes a run).
          // Rows s >= 1: the larger of the measured and the commanded row-to-row speed
          // (#349 review B: a fast command within a chunk must not read slow). Without a
          // fresh measured velocity the commanded speed governs every row.
          double speed =
              known && ws_speed_override_ ? 0.0 : std::numeric_limits<double>::infinity();
          ws_speed_measured_row_ = false;
          if (known && !ws_speed_override_) {
            const double commanded = workspace_hand_speed(*workspace_prev);  // advances prev
            speed = commanded;
            if (workspace_speed_measured_ &&
                (step <= 0 || workspace_measured_speed_mps_ >= commanded)) {
              speed = workspace_measured_speed_mps_;
              ws_speed_measured_row_ = true;
            }
          }
          voxel_grid_.workspace_region.hand_speed_mps = speed;
          voxel_grid_.provider_gate.hand_speed_mps = speed;
          voxel_grid_.provider_gate.hand_contact = ws_hand_contact_;
          // API v5: the provider's verdict region reads the same row as the in-tree one would.
          provider_workspace_.hand_speed_mps = speed;
          provider_workspace_.hand_lead_m = voxel_grid_.workspace_region.hand_lead_m;
        } else {
          fk_config(q);
        }
        if (self_collision_enabled_) {
          // #349: two slow hands meeting inside the live workspace are tolerated
          // like a hand meeting an object there (WARN `link=self@<a> cell=<b index>`).
          voxel_grid_.provider_gate.row = step;
          const auto hit = check_self_collision(
              collision_model_, collision_scratch_, self_collision_margin_m_ + extra_margin,
              workspace_contact_enabled_ ? &voxel_grid_.workspace_region : nullptr, provider_gate);
          disclose_workspace(hit, step, "self@");
          disclose_provider(hit, step, "self@");
          // NOT folded into the graded band (#188), deliberately, since #191.
          // A robot's tightest self-pair is a property of how it is BUILT, not
          // of where it is going: on `panda_mobile`, `panda_link5` <->
          // `panda_link7` is never further apart than 22.72 mm at ANY of the
          // 14641 poses of the subspace that moves it — 0 of them clear a 50 mm
          // band, let alone the 100 mm one. Folding that in pins the scale at a
          // constant (0.21 at 100 mm / k=20, measured) and the world term, which
          // the chunk CAN act on, then only matters below 22 mm. That is not a
          // slowdown, it is a permanent speed limit wearing one's name. The
          // self-collision LATCH is untouched; only its contribution to the
          // velocity band is dropped, which restores the pre-#188 rate on the
          // self path and leaves the world path doing what #188 built it for.
          if (hit.hit) {
            report("self", WsName{'l', hit.link_a}, WsName{'l', hit.link_b}, step, hit);
            return true;
          }
        }
        if (world_voxel_enabled_) {
          // The band is handed in as extra SCAN width, not extra margin: a
          // cell still trips at the margin, but a cell that is merely inside
          // the band has to be visited for `sweep_min_distance` to see it at
          // all. Without this the window is sized by the margin alone and the
          // minimum jumps from "nothing in range" straight to a tripping cell —
          // which made this whole mechanism dead code until a real scene run
          // showed the scale going 1.0 → E-stop with nothing in between.
          voxel_grid_.provider_gate.row = step;
          const auto hit = check_voxel_collision(
              collision_model_, collision_scratch_, voxel_grid_,
              world_voxel_margin_m_ + extra_margin, collision_scale_proximity_m_,
              carrier_links_.empty() ? nullptr : carrier_links_.data());
          note_slack(hit, world_voxel_margin_m_ + extra_margin);
          disclose_workspace(hit, step, "");
          disclose_provider(hit, step, "");
          if (hit.hit) {
            report("world", WsName{'l', hit.link_a}, WsName{'v', hit.link_b}, step, hit);
            return true;
          }
        }
        if (attached_collision_enabled_ && attached_model_.n_objects > 0) {
          // Grasped payloads (ADR-0092): check the attach-link-composed payload
          // geometry against occupancy voxels and the robot's own links
          // (except the attach link + explicit touch links). The
          // collision_kind stays "self"/"world"/"peer" to satisfy CollisionEvidence;
          // the attach:<object_id> label marks it as a payload hit.
          const double amargin = attached_collision_margin_m_ + extra_margin;
          // Legacy contact phase: without an attestation the kernel still can
          // not tell a legitimate support contact from a real one, so it keeps
          // skipping the predicted Cartesian steps. With a live witness it does
          // not need to — the exemption is pose-dependent and bounded — so the
          // predicted steps are checked too. That is strictly more checking.
          const bool contact_constrained_prediction =
              is_cartesian && attached_contact_active_ && step >= 0 && support_witness_live_ == 0;
          if (world_voxel_enabled_ && !contact_constrained_prediction) {
            const auto hit = check_attached_voxel_collision(collision_model_, attached_model_,
                                                            collision_scratch_, voxel_grid_,
                                                            amargin, collision_scale_proximity_m_);
            note_slack(hit, amargin);
            disclose_workspace(hit, step, "payload@");
            disclose_provider(hit, step, "payload@");
            if (hit.hit) {
              // ADR-0098: when declared target geometry adjudicated the pair,
              // hit.min_distance is the distance to that BODY, not the cell
              // link_b indexes, so the evidence must name the body —
              // quoting one geometry's distance under another's identity is
              // the CollisionHit-forbidden failure #187 fixed.
              report("world", WsName{'a', hit.link_a},
                     WsName{hit.place_target_adjudicated ? 'p' : 'v', hit.link_b}, step, hit);
              return true;
            }
          }
          const auto hit = check_attached_self_collision(
              collision_model_, attached_model_, collision_scratch_, amargin,
              workspace_contact_enabled_ ? &voxel_grid_.workspace_region : nullptr, provider_gate,
              payload_narrowing_workspace(workspace_contact_enabled_, provider_ != nullptr,
                                          workspace_live(), workspace_region_),
              carrier_links_.empty() ? nullptr : carrier_links_.data());
          note_slack(hit, amargin);
          disclose_workspace(hit, step, "payload-self@");
          disclose_provider(hit, step, "payload-self@");
          if (hit.hit) {
            report("self", WsName{'a', hit.link_a}, WsName{'l', hit.link_b}, step, hit);
            return true;
          }
          // ADR-0100 contact-force gate, survey Path C. Evaluated LAST, after
          // every geometric check above passed — makes "additive
          // conservatism" literally true: the only configurations this can
          // reach are ones the kernel was about to accept, so it can only
          // turn an accept into a refusal, never widen a margin or create an
          // exemption; geometry keeps priority in the evidence.
          //
          // Configuration-invariant across the horizon (witness describes
          // measured contact now, not a predicted one), so it's reported at
          // the step being checked and the whole chunk is refused, exactly
          // as any other hit at that step would be.
          const auto force = check_contact_force_gate(attached_model_, this->now().nanoseconds(),
                                                      envelope_.contact_force_threshold_n);
          if (force.tripped) {
            CollisionHit fhit{};
            fhit.hit = true;
            fhit.link_a = force.object_index;
            fhit.link_b = -1;
            // There is no geometric pair here, and inventing a distance for one
            // would put a number in the evidence that no check measured — the
            // single-pair-coherence rule `CollisionHit` exists to enforce. The
            // force numbers travel in the log line below instead.
            fhit.min_distance = std::numeric_limits<double>::infinity();
            fhit.sweep_min_distance = std::numeric_limits<double>::infinity();
            report("world", WsName{'a', force.object_index}, WsName{'f', 0}, step, fhit);
            RCLCPP_ERROR(this->get_logger(),
                         "safety.contact_force_gate object=%s target=%s magnitude_n=%g "
                         "threshold_n=%g step=%d",
                         attached_label(force.object_index).c_str(),
                         place_declaration_target_.c_str(), force.magnitude_n, force.threshold_n,
                         step);
            return true;
          }
        }
        // Peer phase (ADR-0137): the robot and anything it carries against the other
        // robots' own geometry. `peer_grid_` carries no region and no provider, so no
        // contact exemption applies: a peer cell trips wherever it is.
        // Reported as kind "peer" (#767): a stop against another robot reads apart from a
        // world stop on /openral/safety_status and in the evidence; the check is unchanged.
        // Known limit: a peer the cameras see can trip the world-octomap phase above first and
        // is then still reported "world"; checking world hits against the peer grid is a follow-up.
        if (peer_voxel_enabled_) {
          peer_grid_.provider_gate.row = step;
          const auto hit = check_voxel_collision(
              collision_model_, collision_scratch_, peer_grid_,
              world_voxel_margin_m_ + extra_margin, collision_scale_proximity_m_,
              peer_unchecked_links_.empty() ? nullptr : peer_unchecked_links_.data());
          note_slack(hit, world_voxel_margin_m_ + extra_margin);
          disclose_provider(hit, step, "peer@");
          if (hit.hit) {
            report("peer", WsName{'l', hit.link_a}, WsName{'r', hit.link_b}, step, hit);
            return true;
          }
          if (attached_collision_enabled_ && attached_model_.n_objects > 0) {
            const double amargin = attached_collision_margin_m_ + extra_margin;
            const auto phit = check_attached_voxel_collision(collision_model_, attached_model_,
                                                             collision_scratch_, peer_grid_,
                                                             amargin, collision_scale_proximity_m_);
            note_slack(phit, amargin);
            if (phit.hit) {
              report("peer", WsName{'a', phit.link_a}, WsName{'r', phit.link_b}, step, phit);
              return true;
            }
          }
        }
        return false;
      };

      if (is_position) {
        // #349 hand speed and lead. The speed bound is about impact energy. Two
        // readings, the larger governs (#349 review B): the measured hand speed,
        // FK(q_meas + dq_meas * period) against FK(q_meas) over one period, the
        // same for every row; and the commanded row-to-row speed below, so a fast
        // command issued from rest does not read as slow. The chunk executor's
        // 0.5-1 rad chunk-boundary steps read fast this way: under the brake such
        // a speed-only violation creeps at the bounded speed instead of stopping.
        //
        // Commanded speed: row s is reached from row s-1 in one
        // control period. Row 0's previous row is, per joint the row commands,
        // that joint's previously ACCEPTED command while it is fresh, else its
        // measured value (a position-controlled arm trails its command by
        // several periods, so measured-to-row reads tracking lag as speed;
        // the fallback can only read the hand faster, never slower). Joints the
        // row does not command keep the value the check places them at (the
        // measured state; for the tick-partner check, the partner's committed
        // target), so they add no phantom motion. The lead is always taken
        // against the MEASURED configuration.
        std::vector<Transform>* ws_plain = nullptr;
        std::vector<Transform>* ws_partner = nullptr;
        if (workspace_speed_known) {
          const std::int64_t now_ns = this->now().nanoseconds();
          const bool full_row = msg->joint_names.empty();
          fk_config(q_meas_.data());
          workspace_snapshot(workspace_meas_pose_);
          // Is the measured hand (or its payload) already touching? Every hand pair
          // read as tolerated (speed and lead 0), so only contact is asked; an arm
          // link's hit counts too (#349 review A: a touching hand gets no per-row
          // lead allowance).
          if (world_voxel_enabled_) {
            voxel_grid_.workspace_region.hand_speed_mps = 0.0;
            voxel_grid_.workspace_region.hand_lead_m = 0.0;
            // Contact is measured without the provider: it cannot hide a touch from its own
            // allowance (ADR-0121).
            ExemptionProvider* const saved_provider = voxel_grid_.provider_gate.provider;
            voxel_grid_.provider_gate.provider = nullptr;
            const auto touch = check_voxel_collision(
                collision_model_, collision_scratch_, voxel_grid_, world_voxel_margin_m_, 0.0,
                carrier_links_.empty() ? nullptr : carrier_links_.data());
            ws_hand_contact_ = touch.hit || touch.workspace_pairs > 0;
            if (!ws_hand_contact_ && attached_collision_enabled_ && attached_model_.n_objects > 0) {
              const auto ptouch = check_attached_voxel_collision(collision_model_, attached_model_,
                                                                 collision_scratch_, voxel_grid_,
                                                                 attached_collision_margin_m_);
              ws_hand_contact_ = ptouch.hit || ptouch.workspace_pairs > 0;
            }
            voxel_grid_.provider_gate.provider = saved_provider;
          }
          if (measured_velocity_fresh(now_ns)) {
            workspace_snapshot(workspace_prev_plain_);
            std::copy(q_meas_.begin(), q_meas_.end(), q_workspace_.begin());
            for (const int d : collision_fk_dofs_) {
              // The jaws' own velocity is not the hand's: a jaw squeezing an object
              // jitters at its contact (#349 p4_mix00, 0.11 -> 0.38 m/s in a second
              // with the arm slow); its closing force is the gripper's effort limit.
              if (std::find(workspace_jaw_cols_.begin(), workspace_jaw_cols_.end(), d) !=
                  workspace_jaw_cols_.end()) {
                continue;
              }
              const auto i = static_cast<std::size_t>(d);
              q_workspace_[i] += dq_meas_[i] * workspace_control_period_s_;
            }
            fk_config(q_workspace_.data());
            workspace_measured_speed_mps_ = workspace_hand_speed(workspace_prev_plain_);
            workspace_speed_measured_ = true;
          }
          for (std::size_t d = 0; d < robot_ndof; ++d) {
            const bool commanded = full_row || slot_commanded_[d] != 0;
            q_workspace_[d] =
                commanded && workspace_command_fresh(d, now_ns) ? workspace_cmd_q_[d] : q_meas_[d];
          }
          fk_config(q_workspace_.data());
          workspace_snapshot(workspace_prev_plain_);
          ws_plain = &workspace_prev_plain_;
          if (tick_partner) {
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              if (slot_commanded_[d] == 0 && tick_target_set_[d] != 0) {
                q_workspace_[d] = tick_target_[d];
              }
            }
            fk_config(q_workspace_.data());
            workspace_snapshot(workspace_prev_partner_);
            ws_partner = &workspace_prev_partner_;
          }
        }
        // A slot row in `q_check_` (its uncommanded joints measured) re-checked at this
        // tick's other committed targets. Only ever an extra check: it can refuse, never
        // accept. Overwrites `q_check_`'s uncommanded joints.
        const auto partner_trips = [&](int step) -> bool {
          if (!tick_partner) {
            return false;
          }
          for (std::size_t d = 0; d < robot_ndof; ++d) {
            if (slot_commanded_[d] == 0 && tick_target_set_[d] != 0) {
              q_check_[d] = tick_target_[d];
            }
          }
          return check_config(q_check_.data(), step, 0.0, ws_partner);
        };
        const auto check_rows = [&]() -> bool {
          // #847: a jog row may hold a joint a hair past its limit at the limit; the
          // measured pose itself is checked too, so that correction never hides a contact.
          // API v7: a session's first pass runs at the pose the session OPENED at with the provider
          // recording every self and peer pair that trips (it tolerates them all, so the pass sees
          // them all). It only collects: its trips are never reported and its verdict is
          // ignored, so a world contact at the opening pose cannot refuse every later step; the
          // measured and row passes below judge. It carries no workspace history, so it never
          // advances the hand-speed reference.
          if (jog_in_flight_ && provider_ != nullptr && !jog_latched_) {
            if (jog_q_start_valid_) {
              jog_provider_phase(1);
              (void)check_config(jog_q_start_.data(), 0, 0.0, nullptr);
              jog_provider_phase(2);
            }
            jog_latched_ = true;
          }
          if (jog_in_flight_) {
            // The step's own reference: the provider reads each pair's depth here.
            jog_provider_phase(3);
            const bool measured_trips = check_config(q_meas_.data(), 0, 0.0, ws_plain);
            jog_provider_phase(2);
            if (measured_trips) {
              return true;
            }
          }
          for (std::uint16_t s = 0; s < view.horizon; ++s) {
            const double* row = view.flat_data + static_cast<std::size_t>(s) * robot_ndof;
            if (!slot_row) {
              // A full row is the joint configuration itself.
              if (check_config(row, static_cast<int>(s), 0.0, ws_plain)) {
                return true;
              }
              continue;
            }
            // Slot row: commanded joints from the row, the rest measured ...
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              q_check_[d] = slot_commanded_[d] != 0 ? row[d] : q_meas_[d];
            }
            // Measured only outside the brake's relaxed pass (which reads speed and lead as
            // 0): there, a contact refused only because the padding moves a hand must stay
            // refused, as the brake publishes the padding unchanged.
            const bool as_published =
                msg->tick_group_size <= 1 && ws_plain != nullptr && !ws_speed_override_;
            if (as_published && s == 0) {
              // Seeded once, from row 0's previous row (before the composed check advances
              // `ws_plain`), then advanced only by the published rows: each published row is
              // read against the previous PUBLISHED row, the motion the HAL actually makes.
              for (const int l : workspace_link_index_) {
                const auto i = static_cast<std::size_t>(l);
                workspace_prev_published_[i] = (*ws_plain)[i];
              }
            }
            if (check_config(q_check_.data(), static_cast<int>(s), 0.0, ws_plain)) {
              return true;
            }
            // ... and, ungrouped, also as published: only a HAL staging a slot group
            // (tick_group_size > 1) composes by name; RosControlHAL and an ungrouped
            // OpenArmRealHAL action execute the full row, zero padding included. Only
            // ever an extra check: it can refuse, never accept. Measured on its own chain
            // (published row to published row, seeded from row 0's previous row): the
            // padding never feeds the composed rows' speed, and a padding jump reads as the
            // speed it is. With unknown speed (nullptr) the workspace rule could never apply
            // here, so a slow hand touching inside the workspace was refused every chunk
            // (openral-pro#109).
            if (msg->tick_group_size <= 1 &&
                check_config(row, static_cast<int>(s), 0.0,
                             as_published ? &workspace_prev_published_ : nullptr)) {
              return true;
            }
            // ... and, additionally, at this tick's other committed targets.
            if (partner_trips(static_cast<int>(s))) {
              return true;
            }
          }
          return false;
        };
        // #349 workspace brake (sim-only draft). With a live workspace and a fresh
        // measured state the rows are first checked as a dry run (nothing reported,
        // disclosure kept): no trip is today's accept, at today's cost. On a trip
        // they are checked again with the workspace hand speed AND lead read as
        // within bound — every other check, every pair's exemption and the measured
        // pose itself unchanged. Passing then means the speed and/or the push were
        // the ONLY reasons to stop, and a hold at the measured pose answers both:
        // no further motion and no push (lead 0) is commanded, power is kept, no
        // latch, and the next chunk is judged afresh. Jaw joints keep their command
        // (a hold must not drop the payload). Any other reason stops as before.
        bool rows_checked = false;
        // #847: never for a jog step: a hold in its place is not the step the operator asked for.
        if (workspace_brake_enabled_ && !jog_in_flight_ &&
            (voxel_grid_.workspace_region.valid || ws_provider_measure_) &&
            workspace_speed_measured_) {
          // Holds are counted per commanded joint (#349 review): with slot dispatch the
          // other arm's chunk passing must not reset this arm's run of holds.
          const bool full_cmd = msg->joint_names.empty();
          const auto commanded_dof = [&](std::size_t d) {
            return d < workspace_command_holds_.size() && (full_cmd || slot_commanded_[d] != 0);
          };
          const bool full_row = full_cmd;
          const auto is_jaw = [&](std::size_t d) {
            return std::find(workspace_jaw_cols_.begin(), workspace_jaw_cols_.end(),
                             static_cast<int>(d)) != workspace_jaw_cols_.end();
          };
          std::uint64_t holds = 0;
          for (std::size_t d = 0; d < robot_ndof; ++d) {
            if (commanded_dof(d)) {
              holds = std::max(holds, workspace_command_holds_[d]);
            }
          }
          ws_dry_run_ = true;
          ws_first_trip_.set = false;
          const bool as_is = check_rows();
          ws_dry_run_ = false;
          rows_checked = !as_is;
          if (!as_is) {
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              if (commanded_dof(d)) {
                workspace_command_holds_[d] = 0;
              }
            }
          }
          // The brake decision for a refused chunk: dry, quiet passes only — no report,
          // no log, no message, no allocation (#349 review F; `workspace_brake_probe`
          // brackets it for the allocation test). Its outcome is acted on below.
          bool rows_refused = false;
          bool hold_trips = true;
          bool slowed = true;
          bool hold_clear = false;
          bool exhausted = false;
          WsTrip refused_trip{};
          double creep = 0.0;
          if (as_is) {
            if (const auto probe = workspace_brake_probe.load(std::memory_order_relaxed)) {
              probe(true);
            }
            ws_dry_run_ = true;
            ws_quiet_ = true;
            ws_speed_override_ = true;
            ws_refused_trip_.set = false;
            rows_refused = check_rows();
            // The hold anchor: each commanded arm joint's last command the kernel itself
            // published, while fresh, else its measured value (pro#51: a position-
            // controlled arm under gravity rests below its command, so a hold at the
            // measured pose commands it down, and each next hold re-anchors lower — the
            // OpenArm twin lost 0.3 rad on joint 4 in 0.4 s). Never a command the kernel
            // did not accept, and only while it leads the measured hand within the lead
            // bound; the hold must pass, else the measured pose is tried as before.
            const std::int64_t anchor_ns = this->now().nanoseconds();
            ws_hold_anchored_ = false;
            ws_anchor_why_ = "uncommanded";
            bool any_miss = false;
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              const bool commanded = full_row || slot_commanded_[d] != 0;
              const char* miss = "no_command";
              const double* held =
                  commanded && !is_jaw(d) ? workspace_hold_q(d, anchor_ns, &miss) : nullptr;
              const bool anchored = held != nullptr;
              if (commanded && !is_jaw(d) && anchored && !any_miss) {
                ws_anchor_why_ = "at_measured";  // anchored, but equal to the measured pose
              }
              if (commanded && !is_jaw(d) && !anchored && !any_miss) {
                ws_anchor_why_ = miss;  // the first commanded arm joint without an anchor
                any_miss = true;
              }
              q_anchor_[d] = anchored ? *held : q_meas_[d];
              ws_hold_anchored_ = ws_hold_anchored_ || (anchored && q_anchor_[d] != q_meas_[d]);
            }
            if (ws_hold_anchored_) {
              fk_config(q_anchor_.data());
              const double anchor_lead = workspace_hand_lead();
              const bool lead_ok =
                  std::isfinite(anchor_lead) && anchor_lead <= workspace_max_lead_m_;
              hold_trips = !lead_ok || check_config(q_anchor_.data(), -1, 0.0, ws_plain);
              if (hold_trips) {
                ws_anchor_why_ = lead_ok ? "collides" : "lead";
                std::copy(q_meas_.begin(), q_meas_.end(), q_anchor_.begin());
                ws_hold_anchored_ = false;
              }
            }
            if (!ws_hold_anchored_) {
              hold_trips = check_config(q_anchor_.data(), -1, 0.0, ws_plain);
            } else {
              ws_anchor_why_ = "-";
            }
            // Speed/lead only (rows pass relaxed): always a hold. A command the relaxed
            // check still refuses: a hold up to the consecutive cap, then a stop.
            const bool command_hold = rows_refused && holds < workspace_hold_max_consecutive_;
            // Past the cap with the hold pose itself clear, the command is refused and the
            // goal ends, without a latch (openral-pro#109): the arm stays at its last hold,
            // nothing the kernel measured is in violation, and an operator reset would
            // answer nothing. A hold pose that trips, or a cap of 0, stops as before.
            exhausted = rows_refused && !command_hold && workspace_hold_max_consecutive_ > 0;
            refused_trip = ws_refused_trip_;  // the jaw-hold pass below reuses the slot
            slowed = hold_trips;
            if (rows_refused && !command_hold && !exhausted) {
              slowed = true;
            }
            ws_creep_lead_m_ = 0.0;
            ws_creep_row_ = -1;
            if (!slowed && !rows_refused && view.horizon > 0) {
              // Creep, not freeze, when speed/lead are the only reasons (#349 r24/r25: a
              // held policy re-issues the same command and stalls, 200-1700 holds a run):
              // the commanded rows scaled toward the hold anchor so the tightest row
              // leads by one control period at the speed bound while the measured hand is
              // over its speed bound, else by half the lead bound (r32: scaling a 0.12 m
              // lead to one period, 0.017 m, stalled the policy as a hold did); row s adds
              // its allowance (s periods at the bound; none while the hand touches, #349
              // review A). The scaled rows must pass the relaxed check themselves;
              // otherwise (and for a refused command) the anchor is held.
              const double per_period = workspace_max_speed_mps_ * workspace_control_period_s_;
              const double base = workspace_measured_speed_mps_ > workspace_max_speed_mps_
                                      ? std::min(0.5 * workspace_max_lead_m_, per_period)
                                      : 0.5 * workspace_max_lead_m_;
              const double per_row = ws_hand_contact_ ? 0.0 : per_period;
              // The same speed rule as the row check: row 0 is bounded by the lead (its
              // step is the chunk-boundary jump), rows s >= 1 also by the row-to-row speed
              // — scaling toward the measured pose scales those steps by `creep`.
              creep = 1.0;
              for (std::uint16_t s = 0; s < view.horizon; ++s) {
                const double* row = view.flat_data + static_cast<std::size_t>(s) * robot_ndof;
                for (std::size_t d = 0; d < robot_ndof; ++d) {
                  const bool commanded = full_row || slot_commanded_[d] != 0;
                  q_check_[d] = commanded && !is_jaw(d) ? row[d] : q_meas_[d];
                }
                fk_config(q_check_.data());
                const double lead = workspace_hand_lead();
                const double allow = base + per_row * static_cast<double>(s);
                if (std::isfinite(lead) && lead > allow && allow / lead < creep) {
                  creep = allow / lead;
                  ws_creep_lead_m_ = lead;
                  ws_creep_row_ = static_cast<int>(s);
                }
                if (s == 0) {
                  workspace_snapshot(workspace_creep_prev_);
                } else {
                  const double v = workspace_hand_speed(workspace_creep_prev_);
                  if (v > workspace_max_speed_mps_ && workspace_max_speed_mps_ / v < creep) {
                    creep = workspace_max_speed_mps_ / v;
                    ws_creep_row_ = static_cast<int>(s);
                  }
                }
              }
              // Lead and speed are Cartesian, not linear in the joint deltas (#349 review):
              // every scaled row must pass its own lead, speed and relaxed check. On an
              // overshoot the creep halves and is re-checked, so a creep still moves
              // (#349 r41: creep=0.000 held the arm still); after three halvings, a hold.
              // ponytail: halving, not a solve; a bisection if holds stay common.
              bool clear = false;
              for (int attempt = 0; attempt < 4 && creep > 0.0 && !clear; ++attempt) {
                if (attempt > 0) {
                  creep *= 0.5;
                }
                clear = true;
                for (std::uint16_t s = 0; s < view.horizon && clear; ++s) {
                  const double* row = view.flat_data + static_cast<std::size_t>(s) * robot_ndof;
                  for (std::size_t d = 0; d < robot_ndof; ++d) {
                    const bool commanded = full_row || slot_commanded_[d] != 0;
                    q_check_[d] = !commanded  ? q_meas_[d]
                                  : is_jaw(d) ? row[d]
                                              : q_anchor_[d] + creep * (row[d] - q_anchor_[d]);
                  }
                  std::copy(q_check_.begin(), q_check_.end(), q_lead_.begin());
                  for (const int jd : workspace_jaw_cols_) {
                    q_lead_[static_cast<std::size_t>(jd)] = q_meas_[static_cast<std::size_t>(jd)];
                  }
                  fk_config(q_lead_.data());
                  const double scaled_lead = workspace_hand_lead();
                  double v = 0.0;
                  if (s == 0) {
                    workspace_snapshot(workspace_creep_prev_);
                  } else {
                    v = workspace_hand_speed(workspace_creep_prev_);
                  }
                  clear = scaled_lead <= base + per_row * static_cast<double>(s) + 1e-9 &&
                          v <= workspace_max_speed_mps_ + 1e-9 &&
                          !check_config(q_check_.data(), static_cast<int>(s), 0.0, ws_plain) &&
                          !partner_trips(static_cast<int>(s));
                }
              }
              if (!clear) {
                creep = 0.0;  // the scaled motion itself is not clear: hold
              }
            }
            if (!slowed) {
              // A hold publishes the arm at its anchor but the jaws at their command (a hold
              // must not drop the payload): every row of exactly that must pass (#349
              // review: only the all-measured pose was checked, so a refused jaw motion
              // was executed under the hold).
              hold_clear = true;
              if (creep == 0.0 && !workspace_jaw_cols_.empty()) {
                ws_refused_trip_.set = false;
                for (std::uint16_t s = 0; s < view.horizon && hold_clear; ++s) {
                  const double* row = view.flat_data + static_cast<std::size_t>(s) * robot_ndof;
                  for (std::size_t d = 0; d < robot_ndof; ++d) {
                    const bool commanded = full_row || slot_commanded_[d] != 0;
                    q_check_[d] = commanded && is_jaw(d) ? row[d] : q_anchor_[d];
                  }
                  hold_clear = !check_config(q_check_.data(), static_cast<int>(s), 0.0, ws_plain) &&
                               !partner_trips(static_cast<int>(s));
                }
              }
            }
            ws_speed_override_ = false;
            ws_quiet_ = false;
            ws_dry_run_ = false;
            if (const auto probe = workspace_brake_probe.load(std::memory_order_relaxed)) {
              probe(false);
            }
          }
          if (as_is && !slowed && hold_clear && exhausted) {
            // Refused, not held again and not latched: the chunk is dropped (the arm keeps
            // its last hold), the as-is trip is reported as evidence, and the typed drop
            // ends the runner's goal so the reasoner can choose what to do next. The run
            // of holds starts again: the next goal gets its own.
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              if (commanded_dof(d)) {
                workspace_command_holds_[d] = 0;
              }
            }
            ++chunks_dropped_;
            last_drop_reason_ = "workspace_hold_exhausted";
            const WsTrip t = ws_first_trip_;
            voxel_grid_.workspace_region.hand_speed_mps = t.hand_speed_mps;
            voxel_grid_.workspace_region.hand_lead_m = t.hand_lead_m;
            ws_speed_measured_row_ = t.speed_measured;
            publish_collision_failure(*msg, t.kind, name_str(t.a), name_str(t.b), t.step, t.hit,
                                      ws_trip_q_);
            report_refusal(*msg, openral_msgs::msg::SafetyStatus::DROP_WORKSPACE_HOLD_EXHAUSTED,
                           "workspace_hold_exhausted");
            RCLCPP_WARN(this->get_logger(),
                        "safety.workspace_hold_exhausted refused=%s as_is=%s holds=%llu "
                        "target=%s rskill_id=%s (command refused, arm held, no latch)",
                        trip_str(refused_trip).c_str(), trip_str(t).c_str(),
                        static_cast<unsigned long long>(workspace_hold_max_consecutive_),
                        workspace_target_.c_str(), msg->rskill_id.c_str());
            span->SetAttribute("safety.severity", "advisory");
            span->SetAttribute("safety.drop_reason", "workspace_hold_exhausted");
            set_distance_attribute(span, "safety.violation_value", t.hit.min_distance);
            span->End();
            return;
          }
          if (as_is && !slowed && hold_clear) {
            if (rows_refused) {
              for (std::size_t d = 0; d < robot_ndof; ++d) {
                if (commanded_dof(d)) {
                  ++workspace_command_holds_[d];
                }
              }
            }
            scaled_chunk_ = *msg;
            for (std::uint16_t s = 0; s < view.horizon; ++s) {
              for (std::size_t d = 0; d < robot_ndof; ++d) {
                const std::size_t k = static_cast<std::size_t>(s) * robot_ndof + d;
                if ((full_row || slot_commanded_[d] != 0) && !is_jaw(d) &&
                    k < scaled_chunk_.flat.size()) {
                  scaled_chunk_.flat[k] =
                      q_anchor_[d] + creep * (scaled_chunk_.flat[k] - q_anchor_[d]);
                }
              }
            }
            publish_safe(scaled_chunk_);
            annotate_steps();
            ++workspace_brakes_;
            // A brake is an accept of the scaled chunk: the status says so, and the
            // tick's later slots are checked against what this slot now commits
            // (#349 review: they were checked against its measured pose).
            // ... unless the command has been refused for half the cap: the reasoner is
            // told the arm is being held before the goal is failed (HOLD_WORKSPACE drops
            // nothing; a transition, so once per run of holds).
            if (rows_refused && 2 * (holds + 1) >= workspace_hold_max_consecutive_) {
              set_safety_status(false, openral_msgs::msg::SafetyStatus::HOLD_WORKSPACE,
                                "command refused, arm held; the goal fails if it continues",
                                msg->rskill_id, msg->trace_id);
            } else if (!workspace_hold_standing(msg->trace_id)) {
              set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_NONE,
                                "workspace brake", msg->rskill_id, msg->trace_id);
            }
            if (slot_row && msg->tick_index != 0 && view.horizon > 0) {
              const std::size_t last = static_cast<std::size_t>(view.horizon - 1) * robot_ndof;
              for (std::size_t d = 0; d < robot_ndof; ++d) {
                if (slot_commanded_[d] != 0 && last + d < scaled_chunk_.flat.size()) {
                  tick_target_[d] = scaled_chunk_.flat[last + d];
                  tick_target_set_[d] = 1;
                }
              }
            }
            clear_workspace_commands();
            record_workspace_hold(scaled_chunk_.flat.data(), view.horizon, robot_ndof, full_row);
            const auto wall = std::chrono::steady_clock::now();
            if (wall - workspace_brake_last_warn_ >= std::chrono::seconds(1)) {
              workspace_brake_last_warn_ = wall;
              RCLCPP_WARN(this->get_logger(),
                          "safety.workspace_brake hand_speed_mps=%.3f max_mps=%g max_lead_m=%g "
                          "brakes=%llu reason=%s refused=%s creep=%.3f lead_m=%.3f row=%d "
                          "anchor=%s anchor_why=%s target=%s rskill_id=%s (0 = held at the anchor; "
                          "no latch)",
                          workspace_measured_speed_mps_, workspace_max_speed_mps_,
                          workspace_max_lead_m_, static_cast<unsigned long long>(workspace_brakes_),
                          rows_refused ? "command_refused" : "speed_lead",
                          rows_refused ? trip_str(refused_trip).c_str() : "", creep,
                          ws_creep_lead_m_, ws_creep_row_,
                          ws_hold_anchored_ ? "command" : "measured",
                          ws_hold_anchored_ ? "-" : ws_anchor_why_, workspace_target_.c_str(),
                          msg->rskill_id.c_str());
            }
            span->SetAttribute("safety.severity", "info");
            span->SetAttribute("safety.workspace_brake", true);
            span->SetAttribute("safety.workspace_hand_speed_mps", workspace_measured_speed_mps_);
            span->End();
            return;
          }
          if (as_is) {
            // Stops as before, on the dry run's own first trip: reported as recorded,
            // at the configuration and hand readings it was measured at, not re-checked
            // (#349 review F: no re-run, no second disclosure).
            const WsTrip t = ws_first_trip_;
            std::copy(ws_trip_q_.begin(), ws_trip_q_.end(), q_fk_.begin());
            voxel_grid_.workspace_region.hand_speed_mps = t.hand_speed_mps;
            voxel_grid_.workspace_region.hand_lead_m = t.hand_lead_m;
            ws_speed_measured_row_ = t.speed_measured;
            report(t.kind, t.a, t.b, t.step, t.hit);
            if (slowed) {
              RCLCPP_WARN_THROTTLE(
                  this->get_logger(), *this->get_clock(), 1000,
                  "safety.workspace_brake_refused hand_speed_mps=%.3f pair=%s "
                  "hold_clear=%d command_holds=%llu/%llu (stops as before)",
                  workspace_measured_speed_mps_, trip_str(ws_refused_trip_).c_str(),
                  static_cast<int>(!hold_trips), static_cast<unsigned long long>(holds),
                  static_cast<unsigned long long>(workspace_hold_max_consecutive_));
            } else {
              RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 1000,
                                   "safety.workspace_brake_refused hand_speed_mps=%.3f pair=%s "
                                   "jaw_hold_clear=0 (stops as before)",
                                   workspace_measured_speed_mps_,
                                   trip_str(ws_refused_trip_).c_str());
            }
            return;
          }
        }
        if (!rows_checked && check_rows()) {
          return;
        }
        // #349: accepted — remember each commanded joint's final row as the
        // previous row of the next chunk's row 0, due once the chunk has
        // played out ((horizon-1) periods from now).
        if (workspace_contact_enabled_ && view.horizon > 0) {
          const double* last =
              view.flat_data + static_cast<std::size_t>(view.horizon - 1) * robot_ndof;
          const std::int64_t due_ns =
              this->now().nanoseconds() +
              static_cast<std::int64_t>(static_cast<double>(view.horizon - 1) *
                                        workspace_control_period_s_ * 1e9);
          const bool full_row = msg->joint_names.empty();
          for (std::size_t d = 0; d < robot_ndof && d < workspace_cmd_q_.size(); ++d) {
            if (full_row || slot_commanded_[d] != 0) {
              workspace_cmd_q_[d] = last[d];
              workspace_cmd_due_ns_[d] = due_ns;
              workspace_cmd_set_[d] = 1;
            }
          }
        }
        // The brake's hold anchor: every accepted command, whoever owns the workspace rules
        // (pro#51: with the rules in the exemption provider it was never recorded, and every
        // brake after free motion held at the sagged measured pose).
        if (view.horizon > 0) {
          record_workspace_hold(view.flat_data, view.horizon, robot_ndof, msg->joint_names.empty());
          hold_recorded = true;
        }
        // ADR-0121: tell the provider which command was accepted (its chain's next row 0).
        if (provider_ != nullptr && view.horizon > 0) {
          const bool full_row = msg->joint_names.empty();
          CandidateOutcome outcome;
          outcome.q_last_row =
              view.flat_data + static_cast<std::size_t>(view.horizon - 1) * robot_ndof;
          outcome.commanded = full_row ? nullptr : slot_commanded_.data();
          outcome.n_dof = robot_ndof;
          outcome.horizon = view.horizon;
          outcome.accepted_ns = this->now().nanoseconds();
          provider_->end_candidate(outcome);
        }
        // Accepted: this slot's final target is what the tick's later slots
        // must be checked against.
        if (slot_row && msg->tick_index != 0 && view.horizon > 0) {
          const double* last =
              view.flat_data + static_cast<std::size_t>(view.horizon - 1) * robot_ndof;
          for (std::size_t d = 0; d < robot_ndof; ++d) {
            if (slot_commanded_[d] != 0) {
              tick_target_[d] = last[d];
              tick_target_set_[d] = 1;
            }
          }
        }
      } else {  // is_velocity (Phase 2) or is_cartesian (Phase 3)
        // Reactive (both modes): the current measured configuration itself —
        // catches an arm already in/at an obstacle. This is what covers the
        // Cartesian-delta arm chunk (LIBERO/SIMPLER/DROID + the robocasa arm).
        std::copy(q_meas_.begin(), q_meas_.end(), q_check_.begin());
        if (check_config(q_check_.data(), -1)) {  // step -1 = measured state
          return;
        }
        // Predictive (velocity only): integrate the commanded joint velocities
        // forward (q_s = q_meas + Σ_{i≤s} v_i·dt) and check each step so a command
        // that *would* drive into an obstacle is rejected before it is applied.
        // dt=0 keeps reactive-only.
        if (is_velocity && rows_full_dof && collision_seed_dt_s_ > 0.0) {
          for (std::uint16_t s = 0; s < view.horizon; ++s) {
            const double* row = view.flat_data + static_cast<std::size_t>(s) * robot_ndof;
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              q_check_[d] += row[d] * collision_seed_dt_s_;
            }
            if (check_config(q_check_.data(), static_cast<int>(s))) {
              return;
            }
          }
        }
        // Predictive Cartesian (CARTESIAN_DELTA, Phase 3): reconstruct
        // where the proposed EE deltas drive the ARM via the damped-least-squares
        // Jacobian and check the full capsule boundary at each look-ahead step.
        // The user contract: at minimum the LAST action in the chunk is verified
        // safe; intermediate steps are checked up to the budget. The reactive
        // check above is the guaranteed floor, so an imperfect IK reconstruction
        // can only ADD early rejections — never make the kernel less safe.
        // Rows are EE twists (base frame assumed) with stride view.n_dof; the
        // first 6 entries are [vx,vy,vz, wx,wy,wz]. Disabled (ee_link<0) for
        // robots whose EE link is not plumbed, and skipped for non-delta modes
        // (CARTESIAN_POSE/TWIST/BODY_TWIST stay reactive — fail-safe).
        if (is_cartesian && mode == ControlMode::kCartesianDelta && collision_ee_link_ >= 0 &&
            view.n_dof >= 6 && view.flat_data != nullptr) {
          std::copy(q_meas_.begin(), q_meas_.end(), q_predict_.begin());
          for (const int d : collision_base_dofs_) {
            q_predict_[static_cast<std::size_t>(d)] = 0.0;
          }
          const std::size_t cap =
              collision_predict_max_steps_ == 0 ? view.horizon : collision_predict_max_steps_;
          for (std::uint16_t s = 0; s < view.horizon; ++s) {
            // FK the current predicted config (base-relative) so the Jacobian is
            // taken at q_predict; integrate q_predict every step to keep the
            // trajectory correct even when a step's check is skipped by the cap.
            fk_config(q_predict_.data());
            const double* row = view.flat_data + static_cast<std::size_t>(s) * view.n_dof;
            const auto physical_delta_at = [&](std::size_t i) {
              if (view.cartesian_delta_scale_size == 0) {
                return row[i];  // identity: policy already emits physical units
              }
              // Native normalized OSC controllers clip to [-1, 1] before
              // multiplying by their per-axis output range.
              return std::clamp(row[i], -1.0, 1.0) * view.cartesian_delta_scale[i];
            };
            const double twist[6] = {physical_delta_at(0), physical_delta_at(1),
                                     physical_delta_at(2), physical_delta_at(3),
                                     physical_delta_at(4), physical_delta_at(5)};
            if (!jacobian_dls_step(collision_model_, collision_scratch_, collision_ee_link_, twist,
                                   collision_predict_lambda_, dq_.data(), robot_ndof,
                                   dof_blocked_.data())) {
              break;  // cannot reconstruct (singular/blocked) → reactive floor stands
            }
            for (std::size_t d = 0; d < robot_ndof; ++d) {
              q_predict_[d] += dq_[d];
            }
            // Always check the final step; earlier steps up to the budget.
            const bool last = (static_cast<std::size_t>(s) + 1 == view.horizon);
            if (s < cap || last) {
              const double extra = collision_predict_margin_growth_m_ * static_cast<double>(s);
              if (check_config(q_predict_.data(), static_cast<int>(s), extra)) {
                return;
              }
            }
          }
        }
      }
    }

    // ADR-0096 recovery transition — a chunk that cleared every check ends
    // whatever non-latching fail-closed drop was in effect, so the latched
    // status must say so rather than staying on the last drop reason
    // forever. Cost on the pass-through hot path when nothing changed (the
    // overwhelmingly common case) is two integer comparisons inside
    // set_safety_status, no string touched, no publish, no allocation.
    // (A hold standing on other joints keeps its HOLD_WORKSPACE: this chunk is another arm's.)
    // #847: not for a jog step: the session is still open (on_jog_step publishes
    // DROP_JOG_ACTIVE), and a DROP_NONE in between reads as the robot handed back.
    if (!jog_in_flight_ && !workspace_hold_standing(msg->trace_id)) {
      set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_NONE, "chunk accepted",
                        msg->rskill_id, msg->trace_id);
    }

    // Distance-graded slowdown (#188). Chunk is ALREADY accepted — this
    // never turns an accept into a drop or vice versa; it only decides how
    // fast the accepted motion executes.
    //
    // Only rate-shaped modes are scalable: multiplying an ABSOLUTE target
    // (JOINT_POSITION, CARTESIAN_POSE, JOINT_TRAJECTORY) by 0.5 doesn't halve
    // the speed, it commands a pose halfway to the origin — a large
    // unrequested motion in an unpredictable direction. Shrinking toward the
    // measured configuration would be correct but needs a fresh seed
    // position mode doesn't require today, so absolute modes are left alone.
    // Gripper/dex-hand/composite rows aren't motion rates either (a scaled
    // grasp drops the object; a scaled mode flag corrupts the multiplexer).
    // BODY_TWIST is excluded on evidence: FK zeroes the base dofs, so
    // nothing here measures where the BASE is going, and slowing it for an
    // arm-side clearance would apply the number to the wrong body (base's
    // own proximity gate is Nav2's collision monitor, #186).
    // #480 review: an arm chunk published without recording a hold anchor (velocity,
    // Cartesian, torque, or a position chunk outside the geometry checks) moves the arm off
    // the recorded command, so a later brake must not hold (move the arm back) there: forget
    // it. Gripper / dex-hand / composite / base-twist chunks command no arm joint and keep it.
    const bool arm_free_mode =
        mode == ControlMode::kGripperBinary || mode == ControlMode::kGripperPosition ||
        mode == ControlMode::kDexHandJoint || mode == ControlMode::kCompositeMode ||
        mode == ControlMode::kBodyTwist;
    if (!hold_recorded && !arm_free_mode) {
      if (msg->joint_names.empty()) {  // a full-row chunk commands every joint
        std::fill(workspace_hold_set_.begin(), workspace_hold_set_.end(), std::uint8_t{0});
      } else {  // a slot commands its own joints only; the other slots keep their anchors
        for (const auto& name : msg->joint_names) {
          const auto it = joint_name_to_dof_.find(name);
          if (it != joint_name_to_dof_.end() &&
              static_cast<std::size_t>(it->second) < workspace_hold_set_.size()) {
            workspace_hold_set_[static_cast<std::size_t>(it->second)] = 0;
          }
        }
      }
    }
    const bool rate_shaped = mode == ControlMode::kJointVelocity ||
                             mode == ControlMode::kCartesianDelta ||
                             mode == ControlMode::kCartesianTwist;
    const double scale =
        (geom_enabled && rate_shaped) ? velocity_scale_for(collision_min_slack_m) : 1.0;
    if (scale < 1.0) {
      // Scaling DOWN a rate keeps every envelope bound it already satisfied
      // (|s·v| <= |v| for s in [0,1]), so the scaled chunk needs no
      // re-validation, and it travels no further than the swept volume the
      // predictive check just cleared. Strictly more conservative, both ways.
      scaled_chunk_ = *msg;
      const std::size_t stride = view.n_dof;
      // A Cartesian row is a 6-vector twist [vx,vy,vz,wx,wy,wz] inside a row of
      // `n_dof`; a velocity row is velocities all the way across.
      const std::size_t scalable =
          (mode == ControlMode::kJointVelocity) ? stride : std::min<std::size_t>(stride, 6);
      // A NORMALIZED Cartesian chunk must be clamped before it is scaled.
      // Native OSC controllers apply `clamp(raw, -1, 1) * per_axis_range`, and
      // the validator deliberately puts no per-axis bound on CARTESIAN_DELTA,
      // so |raw| > 1 is admissible and common. Multiplying 2.5 by 0.5 gives
      // 1.25, which still clips to 1.0 downstream — the identical motion, while
      // the kernel logs and counts a slowdown that did not happen. Clamping
      // first makes the number the robot will actually use the number that gets
      // scaled, so the disclosure describes a real effect.
      const bool normalized = view.cartesian_delta_scale_size != 0;
      for (std::size_t s = 0; s < view.horizon && stride > 0; ++s) {
        const std::size_t row = s * stride;
        for (std::size_t d = 0; d < scalable && row + d < scaled_chunk_.flat.size(); ++d) {
          double& value = scaled_chunk_.flat[row + d];
          if (normalized) {
            value = std::clamp(value, -1.0, 1.0);
          }
          value *= scale;
        }
      }
      publish_safe(scaled_chunk_);
      ++chunks_scaled_;
      // Transition-gated, not per chunk. This is the accept path, which runs at
      // 30-200 Hz and whose pass-through case is documented as touching no
      // string and making no publish; an armed band near an obstacle would
      // otherwise format two std::strings every tick inside a node whose
      // realtime rules forbid string ops in hot loops. A tenth of a scale is
      // the granularity worth a line; the 1 Hz /diagnostics `scaled` counter
      // covers the "has been crawling for a minute" case continuously.
      if (std::abs(scale - last_logged_scale_) >= 0.1) {
        last_logged_scale_ = scale;
        RCLCPP_INFO(this->get_logger(),
                    "safety.collision_scaled scale=%g slack_m=%g band_m=%g mode=%u rskill_id=%s",
                    scale, collision_min_slack_m, collision_scale_proximity_m_,
                    static_cast<unsigned>(view.control_mode), msg->rskill_id.c_str());
      }
      span->SetAttribute("safety.velocity_scale", scale);
      span->SetAttribute("safety.scale_slack_m", collision_min_slack_m);
    } else {
      // Leaving the band is a transition worth one line too, so a reader can
      // see the slowdown end rather than infer it from silence.
      publish_safe(*msg);
      annotate_steps();
      if (last_logged_scale_ < 1.0) {
        last_logged_scale_ = 1.0;
        RCLCPP_INFO(this->get_logger(), "safety.collision_scaled scale=1 (cleared the band)");
      }
    }
    // #847: a gripper-mode command is in the HAL's gripper units, not the joint's: the
    // kernel no longer knows the jaw's command in joint units, and measured would loosen a
    // grip, so a jog is refused until a joint-position command names the jaw again.
    if ((mode == ControlMode::kGripperBinary || mode == ControlMode::kGripperPosition) &&
        safe_pub_ != nullptr && safe_pub_->is_activated()) {
      for (const int d : jog_hold_dofs_) {
        jog_cmd_set_[static_cast<std::size_t>(d)] = kJogHoldUnknown;
      }
    }
    ++chunks_passed_;
    // An accepted chunk is what "the payload backed off" looks like from here,
    // so the advisory run (#176) starts again. Only an unbroken run of refusals
    // counts toward the cap; a skill that alternates progress with the odd
    // in-receptacle graze is making progress, not shoving.
    advisory_refusals_ = 0;
    payload_world_refusals_ = 0;
    span->SetAttribute("safety.severity", "info");
    span->End();
    return;
  }

  // Violation: drop + publish failure + fire estop + latch.
  const Violation& v = result.error();
  if (jog_in_flight_) {
    // #847: an out-of-envelope jog step is dropped without a latch (see report()).
    ++chunks_dropped_;
    span->SetAttribute("safety.severity", "warn");
    span->SetAttribute("safety.drop_reason", "jog_refused");
    span->SetAttribute("safety.violation_reason", v.field);
    span->End();
    refuse_jog_step(std::string("envelope ") + v.field + " joint=" + std::to_string(v.joint_index) +
                    " value=" + std::to_string(v.offending_value) +
                    " limit=" + std::to_string(v.limit_value));
    return;
  }
  ++chunks_dropped_;
  last_drop_reason_ = violation_kind_field(v.kind);
  fault_latch_ = true;
  ++stop_epoch_;  // ADR-0140: the /openral/estop published below
  last_estop_at_ = std::chrono::steady_clock::now();

  publish_failure_trigger(*msg, v);
  // ADR-0096 — same fault, now also as durable current state. The numeric
  // drop_reason is the FailureTrigger KIND_* the trigger above carries, so
  // one number means the same fault on both topics.
  set_safety_status(true, violation_kind_constant(v.kind), v.field, msg->rskill_id, msg->trace_id);

  std_msgs::msg::Empty estop_msg;
  estop_pub_->publish(estop_msg);

  RCLCPP_ERROR(this->get_logger(),
               "safety.envelope_violation kind=%s field=%s joint=%u step=%u value=%g limit=%g "
               "rskill_id=%s trace_id=%s",
               violation_kind_field(v.kind), v.field, static_cast<unsigned>(v.joint_index),
               static_cast<unsigned>(v.horizon_step), v.offending_value, v.limit_value,
               msg->rskill_id.c_str(), msg->trace_id.c_str());

  // Record the typed violation on the span so the dashboard's Safety
  // card surfaces the drop reason + the Event log ticks. The Python
  // SafetyPassthroughNode emits the same shape (supervisor_node.py:286).
  span->SetAttribute("safety.severity", "violation");
  span->SetAttribute("safety.drop_reason", violation_kind_field(v.kind));
  span->SetAttribute("safety.violation_reason", v.field);
  span->SetAttribute("safety.violation_joint", static_cast<int64_t>(v.joint_index));
  span->SetAttribute("safety.violation_value", v.offending_value);
  span->SetAttribute("safety.violation_limit", v.limit_value);
  span->AddEvent(otel::kSafetyViolationEventName, {
                                                      {"safety.kind", violation_kind_field(v.kind)},
                                                      {"safety.field", v.field},
                                                  });
  span->End();
}

void SafetyKernelLifecycleNode::on_joint_state(const sensor_msgs::msg::JointState::SharedPtr msg) {
  // Phase 1 — fold the measured positions into q_meas_ in the action's
  // dof order. Single-threaded executor → direct write, no lock (mirrors the
  // world/voxel ingest). Unknown joint names are ignored; missing FK-relevant
  // dofs leave q_meas_seen_ false so measured_state_fresh() fails closed.
  if (msg == nullptr) {
    return;
  }
  // #349: the measured velocity rides the same message. A joint named without
  // a finite velocity entry forgets its last one, so the workspace speed bound
  // falls back to the commanded speed rather than trusting an old reading.
  const std::int64_t now_ns = this->now().nanoseconds();
  // rclcpp::Time throws on negative seconds; such a stamp reads as unstamped
  // (0) instead of throwing out of the executor and taking the kernel down.
  const std::int64_t src_ns =
      msg->header.stamp.sec < 0 ? 0 : rclcpp::Time(msg->header.stamp).nanoseconds();
  const std::size_t n = std::min(msg->name.size(), msg->position.size());
  for (std::size_t i = 0; i < n; ++i) {
    const auto it = joint_name_to_dof_.find(msg->name[i]);
    if (it == joint_name_to_dof_.end()) {
      continue;
    }
    const std::size_t d = static_cast<std::size_t>(it->second);
    if (d < q_meas_.size()) {
      // A non-finite position is no measurement: the joint has no seed until a
      // finite one lands (FK on it would place NaN geometry, which reads clear).
      if (!std::isfinite(msg->position[i])) {
        q_meas_seen_[d] = false;
        dq_meas_seen_[d] = 0;
        continue;
      }
      const bool has_v = i < msg->velocity.size() && std::isfinite(msg->velocity[i]);
      double v = has_v ? msg->velocity[i] : 0.0;
      // A reported velocity is capped at the rate its own measured position moved since
      // the joint's previous stamped message (Spark R262, 2026-10-22: PhysX reported
      // wrist_roll at its 10 rad/s limit while it sat 6 mrad from the command, a 1.88 m/s
      // "hand" that stopped the grasp). Unstamped, repeated or out-of-order messages are
      // not corroborated: the raw reading stands. Feeds only the #349 workspace speed.
      // Safety-WG review owed.
      //
      // With `workspace_speed_window_s` the rate is the position's path over that window of
      // source time instead (`JointRateWindow`): a sim slower than real time republishes a
      // stale position, then the whole step at once, so the previous message alone read a
      // still wrist as 2-4 m/s at the hand and every contact lost its allowance (aisle
      // m47-m49). Until the window holds two samples, the previous message stands.
      if (!q_rate_window_.empty()) {
        q_rate_window_[d].push(src_ns, msg->position[i], workspace_speed_window_ns_);
      }
      // Only for a message the window took (a stamp past the last one): an unstamped or
      // repeated one is not corroborated by older samples' rate, its raw reading stands.
      const double window_rate =
          q_rate_window_.empty() || !rate_window_corroborates(src_ns, q_meas_src_ns_[d])
              ? -1.0
              : q_rate_window_[d].rate();
      if (has_v && window_rate >= 0.0) {
        v = std::clamp(v, -window_rate, window_rate);
      } else if (has_v && q_meas_seen_[d] && q_meas_src_ns_[d] > 0 && src_ns > q_meas_src_ns_[d] &&
                 std::isfinite(msg->position[i])) {
        const double rate = std::abs(msg->position[i] - q_meas_[d]) /
                            (static_cast<double>(src_ns - q_meas_src_ns_[d]) * 1e-9);
        v = std::clamp(v, -rate, rate);
      }
      q_meas_src_ns_[d] = src_ns > 0 ? src_ns : 0;
      if (force_observer_enabled_) {
        // `effort=[]` means "not measured" (#388), never a row of zeros.
        dq_raw_[d] = has_v ? msg->velocity[i] : 0.0;
        if (i < msg->effort.size() && std::isfinite(msg->effort[i])) {
          tau_meas_[d] = msg->effort[i];
          tau_meas_stamp_ns_[d] = now_ns;
        }
      }
      q_meas_[d] = msg->position[i];
      q_meas_seen_[d] = true;
      dq_meas_[d] = v;
      dq_meas_seen_[d] = has_v ? 1 : 0;
      dq_meas_stamp_ns_[d] = now_ns;
    }
  }
  q_meas_received_ = true;
  q_meas_stamp_ = this->now();
  update_station(now_ns);
  if (force_observer_enabled_) {
    run_force_observer(src_ns > 0 ? src_ns : now_ns);
  }
}

bool SafetyKernelLifecycleNode::grasp_allowance_live() const noexcept {
  // An armed identity the kernel already retired keeps matching `grasp_identity_armed` so it
  // never re-arms (HZ-0115-3); that is history, not an allowance a station exit can retire again.
  return grasp_region_.valid ||
         (grasp_identity_armed() &&
          !grasp_retired_.contains(std::hash<std::string>{}(grasp_declaration_target_),
                                   grasp_declaration_stamp_ns_));
}

bool SafetyKernelLifecycleNode::station_allowance_live() const noexcept {
  if (place_region_.valid || workspace_region_.valid || grasp_allowance_live() ||
      tracked_declaration_live()) {
    return true;
  }
  for (const auto& r : released_records_) {
    if (r.used && !r.closed) {
      return true;
    }
  }
  for (const auto& e : bound_) {
    if (e.used && e.release == BoundPayload::Release::kWindow) {
      return true;
    }
  }
  return false;
}

bool SafetyKernelLifecycleNode::anchor_station() noexcept {
  for (const int d : collision_base_dofs_) {
    if (!q_meas_seen_[static_cast<std::size_t>(d)]) {
      return false;  // no measured base pose: nothing to anchor to (FK fails closed on it)
    }
  }
  for (std::size_t k = 0; k < collision_base_dofs_.size(); ++k) {
    station_anchor_[k] = q_meas_[static_cast<std::size_t>(collision_base_dofs_[k])];
  }
  station_anchor_set_ = true;
  return true;
}

void SafetyKernelLifecycleNode::note_station_allowances() {
  // The first allowance after an idle spell anchors the station where the base stands NOW: a
  // drive moves the anchor only in threshold steps, so a base that stopped short of the next
  // step sits up to one threshold off it, and settle noise or a creep back would leave the
  // station mid-grasp (or reach twice the threshold the other way). An allowance arriving while
  // another is live keeps the anchor the first one was declared at. Safety-WG review owed.
  if (collision_base_dofs_.empty()) {
    return;
  }
  const bool live = station_allowance_live();
  if (live && !station_allowance_live_) {
    anchor_station();
  }
  station_allowance_live_ = live;
}

void SafetyKernelLifecycleNode::update_station(std::int64_t now_ns) {
  if (collision_base_dofs_.empty()) {
    return;  // a fixed base is always at its station
  }
  // A clock that ran backwards (a sim reset) leaves `base_moved_ns_` in the future, so every
  // declaration of the new timeline would read as predating base motion until the clock caught
  // up. A reset teleports the base: leave the station (retire every allowance) and restamp on
  // the new timeline, whether or not this sample measures the base. Without a complete pose the
  // old anchor describes the old timeline: drop it, so the next complete sample anchors anew.
  if (now_ns < station_last_ns_) {
    station_last_ns_ = now_ns;
    if (!anchor_station()) {
      station_anchor_set_ = false;
    }
    leave_station(now_ns, "clock_reset", -1, 0.0, 0.0);
    return;
  }
  station_last_ns_ = now_ns;
  if (!station_anchor_set_) {
    anchor_station();
    return;
  }
  for (const int d : collision_base_dofs_) {
    if (!q_meas_seen_[static_cast<std::size_t>(d)]) {
      return;
    }
  }
  note_station_allowances();
  // Translation is planar: every prismatic base dof together (x, y), one Euclidean distance, so a
  // diagonal drift trips at the threshold, not at sqrt(2) of it. Each revolute dof (yaw) on its
  // own, its delta wrapped to [-pi, pi] so crossing +-pi is no motion.
  double planar_sq = 0.0;
  int planar_dof = -1;
  int moved_dof = -1;
  double delta = 0.0;
  double limit = 0.0;
  for (std::size_t k = 0; k < collision_base_dofs_.size(); ++k) {
    const double d =
        q_meas_[static_cast<std::size_t>(collision_base_dofs_[k])] - station_anchor_[k];
    if (base_dof_angular_[k] != 0) {
      const double yaw = std::abs(std::remainder(d, kTwoPi));
      if (moved_dof < 0 && yaw > station_rotation_rad_) {
        moved_dof = collision_base_dofs_[k];
        delta = yaw;
        limit = station_rotation_rad_;
      }
    } else {
      planar_sq += d * d;
      if (planar_dof < 0) {
        planar_dof = collision_base_dofs_[k];
      }
    }
  }
  if (moved_dof < 0 && std::sqrt(planar_sq) > station_translation_m_) {
    moved_dof = planar_dof;
    delta = std::sqrt(planar_sq);
    limit = station_translation_m_;
  }
  if (moved_dof < 0) {
    return;
  }
  anchor_station();
  leave_station(now_ns, "base_moving", moved_dof, delta, limit);
}

void SafetyKernelLifecycleNode::leave_station(std::int64_t now_ns, const char* reason, int dof,
                                              double delta, double limit) {
  base_moved_ns_ = now_ns;
  station_allowance_live_ = false;
  const bool had_place = place_region_.valid;
  const bool had_workspace = workspace_region_.valid;
  const bool had_grasp = grasp_allowance_live();
  const bool had_tracked = tracked_decl_active_;
  // K5 release windows (declared `apply_declared_release`, tracked `apply_tracked_release`):
  // the released payload is frozen in the BASE frame, so a moving base carries the box with it
  // while the real object stays put. Close every open window on this tick: no link is exempt
  // against the box any more (a plain obstacle, exactly the windows' own close), and a closed
  // window never reopens for the same record (the HAL/tracker's re-sent record keeps its key).
  bool had_release = false;
  for (auto& r : released_records_) {
    if (r.used && !r.closed) {
      r.closed = true;
      had_release = true;
      RCLCPP_WARN(this->get_logger(),
                  "safety.released_payload_closed object=%s reason=%s: a plain obstacle from here",
                  r.object_id.c_str(), reason);
    }
  }
  for (auto& e : bound_) {
    if (e.used && e.release == BoundPayload::Release::kWindow) {
      e.release = BoundPayload::Release::kClosed;
      had_release = true;
      RCLCPP_WARN(this->get_logger(),
                  "safety.tracked_release_closed object=%s epoch=%u reason=%s: a plain "
                  "obstacle from here",
                  e.object_id.c_str(), static_cast<unsigned>(e.epoch), reason);
    }
  }
  // The same tick: the model already resolved from the last message loses its exemptions now,
  // not on the next world-state message.
  for (std::size_t i = 0; i < attached_model_.n_objects; ++i) {
    AttachedObject& obj = attached_model_.objects[i];
    if (obj.attach_link < 0 && (obj.release_hand_link >= 0 || obj.touch_count > 0)) {
      obj.release_hand_link = -1;
      obj.touch_count = 0;
      had_release = true;
    }
  }
  if (had_place || had_workspace || had_grasp || had_tracked || had_release) {
    // One line, logged and published (issue #790): the runner ends the goal whose allowances
    // this retired, instead of running on until a finger step latches.
    std::array<char, 192> line{};
    std::snprintf(line.data(), line.size(),
                  "reason=%s dof=%d delta=%g limit=%g grasp=%d place=%d workspace=%d tracked=%d "
                  "release=%d",
                  reason, dof, delta, limit, had_grasp ? 1 : 0, had_place ? 1 : 0,
                  had_workspace ? 1 : 0, had_tracked ? 1 : 0, had_release ? 1 : 0);
    ++status_msg_.station_epoch;
    status_msg_.station_detail = line.data();
    publish_safety_status_now();
    RCLCPP_WARN(this->get_logger(), "safety.station_left %s", line.data());
  }
  if (had_place) {
    RCLCPP_WARN(this->get_logger(), "safety.place_region_dropped reason=%s target=%s", reason,
                place_declaration_target_.c_str());
  }
  place_region_ = PlaceApproachRegion{};
  if (had_grasp) {
    retire_grasp_declaration(reason);
  }
  drop_workspace(reason);
  tracked_decl_active_ = false;
  // A provider's cover hold (`refresh_tracked_cover`) leans on the kernel's last cover pass, a
  // check run at the previous station: none survives the move, and the cover is re-run.
  cover_pass_n_ = 0;
  tracked_cover_dirty_ = true;
}

bool SafetyKernelLifecycleNode::measured_velocity_fresh(std::int64_t now_ns) const noexcept {
  const double deadline_ns = collision_state_deadline_s_ * 1e9;
  for (const int d : collision_fk_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    if (i >= dq_meas_seen_.size() || dq_meas_seen_[i] == 0) {
      return false;
    }
    const std::int64_t age_ns = now_ns - dq_meas_stamp_ns_[i];
    if (age_ns < 0 || static_cast<double>(age_ns) > deadline_ns) {
      return false;
    }
  }
  return !collision_fk_dofs_.empty();
}

double SafetyKernelLifecycleNode::input_age_ms(bool received, const rclcpp::Time& stamp) const {
  return (this->now() - (received ? stamp : activated_stamp_)).seconds() * 1e3;
}

double SafetyKernelLifecycleNode::measured_state_age_ms() const {
  double age_ms = input_age_ms(q_meas_received_, q_meas_stamp_);
  const std::int64_t now_ns = this->now().nanoseconds();
  for (const int d : collision_fk_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    const bool seen = i < q_meas_seen_.size() && q_meas_seen_[i] && i < dq_meas_stamp_ns_.size();
    const double dof_age_ms = seen ? static_cast<double>(now_ns - dq_meas_stamp_ns_[i]) / 1e6
                                   : input_age_ms(false, activated_stamp_);
    age_ms = std::max(age_ms, dof_age_ms);
  }
  return age_ms;
}

bool SafetyKernelLifecycleNode::measured_state_fresh() const noexcept {
  if (!q_meas_received_) {
    return false;
  }
  if ((this->now() - q_meas_stamp_).seconds() > collision_state_deadline_s_) {
    return false;
  }
  // Per joint, not per message: a stream naming only some joints (or none)
  // must not keep the others' old positions fresh. `dq_meas_stamp_ns_` is the
  // receipt time of each joint's last accepted (finite) position.
  const std::int64_t now_ns = this->now().nanoseconds();
  const double deadline_ns = collision_state_deadline_s_ * 1e9;
  for (const int d : collision_fk_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    if (i >= q_meas_seen_.size() || !q_meas_seen_[i] || i >= dq_meas_stamp_ns_.size()) {
      return false;
    }
    const std::int64_t age_ns = now_ns - dq_meas_stamp_ns_[i];
    if (age_ns < 0 || static_cast<double>(age_ns) > deadline_ns) {
      return false;
    }
  }
  return true;
}

bool SafetyKernelLifecycleNode::load_force_observer(std::string& error) {
  // Reset to the disabled state so a re-configure can never leak a stale model.
  force_observer_enabled_ = false;
  force_model_ = ForceObserverModel{};
  force_state_ = ForceObserverState{};
  force_estimate_valid_ = false;
  force_last_sample_ns_ = 0;
  force_peak_ratio_ = 0.0;
  const std::size_t ndof = envelope_.n_dof;
  joint_external_torque_max_ = this->get_parameter("joint_external_torque_max").as_double_array();
  if (!joint_external_torque_max_.empty() && joint_external_torque_max_.size() != ndof) {
    error = "joint_external_torque_max has " + std::to_string(joint_external_torque_max_.size()) +
            " entries for n_dof=" + std::to_string(ndof);
    return false;
  }
  std::size_t n_monitored = 0;
  for (const double v : joint_external_torque_max_) {
    if (!std::isfinite(v) || v < 0.0) {
      error = "joint_external_torque_max entries must be finite and >= 0 (0 = not monitored)";
      return false;
    }
    n_monitored += v > 0.0 ? 1 : 0;
  }
  joint_external_torque_max_.resize(ndof, 0.0);
  if (!this->get_parameter("force_observer_enabled").as_bool()) {
    if (n_monitored > 0) {
      // A declared ceiling that nothing enforces is the failure mode this
      // layer exists to remove (CLAUDE.md §1.4): refuse it.
      error = "joint_external_torque_max sets a ceiling but force_observer_enabled is false, "
              "so nothing would enforce it";
      return false;
    }
    return true;
  }
  if (!self_collision_enabled_ || collision_model_.n_links == 0) {
    error = "force_observer_enabled needs the self-collision kinematic tree "
            "(self_collision_enabled with a model)";
    return false;
  }
  if (!this->get_parameter("collision_base_dofs").as_integer_array().empty()) {
    error = "force_observer_enabled with collision_base_dofs: the observer models a fixed "
            "root, so a mobile base's own dynamics would read as external torque";
    return false;
  }
  const auto names = this->get_parameter("collision_joint_names").as_string_array();
  if (names.size() < ndof) {
    error = "force_observer_enabled needs collision_joint_names for every dof";
    return false;
  }
  const std::size_t n = collision_model_.n_links;
  const auto mass = this->get_parameter("force_observer_link_mass").as_double_array();
  const auto com = this->get_parameter("force_observer_link_com").as_double_array();
  const auto inertia = this->get_parameter("force_observer_link_inertia").as_double_array();
  const auto armature = this->get_parameter("force_observer_joint_armature").as_double_array();
  const auto viscous = this->get_parameter("force_observer_joint_viscous").as_double_array();
  const auto coulomb = this->get_parameter("force_observer_joint_coulomb").as_double_array();
  const auto offset = this->get_parameter("force_observer_joint_offset").as_double_array();
  const auto gravity = this->get_parameter("force_observer_gravity").as_double_array();
  if (mass.size() != n || com.size() != 3 * n || inertia.size() != 6 * n || armature.size() != n ||
      viscous.size() != n || coulomb.size() != n || offset.size() != n || gravity.size() != 3) {
    error = "force_observer link/joint arrays must be parallel to the " + std::to_string(n) +
            " collision links (mass n, com 3n, inertia 6n, joint terms n) and gravity 3";
    return false;
  }
  const auto all_finite = [](const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
  };
  if (!all_finite(mass) || !all_finite(com) || !all_finite(inertia) || !all_finite(armature) ||
      !all_finite(viscous) || !all_finite(coulomb) || !all_finite(offset) || !all_finite(gravity)) {
    error = "force_observer model has a non-finite entry";
    return false;
  }
  force_model_.links.assign(n, LinkInertial{});
  force_model_.joints.assign(n, JointFrictionModel{});
  for (std::size_t i = 0; i < n; ++i) {
    // Inertia arrives as (ixx, iyy, izz, ixy, ixz, iyz) about the COM.
    const double* t = &inertia[6 * i];
    if (mass[i] < 0.0 || t[0] < 0.0 || t[1] < 0.0 || t[2] < 0.0 || armature[i] < 0.0 ||
        viscous[i] < 0.0 || coulomb[i] < 0.0) {
      error = "force_observer link " + std::to_string(i) +
              " has a negative mass, principal inertia, armature, viscous or Coulomb term";
      return false;
    }
    LinkInertial& body = force_model_.links[i];
    body.mass = mass[i];
    body.com = Vec3{com[3 * i], com[3 * i + 1], com[3 * i + 2]};
    const double tensor[9] = {t[0], t[3], t[4], t[3], t[1], t[5], t[4], t[5], t[2]};
    std::copy(std::begin(tensor), std::end(tensor), std::begin(body.inertia));
    force_model_.joints[i] = JointFrictionModel{armature[i], viscous[i], coulomb[i], offset[i]};
  }
  force_model_.gravity = Vec3{gravity[0], gravity[1], gravity[2]};
  force_model_.gain_per_s = this->get_parameter("force_observer_gain_per_s").as_double();
  force_model_.coulomb_velocity_rad_s =
      this->get_parameter("force_observer_coulomb_velocity_rad_s").as_double();
  force_limit_margin_rad_ = this->get_parameter("force_observer_limit_margin_rad").as_double();
  if (!(std::isfinite(force_model_.gain_per_s) && force_model_.gain_per_s > 0.0) ||
      !(std::isfinite(force_model_.coulomb_velocity_rad_s) &&
        force_model_.coulomb_velocity_rad_s > 0.0) ||
      !(std::isfinite(force_limit_margin_rad_) && force_limit_margin_rad_ >= 0.0)) {
    error = "force_observer_gain_per_s and force_observer_coulomb_velocity_rad_s must be > 0, "
            "force_observer_limit_margin_rad >= 0";
    return false;
  }
  init_force_observer(collision_model_, ndof, force_state_);
  for (std::size_t d = 0; d < ndof; ++d) {
    if (joint_external_torque_max_[d] > 0.0 && force_state_.dof_link[d] < 0) {
      error = "joint_external_torque_max monitors dof " + std::to_string(d) + " (" + names[d] +
              "), which no joint of the kinematic tree drives";
      return false;
    }
  }
  tau_meas_.assign(ndof, 0.0);
  tau_meas_stamp_ns_.assign(ndof, 0);
  dq_raw_.assign(ndof, 0.0);
  external_torque_msg_ = sensor_msgs::msg::JointState{};
  external_torque_msg_.name.assign(names.begin(),
                                   names.begin() + static_cast<std::ptrdiff_t>(ndof));
  external_torque_msg_.effort.assign(ndof, 0.0);
  force_observer_enabled_ = true;
  RCLCPP_WARN(this->get_logger(),
              "safety.force_observer armed (#373, Safety-WG review pending): %zu of %zu dofs "
              "monitored, K=%g/s, limit margin %g rad. Collision tier only: an invalid "
              "estimate stops nothing and relaxes nothing",
              n_monitored, ndof, force_model_.gain_per_s, force_limit_margin_rad_);
  return true;
}

void SafetyKernelLifecycleNode::run_force_observer(std::int64_t sample_ns) {
  const std::size_t ndof = envelope_.n_dof;
  const std::int64_t now_ns = this->now().nanoseconds();
  const double deadline_ns = collision_state_deadline_s_ * 1e9;
  const auto stale = [&](std::int64_t stamp_ns) {
    const std::int64_t age_ns = now_ns - stamp_ns;
    return stamp_ns == 0 || age_ns < 0 || static_cast<double>(age_ns) > deadline_ns;
  };
  // Validity gate. The dynamics couple every column the tree moves, so each
  // needs a fresh position and velocity; a monitored column also needs a fresh
  // effort and must sit outside its limit margin (a hard stop pushes back like
  // an external torque). Anything else resets the estimate: an invalid
  // estimate never trips and never tolerates anything — the geometric checks
  // carry on exactly as without this layer.
  bool valid = true;
  for (const int d : collision_fk_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    if (!q_meas_seen_[i] || dq_meas_seen_[i] == 0 || stale(dq_meas_stamp_ns_[i])) {
      valid = false;
    }
  }
  for (std::size_t d = 0; d < ndof && valid; ++d) {
    if (joint_external_torque_max_[d] <= 0.0) {
      continue;
    }
    const bool near_limit =
        d < envelope_.joint_position_min.size() && d < envelope_.joint_position_max.size() &&
        (q_meas_[d] < envelope_.joint_position_min[d] + force_limit_margin_rad_ ||
         q_meas_[d] > envelope_.joint_position_max[d] - force_limit_margin_rad_);
    if (stale(tau_meas_stamp_ns_[d]) || near_limit) {
      valid = false;
    }
  }
  if (!valid) {
    reset_force_observer(force_state_);
    force_last_sample_ns_ = 0;
    force_estimate_valid_ = false;
    return;
  }
  double dt_s = collision_state_deadline_s_;  // seed sample: any positive value
  if (force_last_sample_ns_ != 0) {
    if (sample_ns <= force_last_sample_ns_) {
      return;  // a repeated or reordered stamp carries no new interval
    }
    dt_s = static_cast<double>(sample_ns - force_last_sample_ns_) * 1e-9;
    if (dt_s > collision_state_deadline_s_) {
      reset_force_observer(force_state_);  // a gap: Ṁ and ṗ over it mean nothing
    }
  }
  force_last_sample_ns_ = sample_ns;
  if (!force_observer_update(collision_model_, force_model_, q_meas_.data(), dq_raw_.data(),
                             tau_meas_.data(), dt_s, force_state_)) {
    force_last_sample_ns_ = 0;
    force_estimate_valid_ = false;
    return;
  }
  force_estimate_valid_ = true;
  const bool can_trip = !fault_latch_ && estop_pub_ != nullptr && estop_pub_->is_activated();
  for (std::size_t d = 0; d < ndof; ++d) {
    const double limit = joint_external_torque_max_[d];
    if (limit <= 0.0) {
      continue;
    }
    const double residual = force_state_.residual[d];
    force_peak_ratio_ = std::max(force_peak_ratio_, std::abs(residual) / limit);
    if (can_trip && std::abs(residual) > limit) {
      trip_force_limit(d, residual, limit);
      break;
    }
  }
  constexpr std::int64_t kExternalTorquePublishPeriodNs = 20'000'000;  // 50 Hz
  if (external_torque_pub_ != nullptr && external_torque_pub_->is_activated() &&
      now_ns - force_last_publish_ns_ >= kExternalTorquePublishPeriodNs) {
    force_last_publish_ns_ = now_ns;
    external_torque_msg_.header.stamp =
        rclcpp::Time(sample_ns, this->get_clock()->get_clock_type());
    std::copy(force_state_.residual.begin(), force_state_.residual.end(),
              external_torque_msg_.effort.begin());
    external_torque_pub_->publish(external_torque_msg_);
  }
}

void SafetyKernelLifecycleNode::trip_force_limit(std::size_t dof, double residual_nm,
                                                 double limit_nm) {
  const std::string& joint = external_torque_msg_.name[dof];
  last_drop_reason_ = "force";
  fault_latch_ = true;
  ++stop_epoch_;                             // ADR-0140: the /openral/estop published below
  const bool jog_ended = end_jog_on_stop();  // #847: any stop ends it, and its unplayed rows
  last_estop_at_ = std::chrono::steady_clock::now();
  clear_workspace_commands(ResetReason::kLatch);

  openral_msgs::msg::FailureTrigger trigger;
  trigger.header.stamp = this->now();
  trigger.kind = openral_msgs::msg::FailureTrigger::KIND_FORCE;
  trigger.severity = openral_msgs::msg::FailureTrigger::SEVERITY_ABORT;
  trigger.rskill_id = envelope_.rskill_id;
  // Shape matches openral_core.ForceEvidence; a joint torque, hence unit "Nm".
  std::ostringstream oss;
  oss << std::setprecision(std::numeric_limits<double>::max_digits10);
  oss << R"({"kind":"force","joint_or_ee":")" << json_escape(joint) << R"(","measured_n":)"
      << residual_nm << R"(,"limit_n":)" << limit_nm << R"(,"unit":"Nm"})";
  trigger.evidence_json = oss.str();
  failure_pub_->publish(trigger);
  set_safety_status(true, openral_msgs::msg::SafetyStatus::KIND_FORCE,
                    "external joint torque over joint_external_torque_max", envelope_.rskill_id,
                    kNoCorrelationId);
  std_msgs::msg::Empty estop_msg;
  estop_pub_->publish(estop_msg);
  RCLCPP_ERROR(this->get_logger(),
               "safety.force_limit joint=%s external_torque_nm=%g limit_nm=%g rskill_id=%s",
               joint.c_str(), residual_nm, limit_nm, envelope_.rskill_id.c_str());
  if (jog_ended) {
    log_jog_ended("force", false);
  }
}

void SafetyKernelLifecycleNode::on_estop_message(const std_msgs::msg::Empty::SharedPtr msg,
                                                 const rclcpp::MessageInfo& info) {
  bool own = false;
  // ADR-0140: a comparison that fails cannot tell the kernel's own copy from a new
  // stop. Not counting it keeps the count low, which only makes a HAL refuse a release.
  bool counted = true;
  if (estop_pub_ != nullptr && rmw_compare_gids_equal(&info.get_rmw_message_info().publisher_gid,
                                                      &estop_pub_->get_gid(), &own) != RMW_RET_OK) {
    own = false;
    counted = false;
  }
  on_external_estop(msg, own, counted);
}

void SafetyKernelLifecycleNode::on_external_estop(const std_msgs::msg::Empty::SharedPtr /*msg*/,
                                                  bool own, bool counted) {
  const bool jog_ended = end_jog_on_stop();  // #847: any stop ends it, and its unplayed rows
  // The reset / jog cooldown runs from the newest stop received, latched already or not
  // (#877 review); the kernel's own latch publication started it when it latched.
  if (!own || !fault_latch_) {
    last_estop_at_ = std::chrono::steady_clock::now();
  }
  if (!own && counted) {
    ++stop_epoch_;  // ADR-0140: a foreign stop; the kernel's own was counted when it latched
  }
  if (!fault_latch_) {
    fault_latch_ = true;
    last_drop_reason_ = "external_estop";
    clear_workspace_commands(ResetReason::kExternalEstop);
    // ADR-0096 — /openral/estop is a bare std_msgs/Empty, so the publisher
    // (deadman watchdog, hardware pendant, dashboard button, the passthrough
    // node) is unknowable from the wire. DROP_EXTERNAL_ESTOP names the topic
    // that latched us rather than claiming a violation kind nobody reported
    // (CLAUDE.md §1.2).
    set_safety_status(true, openral_msgs::msg::SafetyStatus::DROP_EXTERNAL_ESTOP,
                      "external /openral/estop publication latched the kernel", kNoCorrelationId,
                      kNoCorrelationId);
    RCLCPP_WARN(this->get_logger(), "safety.external_estop_received: latching kernel");
  }
  if (jog_ended) {
    log_jog_ended("estop", false);
  }
}

void SafetyKernelLifecycleNode::on_stop_held(const std_msgs::msg::UInt64::SharedPtr msg) {
  if (msg->data <= stop_epoch_) {
    return;  // counted already, or an older report
  }
  // A stop that a HAL or runner holds and this kernel never counted. It latches like the
  // /openral/estop it stands for, and the raised count lets the next reset cover it.
  const std::uint64_t count = stop_epoch_;
  const bool latched = fault_latch_;
  // A jump past half the range could let a later ++stop_epoch_ wrap: it only latches. A count a
  // little ahead is real wherever it is: refused, its reporter could never be released.
  constexpr std::uint64_t kHalf = std::numeric_limits<std::int64_t>::max();
  constexpr std::uint64_t kLittle = std::uint64_t{1} << 32U;
  if (msg->data <= kHalf || msg->data - stop_epoch_ < kLittle) {
    stop_epoch_ = msg->data;
  }
  on_external_estop(nullptr, false, false);
  publish_safety_status_now();  // latched already: the reporter waits for the new count
  RCLCPP_WARN(this->get_logger(), "safety.stop_held_reported count=%llu reported=%llu latched=%d",
              static_cast<unsigned long long>(count), static_cast<unsigned long long>(msg->data),
              static_cast<int>(latched));
}

void SafetyKernelLifecycleNode::on_estop_reset(
    const std_srvs::srv::Trigger::Request::SharedPtr /*request*/,
    const std_srvs::srv::Trigger::Response::SharedPtr response) {
  if (!fault_latch_) {
    // A HAL or runner may hold a stop this kernel never latched for: release what the
    // kernel has seen; a stop it never saw keeps them latched (ADR-0140).
    publish_estop_cleared("not_latched");
    response->success = true;
    response->message = "no estop to reset";
    return;
  }
  std::string why;
  if (!release_allowed(why) || !mark_record_running("", why)) {
    response->success = false;
    response->message = why;
    return;
  }
  // The person has looked at the robot: a stop under its other name is reset with this one.
  const std::string own = this->get_parameter("stop_record_file").as_string();
  for (const std::string& path : other_stops_) {
    const std::string noted_by = unit_that_noted(path);
    if (std::string reason; !noted_by.empty() && note_exists(path, reason)) {
      RCLCPP_WARN(this->get_logger(), "safety.stop_record: reset '%s': %s", path.c_str(),
                  reason.c_str());
    }
    // A deploy under the robot's other name left it: that name's next start is a first one.
    if ((!noted_by.empty() && noted_by != own && !forget_record(noted_by)) ||
        !forget_record(path)) {
      RCLCPP_ERROR(this->get_logger(),
                   "safety.stop_record: '%s' still counts at the next start: a running kernel "
                   "holds it, or it cannot be deleted (%s)",
                   path.c_str(), std::strerror(errno));
    }
  }
  other_stops_.clear();
  clear_latch();
  // ADR-0096 clear transition — the durable value must follow recovery, or a
  // late-joining consumer would read a cleared kernel as still latched.
  set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_NONE,
                    "estop cleared via /openral/estop_reset", kNoCorrelationId, kNoCorrelationId);
  publish_estop_cleared("estop_reset");
  response->success = true;
  response->message = "estop cleared";
  RCLCPP_INFO(this->get_logger(), "safety.estop_reset succeeded");
}

bool SafetyKernelLifecycleNode::release_allowed(std::string& why) const {
  // The latch too: somebody who opens the dead pipe to look at it is not a launch.
  if (output_.reader_gone() ||
      (status_msg_.latched &&
       status_msg_.drop_reason == openral_msgs::msg::SafetyStatus::DROP_OUTPUT_GONE)) {
    why = "whoever started this kernel is gone and nobody reads its output: end this deploy and "
          "start it again";
    return false;
  }
  const auto elapsed = std::chrono::steady_clock::now() - last_estop_at_;
  const auto cooldown = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(estop_reset_cooldown_s_));
  if (elapsed >= cooldown) {
    return true;
  }
  std::ostringstream oss;
  const double sec = std::chrono::duration<double>(elapsed).count();
  oss << "cooldown not elapsed (" << sec << "s < " << estop_reset_cooldown_s_ << "s)";
  why = oss.str();
  return false;
}

void SafetyKernelLifecycleNode::publish_estop_cleared(const char* reason) {
  if (estop_cleared_pub_ == nullptr || !estop_cleared_pub_->is_activated()) {
    return;  // services exist only while active; nothing to release before that
  }
  openral_msgs::msg::EstopCleared msg;
  msg.header.stamp = this->now();
  msg.stop_epoch = stop_epoch_;
  msg.reason = reason;
  estop_cleared_pub_->publish(msg);
}

void SafetyKernelLifecycleNode::clear_latch() {
  fault_latch_ = false;
  // The arm may have been moved while it was stopped: the next row has no previous one.
  std::fill(step_prev_set_.begin(), step_prev_set_.end(), std::uint8_t{0});
  restored_detail_.clear();
  latched_by_.clear();
  last_drop_reason_.clear();
  clear_workspace_commands(ResetReason::kEstopReset);
  // #373: start the external-torque estimate from scratch. A contact that is
  // still there ramps back up within a few observer time constants and trips
  // again; the residual that latched is not carried across the reset.
  reset_force_observer(force_state_);
  force_last_sample_ns_ = 0;
}

void SafetyKernelLifecycleNode::on_jog_start(
    const openral_msgs::srv::JogSession::Request::SharedPtr /*request*/,
    const openral_msgs::srv::JogSession::Response::SharedPtr response) {
  // One session at a time, held by its opener: never handed to a second caller.
  if (jog_active_ && !fault_latch_) {
    response->success = false;
    response->message = "a jog session is already open (an E-STOP ends it, whoever holds it)";
    return;
  }
  if (safe_pub_ == nullptr || !safe_pub_->is_activated()) {
    response->success = false;
    response->message = "the safety kernel is not active";
    return;
  }
  // A jog is a recovery from a stop, never a way around a running policy.
  if (!fault_latch_) {
    response->success = false;
    response->message = "nothing latched: a jog session opens only from a stop";
    return;
  }
  std::string why;
  if (!release_allowed(why) || !mark_record_running("", why)) {
    response->success = false;
    response->message = why;
    return;
  }
  // The id first: if it cannot be made, the latch stays set and nothing opens.
  std::string session_id;
  try {
    session_id = new_jog_session_id();
  } catch (const std::exception& e) {
    response->success = false;
    response->message = std::string("could not make a session id: ") + e.what();
    return;
  }
  const std::string latched_by = last_drop_reason_.empty() ? "-" : last_drop_reason_;
  clear_latch();
  stop_jog_playback();     // a new session never plays an earlier session's rows
  jog_row_valid_ = false;  // nor holds at an earlier session's row
  jog_session_id_ = std::move(session_id);
  jog_active_ = true;
  jog_last_at_ = std::chrono::steady_clock::now();
  jog_provider_session(true);
  // Only a fresh pose: a stale one would latch contacts the arm met after it was measured.
  jog_q_start_valid_ =
      q_meas_received_ && !q_meas_.empty() && measured_state_fresh() && every_dof_fresh();
  if (jog_q_start_valid_) {
    jog_q_start_ = q_meas_;
  }
  set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE,
                    "operator jog active: only /openral/jog_step moves the robot", kNoCorrelationId,
                    kNoCorrelationId);
  publish_estop_cleared("jog_start");
  response->success = true;
  response->message = "jog active";
  response->session_id = jog_session_id_;
  RCLCPP_WARN(this->get_logger(),
              "safety.jog_started latched_by=%s max_step_rad=%g idle_timeout_s=%g",
              latched_by.c_str(), jog_max_step_rad_, jog_idle_timeout_s_);
}

void SafetyKernelLifecycleNode::on_jog_stop(
    const openral_msgs::srv::JogSession::Request::SharedPtr request,
    const openral_msgs::srv::JogSession::Response::SharedPtr response) {
  if (!jog_active_) {
    response->success = true;
    response->message = "no jog active";
    return;
  }
  if (request->session_id.empty() || request->session_id != jog_session_id_) {
    response->success = false;
    response->message = "not this session's id: only its opener ends it (an E-STOP ends any)";
    RCLCPP_WARN(this->get_logger(), "safety.jog_stop refused: a foreign session id");
    return;
  }
  if (end_jog_if_idle()) {  // expired before Done arrived: never handed back unlatched
    response->success = false;
    response->message = "the session had idled out: re-latched (reset or start a new jog)";
    return;
  }
  end_jog("operator", false);
  response->success = true;
  response->message = "jog ended";
}

bool SafetyKernelLifecycleNode::end_jog_if_idle() {
  if (!jog_active_ ||
      std::chrono::duration<double>(std::chrono::steady_clock::now() - jog_last_at_).count() <=
          jog_idle_timeout_s_) {
    return false;
  }
  end_jog("idle_timeout", true);
  return true;
}

void SafetyKernelLifecycleNode::publish_safe(const openral_msgs::msg::ActionChunk& chunk) {
  if (!jog_in_flight_) {
    safe_pub_->publish(chunk);
    if (safe_pub_->is_activated()) {  // an inactive lifecycle publisher sends nothing
      record_jog_hold(chunk);
      measure_steps(chunk);
    }
    return;
  }
  // A whole checked ramp is not one command on every HAL (ALOHA plays row 0, the MuJoCo
  // twin applies the last row for one period): the kernel plays it, one row per period.
  jog_play_ = chunk;
  jog_row_ = chunk;  // sized here, once per step: a played row copies values, never allocates
  jog_row_.horizon = 1;
  jog_row_.flat.resize(chunk.n_dof);
  jog_play_next_ = 0;
  jog_playing_ = true;
  jog_play_admitted_at_ = std::chrono::steady_clock::now();
  play_jog_row();
}

void SafetyKernelLifecycleNode::measure_steps(
    const openral_msgs::msg::ActionChunk& chunk) noexcept {
  step_ratio_ = 0.0;
  step_start_ratio_ = 0.0;
  if (step_row_period_s_ <= 0.0) {
    return;
  }
  const auto mode = static_cast<ControlMode>(chunk.control_mode);
  if (mode == ControlMode::kGripperBinary || mode == ControlMode::kGripperPosition) {
    return;  // moves no arm joint: the arm's previous row still stands
  }
  const std::size_t n_dof = envelope_.n_dof;
  if ((mode != ControlMode::kJointPosition && mode != ControlMode::kJointTrajectory) ||
      chunk.n_dof != n_dof || chunk.horizon == 0 || chunk.flat.size() < chunk.horizon * n_dof) {
    // Another mode may move the arm: the last commanded row no longer says where it is.
    std::fill(step_prev_set_.begin(), step_prev_set_.end(), std::uint8_t{0});
    return;
  }
  const std::int64_t now_ns = this->now().nanoseconds();
  const auto measure = [&](std::size_t d) {
    const double per_row = envelope_.joint_velocity_max[d] * step_row_period_s_;
    if (!(per_row > 0.0) || !std::isfinite(per_row)) {
      return;  // no limit to compare with
    }
    const double first = chunk.flat[d];
    if (d < q_meas_seen_.size() && q_meas_seen_[d] && d < dq_meas_stamp_ns_.size()) {
      const std::int64_t age_ns = now_ns - dq_meas_stamp_ns_[d];
      if (age_ns >= 0 && static_cast<double>(age_ns) <= collision_state_deadline_s_ * 1e9) {
        const double ratio = std::abs(first - q_meas_[d]) / per_row;
        step_start_ratio_ = std::max(step_start_ratio_, ratio);
        step_start_by_joint_[d] = std::max(step_start_by_joint_[d], ratio);
        step_starts_over_limit_ += ratio > 1.0 + 1e-9 ? 1 : 0;
      }
    }
    double prev = step_prev_set_[d] != 0 ? step_prev_[d] : first;
    for (std::size_t s = 0; s < chunk.horizon; ++s) {
      const double target = chunk.flat[s * n_dof + d];
      const double ratio = std::abs(target - prev) / per_row;
      step_ratio_ = std::max(step_ratio_, ratio);
      step_ratio_by_joint_[d] = std::max(step_ratio_by_joint_[d], ratio);
      steps_over_limit_ += ratio > 1.0 + 1e-9 ? 1 : 0;
      prev = target;
    }
    step_prev_[d] = prev;
    step_prev_set_[d] = 1;
  };
  if (chunk.joint_names.empty()) {
    for (std::size_t d = 0; d < n_dof; ++d) {
      measure(d);
    }
    return;
  }
  for (const auto& name : chunk.joint_names) {  // a slot row is zero-padded at the others
    const auto it = joint_name_to_dof_.find(name);
    if (it != joint_name_to_dof_.end() && static_cast<std::size_t>(it->second) < n_dof) {
      measure(static_cast<std::size_t>(it->second));
    }
  }
}

void SafetyKernelLifecycleNode::play_jog_row() {
  if (!jog_playing_) {
    return;
  }
  // Every row was checked with the chunk; a stop since (E-stop, latch, session end,
  // deactivate) drops the rest unplayed.
  if (end_jog_if_idle() || !jog_active_ || fault_latch_ || safe_pub_ == nullptr ||
      !safe_pub_->is_activated()) {
    stop_jog_playback();
    return;
  }
  // The rows' collision check is admission-time evidence for kJogMaxRampS: a row the timer
  // would publish later (a late executor) is dropped with the rest, never played stale.
  if (std::chrono::duration<double>(std::chrono::steady_clock::now() - jog_play_admitted_at_)
          .count() > kJogMaxRampS) {
    stop_jog_playback();
    set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE,
                      "operator jog active: only /openral/jog_step moves the robot",
                      kNoCorrelationId, kNoCorrelationId);
    RCLCPP_WARN(this->get_logger(),
                "safety.jog_ramp_truncated played=%zu of %u rows (past the %g s ramp)",
                jog_play_next_, static_cast<unsigned>(jog_play_.horizon), kJogMaxRampS);
    return;
  }
  const std::size_t n = jog_play_.n_dof;
  const auto first = jog_play_.flat.begin() + static_cast<std::ptrdiff_t>(jog_play_next_ * n);
  std::copy(first, first + static_cast<std::ptrdiff_t>(n), jog_row_.flat.begin());
  jog_row_.header.stamp = this->now();
  safe_pub_->publish(jog_row_);
  // What the HAL was last commanded is this row, not the ramp's end: a stop before the end
  // (E-stop, done, idle) must not leave a gripper hold or a workspace hold at an unplayed row.
  record_workspace_hold(jog_row_.flat.data(), 1, n, true);
  // The workspace command cache too: admission recorded the ramp's end, due once it has
  // played; a ramp cut short (Done, a stop, the 1 s cap) must not leave that unplayed end
  // as the next chunk's previous row (#877 review).
  if (workspace_contact_enabled_) {
    const std::int64_t played_ns = this->now().nanoseconds();
    for (std::size_t d = 0; d < n && d < workspace_cmd_q_.size(); ++d) {
      workspace_cmd_q_[d] = jog_row_.flat[d];
      workspace_cmd_due_ns_[d] = played_ns;
      workspace_cmd_set_[d] = 1;
    }
  }
  record_jog_hold(jog_row_);
  jog_row_valid_ = true;
  // The next row is due one period after this publication, not after the timer's previous
  // deadline (a late callback would otherwise be followed at once by the next row).
  if (jog_play_timer_ != nullptr) {
    jog_play_timer_->reset();
  }
  if (++jog_play_next_ >= jog_play_.horizon) {
    stop_jog_playback();
    // A step refused while this one played left DROP_JOG_REFUSED up; the session is open.
    set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE,
                      "operator jog active: only /openral/jog_step moves the robot",
                      kNoCorrelationId, kNoCorrelationId);
  }
}

void SafetyKernelLifecycleNode::record_jog_hold(const openral_msgs::msg::ActionChunk& chunk) {
  // #847: each held joint's last PUBLISHED position command (its last row), kept across
  // latches: a jog holds the jog_hold_command_joints (the grippers) there, not at measured.
  // Recorded at publication, whatever checks ran, so a row never sent is never held.
  if (jog_hold_dofs_.empty() || chunk.horizon == 0 ||
      (chunk.control_mode != static_cast<std::uint8_t>(ControlMode::kJointPosition) &&
       chunk.control_mode != static_cast<std::uint8_t>(ControlMode::kJointTrajectory))) {
    return;
  }
  const std::size_t n = chunk.n_dof;
  if (chunk.flat.size() < static_cast<std::size_t>(chunk.horizon) * n) {
    return;
  }
  const double* rows = chunk.flat.data();
  for (const int d : jog_hold_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    if (i >= n || i >= jog_cmd_lo_.size()) {
      continue;
    }
    bool commanded = chunk.joint_names.empty();   // a full row commands every dof
    for (const auto& name : chunk.joint_names) {  // a slot row: only the joints it names
      const auto it = joint_name_to_dof_.find(name);
      if (it != joint_name_to_dof_.end() && it->second == d) {
        commanded = true;
        break;
      }
    }
    if (commanded) {
      double lo = rows[i];
      double hi = rows[i];
      for (std::size_t s = 1; s < static_cast<std::size_t>(chunk.horizon); ++s) {
        lo = std::min(lo, rows[s * n + i]);
        hi = std::max(hi, rows[s * n + i]);
      }
      jog_cmd_lo_[i] = lo;
      jog_cmd_hi_[i] = hi;
      // Rows that differ at all: which one the HAL executes is the HAL's (row 0, the last,
      // or each in turn), so the jaw's target is unknown (#877 review).
      jog_cmd_set_[i] = hi != lo ? kJogHoldAmbiguous : 1;
    }
  }
}

void SafetyKernelLifecycleNode::jog_provider_phase(std::uint8_t phase) noexcept {
  // The peer grid carries no provider and no mask in a policy chunk: its gate opens only for a jog
  // step's checks, and only for self-and-peer pairs (never the world grid's cells).
  voxel_grid_.provider_gate.jog_phase = phase;
  voxel_grid_.provider_gate.jog_step = jog_step_id_;
  peer_grid_.provider_gate = ProviderGate{};
  if (phase != 0 && provider_ != nullptr) {
    peer_grid_.provider_gate.provider = provider_.get();
    peer_grid_.provider_gate.jog_phase = phase;
    peer_grid_.provider_gate.jog_step = jog_step_id_;
    peer_grid_.provider_gate.jog_peer = true;
  }
}

bool SafetyKernelLifecycleNode::every_dof_fresh() {
  const std::int64_t now_ns = this->now().nanoseconds();
  for (std::size_t i = 0; i < envelope_.n_dof; ++i) {
    if (i >= q_meas_seen_.size() || !q_meas_seen_[i] || i >= dq_meas_stamp_ns_.size()) {
      return false;
    }
    const std::int64_t age_ns = now_ns - dq_meas_stamp_ns_[i];
    if (age_ns < 0 || static_cast<double>(age_ns) > collision_state_deadline_s_ * 1e9) {
      return false;
    }
  }
  return true;
}

void SafetyKernelLifecycleNode::jog_provider_session(bool open) noexcept {
  jog_latched_ = false;
  jog_q_start_valid_ = false;
  jog_step_id_ = 0;
  jog_provider_phase(0);
  if (provider_ != nullptr) {
    provider_->jog_session(open);
  }
}

bool SafetyKernelLifecycleNode::end_jog_on_stop() {
  stop_jog_playback();
  jog_session_id_.clear();
  if (!jog_active_) {
    return false;
  }
  jog_active_ = false;
  jog_provider_session(false);
  return true;
}

void SafetyKernelLifecycleNode::log_jog_ended(const char* reason, bool relatch) {
  RCLCPP_WARN(this->get_logger(),
              "safety.jog_ended reason=%s admitted=%llu refused=%llu relatch=%d", reason,
              static_cast<unsigned long long>(jog_steps_admitted_),
              static_cast<unsigned long long>(jog_steps_refused_), static_cast<int>(relatch));
}

void SafetyKernelLifecycleNode::stop_jog_playback() noexcept {
  const bool cut_short = jog_playing_;
  jog_playing_ = false;
  if (jog_play_timer_ != nullptr) {
    jog_play_timer_->cancel();
  }
  // A ramp cut short never published its last row, yet the provider saw that row as the
  // accepted candidate's end (end_candidate at admission): it forgets its chain, as on a
  // refusal, so its next check never starts from an unplayed command (#877 review).
  if (cut_short && provider_ != nullptr) {
    provider_->on_reset(ResetReason::kOther);
  }
}

std::string SafetyKernelLifecycleNode::new_jog_session_id() {
  // 128 random bits as hex: a key a caller cannot guess, not a secret against the graph
  // (SROS2 is what keeps non-operators off /openral/jog_step and the jog services).
  std::random_device rd;
  std::ostringstream oss;
  oss << std::hex << std::setfill('0');
  for (int i = 0; i < 4; ++i) {
    oss << std::setw(8) << static_cast<std::uint32_t>(rd());
  }
  return oss.str();
}

void SafetyKernelLifecycleNode::end_jog(const char* reason, bool relatch) {
  if (!end_jog_on_stop()) {
    return;
  }
  if (relatch) {
    fault_latch_ = true;
    last_drop_reason_ = "jog_idle";
    ++stop_epoch_;  // ADR-0140: the /openral/estop published below
    last_estop_at_ = std::chrono::steady_clock::now();
    clear_workspace_commands(ResetReason::kLatch);
    set_safety_status(true, openral_msgs::msg::SafetyStatus::DROP_JOG_IDLE,
                      (std::string("operator jog ended: ") + reason + "; re-latched").c_str(),
                      kNoCorrelationId, kNoCorrelationId);
    std_msgs::msg::Empty estop_msg;
    estop_pub_->publish(estop_msg);
  } else {
    set_safety_status(false, openral_msgs::msg::SafetyStatus::DROP_NONE,
                      (std::string("operator jog ended: ") + reason).c_str(), kNoCorrelationId,
                      kNoCorrelationId);
  }
  log_jog_ended(reason, relatch);
}

void SafetyKernelLifecycleNode::refuse_jog_step(const std::string& detail) {
  ++jog_steps_refused_;
  last_drop_reason_ = "jog_refused";
  // Every refusal, not only the first of a run (set_safety_status publishes transitions
  // only): the operator reads each step's verdict here. Operator-paced, so never a flood.
  status_msg_.latched = false;
  status_msg_.drop_reason = openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED;
  // "jog step <n> refused: ..." / "jog step <n> admitted: ...": n counts every verdict, so a
  // client that sent one step tells its own verdict from an earlier one (the dashboard does).
  status_msg_.detail = jog_verdict_label() + " refused: " + detail;
  status_msg_.rskill_id = kNoCorrelationId;
  status_msg_.trace_id = kNoCorrelationId;
  publish_safety_status_now();
  RCLCPP_WARN(this->get_logger(), "safety.jog_refused %s (no latch)", detail.c_str());
}

std::string SafetyKernelLifecycleNode::jog_verdict_label() const {
  std::string label = "jog step " + std::to_string(jog_steps_admitted_ + jog_steps_refused_);
  if (!jog_step_tag_.empty()) {
    label += " id=" + jog_step_tag_;
  }
  return label;
}

void SafetyKernelLifecycleNode::on_jog_step(const openral_msgs::msg::JogStep::SharedPtr msg) {
  if (msg == nullptr) {
    return;
  }
  if (fault_latch_ && end_jog_on_stop()) {
    log_jog_ended("latched", false);
  }
  if (!jog_active_) {
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                         "safety.jog_step ignored: no jog session (call /openral/jog_start)");
    return;
  }
  // Only the session's opener moves the robot. A foreign step is ignored, never a verdict
  // on the holder's status, and never keeps the session from idling out.
  if (msg->session_id.empty() || msg->session_id != jog_session_id_) {
    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
                         "safety.jog_step ignored: not the open session's id");
    return;
  }
  // The sender's step id, echoed in this step's verdict: kept only if it is a short token,
  // so it can never forge or garble the verdict text.
  jog_step_tag_.clear();
  if (msg->step_id.size() <= 64 &&
      std::all_of(msg->step_id.begin(), msg->step_id.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_' || c == '-';
      })) {
    jog_step_tag_ = msg->step_id;
  }
  // An expired session is never renewed by a step that beats the 1 Hz idle check to it.
  if (end_jog_if_idle()) {
    return;
  }
  jog_last_at_ = std::chrono::steady_clock::now();
  if (safe_pub_ == nullptr || !safe_pub_->is_activated()) {
    refuse_jog_step("the safety kernel is not active");
    return;
  }
  if (jog_playing_) {
    refuse_jog_step("the previous step is still playing");
    return;
  }
  // One finite non-zero step within the cap. Anything else is refused whole.
  if (!std::isfinite(msg->delta) || msg->delta == 0.0 || std::abs(msg->delta) > jog_max_step_rad_) {
    refuse_jog_step("a jog step is one finite non-zero delta within +-" +
                    std::to_string(jog_max_step_rad_) + " rad");
    return;
  }
  const std::string& joint = msg->joint;
  const double delta = msg->delta;
  const auto it = joint_name_to_dof_.find(joint);
  const std::size_t ndof = envelope_.n_dof;
  if (it == joint_name_to_dof_.end() || it->second < 0 ||
      static_cast<std::size_t>(it->second) >= ndof) {
    refuse_jog_step("unknown joint " + joint);
    return;
  }
  const auto dof = static_cast<std::size_t>(it->second);
  // FK zeroes the base dofs, so no check here sees a base step: refused (#847 follow-up).
  if (std::find(collision_base_dofs_.begin(), collision_base_dofs_.end(), it->second) !=
      collision_base_dofs_.end()) {
    refuse_jog_step("joint " + joint + " is a base dof; base jog is not supported");
    return;
  }
  // Every other joint is held at its measured value, so every one must be measured now:
  // each dof's own receipt within the state deadline, not only the FK dofs'.
  if (!measured_state_fresh() || !every_dof_fresh()) {
    refuse_jog_step("measured joint state is stale or incomplete");
    return;
  }
  // The pose every row holds: the measured one, but a joint resting a hair past its position
  // limit (encoder noise on an arm parked at a stop) is held at the limit. Further past than
  // kJogLimitNoiseRad the correction would be an unramped jump, so the joint is held where it
  // measures: jog_envelope_ lets a row hold it there or step it back in, never further out
  // (an arm hanging past its limit at a stop is a pose jog must recover). The measured pose
  // itself is still collision-checked, see check_rows.
  std::vector<double> q_ref(q_meas_.begin(), q_meas_.begin() + static_cast<std::ptrdiff_t>(ndof));
  const auto& lo = envelope_.joint_position_min;
  const auto& hi = envelope_.joint_position_max;
  double max_correction = 0.0;
  for (std::size_t i = 0; i < ndof; ++i) {
    const double held =
        std::clamp(q_ref[i], i < lo.size() ? lo[i] : -std::numeric_limits<double>::infinity(),
                   i < hi.size() ? hi[i] : std::numeric_limits<double>::infinity());
    if (std::abs(held - q_ref[i]) > kJogLimitNoiseRad) {
      continue;  // held where it measures (jog_envelope_)
    }
    max_correction = std::max(max_correction, std::abs(held - q_ref[i]));
    q_ref[i] = held;
  }
  // From a session's second step on, every joint starts at this session's last played row:
  // that is what the HAL is commanded, so row 0 never jumps, and re-holding at measured each
  // step would let tracking error under load add up a step at a time (#847 review). The row
  // passed the envelope; the measured pose is still checked (check_rows), and the jogged
  // joint's travel from measured stays capped below, so a command never runs ahead of an
  // arm that does not follow. (A threshold falling back to measured would itself jump.)
  if (jog_row_valid_ && jog_row_.flat.size() >= ndof) {
    max_correction = 0.0;
    std::copy(jog_row_.flat.begin(), jog_row_.flat.begin() + static_cast<std::ptrdiff_t>(ndof),
              q_ref.begin());
  }
  // Grippers held at their last published command (it passed the envelope): a jaw closed on
  // an object keeps its squeeze. Never commanded since configure: measured, as above. A
  // jaw whose last chunk moved has no known target: only a step of that jaw itself is
  // admitted (from measured), which leaves it a known one-row command (#877 review).
  for (const int d : jog_hold_dofs_) {
    const auto i = static_cast<std::size_t>(d);
    if (jog_cmd_set_[i] == kJogHoldAmbiguous) {
      if (i == dof) {
        continue;
      }
      refuse_jog_step("dof " + std::to_string(i) +
                      "'s last chunk moved the jaw across rows, and which row a HAL executes "
                      "is the HAL's: the kernel cannot tell the jaw's target, and holding it "
                      "elsewhere could release a grasp. Jog the jaw itself first");
      return;
    }
    if (jog_cmd_set_[i] == kJogHoldUnknown) {
      refuse_jog_step("dof " + std::to_string(i) +
                      "'s last command was gripper-mode (HAL units): the kernel cannot hold the "
                      "jaw at it, and holding it at measured could release a grasp");
      return;
    }
    if (jog_cmd_set_[i] != 0) {
      q_ref[i] = std::clamp(q_ref[i], jog_cmd_lo_[i], jog_cmd_hi_[i]);
    }
  }
  // A session's first step: the jogged joint's travel from measured, its limit correction
  // included, stays within the step cap. Later steps start at the HAL's command, so a step
  // starts only while the arm is within one step of it: the command leads the arm by at most
  // two steps and never winds up ahead of an arm that does not follow (blocked, or sagging).
  if (!jog_row_valid_ && std::abs(q_ref[dof] + delta - q_meas_[dof]) > jog_max_step_rad_ + 1e-12) {
    refuse_jog_step("joint " + joint + "'s travel from measured, its limit correction " +
                    "included, exceeds +-" + std::to_string(jog_max_step_rad_) + " rad");
    return;
  }
  if (jog_row_valid_ && std::abs(q_ref[dof] - q_meas_[dof]) > jog_max_step_rad_ + 1e-12) {
    refuse_jog_step("joint " + joint + " measures " + std::to_string(q_meas_[dof]) + ", over +-" +
                    std::to_string(jog_max_step_rad_) + " rad from its command " +
                    std::to_string(q_ref[dof]) + ": it is not following (blocked?)");
    return;
  }
  // Full rows from that pose (a slot row would be executed zero-padded by an ungrouped HAL),
  // the jogged joint ramped at <= jog_max_speed_rad_s per row period.
  const double per_row = jog_max_speed_rad_s_ * jog_control_period_s_;
  // Row 0 carries any limit correction, unramped: it must keep the row speed cap too.
  if (max_correction > per_row + 1e-12) {
    refuse_jog_step("a limit correction of " + std::to_string(max_correction) +
                    " rad exceeds one row at jog_max_speed_rad_s (" + std::to_string(per_row) +
                    " rad)");
    return;
  }
  const auto steps = static_cast<std::size_t>(std::ceil(std::abs(delta) / per_row));
  const std::size_t horizon = std::max<std::size_t>(steps, 1) + 1;
  openral_msgs::msg::ActionChunk chunk;
  chunk.header.stamp = this->now();
  chunk.control_mode = static_cast<std::uint8_t>(ControlMode::kJointPosition);
  chunk.horizon = static_cast<decltype(chunk.horizon)>(horizon);
  chunk.n_dof = static_cast<decltype(chunk.n_dof)>(ndof);
  chunk.rskill_id = "operator_jog";
  chunk.flat.resize(horizon * ndof);
  const double q0 = q_ref[dof];
  for (std::size_t s = 0; s < horizon; ++s) {
    std::copy(q_ref.begin(), q_ref.end(),
              chunk.flat.begin() + static_cast<std::ptrdiff_t>(s * ndof));
    chunk.flat[s * ndof + dof] =
        q0 + delta * static_cast<double>(s) / static_cast<double>(horizon - 1);
  }
  // Rows are validated against the envelope widened to row 0: a joint past its limit may be
  // held where it is or stepped back in, never commanded further out.
  for (std::size_t i = 0; i < ndof && i < jog_envelope_.joint_position_min.size() &&
                          i < jog_envelope_.joint_position_max.size();
       ++i) {
    jog_envelope_.joint_position_min[i] = std::min(envelope_.joint_position_min[i], q_ref[i]);
    jog_envelope_.joint_position_max[i] = std::max(envelope_.joint_position_max[i], q_ref[i]);
  }
  const std::uint64_t passed_before = chunks_passed_;
  jog_in_flight_ = true;
  ++jog_step_id_;
  jog_depth_m_.fill(-std::numeric_limits<double>::infinity());
  jog_provider_phase(2);
  on_candidate_action(std::make_shared<openral_msgs::msg::ActionChunk>(chunk));
  jog_provider_phase(0);
  jog_in_flight_ = false;
  // Never silent about what the provider tolerated: each pass's deepest pair, NaN = none.
  const auto mm = [](double d) {
    return std::isfinite(d) ? d * 1e3 : std::numeric_limits<double>::quiet_NaN();
  };
  RCLCPP_INFO(this->get_logger(),
              "safety.jog_depths step=%u latch_mm=%.2f measured_mm=%.2f row0_mm=%.2f rows_mm=%.2f",
              jog_step_id_, mm(jog_depth_m_[0]), mm(jog_depth_m_[1]), mm(jog_depth_m_[2]),
              mm(jog_depth_m_[3]));
  if (chunks_passed_ == passed_before) {
    // Refused (logged by the refusing path) or dropped as unavailable: nothing moved.
    if (last_drop_reason_ != "jog_refused") {
      refuse_jog_step("not checkable now: " + last_drop_reason_);
    }
    return;
  }
  // The checks can outlast the idle deadline: then the first row's playback ended the session
  // and re-latched (end_jog_if_idle), and that verdict stands, not an admission (#877 review).
  if (!jog_active_ || fault_latch_) {
    return;
  }
  ++jog_steps_admitted_;
  // The session stays open until the operator says done (/openral/jog_stop), an E-stop, or
  // the idle timeout: clearance alone never hands the robot back to a policy. Published on
  // every admission, like every refusal: each step's verdict, numbered (refuse_jog_step).
  status_msg_.latched = false;
  status_msg_.drop_reason = openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE;
  status_msg_.detail =
      jog_verdict_label() + " admitted: " + joint + " " + std::to_string(delta) + " rad";
  status_msg_.rskill_id = kNoCorrelationId;
  status_msg_.trace_id = kNoCorrelationId;
  publish_safety_status_now();
  RCLCPP_INFO(this->get_logger(), "safety.jog_admitted joint=%s delta_rad=%g rows=%zu",
              joint.c_str(), delta, horizon);
}

namespace {
constexpr const char* kOutputGoneDetail =
    "whoever started the safety kernel is gone: nobody supervises the robot";
constexpr const char* kOutputGoneLine =
    "safety.output_gone: the reader of the kernel's output (`ros2 launch`, a terminal) is gone; "
    "latched until this deploy is ended and started again";
}  // namespace

void SafetyKernelLifecycleNode::watch_output() {
  // Seen twice, half a second apart: when everything ends together (Ctrl+C on `ros2 run ... |
  // tee`), the reader may go some milliseconds before this kernel, and that is no stop.
  const bool seen_before = std::exchange(output_gone_, output_.reader_gone());
  if (!output_gone_ || !seen_before) {
    return;
  }
  if (fault_latch_) {
    // Stopped already, so no second /openral/estop. But no reset releases it from here on, and
    // the operator must hear that instead of "reset it".
    if (status_msg_.drop_reason != openral_msgs::msg::SafetyStatus::DROP_OUTPUT_GONE) {
      // openral_compliance knows by "stopped before that: " that no reset came in between.
      const std::string detail =
          std::string(kOutputGoneDetail) + "; stopped before that: " + status_msg_.detail;
      set_safety_status(true, openral_msgs::msg::SafetyStatus::DROP_OUTPUT_GONE, detail.c_str(),
                        status_msg_.rskill_id, status_msg_.trace_id);
      RCLCPP_ERROR(this->get_logger(), "%s", kOutputGoneLine);
    }
    return;
  }
  fault_latch_ = true;
  last_drop_reason_ = "output_gone";
  ++stop_epoch_;                             // ADR-0140: the /openral/estop published below
  const bool jog_ended = end_jog_on_stop();  // #847: any stop ends it, and its unplayed rows
  last_estop_at_ = std::chrono::steady_clock::now();
  clear_workspace_commands(ResetReason::kLatch);
  set_safety_status(true, openral_msgs::msg::SafetyStatus::DROP_OUTPUT_GONE, kOutputGoneDetail,
                    kNoCorrelationId, kNoCorrelationId);
  if (estop_pub_->is_activated()) {
    estop_pub_->publish(std_msgs::msg::Empty{});
  }
  RCLCPP_ERROR(this->get_logger(), "%s", kOutputGoneLine);
  if (jog_ended) {
    log_jog_ended("output_gone", false);
  }
}

void SafetyKernelLifecycleNode::publish_diagnostics() {
  // #847: an open jog session nobody drives re-latches (checked at this 1 Hz tick).
  end_jog_if_idle();
  diagnostic_msgs::msg::DiagnosticArray arr;
  arr.header.stamp = this->now();
  diagnostic_msgs::msg::DiagnosticStatus status;
  status.name = "openral_safety_kernel";
  status.hardware_id = envelope_.robot_name;
  status.level = fault_latch_ ? diagnostic_msgs::msg::DiagnosticStatus::ERROR
                              : diagnostic_msgs::msg::DiagnosticStatus::OK;
  status.message = fault_latch_ ? "fault latched" : "passthrough active";
  auto add_kv = [&status](const std::string& k, const std::string& v) {
    diagnostic_msgs::msg::KeyValue kv;
    kv.key = k;
    kv.value = v;
    status.values.push_back(kv);
  };
  add_kv("passed", std::to_string(chunks_passed_));
  add_kv("dropped", std::to_string(chunks_dropped_));
  // A subset of `passed` (#188), not of `dropped`: these chunks were accepted
  // and executed, just slower. The per-event log line is transition-free, so
  // this heartbeat is what makes a robot that has been crawling for a minute
  // visible without grepping for every scaling event.
  add_kv("scaled", std::to_string(chunks_scaled_));
  add_kv("last_drop_reason", last_drop_reason_.empty() ? "-" : last_drop_reason_);
  add_kv("envelope_loaded", envelope_loaded_ ? "true" : "false");
  add_kv("n_dof", std::to_string(envelope_.n_dof));
  add_kv("exemption_provider", provider_status_);
  add_kv("exemption_provider_pairs", std::to_string(provider_pairs_total_));
  if (step_row_period_s_ > 0.0) {
    // Measured only (`measure_steps`): how close the joint-position targets sent since
    // configure come to `joint_velocity_max`. Per joint, because a gripper closing in one
    // row would otherwise hide the arm.
    const auto per_joint = [this](const std::vector<double>& ratios) {
      std::ostringstream out;
      out << std::fixed << std::setprecision(2);
      for (std::size_t d = 0; d < ratios.size(); ++d) {
        out << (d == 0 ? "" : " ")
            << (d < collision_joint_names_.size() ? collision_joint_names_[d] : std::to_string(d))
            << "=" << ratios[d];
      }
      return out.str();
    };
    const auto largest = [](const std::vector<double>& ratios) {
      return ratios.empty() ? 0.0 : *std::max_element(ratios.begin(), ratios.end());
    };
    add_kv("step_ratio_max", std::to_string(largest(step_ratio_by_joint_)));
    add_kv("steps_over_limit", std::to_string(steps_over_limit_));
    add_kv("step_ratio_by_joint", per_joint(step_ratio_by_joint_));
    add_kv("step_start_ratio_max", std::to_string(largest(step_start_by_joint_)));
    add_kv("step_starts_over_limit", std::to_string(step_starts_over_limit_));
    add_kv("step_start_ratio_by_joint", per_joint(step_start_by_joint_));
  }
  if (jog_enabled_) {
    add_kv("jog", jog_active_ ? "active" : "idle");
    add_kv("jog_admitted", std::to_string(jog_steps_admitted_));
    add_kv("jog_refused", std::to_string(jog_steps_refused_));
  }
  // Standing place-declaration state. The refusal logs are transition-gated, so
  // this heartbeat is what makes a persistent refusal (or a live allowance)
  // observable without re-warning at the attachment rate.
  std::string place_region_state{"-"};
  if (place_region_.valid) {
    place_region_state = (place_declaration_live() ? "live:" : "expired:") +
                         place_declaration_target_ +
                         ":geom=" + std::to_string(place_region_.n_geometry);
  } else if (!place_region_refusal_reason_.empty()) {
    place_region_state = place_region_refusal_reason_ + ":" + place_region_refusal_target_;
  }
  add_kv("place_region", place_region_state);
  // Standing grasp-declaration state (ADR-0115 draft), for the same reason.
  std::string grasp_region_state{"-"};
  if (!grasp_allowance_enabled_) {
    grasp_region_state = "off";
  } else if (grasp_region_.valid) {
    grasp_region_state = (grasp_declaration_live() ? "live:" : "expired:") +
                         grasp_declaration_target_ +
                         ":links=" + std::to_string(grasp_region_.link_mask.count()) +
                         (grasp_region_.handover ? ":handover" : "");
  } else if (!grasp_region_refusal_reason_.empty()) {
    grasp_region_state = grasp_region_refusal_reason_ + ":" + grasp_region_refusal_target_;
  }
  add_kv("grasp_region", grasp_region_state);
  if (force_observer_enabled_) {
    add_kv("force_observer", force_estimate_valid_ ? "valid" : "invalid");
    add_kv("force_peak_ratio", std::to_string(force_peak_ratio_));
    force_peak_ratio_ = 0.0;
  }
  arr.status.push_back(status);
  diagnostics_pub_->publish(arr);
  // ADR-0096 / HZ-0096-1 mitigation 2 — refresh the latched status at the
  // same 1 Hz cadence so `header.stamp` is standing evidence the publisher is
  // alive. Without it a consumer applying the staleness rule could not tell a
  // genuinely-latched kernel from a dead publisher's leftover durable sample.
  // The value itself is unchanged; only the stamp moves.
  publish_safety_status_now();
}

bool SafetyKernelLifecycleNode::set_safety_status(bool latched, std::uint8_t drop_reason,
                                                  const char* detail, const std::string& rskill_id,
                                                  const std::string& trace_id) {
  ever_stopped_ = ever_stopped_ || latched || fault_latch_;  // an inactive kernel latches too
  if (latched && latched_by_.empty()) {
    latched_by_ = last_drop_reason_;  // every chunk dropped from here on overwrites that one
  }
  // An open jog session reads as one in every status, or a reader takes the robot for reset. What
  // a step lacked is in its refusal, which names last_drop_reason_ (on_jog_step).
  if (!latched && jog_active_ && drop_reason != openral_msgs::msg::SafetyStatus::DROP_JOG_ACTIVE &&
      drop_reason != openral_msgs::msg::SafetyStatus::DROP_JOG_REFUSED) {
    return false;
  }
  if (status_msg_.latched == latched && status_msg_.drop_reason == drop_reason) {
    return false;  // not a transition — see the header comment for why this gates
  }
  status_msg_.latched = latched;
  status_msg_.drop_reason = drop_reason;
  status_msg_.detail = detail;
  status_msg_.rskill_id = rskill_id;
  status_msg_.trace_id = trace_id;
  publish_safety_status_now();
  return true;
}

void SafetyKernelLifecycleNode::report_refusal(const openral_msgs::msg::ActionChunk& chunk,
                                               std::uint8_t drop_reason, const char* detail) {
  const bool new_tick =
      chunk.tick_index != 0 && (status_msg_.refused_tick_index != chunk.tick_index ||
                                status_msg_.refused_runner_session_id != chunk.runner_session_id);
  if (chunk.tick_index != 0) {
    status_msg_.refused_tick_index = chunk.tick_index;
    status_msg_.refused_runner_session_id = chunk.runner_session_id;
    status_msg_.refused_reason = drop_reason;
  }
  if (!set_safety_status(false, drop_reason, detail, chunk.rskill_id, chunk.trace_id) && new_tick) {
    publish_safety_status_now();
  }
}

void SafetyKernelLifecycleNode::publish_safety_status_now() {
  ever_stopped_ = ever_stopped_ || status_msg_.latched || fault_latch_;
  if (status_pub_ == nullptr || !status_pub_->is_activated()) {
    // Not activated: the transition is still recorded in status_msg_ and goes
    // out with the activation publish. Skipping keeps the deactivated-publish
    // warning off the 1 Hz timer.
    return;
  }
  status_msg_.header.stamp = this->now();
  status_msg_.stop_epoch = stop_epoch_;
  status_msg_.never_stopped = !ever_stopped_;
  status_pub_->publish(status_msg_);
}

void SafetyKernelLifecycleNode::publish_failure_trigger(const openral_msgs::msg::ActionChunk& chunk,
                                                        const Violation& v) {
  openral_msgs::msg::FailureTrigger trigger;
  trigger.header.stamp = this->now();
  trigger.kind = violation_kind_constant(v.kind);
  trigger.severity = openral_msgs::msg::FailureTrigger::SEVERITY_ABORT;
  trigger.rskill_id = chunk.rskill_id;
  trigger.trace_id = chunk.trace_id;

  // evidence_json — shape matches openral_core.FailureEvidence
  // discriminated-union variants exactly. Hand-built JSON; the
  // receiver (reasoner) round-trips via
  // ``TypeAdapter(FailureEvidence).validate_json(...)``.
  const bool joint_mode =
      chunk.control_mode <= static_cast<std::uint8_t>(ControlMode::kJointTrajectory);
  const auto joint_label = [&]() -> std::string {
    if (v.joint_index == 0xFFFF) {
      return "ee";
    }
    if (joint_mode && collision_joint_names_.size() == envelope_.n_dof &&
        joint_name_to_dof_.size() == envelope_.n_dof &&
        v.joint_index < collision_joint_names_.size() &&
        collision_joint_names_[v.joint_index].find_first_not_of(" \t\r\n\f\v") !=
            std::string::npos) {
      return collision_joint_names_[v.joint_index];
    }
    return "joint_" + std::to_string(v.joint_index);
  };
  std::ostringstream oss;
  switch (v.kind) {
  case ViolationKind::kForce: {
    // ForceEvidence: joint_or_ee, measured_n, limit_n (limit_n must be > 0).
    // For joint-velocity / cartesian-twist speed violations we still
    // route through ForceEvidence — the measured field carries the
    // magnitude that crossed the limit.
    const double measured = std::abs(v.offending_value);
    const double limit =
        std::abs(v.limit_value) > 0.0 ? std::abs(v.limit_value) : 1e-9;  // schema requires > 0
    oss << R"({"kind":"force","joint_or_ee":")" << json_escape(joint_label())
        << R"(","measured_n":)" << measured << R"(,"limit_n":)" << limit << "}";
    break;
  }
  case ViolationKind::kWorkspace: {
    // WorkspaceEvidence: ee_name, measured_xyz, box_min, box_max.
    // For joint-position violations there is no Cartesian xyz; we
    // synthesise a 1-D embedding (offending value on x, limit on
    // box_min.x or box_max.x) so the schema is satisfied. The reasoner
    // sees the field shape; the joint_index and field semantics are
    // carried by ``ee_name`` (e.g. ``"joint_1"``).
    const bool is_cartesian = (v.field[0] == 'w' && v.field[1] == 'o');
    // workspace_xyz field → real Cartesian violation. Other fields are joint.
    // A gripper_range violation carries the gripper's index in joint_index;
    // report the configured end-effector name, which the reasoner reads.
    const bool is_gripper = std::string_view(v.field) == "gripper_range" &&
                            v.joint_index < envelope_.gripper_ee_names.size();
    const std::string ee_name = is_cartesian ? std::string{"end_effector"}
                                : is_gripper ? envelope_.gripper_ee_names[v.joint_index]
                                             : joint_label();
    const double meas = v.offending_value;
    const double limit = v.limit_value;
    // For non-cartesian violations, embed the 1-D bound into the x axis
    // and zero the others. Cartesian violations supply the real xyz
    // semantics through joint_index ∈ {0,1,2} → x/y/z.
    double mx = 0.0;
    double my = 0.0;
    double mz = 0.0;
    double box_min_x = 0.0;
    double box_max_x = 0.0;
    if (is_cartesian) {
      const std::size_t axis = static_cast<std::size_t>(v.joint_index % 3);
      if (axis == 0) {
        mx = meas;
      } else if (axis == 1) {
        my = meas;
      } else {
        mz = meas;
      }
      // Use the offending value vs. limit as a 1-D synthetic box on x;
      // downstream consumers care about ee_name + measured_xyz.
      box_min_x = std::min(limit, meas);
      box_max_x = std::max(limit, meas);
    } else {
      mx = meas;
      box_min_x = std::min(limit, meas - 1e-9);
      box_max_x = std::max(limit, meas + 1e-9);
    }
    oss << R"({"kind":"workspace","ee_name":")" << json_escape(ee_name) << R"(","measured_xyz":[)"
        << mx << "," << my << "," << mz << R"(],"box_min":[)" << box_min_x
        << R"(,0.0,0.0],"box_max":[)" << box_max_x << R"(,0.0,0.0]})";
    break;
  }
  case ViolationKind::kPerception: {
    // PerceptionStaleEvidence: sensor_id (the stale input's topic), staleness_ms,
    // threshold_ms (schema requires > 0; every caller passes a configured limit).
    const double threshold = v.limit_value > 0.0 ? v.limit_value : 1e-9;
    oss << R"({"kind":"perception","sensor_id":")" << json_escape(v.field) << R"(","staleness_ms":)"
        << std::max(v.offending_value, 0.0) << R"(,"threshold_ms":)" << threshold << "}";
    break;
  }
  case ViolationKind::kController:
  default: {
    // ControllerEvidence: controller_name, state, detail.
    const std::string state =
        (v.sub == ControllerSubKind::kNanInAction)            ? "nan_in_action"
        : (v.sub == ControllerSubKind::kNdofMismatch)         ? "ndof_mismatch"
        : (v.sub == ControllerSubKind::kDimMismatch)          ? "dim_mismatch"
        : (v.sub == ControllerSubKind::kInvalidScale)         ? "invalid_scale"
        : (v.sub == ControllerSubKind::kGripperUnresolved)    ? "gripper_unresolved"
        : (v.sub == ControllerSubKind::kEnvelopeUnconfigured) ? "envelope_unconfigured"
                                                              : "controller_error";
    std::ostringstream detail;
    detail << "field=" << v.field;
    if (v.joint_index != 0xFFFF) {
      detail << " joint=" << joint_label();
    }
    detail << " value=" << v.offending_value << " limit=" << v.limit_value;
    oss << R"({"kind":"controller","controller_name":"openral_safety_kernel","state":")" << state
        << R"(","detail":")" << json_escape(detail.str()) << R"("})";
    break;
  }
  }
  trigger.evidence_json = oss.str();
  failure_pub_->publish(trigger);
}

TrackedObjectView SafetyKernelLifecycleNode::tracked_view(const TrackedEntry& e) const noexcept {
  TrackedObjectView v;
  v.id_hash = e.id_hash;
  v.epoch = e.epoch;
  v.live = e.live;
  v.released = e.released;
  v.target = e.target;
  v.contact = e.contact;
  v.exemptible = e.exemptible;
  v.provisional = e.provisional;
  v.cover_ok = e.cover_ok;
  v.visible_cells = e.visible_cells;
  v.confirmed_ns = e.confirmed_ns;
  v.confirmed_fresh = region_measurement_fresh(e.confirmed_ns, grasp_region_max_age_s_);
  v.support_z = e.support_z;
  v.floor_z = e.floor_z;
  v.declaration_key_hash = std::hash<std::string>{}(e.declaration_key);
  v.box = e.box;
  return v;
}

std::string
SafetyKernelLifecycleNode::configure_workspace_measurement(const std::vector<std::string>& names,
                                                           std::string& listed, const char* param) {
  // The #349 hand speed / lead MEASUREMENT (links, reaches, jaw joints, command memory), shared by
  // the in-tree rule and an ADR-0121 provider. The rule's own bounds are configured by its caller.
  workspace_links_.reset();
  workspace_link_index_.clear();
  if (names.empty()) {
    return std::string(param) + " is empty";
  }
  for (const auto& name : names) {
    const auto it = std::find(collision_link_names_.begin(), collision_link_names_.end(), name);
    const auto index = static_cast<std::size_t>(it - collision_link_names_.begin());
    if (it == collision_link_names_.end() || index >= kMaxGraspMaskLinks ||
        index >= collision_model_.n_links) {
      return std::string(param) + " names '" + name +
             "', which is not a collision link of this model";
    }
    if (!workspace_links_[index]) {
      workspace_links_.set(index);
      workspace_link_index_.push_back(static_cast<int>(index));
      listed += (listed.empty() ? "" : ",") + name;
    }
  }
  const std::size_t n_links = collision_model_.n_links;
  workspace_link_reach_.assign(n_links, 0.0);
  for (const int l : workspace_link_index_) {
    workspace_link_reach_[static_cast<std::size_t>(l)] = link_geometry_reach(collision_model_, l);
  }
  workspace_prev_plain_.assign(n_links, Transform{});
  workspace_prev_partner_.assign(n_links, Transform{});
  workspace_prev_published_.assign(n_links, Transform{});
  workspace_creep_prev_.assign(n_links, Transform{});
  workspace_meas_pose_.assign(n_links, Transform{});
  workspace_last_warn_.assign(n_links, std::chrono::steady_clock::time_point{});
  q_workspace_.assign(envelope_.n_dof, 0.0);
  q_lead_.assign(envelope_.n_dof, 0.0);
  workspace_jaw_cols_.clear();
  // Resolved against the parameter: `collision_joint_names_` is read further down.
  const auto joint_names = this->get_parameter("collision_joint_names").as_string_array();
  const auto jaw_joints = this->get_parameter("workspace_contact_jaw_joints").as_string_array();
  for (const auto& name : jaw_joints) {
    const auto it = std::find(joint_names.begin(), joint_names.end(), name);
    const auto d = static_cast<std::size_t>(it - joint_names.begin());
    if (it == joint_names.end() || d >= envelope_.n_dof) {
      return "workspace_contact_jaw_joints names '" + name +
             "', which is not a joint of this model";
    }
    workspace_jaw_cols_.push_back(static_cast<int>(d));
  }
  workspace_cmd_q_.assign(envelope_.n_dof, 0.0);
  workspace_cmd_due_ns_.assign(envelope_.n_dof, 0);
  workspace_cmd_set_.assign(envelope_.n_dof, 0);
  workspace_hold_rows_.assign(envelope_.n_dof * kWorkspaceHoldMaxRows, 0.0);
  workspace_hold_start_ns_.assign(envelope_.n_dof, 0);
  workspace_hold_horizon_.assign(envelope_.n_dof, 0);
  workspace_hold_set_.assign(envelope_.n_dof, 0);
  q_anchor_.assign(envelope_.n_dof, 0.0);
  workspace_command_holds_.assign(envelope_.n_dof, 0);
  return {};
}

void SafetyKernelLifecycleNode::load_exemption_provider() {
  voxel_grid_.provider_gate = ProviderGate{};
  provider_replaces_region_ = false;
  provider_workspace_on_ = false;
  provider_.reset();
  provider_links_.clear();
  provider_pairs_total_ = 0;
  const std::string name = this->get_parameter("exemption_provider").as_string();
  if (name.empty()) {
    provider_status_ = "none";
    return;
  }
  // Every refusal leaves the kernel exactly as with no provider (ADR-0121 §4.1), and is
  // announced: logged here, standing on /diagnostics.
  const auto refuse = [&](const std::string& why) {
    provider_.reset();
    provider_links_.clear();
    provider_replaces_region_ = false;
    provider_workspace_on_ = false;
    provider_status_ = "refused: " + why;
    RCLCPP_ERROR(this->get_logger(), "safety.exemption_provider refused name=%s: %s", name.c_str(),
                 why.c_str());
  };
  const std::string hal_mode = this->get_parameter("hal_mode").as_string();
  if (hal_mode != "sim") {
    refuse("sim only (ADR-0121), hal_mode=" + hal_mode);
    return;
  }
  const auto links = this->get_parameter("exemption_provider_links").as_string_array();
  // No hand links (a robot with no gripper joint): the provider is asked only about an operator
  // jog's pairs, whose gate never reads the mask; without the jog it would be asked nothing.
  if (links.empty() && !this->get_parameter("jog_enabled").as_bool()) {
    refuse("exemption_provider_links is empty and jog_enabled is off: nothing to ask");
    return;
  }
  std::vector<std::uint8_t> mask(collision_link_names_.size(), 0);
  for (const auto& link : links) {
    const auto it = std::find(collision_link_names_.begin(), collision_link_names_.end(), link);
    if (it == collision_link_names_.end()) {
      refuse("exemption_provider_links names an unknown link: " + link);
      return;
    }
    mask[static_cast<std::size_t>(it - collision_link_names_.begin())] = 1;
  }
  if (!workspace_contact_enabled_) {
    // The provider's rules read the kernel's own hand speed / lead measurement (ADR-0121: the
    // measurement stays open). Configured on the provider's mask when a control period is given;
    // without one the queries quote the hand as unknown (+inf).
    const double period = this->get_parameter("workspace_contact_control_period_s").as_double();
    if (period != 0.0 && !links.empty()) {
      if (!std::isfinite(period) || period < 0.0) {
        refuse("workspace_contact_control_period_s must be finite and > 0 (or 0 = no hand "
               "measurement), got " +
               std::to_string(period));
        return;
      }
      workspace_control_period_s_ = period;
      std::string listed;
      const std::string why =
          configure_workspace_measurement(links, listed, "exemption_provider_links");
      if (!why.empty()) {
        refuse(why);
        return;
      }
      clear_workspace_commands(ResetReason::kConfigure);
    }
  }
  if (!std::isfinite(release_clear_m_) || release_clear_m_ <= 0.0 || release_clear_m_ > 0.1 ||
      !std::isfinite(release_timeout_s_) || release_timeout_s_ <= 0.0 ||
      release_timeout_s_ > 10.0) {
    // A provider-decided release is frozen and closed by the kernel's own window bounds.
    refuse("tracked_release_clear_m must be in (0, 0.1] and tracked_release_timeout_s in (0, 10]");
    return;
  }
  if (static_points_.empty()) {
    // The declared static colliders, for the provider's view (`CandidateView::static_cells`).
    const std::string points_file = this->get_parameter("static_points_file").as_string();
    if (!points_file.empty()) {
      std::string error;
      if (!load_static_points(points_file, static_points_, error)) {
        refuse("static_points_file: " + error);
        return;
      }
    }
  }
  if (!static_points_.empty() && static_cells_.size() != world_voxel_max_cells_) {
    static_cells_.assign(world_voxel_max_cells_, 0);
  }
  try {
    if (provider_loader_ == nullptr) {
      provider_loader_ = std::make_unique<pluginlib::ClassLoader<ExemptionProvider>>(
          "openral_safety_kernel", "openral_safety_kernel::ExemptionProvider");
    }
    provider_ = provider_loader_->createSharedInstance(name);
  } catch (const std::exception& e) {
    refuse(std::string("load failed: ") + e.what());
    return;
  }
  if (provider_->api_version() != kExemptionProviderApiVersion) {
    refuse("api_version " + std::to_string(provider_->api_version()) +
           " != " + std::to_string(kExemptionProviderApiVersion));
    return;
  }
  bool ok = false;
  try {
    ok = provider_->initialize(collision_model_, this->get_node_parameters_interface(),
                               this->get_logger().get_child("exemption_provider"));
  } catch (const std::exception& e) {
    refuse(std::string("initialize threw: ") + e.what());
    return;
  }
  if (!ok) {
    refuse("initialize declined");
    return;
  }
  provider_links_ = std::move(mask);
  provider_link_bits_.reset();
  for (std::size_t l = 0; l < provider_links_.size() && l < kMaxGraspMaskLinks; ++l) {
    provider_link_bits_[l] = provider_links_[l] != 0;
  }
  // The hands for the provider's DeclarationView: the open ADR-0115 allowlist plus the extra
  // fixed jaws (`build_grasp_hands`).
  provider_hands_ = TrackedGraspTable{};
  provider_hands_valid_ =
      grasp_allowance_enabled_ &&
      build_grasp_hands(collision_model_, grasp_allowlist_, provider_hands_, grasp_extra_links_);
  provider_meas_scratch_.link_world.assign(collision_model_.n_links, Transform{});
  provider_attachments_.assign(attached_max_objects_, AttachmentView{});
  provider_q_fk_.assign(q_fk_.size(), 0.0);
  provider_replaces_region_ = provider_->replaces_grasp_region();
  if (!workspace_contact_enabled_) {
    // API v5: the kernel's own #349 rule on the provider's bounds, its verdict quoted in every
    // pair query (`workspace_exempt`), and the kernel's own brake (validated here, refused
    // otherwise).
    const WorkspaceContactConfig ws = provider_->workspace_contact_config();
    if (ws.brake_enabled && !ws.enabled) {
      refuse("workspace_contact_config: the brake requires the workspace-contact rule");
      return;
    }
    if (ws.enabled) {
      if (!std::isfinite(ws.max_speed_mps) || ws.max_speed_mps <= 0.0 ||
          !std::isfinite(ws.max_lead_m) || ws.max_lead_m <= 0.0 ||
          ws.max_lead_m > kMaxWorkspaceContactLeadM) {
        refuse("workspace_contact_config needs a finite max_speed_mps > 0 and max_lead_m in (0, " +
               std::to_string(kMaxWorkspaceContactLeadM) + "]");
        return;
      }
      const bool measured = !workspace_link_index_.empty() && workspace_control_period_s_ > 0.0;
      if (ws.brake_enabled && !measured) {
        refuse("workspace_contact_config: the brake needs the hand measurement "
               "(workspace_contact_control_period_s)");
        return;
      }
      if (!measured) {
        // Unmeasured, the hand speed stays +inf and `workspace_exempt` is false for every pair:
        // a rule that can never fire must not load as if it could.
        refuse("workspace_contact_config: the workspace-contact rule needs the hand measurement "
               "(workspace_contact_control_period_s and workspace links)");
        return;
      }
      provider_workspace_on_ = true;
      workspace_max_speed_mps_ = ws.max_speed_mps;
      workspace_max_lead_m_ = ws.max_lead_m;
      if (ws.brake_enabled) {
        workspace_brake_enabled_ = true;
        workspace_hold_max_consecutive_ = ws.hold_max_consecutive;
        workspace_brakes_ = 0;
      }
    }
  }
  provider_status_ = std::string("loaded: ") + provider_->name();
  RCLCPP_WARN(this->get_logger(),
              "safety.exemption_provider loaded name=%s provider=%s links=%zu "
              "replaces_grasp_region=%d (ADR-0121, sim only)",
              name.c_str(), provider_->name(), links.size(), provider_replaces_region_ ? 1 : 0);
}

bool SafetyKernelLifecycleNode::load_collision_model(std::string& error) {
  // Reset to the disabled state so a re-configure can never leak a stale model.
  collision_model_ = CollisionModel{};
  collision_link_names_.clear();
  collision_scratch_.link_world.clear();
  binding_scratch_.link_world.clear();
  collision_required_dof_ = 0;
  self_collision_enabled_ = this->get_parameter("self_collision_enabled").as_bool();
  if (!collision_scalars_usable(*this, error)) {
    return false;
  }

  // Voxel (dense occupancy grid) config. Pre-size the occupancy buffer once so
  // the subscription callback never reallocates and the view pointer is stable.
  world_voxel_enabled_ = this->get_parameter("world_voxel_enabled").as_bool();
  world_voxel_margin_m_ = this->get_parameter("world_voxel_margin_m").as_double();
  const double deadline_ms = this->get_parameter("world_voxel_deadline_ms").as_double();
  const double data_age_budget_ms =
      this->get_parameter("world_voxel_data_age_budget_ms").as_double();
  world_voxel_deadline_s_ = deadline_ms / 1000.0;
  world_voxel_data_age_budget_s_ = data_age_budget_ms / 1000.0;
  // Hard caps, mirroring DeployRuntime (hazard log Entries 033/034). Refused,
  // never clamped: a cap exceeded here means a launch path bypassed the
  // schema, and the operator must see it rather than run on a guess.
  if (world_voxel_enabled_) {
    if (!(deadline_ms > 0.0 && deadline_ms <= kMaxWorldVoxelDeadlineMs)) {
      error = "world_voxel_deadline_ms=" + std::to_string(deadline_ms) + " is outside (0, " +
              std::to_string(kMaxWorldVoxelDeadlineMs) +
              "]: the kernel would check chunks against a voxel grid that old";
      return false;
    }
    if (!(data_age_budget_ms > 0.0 && data_age_budget_ms <= kMaxWorldVoxelDataAgeBudgetMs)) {
      error = "world_voxel_data_age_budget_ms=" + std::to_string(data_age_budget_ms) +
              " is outside (0, " + std::to_string(kMaxWorldVoxelDataAgeBudgetMs) +
              "]: the kernel would certify chunks against a world that old (0 no longer "
              "disables the check)";
      return false;
    }
  }
  voxel_source_known_ = false;
  world_voxel_max_cells_ =
      static_cast<std::size_t>(this->get_parameter("world_voxel_max_cells").as_int());
  voxel_received_ = false;
  voxel_overflow_ = false;
  voxel_grid_ = VoxelGrid{};
  voxel_occupancy_.assign(world_voxel_max_cells_, 0);
  voxel_grid_.occupancy = voxel_occupancy_.data();

  // Peer grid (ADR-0137). Refused, never clamped, like the world grid's caps.
  peer_voxel_enabled_ = this->get_parameter("peer_voxel_enabled").as_bool();
  const double peer_deadline_ms = this->get_parameter("peer_voxel_deadline_ms").as_double();
  const double peer_budget_ms = this->get_parameter("peer_voxel_data_age_budget_ms").as_double();
  peer_voxel_deadline_s_ = peer_deadline_ms / 1000.0;
  peer_voxel_data_age_budget_s_ = peer_budget_ms / 1000.0;
  if (peer_voxel_enabled_) {
    if (!world_voxel_enabled_) {
      error = "peer_voxel_enabled needs world_voxel_enabled: the peer grid shares the world "
              "grid's frame and cell cap";
      return false;
    }
    if (!(peer_deadline_ms > 0.0 && peer_deadline_ms <= kMaxWorldVoxelDeadlineMs)) {
      error = "peer_voxel_deadline_ms=" + std::to_string(peer_deadline_ms) + " is outside (0, " +
              std::to_string(kMaxWorldVoxelDeadlineMs) + "]";
      return false;
    }
    if (!(peer_budget_ms > 0.0 && peer_budget_ms <= kMaxWorldVoxelDataAgeBudgetMs)) {
      error = "peer_voxel_data_age_budget_ms=" + std::to_string(peer_budget_ms) +
              " is outside (0, " + std::to_string(kMaxWorldVoxelDataAgeBudgetMs) + "]";
      return false;
    }
  }
  peer_received_ = false;
  peer_overflow_ = false;
  peer_source_known_ = false;
  peer_frame_id_.clear();
  peer_grid_ = VoxelGrid{};
  peer_occupancy_.assign(peer_voxel_enabled_ ? world_voxel_max_cells_ : 0, 0);
  peer_grid_.occupancy = peer_occupancy_.data();
  // `peer_unchecked_links_` is filled once the model's base dofs are known (configure).

  // Attached-payload config (ADR-0092). Pre-size the fixed-capacity attached
  // model + label buffer once so the world-state callback fills in place and the
  // hot path never allocates.
  attached_collision_enabled_ = this->get_parameter("attached_collision_enabled").as_bool();
  attached_collision_margin_m_ = this->get_parameter("attached_collision_margin_m").as_double();
  {
    const std::int64_t advisory_cap =
        this->get_parameter("place_advisory_max_consecutive").as_int();
    // A negative cap is a misconfiguration, and the safe reading of one is "no
    // advisory band" rather than "an unbounded one".
    place_advisory_max_consecutive_ =
        advisory_cap > 0 ? static_cast<std::uint64_t>(advisory_cap) : 0U;
  }
  advisory_refusals_ = 0;
  payload_world_refuses_ = this->get_parameter("payload_world_contact_refuses").as_bool();
  payload_world_refusals_ = 0;
  {
    // A negative band is a misconfiguration, and the safe reading is "no
    // band".
    const double proximity = this->get_parameter("collision_scale_proximity_m").as_double();
    collision_scale_proximity_m_ = proximity > 0.0 ? proximity : 0.0;
    const double k = this->get_parameter("collision_scale_k").as_double();
    collision_scale_k_ = k > 0.0 ? k : 0.0;
    // The floor must be strictly positive and at most 1. Zero is not a "very
    // slow" setting — it is a full stop that emits no E-stop, no
    // FailureTrigger and no latched status, while /openral/safety_status still
    // reports "chunk accepted". Above 1 would SPEED THE ROBOT UP. Either is a
    // misconfiguration of a safety surface, so neither is quietly clamped into
    // range: the band is refused outright and the kernel says why, leaving
    // today's behaviour rather than an invented one.
    collision_scale_min_ = this->get_parameter("collision_scale_min").as_double();
    if (collision_scale_proximity_m_ > 0.0 &&
        !(collision_scale_min_ > 0.0 && collision_scale_min_ <= 1.0)) {
      RCLCPP_ERROR(this->get_logger(),
                   "collision_scale_min=%g is outside (0, 1] — graded velocity scaling is "
                   "DISABLED. A floor of 0 is a stop that reports itself as an accepted "
                   "chunk; above 1 would speed the robot up.",
                   collision_scale_min_);
      collision_scale_proximity_m_ = 0.0;
      collision_scale_min_ = 1.0;
    }
    if (collision_scale_proximity_m_ > 0.0) {
      RCLCPP_INFO(this->get_logger(),
                  "safety.collision_scaling armed: band=%g m k=%g floor=%g (scale at margin=%g)",
                  collision_scale_proximity_m_, collision_scale_k_, collision_scale_min_,
                  velocity_scale_for(0.0));
    }
  }
  attached_collision_deadline_s_ =
      this->get_parameter("attached_collision_deadline_ms").as_double() / 1000.0;
  attached_max_objects_ =
      static_cast<std::size_t>(this->get_parameter("attached_max_objects").as_int());
  attached_max_primitives_ =
      static_cast<std::size_t>(this->get_parameter("attached_max_primitives").as_int());
  attached_max_touch_links_ =
      static_cast<std::size_t>(this->get_parameter("attached_max_touch_links").as_int());
  attached_received_ = false;
  attached_overflow_ = false;
  attached_revision_ = 0;
  attached_set_identity_ = 0;
  attached_object_identity_n_ = 0;
  attached_contact_snapshot_mask_ = 0;
  attached_contact_active_ = false;
  support_witness_live_ = 0;
  support_witness_keys_.assign(std::min<std::size_t>(attached_max_objects_, 8),
                               SupportWitnessKey{});
  support_witness_keys_next_.assign(support_witness_keys_.size(), SupportWitnessKey{});
  support_witness_max_patch_radius_m_ =
      this->get_parameter("support_witness_max_patch_radius_m").as_double();
  support_witness_max_penetration_m_ =
      this->get_parameter("support_witness_max_penetration_m").as_double();
  attached_contact_mask_.assign(world_voxel_max_cells_, 0);
  attached_contact_distance_.assign(attached_max_objects_ * world_voxel_max_cells_,
                                    std::numeric_limits<double>::infinity());
  attached_contact_temp_block_.assign(world_voxel_max_cells_,
                                      std::numeric_limits<double>::infinity());
  voxel_grid_.attached_contact_mask = attached_contact_mask_.data();
  voxel_grid_.attached_contact_distance = attached_contact_distance_.data();
  voxel_grid_.attached_contact_stride = world_voxel_max_cells_;
  voxel_grid_.attached_contact_tolerance =
      this->get_parameter("attached_contact_tolerance_m").as_double();
  voxel_grid_.support_witness_live = 0;
  voxel_grid_.place_region = PlaceApproachRegion{};
  place_region_ = PlaceApproachRegion{};
  voxel_grid_.grasp_region = GraspTargetRegion{};
  grasp_region_ = GraspTargetRegion{};
  grasp_declaration_stamp_ns_ = 0;
  grasp_declaration_timeout_s_ = 0.0;
  grasp_declaration_target_.clear();
  grasp_retired_.clear();
  grasp_retired_overflow_logged_ = false;
  tracked_retired_.clear();
  tracked_n_ = 0;
  cover_pass_n_ = 0;
  tracked_have_revision_ = false;
  tracked_revision_ = 0;
  tracked_refusal_reason_.clear();
  tracked_set_frame_.clear();
  tracked_cover_dirty_ = true;
  tracked_decl_active_ = false;
  tracked_decl_key_.clear();
  static_cells_marked_ = 0;
  static_cells_for_ = VoxelGrid{};
  static_cells_for_valid_ = false;
  static_cells_lattice_ok_ = false;
  bound_.fill(BoundPayload{});
  grasp_latched_tracked_ = false;
  grasp_latched_epoch_ = 0;
  grasp_wrong_claim_ = false;
  grasp_region_refusal_reason_.clear();
  grasp_region_refusal_target_.clear();
  grasp_latched_region_ = GraspTargetRegion{};
  grasp_latched_target_.clear();
  grasp_latched_stamp_ns_ = 0;
  grasp_latched_ = false;
  grasp_latched_moved_warned_ = false;
  workspace_region_ = WorkspaceContactRegion{};
  voxel_grid_.workspace_region = WorkspaceContactRegion{};
  workspace_target_.clear();
  workspace_refusal_reason_.clear();
  workspace_pairs_total_ = 0;
  place_declaration_stamp_ns_ = 0;
  place_declaration_timeout_s_ = 0.0;
  place_declaration_target_.clear();
  voxel_frame_id_.clear();
  attached_model_ = AttachedModel{};
  attached_model_.objects.assign(attached_max_objects_, AttachedObject{});
  attached_model_.primitives.assign(attached_max_primitives_, AttachedPrimitive{});
  attached_model_.touch_links.assign(attached_max_touch_links_, 0);
  // Stage-2 store for carried payloads (#266). Pre-sized to the worst case —
  // every primitive refined, each with a full-budget hull — so the ingest path
  // fills it in place and the hot path never allocates, the same contract the
  // fixed link hulls are under. 16 primitives x 320 vertices x 24 B is ~123 kB.
  attached_model_.hulls.assign(attached_max_primitives_, LinkHull{});
  attached_model_.hull_vertices.assign(
      attached_max_primitives_ * static_cast<std::size_t>(kMaxTightHullVertices), Vec3{});
  attached_labels_.assign(attached_max_objects_, std::string{});
  attached_evidence_kinds_.assign(attached_max_objects_, std::string{});
  attached_evidence_refs_.assign(attached_max_objects_, std::string{});
  attached_binding_.assign(attached_max_objects_, AttachedBinding{});
  bound_slot_.assign(attached_max_objects_, -1);
  attached_ingest_scratch_.clear();
  attached_ingest_scratch_.reserve(attached_max_objects_);
  // Sized once, here, and never resized again: `place_region_.geometry` is a
  // view into this buffer and the hot path reads it (ADR-0098).
  place_geometry_.assign(kMaxPlaceTargetPrimitives, AttachedPrimitive{});
  place_geometry_scratch_.clear();
  place_geometry_scratch_.reserve(kMaxPlaceTargetPrimitives);

  // The robot collision model is needed for any geometric check; skip loading
  // only when all of them are disabled.
  if (!self_collision_enabled_ && !world_voxel_enabled_ && !attached_collision_enabled_) {
    return true;
  }

  self_collision_margin_m_ = this->get_parameter("self_collision_margin_m").as_double();
  // A NaN margin reads every `d <= margin` false: the self check would never trip.
  if (!std::isfinite(self_collision_margin_m_)) {
    error = "self_collision_margin_m must be finite";
    return false;
  }
  const auto n_links = static_cast<std::size_t>(this->get_parameter("collision_n_links").as_int());
  if (n_links == 0) {
    error = "self_collision_enabled but collision_n_links == 0";
    return false;
  }

  const auto parent = this->get_parameter("collision_parent").as_integer_array();
  const auto kind = this->get_parameter("collision_joint_kind").as_integer_array();
  const auto dof = this->get_parameter("collision_dof_index").as_integer_array();
  const auto origin = this->get_parameter("collision_origin_xyzrpy").as_double_array();
  const auto axis = this->get_parameter("collision_axis").as_double_array();
  const auto cap_link = this->get_parameter("collision_capsule_link").as_integer_array();
  const auto cap_r = this->get_parameter("collision_capsule_radius").as_double_array();
  const auto cap_h = this->get_parameter("collision_capsule_half_length").as_double_array();
  const auto cap_o = this->get_parameter("collision_capsule_origin_xyzrpy").as_double_array();
  const auto box_link = this->get_parameter("collision_box_link").as_integer_array();
  const auto box_he = this->get_parameter("collision_box_half_extents").as_double_array();
  const auto box_o = this->get_parameter("collision_box_origin_xyzrpy").as_double_array();
  const auto box_hull = this->get_parameter("collision_box_hull").as_integer_array();
  const auto hull_lo = this->get_parameter("collision_hull_dop_lo").as_double_array();
  const auto hull_hi = this->get_parameter("collision_hull_dop_hi").as_double_array();
  const auto hull_first = this->get_parameter("collision_hull_vertex_first").as_integer_array();
  const auto hull_count = this->get_parameter("collision_hull_vertex_count").as_integer_array();
  const auto hull_verts = this->get_parameter("collision_hull_vertices").as_double_array();
  const auto pairs = this->get_parameter("collision_allowed_pairs").as_integer_array();
  const auto names = this->get_parameter("collision_link_names").as_string_array();
  const auto mimic_mult = this->get_parameter("collision_mimic_multiplier").as_double_array();
  const auto mimic_off = this->get_parameter("collision_mimic_offset").as_double_array();
  const auto curve_first = this->get_parameter("collision_curve_point_first").as_integer_array();
  const auto curve_count = this->get_parameter("collision_curve_point_count").as_integer_array();
  const auto curve_pts = this->get_parameter("collision_curve_points").as_double_array();

  // Per-link arrays are sized to n_links; capsule/box arrays are sized to the
  // (independent) primitive count — a link may carry zero, one, or several.
  const std::size_t n_caps = cap_r.size();
  const std::size_t n_boxes = box_link.size();
  if (parent.size() != n_links || kind.size() != n_links || dof.size() != n_links ||
      origin.size() != 6 * n_links || axis.size() != 3 * n_links || names.size() != n_links ||
      cap_link.size() != n_caps || cap_h.size() != n_caps || cap_o.size() != 6 * n_caps ||
      box_he.size() != 3 * n_boxes || box_o.size() != 6 * n_boxes || pairs.size() % 2 != 0) {
    error = "collision_* array shapes disagree with collision_n_links / primitive count";
    return false;
  }
  // A non-finite pose or size makes every distance NaN, and `NaN <= margin` is never a contact.
  // The hull arrays are proved against their box by `validate_tight_geometry` below.
  const auto all_finite = [](const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
  };
  const auto all_sizes = [](const std::vector<double>& v) {
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x) && x >= 0.0; });
  };
  if (!all_finite(origin) || !all_finite(axis) || !all_finite(cap_o) || !all_finite(box_o) ||
      !all_sizes(cap_r) || !all_sizes(cap_h) || !all_sizes(box_he)) {
    error = "collision_* origins and axes must be finite, primitive sizes finite and >= 0";
    return false;
  }
  // Tight geometry is all-or-nothing per model: either no box declares any, or
  // `collision_box_hull` names one entry per box. A partially-shaped set is a
  // producer bug, and refusing it keeps the shipped narrow phase everywhere
  // rather than half-applying a tightening nobody checked.
  const std::size_t n_hulls = hull_count.size();
  if (!box_hull.empty()) {
    if (box_hull.size() != n_boxes || hull_first.size() != n_hulls ||
        hull_lo.size() != static_cast<std::size_t>(kDopAxes) * n_hulls ||
        hull_hi.size() != static_cast<std::size_t>(kDopAxes) * n_hulls ||
        hull_verts.size() % 3 != 0) {
      error = "collision_hull_* array shapes disagree with the box / hull count";
      return false;
    }
  } else if (n_hulls != 0 || !hull_lo.empty() || !hull_hi.empty() || !hull_verts.empty()) {
    error = "collision_hull_* supplied without collision_box_hull";
    return false;
  }
  // Mimic relation: all-or-nothing per model, one entry per link.
  if (mimic_mult.size() != mimic_off.size() ||
      (!mimic_mult.empty() && mimic_mult.size() != n_links)) {
    error = "collision_mimic_* array shapes disagree with collision_n_links";
    return false;
  }

  // Curves: all-or-nothing per model, one (first, count) per link.
  if (curve_first.size() != curve_count.size() ||
      (!curve_first.empty() && curve_first.size() != n_links) || curve_pts.size() % 2 != 0 ||
      (curve_first.empty() && !curve_pts.empty())) {
    error = "collision_curve_* array shapes disagree with collision_n_links";
    return false;
  }

  // Range before the narrowing copy below, so the re-check sees the values FK uses.
  for (std::size_t i = 0; i < curve_first.size(); ++i) {
    if (curve_first[i] < -1 || curve_first[i] > std::numeric_limits<int>::max() ||
        curve_count[i] < 0 || curve_count[i] > std::numeric_limits<int>::max()) {
      error = "collision_curve_point_first / _count out of range";
      return false;
    }
  }

  CollisionModel m;
  m.n_links = n_links;
  m.parent.resize(n_links);
  m.joint_kind.resize(n_links);
  m.dof_index.resize(n_links);
  m.origin.resize(n_links);
  m.axis.resize(n_links);
  m.mimic_multiplier.assign(mimic_mult.begin(), mimic_mult.end());
  m.mimic_offset.assign(mimic_off.begin(), mimic_off.end());
  m.curve_point_first.assign(curve_first.begin(), curve_first.end());
  m.curve_point_count.assign(curve_count.begin(), curve_count.end());
  m.curve_points.assign(curve_pts.begin(), curve_pts.end());
  for (std::size_t i = 0; i < m.curve_point_first.size(); ++i) {
    // A curve is a gripper calibration the producer sorted and checked
    // (`check_urdf_curve`); the kernel re-checks rather than trusting it.
    const int first = m.curve_point_first[i];
    const int count = m.curve_point_count[i];
    if (first < 0) {
      if (count != 0) {
        error = "collision_curve_point_count is non-zero on a link without a curve";
        return false;
      }
      continue;
    }
    if (count < 2 || 2 * (static_cast<std::size_t>(first) + static_cast<std::size_t>(count)) >
                         m.curve_points.size()) {
      error = "a collision curve needs at least 2 points inside collision_curve_points";
      return false;
    }
    if (dof[i] < 0 || kind[i] == 0) {
      error = "a collision curve sits on a link no joint column moves";
      return false;
    }
    const double* p = m.curve_points.data() + 2 * static_cast<std::size_t>(first);
    bool rising = true;
    bool falling = true;
    for (int k = 0; k < count; ++k) {
      if (!std::isfinite(p[2 * k]) || !std::isfinite(p[2 * k + 1]) ||
          (k > 0 && !(p[2 * k] > p[2 * k - 2]))) {
        error = "a collision curve must be finite with strictly increasing values";
        return false;
      }
      if (k > 0) {
        rising = rising && p[2 * k + 1] > p[2 * k - 1];
        falling = falling && p[2 * k + 1] < p[2 * k - 1];
      }
    }
    if (!rising && !falling) {
      error = "a collision curve must be strictly monotonic in urdf value";
      return false;
    }
  }
  for (std::size_t i = 0; i < n_links; ++i) {
    // FK walks the links in order, so a parent must come before its child.
    if (parent[i] < -1 || parent[i] >= static_cast<std::int64_t>(i)) {
      error = "collision_parent[" + std::to_string(i) + "]=" + std::to_string(parent[i]) +
              " must be -1 or an earlier link";
      return false;
    }
    // A column past `n_dof` is in no row this kernel accepts. The geometric check runs only on
    // rows that carry every column the model reads, so it would never run at all.
    if (dof[i] >= static_cast<std::int64_t>(envelope_.n_dof)) {
      error = "collision_dof_index[" + std::to_string(i) + "]=" + std::to_string(dof[i]) +
              " is past n_dof=" + std::to_string(envelope_.n_dof) +
              ": no commanded row could be checked for collisions";
      return false;
    }
    m.parent[i] = static_cast<int>(parent[i]);
    if (kind[i] < 0 || kind[i] > static_cast<std::int64_t>(JointKind::kMimicPrismatic)) {
      error = "collision_joint_kind carries an unknown joint code";
      return false;
    }
    m.joint_kind[i] = static_cast<JointKind>(static_cast<std::uint8_t>(kind[i]));
    m.dof_index[i] = static_cast<int>(dof[i]);
    if (is_mimic(m.joint_kind[i])) {
      // A mimic link reads another joint's column: it needs that column, a
      // finite relation and a non-zero multiplier (zero is a fixed link
      // wearing a moving kind), all of which the manifest schema also
      // refuses — the kernel does not trust the producer for it.
      if (m.dof_index[i] < 0 || m.mimic_multiplier.empty() ||
          !std::isfinite(m.mimic_multiplier[i]) || !std::isfinite(m.mimic_offset[i]) ||
          m.mimic_multiplier[i] == 0.0) {
        error = "a mimic link (collision_joint_kind 3/4) needs a dof column and a finite, "
                "non-zero collision_mimic_multiplier / finite collision_mimic_offset";
        return false;
      }
    }
    m.origin[i] = transform_from_xyz_rpy(origin[6 * i + 0], origin[6 * i + 1], origin[6 * i + 2],
                                         origin[6 * i + 3], origin[6 * i + 4], origin[6 * i + 5]);
    m.axis[i] = Vec3{axis[3 * i + 0], axis[3 * i + 1], axis[3 * i + 2]};
    if (m.dof_index[i] >= 0) {
      const std::size_t needed = static_cast<std::size_t>(m.dof_index[i]) + 1;
      if (needed > collision_required_dof_) {
        collision_required_dof_ = needed;
      }
    }
  }
  m.capsule_link.resize(n_caps);
  m.capsules.resize(n_caps);
  for (std::size_t c = 0; c < n_caps; ++c) {
    const int link = static_cast<int>(cap_link[c]);
    if (link < 0 || static_cast<std::size_t>(link) >= n_links) {
      error = "collision_capsule_link out of range";
      return false;
    }
    m.capsule_link[c] = link;
    m.capsules[c].radius = cap_r[c];
    m.capsules[c].half_length = cap_h[c];
    m.capsules[c].origin =
        transform_from_xyz_rpy(cap_o[6 * c + 0], cap_o[6 * c + 1], cap_o[6 * c + 2],
                               cap_o[6 * c + 3], cap_o[6 * c + 4], cap_o[6 * c + 5]);
  }
  m.box_link.resize(n_boxes);
  m.boxes.resize(n_boxes);
  for (std::size_t b = 0; b < n_boxes; ++b) {
    const int link = static_cast<int>(box_link[b]);
    if (link < 0 || static_cast<std::size_t>(link) >= n_links) {
      error = "collision_box_link out of range";
      return false;
    }
    m.box_link[b] = link;
    m.boxes[b].half_extents = Vec3{box_he[3 * b + 0], box_he[3 * b + 1], box_he[3 * b + 2]};
    m.boxes[b].origin =
        transform_from_xyz_rpy(box_o[6 * b + 0], box_o[6 * b + 1], box_o[6 * b + 2],
                               box_o[6 * b + 3], box_o[6 * b + 4], box_o[6 * b + 5]);
  }
  if (!box_hull.empty()) {
    m.hulls.resize(n_hulls);
    for (std::size_t h = 0; h < n_hulls; ++h) {
      m.hulls[h].vertex_first = static_cast<int>(hull_first[h]);
      m.hulls[h].vertex_count = static_cast<int>(hull_count[h]);
      for (int i = 0; i < kDopAxes; ++i) {
        m.hulls[h].dop_lo[i] = hull_lo[h * kDopAxes + static_cast<std::size_t>(i)];
        m.hulls[h].dop_hi[i] = hull_hi[h * kDopAxes + static_cast<std::size_t>(i)];
      }
    }
    m.hull_vertices.resize(hull_verts.size() / 3);
    for (std::size_t v = 0; v < m.hull_vertices.size(); ++v) {
      m.hull_vertices[v] = Vec3{hull_verts[3 * v], hull_verts[3 * v + 1], hull_verts[3 * v + 2]};
    }
    m.box_hull.resize(n_boxes);
    for (std::size_t b = 0; b < n_boxes; ++b) {
      const std::int64_t h = box_hull[b];
      if (h < -1 || h >= static_cast<std::int64_t>(n_hulls)) {
        error = "collision_box_hull out of range";
        return false;
      }
      m.box_hull[b] = static_cast<int>(h);
    }
    // The containment proof, enforced at load and never assumed: every declared
    // representation must sit inside the OBB whose broad-phase window it will be
    // checked in. Fail-closed -- a model that cannot prove it does not configure.
    std::size_t offending = 0;
    const TightGeometryStatus status = validate_tight_geometry(m, offending);
    if (status != TightGeometryStatus::kOk) {
      error = std::string("tight collision geometry rejected for box ") +
              std::to_string(offending) + ": " + tight_geometry_status_reason(status);
      return false;
    }
  }

  for (std::size_t k = 0; k + 1 < pairs.size(); k += 2) {
    m.allowed_pairs.emplace_back(static_cast<int>(pairs[k]), static_cast<int>(pairs[k + 1]));
  }

  collision_model_ = std::move(m);
  collision_link_names_.assign(names.begin(), names.end());
  collision_scratch_.link_world.resize(n_links);
  binding_scratch_.link_world.resize(n_links);
  return true;
}

double SafetyKernelLifecycleNode::velocity_scale_for(double slack_m) const noexcept {
  if (collision_scale_proximity_m_ <= 0.0 || !std::isfinite(slack_m) ||
      slack_m >= collision_scale_proximity_m_) {
    return 1.0;
  }
  // `slack_m` is clearance ABOVE the pair's own gate margin, so it is >= 0 for
  // anything that did not trip. exp() is 1.0 at the top of the band and decays
  // toward the margin; the floor bounds it away from an unlogged stop.
  const double raw = std::exp(collision_scale_k_ * (slack_m - collision_scale_proximity_m_));
  return std::clamp(raw, collision_scale_min_, 1.0);
}

void SafetyKernelLifecycleNode::publish_collision_failure(
    const openral_msgs::msg::ActionChunk& chunk, const char* collision_kind,
    const std::string& link_a, const std::string& link_b, int horizon_step, const CollisionHit& hit,
    const std::vector<double>& joint_positions) {
  openral_msgs::msg::FailureTrigger trigger;
  trigger.header.stamp = this->now();
  trigger.kind = openral_msgs::msg::FailureTrigger::KIND_COLLISION;
  trigger.severity = openral_msgs::msg::FailureTrigger::SEVERITY_ABORT;
  trigger.rskill_id = chunk.rskill_id;
  trigger.trace_id = chunk.trace_id;

  // Shape matches openral_core.CollisionEvidence (kind="collision").
  // `max_digits10` is load-bearing, not tidiness: the default 6 significant
  // digits round a joint angle to ~1e-6 rad, which at a metre of reach is
  // millimetres of end-effector error — the same order as the distances this
  // evidence exists to adjudicate. Every number here must round-trip exactly.
  //
  // JSON has no token for a non-finite number, and `min_distance_m` is required: a stop that
  // measured no distance (the contact-force gate's +infinity, no geometric pair) writes the
  // not-evaluated sentinel `fold_pair` (collision.cpp) already uses for an unevaluable pair.
  const double min_distance =
      std::isfinite(hit.min_distance) ? hit.min_distance : std::numeric_limits<double>::lowest();
  std::ostringstream oss;
  oss << std::setprecision(std::numeric_limits<double>::max_digits10);
  oss << R"({"kind":"collision","collision_kind":")" << json_escape(collision_kind)
      << R"(","link_a":")" << json_escape(link_a) << R"(","link_b_or_object":")"
      << json_escape(link_b) << R"(","horizon_step":)" << horizon_step << R"(,"min_distance_m":)"
      << min_distance << R"(,"joint_positions_rad":[)";
  for (std::size_t i = 0; i < joint_positions.size(); ++i) {
    if (i != 0) {
      oss << ',';
    }
    oss << joint_positions[i];
  }
  oss << ']';
  constexpr std::size_t kEvidenceStringMax = 256;
  const bool joint_names_usable =
      collision_joint_names_.size() == joint_positions.size() &&
      std::all_of(
          collision_joint_names_.begin(), collision_joint_names_.end(),
          [](const auto& name) { return !name.empty() && name.size() <= kEvidenceStringMax; });
  if (joint_names_usable) {
    oss << R"(,"joint_names":[)";
    for (std::size_t i = 0; i < collision_joint_names_.size(); ++i) {
      if (i != 0) {
        oss << ',';
      }
      oss << '"' << json_escape(collision_joint_names_[i]) << '"';
    }
    oss << ']';
  }
  if (std::isfinite(hit.sweep_min_distance)) {
    oss << R"(,"sweep_min_distance_m":)" << hit.sweep_min_distance;
  }
  if (const char* reason = workspace_denial_reason(hit.workspace_denied); reason != nullptr) {
    oss << R"(,"workspace_denial_reason":")" << reason << '"';
  }
  oss << R"(,"workspace_contact_active":)"
      << (voxel_grid_.workspace_region.valid ? "true" : "false");
  // The declaration itself, whoever applies it: with an exemption provider the in-tree rule
  // above is off (ADR-0121), so `workspace_contact_active` read false on every provider stop,
  // a live workspace and a lapsed one alike.
  oss << R"(,"workspace_declaration_live":)" << (workspace_live() ? "true" : "false");
  const char* grasp_source = grasp_exemption_source();
  const bool grasp_active = std::strcmp(grasp_source, "none") != 0;
  oss << R"(,"grasp_exemption_active":)" << (grasp_active ? "true" : "false")
      << R"(,"grasp_exemption_source":")" << grasp_source << '"';
  if (std::strcmp(grasp_source, "provider") == 0) {
    oss << R"(,"grasp_exemption_provider":")" << json_escape(provider_->name()) << '"';
  }
  oss << R"(,"depth_is_box_bound":)" << (hit.depth_is_box_bound ? "true" : "false");
  // The ADR-0097 place-approach allowance, as the safety.collision log line discloses it.
  oss << R"(,"place_allowance_active":)" << (hit.place_allowance_active ? "true" : "false");
  if (hit.place_allowance_active && !place_declaration_target_.empty() &&
      place_declaration_target_.size() <= kEvidenceStringMax) {
    oss << R"(,"place_target":")" << json_escape(place_declaration_target_) << '"';
  }
  // Expose accepted wire provenance only when the named pair contains that
  // attached object. Keep both values paired and omit malformed or overlong
  // producer text rather than truncating it into a different reference.
  for (std::size_t i = 0; i < attached_labels_.size(); ++i) {
    if (attached_labels_[i].empty()) {
      continue;
    }
    const std::string attached_name = "attached:" + attached_labels_[i];
    if (link_a != attached_name && link_b != attached_name) {
      continue;
    }
    const auto& evidence_kind = attached_evidence_kinds_[i];
    const auto& evidence_ref = attached_evidence_refs_[i];
    if (!evidence_kind.empty() && !evidence_ref.empty() &&
        evidence_kind.size() <= kEvidenceStringMax && evidence_ref.size() <= kEvidenceStringMax) {
      oss << R"(,"payload_evidence_kind":")" << json_escape(evidence_kind)
          << R"(","payload_evidence_ref":")" << json_escape(evidence_ref) << '"';
    }
    break;
  }
  // WHICH grid this index addresses (#275). The cell is named only as
  // `voxel_<n>`, an index into a grid the kernel does not republish, and the
  // published window is snapped to the source lattice -- so a base drift
  // across one cell boundary shifts the whole window and the same index names
  // a different cell downstream. A consumer matching on stamps cannot separate
  // two grids inside one `/clock` tick, which quantises every stamp in the
  // graph; the origin is exact. Disclosure only: nothing here gates, and the
  // value is the grid the check above actually ran against.
  if (link_b.rfind("voxel_", 0) == 0) {
    oss << R"(,"world_grid_origin_m":[)" << voxel_grid_.pose.t.x << ',' << voxel_grid_.pose.t.y
        << ',' << voxel_grid_.pose.t.z << ']';
    // WHERE that cell is, in base_frame. The grid's dimensions are not in the evidence,
    // so the index alone cannot be decoded: a stop read "hit voxel_467357" and gave the
    // reasoner and an operator no place to look.
    const long long sx = voxel_grid_.sx;
    const long long sxy = sx * voxel_grid_.sy;
    const char* digits = link_b.c_str() + 6;
    char* end = nullptr;
    const long long idx = std::strtoll(digits, &end, 10);
    if (end != digits && *end == '\0' && idx >= 0 && idx < sxy * voxel_grid_.sz) {
      const Vec3 c = voxel_center(voxel_grid_, static_cast<int>(idx % sx),
                                  static_cast<int>((idx % sxy) / sx), static_cast<int>(idx / sxy));
      oss << R"(,"world_cell_center_m":[)" << c.x << ',' << c.y << ',' << c.z << ']';
    }
  }
  oss << '}';
  trigger.evidence_json = oss.str();
  failure_pub_->publish(trigger);
}

void SafetyKernelLifecycleNode::on_world_voxels(
    const openral_msgs::msg::OccupancyVoxels::SharedPtr msg) {
  if (msg == nullptr) {
    return;
  }
  tracked_cover_dirty_ = true;  // #418: the cover check runs once per grid
  ++voxel_grid_seq_;            // ADR-0121: a provider caches per grid on this
  if (!occupancy_grid_usable(*msg, world_voxel_max_cells_)) {
    voxel_overflow_ = true;
    voxel_received_ = true;
    voxel_stamp_ = this->now();
    return;
  }
  voxel_overflow_ = false;
  std::copy(msg->occupancy.begin(), msg->occupancy.end(), voxel_occupancy_.begin());
  voxel_grid_.occupancy = voxel_occupancy_.data();
  voxel_grid_.pose = transform_from_translation_quat(msg->origin.x, msg->origin.y, msg->origin.z,
                                                     msg->orientation.x, msg->orientation.y,
                                                     msg->orientation.z, msg->orientation.w);
  voxel_grid_.resolution = msg->resolution;
  voxel_grid_.sx = static_cast<int>(msg->size_x);
  voxel_grid_.sy = static_cast<int>(msg->size_y);
  voxel_grid_.sz = static_cast<int>(msg->size_z);
  if (provider_ != nullptr) {
    refresh_static_cells();  // ADR-0121: once per change of the grid's lattice
  }
  // A grid that re-frames invalidates any region declared against the old frame
  // — the allowance would otherwise apply to a volume in the wrong place.
  if (msg->header.frame_id != voxel_frame_id_) {
    if (place_region_.valid) {
      RCLCPP_WARN(this->get_logger(),
                  "safety.place_region_dropped reason=grid_frame_changed grid_frame=%s",
                  msg->header.frame_id.c_str());
    }
    voxel_frame_id_ = msg->header.frame_id;
    place_region_ = PlaceApproachRegion{};
    if (grasp_identity_armed()) {
      retire_grasp_declaration("grid_frame_changed");
    }
  }
  voxel_received_ = true;
  voxel_stamp_ = this->now();
  // Zero = the producer said nothing about when its world was captured. A
  // negative stamp says nothing usable either (and rclcpp::Time throws on it):
  // unknown, which the data-age gate refuses.
  voxel_source_known_ =
      msg->source_stamp.sec > 0 || (msg->source_stamp.sec == 0 && msg->source_stamp.nanosec != 0);
  if (voxel_source_known_) {
    voxel_source_stamp_ = rclcpp::Time(msg->source_stamp, this->get_clock()->get_clock_type());
  }
}

void SafetyKernelLifecycleNode::on_peer_voxels(
    const openral_msgs::msg::OccupancyVoxels::SharedPtr msg) {
  if (msg == nullptr) {
    return;
  }
  peer_received_ = true;
  peer_stamp_ = this->now();
  // The world grid's checks: a malformed grid is refused, never read as free space.
  if (!occupancy_grid_usable(*msg, peer_occupancy_.size())) {
    peer_overflow_ = true;
    return;
  }
  peer_overflow_ = false;
  std::copy(msg->occupancy.begin(), msg->occupancy.end(), peer_occupancy_.begin());
  peer_grid_.occupancy = peer_occupancy_.data();
  peer_grid_.pose = transform_from_translation_quat(msg->origin.x, msg->origin.y, msg->origin.z,
                                                    msg->orientation.x, msg->orientation.y,
                                                    msg->orientation.z, msg->orientation.w);
  peer_grid_.resolution = msg->resolution;
  peer_grid_.sx = static_cast<int>(msg->size_x);
  peer_grid_.sy = static_cast<int>(msg->size_y);
  peer_grid_.sz = static_cast<int>(msg->size_z);
  peer_frame_id_ = msg->header.frame_id;
  peer_source_known_ =
      msg->source_stamp.sec > 0 || (msg->source_stamp.sec == 0 && msg->source_stamp.nanosec != 0);
  if (peer_source_known_) {
    peer_source_stamp_ = rclcpp::Time(msg->source_stamp, this->get_clock()->get_clock_type());
  }
}

void SafetyKernelLifecycleNode::on_world_state(
    const openral_msgs::msg::WorldStateStamped::SharedPtr msg) {
  if (msg == nullptr) {
    return;
  }
  // Issue #418 K1: the tracker's set first, so the binding check below reads
  // this snapshot's set, whatever happens to the attachments.
  ingest_tracked_objects(*msg);
  // Parse the wire attachments into the by-name ingest scratch, then validate +
  // resolve into the fixed-capacity attached model. Any malformed shape,
  // capacity overflow, or unknown attach/touch link fails closed: the model is
  // emptied and the world state is marked invalid so the next candidate action
  // is dropped until a clean message lands (never a silently-unchecked payload).
  const auto clock_type = this->get_clock()->get_clock_type();
  const bool stamp_valid = msg->attachment_stamp_ns > 0;
  const rclcpp::Time producer_stamp(stamp_valid ? msg->attachment_stamp_ns : 0, clock_type);
  const auto fail_closed = [this, producer_stamp](const char* reason) {
    const std::size_t dropped = attached_model_.n_objects;
    attached_model_.n_objects = 0;
    attached_overflow_ = true;
    attached_received_ = true;
    attached_stamp_ = producer_stamp;
    attached_contact_snapshot_mask_ = 0;
    attached_contact_active_ = false;
    support_witness_live_ = 0;
    std::fill(support_witness_keys_.begin(), support_witness_keys_.end(), SupportWitnessKey{});
    std::fill(attached_contact_mask_.begin(), attached_contact_mask_.end(), 0);
    // A message we do not trust for the payload model is not one to trust for
    // the region scoped to that payload either.
    place_region_ = PlaceApproachRegion{};
    if (grasp_identity_armed()) {
      retire_grasp_declaration("attachment_rejected");
    }
    // Never silent (CLAUDE.md §1.4): a producer stuck on a message the kernel
    // refuses looks, from outside, like a kernel that lost its payload model.
    const auto wall = std::chrono::steady_clock::now();
    if (wall - attached_fail_closed_last_warn_ >= std::chrono::seconds(1)) {
      attached_fail_closed_last_warn_ = wall;
      RCLCPP_WARN(this->get_logger(), "safety.attachment_fail_closed reason=%s objects=%zu", reason,
                  dropped);
    }
  };

  const auto& wire = msg->attached_objects;
  if (!stamp_valid) {
    fail_closed("no_attachment_stamp");
    return;
  }
  if (wire.size() > attached_max_objects_) {
    fail_closed("too_many_objects");
    return;
  }
  // Total-primitive cap across every attached object (early fail-closed before
  // the by-name ingest; ingest_attached_objects re-checks incrementally).
  std::size_t total_primitives = 0;
  for (const auto& obj : wire) {
    total_primitives += obj.primitives.size();
  }
  if (total_primitives > attached_max_primitives_) {
    fail_closed("too_many_primitives");
    return;
  }

  attached_ingest_scratch_.clear();
  for (const auto& obj : wire) {
    AttachedObjectInput in;
    // Object pose in the attach-link frame; each primitive composes on top.
    in.pose_in_link = transform_from_translation_quat(
        obj.pose_in_link.position.x, obj.pose_in_link.position.y, obj.pose_in_link.position.z,
        obj.pose_in_link.orientation.x, obj.pose_in_link.orientation.y,
        obj.pose_in_link.orientation.z, obj.pose_in_link.orientation.w);
    if (!transform_is_finite(in.pose_in_link)) {
      fail_closed("non_finite_pose");
      return;
    }
    in.attach_link = obj.attach_link;
    in.touch_links.assign(obj.touch_links.begin(), obj.touch_links.end());
    in.released_by_link = obj.released_by_link;
    // Support-contact attestation (ADR-0092 D6). World State may attest that
    // this payload rests on a named surface; the kernel bounds what it will
    // accept. An attestation outside those bounds is not silently downgraded to
    // "no witness" — it fails the whole message closed, because a producer that
    // over-claims here is not one to trust with the rest of the payload model.
    in.has_support_witness = obj.support_contact_valid;
    if (in.has_support_witness) {
      const auto& witness = obj.support_contact;
      if (witness.patch_radius_m > support_witness_max_patch_radius_m_ ||
          witness.max_penetration_m > support_witness_max_penetration_m_) {
        RCLCPP_WARN(this->get_logger(),
                    "safety.support_witness_rejected object=%s patch_m=%g penetration_m=%g",
                    obj.object_id.c_str(), witness.patch_radius_m, witness.max_penetration_m);
        fail_closed("support_witness_out_of_bounds");
        return;
      }
      in.support_point = Vec3{witness.contact_point_in_object.x, witness.contact_point_in_object.y,
                              witness.contact_point_in_object.z};
      in.support_normal =
          Vec3{witness.contact_normal_in_object.x, witness.contact_normal_in_object.y,
               witness.contact_normal_in_object.z};
      in.support_patch_radius = witness.patch_radius_m;
      in.support_max_penetration = witness.max_penetration_m;
    }
    // Contact-force attestation (ADR-0100). Unlike the support witness above,
    // an out-of-bounds value here does NOT fail the message closed: this
    // witness licenses nothing, so a producer over-claiming on it cannot buy
    // anything, and refusing the whole payload model would make an additive
    // conservatism feature able to stop the robot by being malformed. It is
    // dropped instead, which lands on the shipped geometry-only behaviour.
    in.has_contact_force_witness = obj.contact_force_valid;
    if (in.has_contact_force_witness) {
      const auto& force = obj.contact_force;
      // The magnitude is Newtons ONLY under a named calibration (survey §21.7).
      // Both conditions are resolved here so the hot path reads two bools.
      in.contact_force_calibrated =
          force.magnitude_calibrated && has_calibration_name(force.calibration_ref);
      // Scoping: the measured contact must be against the surface the
      // declaration named. `target_id` matches the declared target outright, or
      // names a surface that is part of it — the same rule the support
      // witness's `support_id` is under.
      // Read off THIS message, never off `place_declaration_target_`: the
      // declaration is ingested after the payloads (it is resolved against the
      // objects just accepted), so the member still holds the previous
      // snapshot's target here. An empty or inactive declaration matches
      // nothing, which lands on the shipped geometry-only behaviour.
      const std::string declared_target =
          (msg->place_declaration_valid && msg->place_declaration.active)
              ? msg->place_declaration.target_id
              : std::string{};
      in.contact_force_target_matches =
          !declared_target.empty() && (force.target_id == declared_target ||
                                       force.target_id.rfind(declared_target + ":", 0) == 0);
      in.contact_force_magnitude = force.magnitude_n;
      in.contact_force_stamp_ns = force.stamp_ns;
      if (!std::isfinite(in.contact_force_magnitude) || in.contact_force_magnitude < 0.0) {
        in.has_contact_force_witness = false;
        in.contact_force_calibrated = false;
        in.contact_force_target_matches = false;
        in.contact_force_magnitude = 0.0;
      }
    }
    in.primitives.clear();
    in.primitives.reserve(obj.primitives.size());
    for (const auto& prim : obj.primitives) {
      AttachedPrimitiveInput pin;
      // Unknown shape tag or too few dimensions → fail closed (an unrecognised
      // payload is not safe to ignore).
      if (!decode_attached_primitive(prim, pin)) {
        fail_closed("undecodable_primitive");
        return;
      }
      // Moved, not copied: `AttachedPrimitiveInput` now owns a vertex vector,
      // and a copy duplicates up to kMaxTightHullVertices Vec3 per primitive
      // (~123 kB for a fully refined object) on every world-state message, in
      // a node whose whole contract is allocation discipline.
      in.primitives.push_back(std::move(pin));
    }
    attached_ingest_scratch_.push_back(std::move(in));
  }

  union_bound_geometry(*msg);
  AttachIngestStatus status = ingest_attached_objects(
      attached_ingest_scratch_, collision_link_names_, attached_max_objects_,
      attached_max_primitives_, attached_max_touch_links_, attached_model_);
  // A released record is frozen where its attach link holds it, so that link must be one FK never
  // moves: on a moving link the "frozen" payload would ride the robot, unchecked against the world.
  // Resolved here, node-side, so `AttachedObject` (which a provider reads) keeps its layout.
  for (std::size_t i = 0; status == AttachIngestStatus::kOk && i < attached_model_.n_objects; ++i) {
    attached_released_by_[i] = -1;
    const std::string& by = attached_ingest_scratch_[i].released_by_link;
    for (std::size_t l = 0; !by.empty() && l < collision_link_names_.size(); ++l) {
      if (collision_link_names_[l] == by) {
        attached_released_by_[i] = static_cast<int>(l);
      }
    }
    const AttachedObject& obj = attached_model_.objects[i];
    if (attached_released_by_[i] >= 0 &&
        link_static_[static_cast<std::size_t>(obj.attach_link)] == 0) {
      RCLCPP_WARN(this->get_logger(),
                  "safety.released_payload_rejected object=%s reason=attach_link_moves link=%s",
                  wire[i].object_id.c_str(), wire[i].attach_link.c_str());
      attached_model_.n_objects = 0;
      attached_model_.n_primitives = 0;
      status = AttachIngestStatus::kMalformed;
    }
  }
  if (status != AttachIngestStatus::kOk) {
    attached_overflow_ = true;
    attached_received_ = true;
    attached_stamp_ = producer_stamp;
    RCLCPP_WARN(this->get_logger(), "safety.attached_ingest_rejected status=%d n=%zu",
                static_cast<int>(status), wire.size());
    // A rejected payload model takes the region scoped to it: the object mask
    // the region was resolved against no longer describes anything.
    place_region_ = PlaceApproachRegion{};
    if (grasp_identity_armed()) {
      retire_grasp_declaration("attachment_rejected");
    }
    return;
  }
  // Labels and provenance parallel the accepted objects. Provenance is copied
  // only for diagnostic FailureTrigger evidence; it never reaches a check.
  // The identity of the accepted SET (each object's id, epoch and attach link, in order): the
  // embedded-residue snapshot below is retaken on a revision edge only when it changed.
  std::size_t set_identity = 0;
  const auto mix = [&set_identity](std::size_t h) {
    set_identity ^= h + 0x9e3779b97f4a7c15ULL + (set_identity << 6) + (set_identity >> 2);
  };
  std::array<std::size_t, 8> object_identity{};
  for (std::size_t i = 0; i < attached_model_.n_objects; ++i) {
    attached_labels_[i] = wire[i].object_id;
    attached_evidence_kinds_[i] = wire[i].evidence_kind;
    attached_evidence_refs_[i] = wire[i].evidence_ref;
    mix(std::hash<std::string>{}(wire[i].object_id));
    mix(std::hash<std::uint32_t>{}(wire[i].epoch));
    mix(std::hash<std::string>{}(wire[i].attach_link));
    if (i < object_identity.size()) {
      // The object's own identity: the three mixed into a fresh seed, not the running set hash.
      std::size_t own = 0;
      own ^= std::hash<std::string>{}(wire[i].object_id) + 0x9e3779b97f4a7c15ULL;
      own ^= std::hash<std::uint32_t>{}(wire[i].epoch) + 0x9e3779b97f4a7c15ULL + (own << 6) +
             (own >> 2);
      own ^= std::hash<std::string>{}(wire[i].attach_link) + 0x9e3779b97f4a7c15ULL + (own << 6) +
             (own >> 2);
      object_identity[i] = own;
    }
  }
  // Where each accepted object sat in the previously accepted set (-1: new to it).
  SlotOrigin slot_origin{};
  slot_origin.fill(-1);
  {
    std::uint8_t taken = 0;
    for (std::size_t i = 0; i < attached_model_.n_objects && i < slot_origin.size(); ++i) {
      for (std::size_t j = 0; j < attached_object_identity_n_; ++j) {
        if ((taken & (1U << j)) == 0 && attached_object_identity_[j] == object_identity[i]) {
          slot_origin[i] = static_cast<int>(j);
          taken = static_cast<std::uint8_t>(taken | (1U << j));
          break;
        }
      }
    }
  }
  attached_object_identity_ = object_identity;
  attached_object_identity_n_ = std::min<std::size_t>(attached_model_.n_objects, 8);
  check_attachment_bindings(*msg);
  apply_declared_release(wire);
  apply_tracked_release();
  // Arm a support-contact witness only when World State attests a genuinely NEW
  // one. The attachment set is heartbeated, so keying off message arrival would
  // silently resurrect an exemption the kernel had already killed on
  // separation. The key is (object id, support id, producer stamp): a regrasp
  // or a re-contact produces a fresh stamp and re-arms honestly; a republished
  // snapshot does not.
  //
  // The key is looked up across EVERY previous slot, not only this one: when another
  // payload joins or leaves, a record moves to a new slot, and comparing slot-wise would
  // resurrect a witness its separation had killed (a bimanual partial release). A key
  // found anywhere keeps that slot's liveness; only a key new to the set arms.
  SlotOrigin witness_from{};
  witness_from.fill(-1);
  std::uint8_t armed = 0;
  for (std::size_t i = 0; i < support_witness_keys_next_.size(); ++i) {
    const auto bit = static_cast<std::uint8_t>(1U << i);
    // An off-hand tracked binding (#418 K3) arms no witness: a payload the
    // kernel cannot place in the hand licenses no contact.
    if (i >= attached_model_.n_objects || !attached_model_.objects[i].has_support_witness ||
        attached_binding_[i].off_hand != nullptr) {
      support_witness_keys_next_[i] = SupportWitnessKey{};
      continue;
    }
    SupportWitnessKey& key = support_witness_keys_next_[i];
    key.object_id = wire[i].object_id;
    key.support_id = wire[i].support_contact.support_id;
    key.stamp_ns = wire[i].support_contact.stamp_ns;
    key.valid = true;
    for (std::size_t j = 0; j < support_witness_keys_.size() && witness_from[i] < 0; ++j) {
      if (key == support_witness_keys_[j]) {
        witness_from[i] = static_cast<int>(j);
      }
    }
    if (witness_from[i] < 0) {
      armed = static_cast<std::uint8_t>(armed | bit);
      RCLCPP_INFO(this->get_logger(), "safety.support_witness_armed object=%s support=%s",
                  key.object_id.c_str(), key.support_id.c_str());
    }
  }
  support_witness_keys_.swap(support_witness_keys_next_);
  support_witness_live_ =
      static_cast<std::uint8_t>(carry_slot_bits(support_witness_live_, witness_from) | armed);
  // Attachment-revision edge FIRST, and specifically before the declaration is
  // re-ingested: a detach retires the payload the region is scoped to, and a
  // region ingested against a payload that is already gone resolves to an empty
  // object mask — which the ingest can only report as a refusal. Round-8
  // (`spark:~/openral-runs/2026-08-15-round8/`) logged every clean release that
  // way, as `place_region_rejected`, when what happened was an ordinary disarm.
  // Announcing the drop here keeps a detach one `place_region_dropped` line.
  // A set change is handled like a revision edge even under the same revision: producers do
  // not have to bump it, and a reordered or shrunk set under an unchanged revision must still
  // move each payload's baseline with it (left in place, a slot's baseline would belong to
  // whichever payload now sits there).
  const bool revision_edge = msg->attachment_revision != attached_revision_;
  if (revision_edge || attached_set_identity_ != set_identity) {
    attached_revision_ = msg->attachment_revision;
    if (attached_model_.n_objects == 0) {
      attached_contact_snapshot_mask_ = 0;
      attached_contact_active_ = false;
      // Detach: every exemption dies with the payload it belonged to.
      support_witness_live_ = 0;
      std::fill(support_witness_keys_.begin(), support_witness_keys_.end(), SupportWitnessKey{});
      std::fill(attached_contact_mask_.begin(), attached_contact_mask_.end(), 0);
      std::fill(attached_contact_distance_.begin(), attached_contact_distance_.end(),
                std::numeric_limits<double>::infinity());
      // Detach: the approach allowance dies with the payload it was scoped to,
      // exactly as the witness does.
      if (place_region_.valid) {
        RCLCPP_INFO(this->get_logger(), "safety.place_region_dropped reason=detached target=%s",
                    place_declaration_target_.c_str());
      }
      place_region_ = PlaceApproachRegion{};
      attached_model_.force_gate = PlaceForceGate{};
      place_region_refusal_reason_.clear();
      place_region_refusal_target_.clear();
      // A detach while a grasp region is armed retires it, before or after its
      // handover: either the grasped payload was released (the handover is over)
      // or something else let go — another hand, a frozen release record — and
      // the scene the region was measured in is gone. Retirement is decided on
      // the revision edge alone, never on which hand the kernel last saw holding
      // (with KeepLast(1) a missed ATTACH snapshot would make the declaring
      // hand's own release look like another's), and a retired identity never
      // re-arms. Liveness is the producer's: it sees every DETACH, drops its
      // other hand's pre-handover region and re-arms under a fresh identity from
      // a measurement taken after the detach.
      if (grasp_identity_armed()) {
        retire_grasp_declaration("detached");
      }
      attached_set_identity_ = 0;
    } else if (provider_ != nullptr) {
      // An exemption provider re-baselines the whole set on every revision edge.
      attached_contact_snapshot_mask_ = 0xFF;
      attached_contact_active_ = false;
      attached_set_identity_ = set_identity;
    } else if (attached_set_identity_ != set_identity) {
      // A payload joined, left or moved slot: each carried payload keeps its own
      // attach-time baseline in its new slot; only payloads new to the set are
      // snapshotted. Re-baselining a carried payload would exempt whatever it
      // overlaps at this instant (a box being lowered into a shelf).
      carry_attached_contacts(attached_contact_mask_.data(), attached_contact_mask_.size(),
                              attached_contact_distance_.data(), world_voxel_max_cells_,
                              attached_max_objects_, slot_origin, attached_model_.n_objects,
                              attached_contact_temp_block_.data());
      std::uint8_t fresh = 0;
      for (std::size_t i = 0; i < attached_model_.n_objects && i < slot_origin.size(); ++i) {
        if (slot_origin[i] < 0) {
          fresh = static_cast<std::uint8_t>(fresh | (1U << i));
        }
      }
      // A baseline still pending from an earlier revision moves with its payload too.
      attached_contact_snapshot_mask_ = static_cast<std::uint8_t>(
          carry_slot_bits(attached_contact_snapshot_mask_, slot_origin) | fresh);
      attached_set_identity_ = set_identity;
    } else {
      // Same objects, no exemption provider: the revision moved because a payload's geometry grew
      // (the open `tracking` declarations). A track must not widen an allowance, so the residue
      // mask taken at attach stays, with its active state; the per-tick update keeps pruning it as
      // cells separate. Safety-WG review owed; hazard-log row owed.
      RCLCPP_INFO(this->get_logger(),
                  "safety.attached_residue_kept reason=same_objects revision=%lu",
                  static_cast<unsigned long>(msg->attachment_revision));
    }
  }
  // The place declaration rides the same snapshot as the payload it is scoped
  // to, so it is resolved here, against the objects that were just accepted.
  ingest_place_declaration(*msg);
  if (grasp_allowance_enabled_) {
    ingest_grasp_declaration(*msg);
  }
  if (provider_ != nullptr) {
    ingest_tracked_declaration_key(*msg);
  }
  if (workspace_ingest_enabled_) {
    ingest_workspace_contact(*msg);
  }
  attached_overflow_ = false;
  attached_received_ = true;
  attached_stamp_ = producer_stamp;
  // After the stream's freshness is committed: a tracked declaration is live only on a fresh
  // stream, so noting it before would miss its arrival and anchor at a later (moved) pose.
  note_station_allowances();
  if (attachment_applied_pub_ != nullptr) {
    std_msgs::msg::UInt64 applied;
    applied.data = msg->attachment_revision;
    attachment_applied_pub_->publish(applied);
  }
}

void SafetyKernelLifecycleNode::ingest_place_declaration(
    const openral_msgs::msg::WorldStateStamped& msg) {
  const bool was_valid = place_region_.valid;
  const std::size_t was_geometry = place_region_.n_geometry;
  const std::string previous_target = place_declaration_target_;
  place_region_ = PlaceApproachRegion{};
  // ADR-0100: the force gate is re-derived from scratch on every snapshot, for
  // the same reason the region is — a bound that outlived its declaration is an
  // armed enforcement surface nobody declared.
  attached_model_.force_gate = PlaceForceGate{};
  place_declaration_stamp_ns_ = 0;
  place_declaration_timeout_s_ = 0.0;
  place_declaration_target_.clear();
  place_region_stamp_ns_ = 0;

  const auto announce_dropped = [&](const char* reason) {
    // A declaration that is gone is not a declaration being refused: the next
    // refusal, whatever it is, is news again.
    place_region_refusal_reason_.clear();
    place_region_refusal_target_.clear();
    if (was_valid) {
      RCLCPP_INFO(this->get_logger(), "safety.place_region_dropped reason=%s target=%s", reason,
                  previous_target.c_str());
    }
  };
  // The attachment set is heartbeated at 30 Hz and a refusal almost always
  // describes a STANDING state, not an event: a declaration published before the
  // grasp lands resolves to no carried payload on every beat of the approach.
  // Round-8 logged 672-811 such lines per run. Emit on the (reason, target)
  // transition only — the same discipline the support-contact witness logs are
  // under — and leave the standing state to the 1 Hz diagnostics heartbeat's
  // `place_region` key, which is where a state that persists belongs.
  const auto refusal_is_new = [this](const char* reason, const std::string& target) {
    if (place_region_refusal_reason_ == reason && place_region_refusal_target_ == target) {
      return false;
    }
    place_region_refusal_reason_ = reason;
    place_region_refusal_target_ = target;
    return true;
  };
  if (!msg.place_declaration_valid) {
    announce_dropped("no_declaration");
    return;
  }
  const auto& declaration = msg.place_declaration;
  // Attributability first (HZ-0097-2 mitigation 1): a wrong declaration must be
  // reconstructible from the trace whether or not it ends up arming anything.
  place_declaration_target_ = declaration.target_id;
  if (!declaration.active) {
    announce_dropped("retracted");
    return;
  }
  if (declaration.stamp_ns <= 0 || !std::isfinite(declaration.timeout_s) ||
      declaration.timeout_s <= 0.0 || declaration.timeout_s > kMaxPlaceForceGateTimeoutS) {
    if (refusal_is_new("invalid_liveness", declaration.target_id)) {
      RCLCPP_WARN(this->get_logger(),
                  "safety.place_force_gate_rejected reason=invalid_liveness stamp_ns=%ld "
                  "timeout_s=%g target=%s",
                  static_cast<long>(declaration.stamp_ns), declaration.timeout_s,
                  declaration.target_id.c_str());
    }
    announce_dropped("invalid_liveness");
    return;
  }
  place_declaration_stamp_ns_ = declaration.stamp_ns;
  place_declaration_timeout_s_ = declaration.timeout_s;
  // Which carried payload the declaration is scoped to. An empty object_id is
  // the direct-dispatch case ("whichever payload is carried"), which the
  // producer resolves at attach time; the kernel maps it onto every accepted
  // object. Resolved HERE, above the region checks, because the ADR-0100 force
  // gate travels with the *declaration* and must arm for the region-less
  // declaration dispatch actually publishes — unlike the approach allowance,
  // which needs a producer-measured region to mean anything.
  std::uint8_t object_mask = 0;
  const std::size_t objects = std::min<std::size_t>(attached_model_.n_objects, 8);
  for (std::size_t i = 0; i < objects; ++i) {
    if (declaration.object_id.empty() || attached_labels_[i] == declaration.object_id) {
      object_mask = static_cast<std::uint8_t>(object_mask | (1U << i));
    }
  }
  // ADR-0100. `<= 0` is the default and means no gate at all; a threshold past
  // the shared ceiling is a producer error and buys nothing, failing closed
  // toward the shipped geometry-only behaviour rather than toward a clamped
  // bound nobody chose.
  const double threshold_n = declaration.contact_force_threshold_n;
  if (object_mask != 0 && std::isfinite(threshold_n) && threshold_n > 0.0 &&
      threshold_n <= kMaxContactForceThresholdN) {
    attached_model_.force_gate.valid = true;
    attached_model_.force_gate.object_mask = object_mask;
    attached_model_.force_gate.threshold_n = threshold_n;
    attached_model_.force_gate.declaration_stamp_ns = declaration.stamp_ns;
    attached_model_.force_gate.declaration_timeout_s = declaration.timeout_s;
    attached_model_.force_gate.witness_max_age_s = attached_collision_deadline_s_;
  } else if (threshold_n > kMaxContactForceThresholdN &&
             refusal_is_new("force_threshold_out_of_range", declaration.target_id)) {
    RCLCPP_WARN(this->get_logger(),
                "safety.place_force_gate_rejected reason=out_of_range threshold_n=%g ceiling_n=%g "
                "target=%s",
                threshold_n, kMaxContactForceThresholdN, declaration.target_id.c_str());
  }
  if (!declaration.region_valid) {
    // The common, correct case for dispatch's own publication and for every real
    // deployment today: a declaration with no producer-measured region. It still
    // gates the place witness; it buys no approach allowance.
    announce_dropped("no_region");
    return;
  }
  const auto& region = declaration.region;
  if (predates_base_motion(declaration.stamp_ns) || predates_base_motion(region.stamp_ns)) {
    // Station mode: a region declared at the previous station allows nothing here; the
    // force gate above is a refusal-only check and stays as declared.
    announce_dropped("base_moved");
    if (refusal_is_new("base_moved", declaration.target_id)) {
      RCLCPP_WARN(this->get_logger(), "safety.place_region_rejected reason=base_moved target=%s",
                  declaration.target_id.c_str());
    }
    return;
  }
  if (!region_measurement_fresh(region.stamp_ns, place_region_max_age_s_)) {
    // A measurement older than the bound (or from the future) is not evidence
    // of where the receptacle is now: no allowance, the undeclared margins.
    if (was_valid) {
      RCLCPP_INFO(this->get_logger(), "safety.place_region_dropped reason=region_stale target=%s",
                  previous_target.c_str());
    }
    if (refusal_is_new("region_stale", declaration.target_id)) {
      RCLCPP_WARN(this->get_logger(),
                  "safety.place_region_rejected reason=region_stale target=%s age_s=%g "
                  "max_age_s=%g rskill=%s trace=%s evidence=%s",
                  declaration.target_id.c_str(),
                  static_cast<double>(this->now().nanoseconds() - region.stamp_ns) * 1e-9,
                  place_region_max_age_s_, declaration.rskill_id.c_str(),
                  declaration.trace_id.c_str(), region.evidence_ref.c_str());
    }
    return;
  }
  if (voxel_frame_id_.empty() || region.frame_id != voxel_frame_id_) {
    if (refusal_is_new("frame_mismatch", declaration.target_id)) {
      RCLCPP_WARN(
          this->get_logger(),
          "safety.place_region_rejected reason=frame_mismatch region_frame=%s grid_frame=%s "
          "target=%s",
          region.frame_id.c_str(), voxel_frame_id_.c_str(), declaration.target_id.c_str());
    }
    return;
  }
  const Transform pose = transform_from_translation_quat(
      region.pose.position.x, region.pose.position.y, region.pose.position.z,
      region.pose.orientation.x, region.pose.orientation.y, region.pose.orientation.z,
      region.pose.orientation.w);
  const Vec3 half{region.half_extents.x, region.half_extents.y, region.half_extents.z};
  PlaceRegionStatus status = PlaceRegionStatus::kBadPose;
  if (is_unit_quaternion(region.pose.orientation)) {
    status = ingest_place_region(pose, half, object_mask, place_region_);
  } else {
    place_region_ = PlaceApproachRegion{};
  }
  if (status == PlaceRegionStatus::kOk) {
    // ADR-0098: the declared target's own geometry, decoded off the same
    // message and validated the same fail-closed way. A producer that names a
    // target and then describes it with a shape the kernel cannot measure is
    // not one whose BOX is trusted either — so a bad list takes the whole
    // region with it (#142/#146), leaving exactly the undeclared margins rather
    // than a silent downgrade to box-only that would read on the wire like a
    // producer that measured nothing.
    place_geometry_scratch_.clear();
    for (const auto& prim : region.geometry) {
      AttachedPrimitiveInput pin;
      if (!decode_attached_primitive(prim, pin)) {
        place_geometry_scratch_.clear();
        status = PlaceRegionStatus::kBadGeometry;
        break;
      }
      if (place_geometry_scratch_.size() >= kMaxPlaceTargetPrimitives) {
        place_geometry_scratch_.clear();
        status = PlaceRegionStatus::kGeometryOverflow;
        break;
      }
      place_geometry_scratch_.push_back(pin);
    }
    if (status == PlaceRegionStatus::kOk) {
      status =
          ingest_place_target_geometry(place_geometry_scratch_, place_geometry_, place_region_);
    }
    if (status != PlaceRegionStatus::kOk) {
      place_region_ = PlaceApproachRegion{};
    }
  }
  if (status != PlaceRegionStatus::kOk) {
    const char* reason = place_region_status_reason(status);
    if (refusal_is_new(reason, declaration.target_id)) {
      if (status == PlaceRegionStatus::kNoObject) {
        // Not a fault, and not the producer's: dispatch declares the place phase
        // for the whole goal, and the goal starts before the grasp — so until
        // the payload is attached the declaration names an object the kernel is
        // not carrying. Nothing is refused that would otherwise have been
        // granted, and the margins in force are exactly the undeclared ones, so
        // this is a state note at INFO rather than a warning. It is still
        // logged: an allowance that never armed has to be reconstructible from
        // the trace (HZ-0097-2 mitigation 1, CLAUDE.md §1.4).
        RCLCPP_INFO(this->get_logger(),
                    "safety.place_region_not_armed reason=no_object target=%s object=%s "
                    "attached=%zu rskill=%s trace=%s",
                    declaration.target_id.c_str(), declaration.object_id.c_str(),
                    attached_model_.n_objects, declaration.rskill_id.c_str(),
                    declaration.trace_id.c_str());
      } else {
        // Everything else is a malformed region in a message that reached the
        // kernel: a producer error, warned once per (reason, target) transition.
        RCLCPP_WARN(this->get_logger(),
                    "safety.place_region_rejected reason=%s target=%s object=%s half_m=%g,%g,%g "
                    "rskill=%s trace=%s",
                    reason, declaration.target_id.c_str(), declaration.object_id.c_str(), half.x,
                    half.y, half.z, declaration.rskill_id.c_str(), declaration.trace_id.c_str());
      }
    }
    return;
  }
  place_region_refusal_reason_.clear();
  place_region_refusal_target_.clear();
  place_region_stamp_ns_ = region.stamp_ns;
  // Announce on the arming transition, and again whenever the target's geometry
  // count changes: a region that gains or loses the declared body's primitives
  // is adjudicating against something materially different, and a producer whose
  // measurement started failing mid-goal would otherwise be silent (CLAUDE.md
  // §1.4). The count is stable across the 30 Hz heartbeat, so this stays a
  // transition line rather than a stream; the standing state is on the 1 Hz
  // `/diagnostics` `place_region` key.
  if (!was_valid || was_geometry != place_region_.n_geometry) {
    RCLCPP_INFO(this->get_logger(),
                "safety.place_region_armed target=%s object_mask=0x%x half_m=%g,%g,%g "
                "allowance_m=%g geometry=%zu rskill=%s trace=%s",
                declaration.target_id.c_str(), static_cast<unsigned>(object_mask), half.x, half.y,
                half.z, place_approach_allowance_cap(voxel_grid_.resolution),
                place_region_.n_geometry, declaration.rskill_id.c_str(),
                declaration.trace_id.c_str());
  }
}

bool SafetyKernelLifecycleNode::place_declaration_live() const noexcept {
  if (!place_region_.valid || place_declaration_timeout_s_ <= 0.0) {
    return false;
  }
  // Fails toward dead, the same three ways PlaceDeclaration::is_live does: past
  // the backstop, and stamped in the future (a clock that jumped is not evidence
  // of anything). The producer stopping publication is covered separately by the
  // attachment freshness deadline.
  const std::int64_t elapsed_ns = this->now().nanoseconds() - place_declaration_stamp_ns_;
  return elapsed_ns >= 0 &&
         elapsed_ns <= static_cast<std::int64_t>(place_declaration_timeout_s_ * 1e9) &&
         // The measurement ages between world-state messages too.
         region_measurement_fresh(place_region_stamp_ns_, place_region_max_age_s_);
}

bool SafetyKernelLifecycleNode::region_measurement_fresh(std::int64_t stamp_ns,
                                                         double max_age_s) const noexcept {
  if (!(max_age_s > 0.0)) {
    return false;
  }
  const std::int64_t age_ns = this->now().nanoseconds() - stamp_ns;
  return age_ns >= 0 && age_ns <= static_cast<std::int64_t>(max_age_s * 1e9);
}

void SafetyKernelLifecycleNode::ingest_tracked_objects(
    const openral_msgs::msg::WorldStateStamped& msg) {
  tracked_n_ = 0;  // every path but acceptance leaves the whole set ineligible
  if (!msg.tracked_objects_valid) {
    tracked_refusal_reason_.clear();  // no tracker publishing: nothing to refuse
    return;
  }
  const auto& set = msg.tracked_objects;
  // The objects count (<= 32) and each object's hull count (<= 4) are bounded
  // by the IDL sequences themselves; everything else is checked here.
  const char* reason = nullptr;
  if (voxel_frame_id_.empty() || set.frame_id != voxel_frame_id_) {
    reason = "frame_mismatch";
  } else if (tracked_have_revision_ && set.revision < tracked_revision_) {
    // Equal is the aggregator re-sending the same set on every beat.
    reason = "revision_regressed";
  } else if (set.stamp_ns > this->now().nanoseconds()) {
    reason = "future_stamp";
  }
  for (std::size_t i = 0; reason == nullptr && i < set.objects.size(); ++i) {
    const auto& obj = set.objects[i];
    if (obj.box.frame_id != set.frame_id) {
      reason = "frame_mismatch";
      break;
    }
    if (!obj.box.geometry.empty()) {
      reason = "geometry_not_supported";
      break;
    }
    for (const auto& hull : obj.tight) {
      const std::size_t values = hull.tight_hull_vertices.size();
      if (values % 3 != 0 || values / 3 > kMaxTrackedHullVertices) {
        reason = "hull_too_many_vertices";
        break;
      }
    }
    for (std::size_t k = 0; reason == nullptr && k < i; ++k) {
      if (set.objects[k].object_id == obj.object_id) {
        reason = "duplicate_object_id";
      }
    }
    if (reason != nullptr) {
      break;
    }
    // The grasp-region caps (half-extent, volume, finite, non-degenerate) are
    // the tracked box's caps; the region's link mask is unused here.
    TrackedEntry& entry = tracked_[i];
    const GraspRegionStatus status =
        is_unit_quaternion(obj.box.pose.orientation)
            ? ingest_grasp_region(
                  transform_from_translation_quat(
                      obj.box.pose.position.x, obj.box.pose.position.y, obj.box.pose.position.z,
                      obj.box.pose.orientation.x, obj.box.pose.orientation.y,
                      obj.box.pose.orientation.z, obj.box.pose.orientation.w),
                  Vec3{obj.box.half_extents.x, obj.box.half_extents.y, obj.box.half_extents.z},
                  std::bitset<kMaxGraspMaskLinks>{}.set(0), entry.box)
            : GraspRegionStatus::kBadPose;
    if (status != GraspRegionStatus::kOk) {
      reason = grasp_region_status_reason(status);
      break;
    }
    entry.object_id = obj.object_id;
    entry.epoch = obj.epoch;
    entry.live = obj.status == "confirmed" || obj.status == "occluded" || obj.status == "bound";
    entry.released = obj.status == "released";
    entry.target = obj.role == "target";
    entry.contact = entry.target || obj.role == "destination";
    entry.exemptible = obj.status == "confirmed" || obj.status == "occluded";
    entry.provisional = obj.provisional;
    entry.declaration_key = obj.declaration_key;
    entry.id_hash = std::hash<std::string>{}(obj.object_id);
    entry.confirmed_ns = obj.last_confirmed_stamp_ns;
    entry.visible_cells = obj.visible_cells;
    entry.cover_ok = false;
    entry.support_z = obj.support_z;  // provider view; non-finite = no measured support
    entry.floor_z = obj.floor_z;      // provider view; non-finite = none
  }
  if (reason != nullptr) {
    if (tracked_refusal_reason_ != reason) {
      tracked_refusal_reason_ = reason;
      RCLCPP_WARN(this->get_logger(),
                  "safety.tracked_objects_rejected reason=%s revision=%llu frame=%s "
                  "grid_frame=%s objects=%zu: every tracked object is ineligible",
                  reason, static_cast<unsigned long long>(set.revision), set.frame_id.c_str(),
                  voxel_frame_id_.c_str(), set.objects.size());
    }
    return;
  }
  tracked_refusal_reason_.clear();
  tracked_n_ = set.objects.size();
  tracked_set_frame_ = set.frame_id;
  tracked_cover_dirty_ = true;
  tracked_revision_ = set.revision;
  tracked_have_revision_ = true;
}

void SafetyKernelLifecycleNode::check_attachment_bindings(
    const openral_msgs::msg::WorldStateStamped& msg) {
  bool fk_done = false;
  for (auto& f : pinch_floor_) {
    f.seen = false;
  }
  for (std::size_t i = 0; i < attached_model_.n_objects; ++i) {
    const auto& wire = msg.attached_objects[i];
    AttachedBinding& binding = attached_binding_[i];
    binding = AttachedBinding{};
    binding.epoch = wire.epoch;
    binding.tracked = wire.evidence_kind == "tracked_object";
    binding.id_hash = std::hash<std::string>{}(wire.object_id);
    if (binding.tracked) {
      binding.evidence = AttachmentView::Evidence::kTracked;
    } else if (wire.evidence_kind == "pinch_fallback" && wire.evidence_ref == "untracked_grasp") {
      binding.evidence = AttachmentView::Evidence::kUntrackedGrasp;
    } else if (wire.evidence_kind == "pinch_fallback" &&
               wire.evidence_ref.rfind("provisional:", 0) == 0 &&
               wire.evidence_ref.find(',') == std::string::npos) {
      // Exactly one named candidate (no comma): the live provisional track by identity only.
      binding.evidence = AttachmentView::Evidence::kProvisionalSingle;
      const std::string id = wire.evidence_ref.substr(std::string("provisional:").size());
      for (std::size_t k = 0; k < tracked_n_; ++k) {
        if (tracked_[k].live && tracked_[k].provisional && tracked_[k].object_id == id) {
          binding.track_k = static_cast<int>(k);
          break;
        }
      }
    }
    const auto ensure_fk = [&]() {
      if (!fk_done) {
        // The MEASURED configuration, base dofs zeroed exactly as the candidate
        // path's FK does, into the binding's own scratch.
        std::copy(q_meas_.begin(), q_meas_.end(), q_fk_.begin());
        for (const int d : collision_base_dofs_) {
          q_fk_[static_cast<std::size_t>(d)] = 0.0;
        }
        forward_kinematics(collision_model_, q_fk_.data(), q_fk_.size(), binding_scratch_);
        fk_done = true;
      }
    };
    if (!binding.tracked) {
      // Legacy and PINCH_FALLBACK payloads: today's rules, unchanged. For a loaded exemption
      // provider only, an untracked hold's floor is measured (`AttachmentView::bind_low_z`).
      if (provider_ != nullptr && wire.evidence_kind == "pinch_fallback" &&
          wire.evidence_ref == "untracked_grasp" && measured_state_fresh()) {
        // An untracked hold: the pinch volume is the object in the hand. Its floor is the
        // box's lowest point the first time this hold is seen (the fingers closed above the
        // support), kept while the hold lasts (Spark R191 / R194 / R200 / R203 / R206).
        PinchFloor* f = nullptr;
        for (auto& c : pinch_floor_) {
          if (c.used && c.object_id == wire.object_id && c.attach_link == wire.attach_link) {
            f = &c;
            break;
          }
        }
        if (f == nullptr) {
          for (auto& c : pinch_floor_) {
            if (!c.used) {
              const AttachedObject& obj = attached_model_.objects[i];
              if (obj.attach_link < 0 ||
                  static_cast<std::size_t>(obj.attach_link) >= collision_model_.n_links) {
                break;  // frozen or unknown: no hand, no hold
              }
              ensure_fk();
              const Transform object_xf = rigid_compose(
                  binding_scratch_.link_world[static_cast<std::size_t>(obj.attach_link)],
                  obj.pose_in_link);
              double low = std::numeric_limits<double>::infinity();
              for (int p = 0; p < obj.prim_count; ++p) {
                const AttachedPrimitive& prim =
                    attached_model_.primitives[static_cast<std::size_t>(obj.prim_first + p)];
                const Transform x = rigid_compose(object_xf, prim.pose_in_object);
                const double reach = std::abs(x.r[6]) * prim.half_extents.x +
                                     std::abs(x.r[7]) * prim.half_extents.y +
                                     std::abs(x.r[8]) * prim.half_extents.z;
                low = std::min(low, x.t.z - reach);
              }
              if (std::isfinite(low)) {
                c = PinchFloor{wire.object_id, wire.attach_link, low, true, false};
                f = &c;
                RCLCPP_INFO(this->get_logger(), "safety.pinch_own_floor object=%s floor_z=%.4f",
                            wire.object_id.c_str(), low);
              }
              break;
            }
          }
        }
        if (f != nullptr) {
          f->seen = true;
          binding.bind_low_z = f->floor_z;  // the measurement, for a provider's view
        }
      }
      continue;
    }
    const TrackedEntry* entry = nullptr;
    int entry_k = -1;
    for (std::size_t k = 0; k < tracked_n_; ++k) {
      if (tracked_[k].live && tracked_[k].epoch == wire.epoch &&
          tracked_[k].object_id == wire.object_id) {
        entry = &tracked_[k];
        entry_k = static_cast<int>(k);
        break;
      }
    }
    binding.track_k = entry_k;
    if (tracked_n_ == 0) {
      binding.off_hand = "no_accepted_set";
    } else if (entry == nullptr) {
      binding.off_hand = "no_live_track";
    } else if (entry->provisional) {
      // A provisional fit may under-contain the object: exemption geometry only,
      // never a payload binding (the tracker never binds one; fail closed anyway).
      binding.off_hand = "provisional_track";
    } else if (!measured_state_fresh()) {
      binding.off_hand = "no_measured_state";
    } else {
      ensure_fk();
      const double cell = voxel_grid_.resolution > 0.0 ? voxel_grid_.resolution : 0.0;
      if (!tracked_box_meets_hand(collision_model_, binding_scratch_, attached_model_,
                                  attached_model_.objects[i], entry->box.pose,
                                  entry->box.half_extents, cell)) {
        binding.off_hand = "box_off_hand";
      }
    }
    if (binding.off_hand != nullptr) {
      const auto wall = std::chrono::steady_clock::now();
      if (wall - binding_last_warn_ >= std::chrono::seconds(1)) {
        binding_last_warn_ = wall;
        RCLCPP_WARN(this->get_logger(),
                    "safety.attachment_binding_off_hand object=%s epoch=%u reason=%s: still "
                    "checked as a payload; no handover, no support witness",
                    wire.object_id.c_str(), static_cast<unsigned>(wire.epoch), binding.off_hand);
      }
    }
  }
  for (auto& f : pinch_floor_) {
    if (f.used && !f.seen) {
      f = PinchFloor{};  // the hold ended: the next one is measured afresh
    }
  }
}

void SafetyKernelLifecycleNode::union_bound_geometry(
    const openral_msgs::msg::WorldStateStamped& msg) {
  for (auto& e : bound_) {
    e.seen = false;
  }
  std::fill(bound_slot_.begin(), bound_slot_.end(), -1);
  for (std::size_t i = 0; i < attached_ingest_scratch_.size(); ++i) {
    const auto& wire = msg.attached_objects[i];
    if (wire.evidence_kind != "tracked_object") {
      continue;  // legacy and PINCH_FALLBACK payloads: replaced per message, as today
    }
    AttachedObjectInput& in = attached_ingest_scratch_[i];
    BoundPayload* e = nullptr;
    for (auto& c : bound_) {
      if (c.used && c.object_id == wire.object_id && c.attach_link == wire.attach_link) {
        e = &c;
        break;
      }
    }
    if (e != nullptr && e->epoch != wire.epoch) {
      e->used = false;  // a new epoch starts fresh
    }
    if (e == nullptr) {
      for (auto& c : bound_) {
        if (!c.used || !c.seen) {
          // A slot another binding left (off this wire) starts fresh: kept `used`, it handed
          // that binding's K4 union and K5 release to this one (Spark R285, 2026-10-23: the
          // orange just bound inherited the released one's closed window and frozen box, and
          // the gripper stopped against it).
          c.used = false;
          e = &c;
          break;
        }
      }
    }
    if (e == nullptr) {
      continue;  // unreachable: more tracked payloads than slots; today's semantics
    }
    if (!e->used) {
      if (in.primitives.size() > kMaxBoundPrimitives) {
        RCLCPP_WARN(this->get_logger(),
                    "safety.tracked_geometry_cap object=%s epoch=%u primitives=%zu cap=%zu: "
                    "checked as published, no union held",
                    wire.object_id.c_str(), static_cast<unsigned>(wire.epoch), in.primitives.size(),
                    kMaxBoundPrimitives);
        continue;
      }
      *e = BoundPayload{};  // K4 and K5 state both start fresh
      e->used = true;
      e->object_id = wire.object_id;
      e->attach_link = wire.attach_link;
      e->epoch = wire.epoch;
      e->revision = wire.geometry_revision;
      e->frame = in.pose_in_link;
      e->n = in.primitives.size();
      std::copy(in.primitives.begin(), in.primitives.end(), e->prims.begin());
    }
    e->seen = true;
    if (i < bound_slot_.size()) {
      bound_slot_[i] = static_cast<int>(e - bound_.data());
    }
    // This message's object frame, expressed in the union's.
    const Transform to_union = rigid_compose(rigid_inverse(e->frame), in.pose_in_link);
    {
      // Any primitive not yet held is unioned in. A lower or equal revision
      // carrying new content is a producer that changed geometry without
      // bumping it: still unioned (growth is the safe direction), and WARNed.
      std::size_t n = e->n;
      std::array<AttachedPrimitiveInput, kMaxBoundPrimitives> grown = e->prims;
      bool over = false;
      for (const auto& p : in.primitives) {
        AttachedPrimitiveInput q = p;
        q.pose_in_object = rigid_compose(to_union, p.pose_in_object);
        const auto held_same =
            std::find_if(grown.begin(), grown.begin() + static_cast<std::ptrdiff_t>(n),
                         [&q](const AttachedPrimitiveInput& h) { return same_primitive(h, q); });
        if (held_same != grown.begin() + static_cast<std::ptrdiff_t>(n)) {
          // The same geometry published again keeps its place in the union; a publisher that
          // later says it is only fallback downgrades it (the evidence can only get weaker).
          if (q.source == PrimitiveSource::kFallback) {
            held_same->source = PrimitiveSource::kFallback;
          }
          continue;
        }
        if (n == kMaxBoundPrimitives) {
          over = true;
          break;
        }
        grown[n++] = std::move(q);
      }
      if (over) {
        const auto wall = std::chrono::steady_clock::now();
        if (wall - bound_cap_last_warn_ >= std::chrono::seconds(1)) {
          bound_cap_last_warn_ = wall;
          RCLCPP_WARN(this->get_logger(),
                      "safety.tracked_geometry_cap object=%s epoch=%u revision=%llu cap=%zu: "
                      "update refused, the held union (revision %llu) stays",
                      wire.object_id.c_str(), static_cast<unsigned>(wire.epoch),
                      static_cast<unsigned long long>(wire.geometry_revision), kMaxBoundPrimitives,
                      static_cast<unsigned long long>(e->revision));
        }
      } else if (n > e->n) {
        if (wire.geometry_revision <= e->revision) {
          const auto wall = std::chrono::steady_clock::now();
          if (wall - bound_cap_last_warn_ >= std::chrono::seconds(1)) {
            bound_cap_last_warn_ = wall;
            RCLCPP_WARN(this->get_logger(),
                        "safety.tracked_geometry_unrevised object=%s epoch=%u revision=%llu "
                        "held=%llu: new geometry without a higher revision, unioned anyway",
                        wire.object_id.c_str(), static_cast<unsigned>(wire.epoch),
                        static_cast<unsigned long long>(wire.geometry_revision),
                        static_cast<unsigned long long>(e->revision));
          }
        }
        e->prims = std::move(grown);
        e->n = n;
      }
      e->revision = std::max(e->revision, wire.geometry_revision);
    }
    // The support witness rides this message's object frame: re-express it.
    if (in.has_support_witness) {
      Transform point;
      point.t = in.support_point;
      in.support_point = rigid_compose(to_union, point).t;
      Transform normal;
      normal.t = in.support_normal;
      Transform rot = to_union;
      rot.t = Vec3{};
      in.support_normal = rigid_compose(rot, normal).t;
    }
    in.pose_in_link = e->frame;
    in.primitives.assign(e->prims.begin(), e->prims.begin() + static_cast<std::ptrdiff_t>(e->n));
  }
}

void SafetyKernelLifecycleNode::apply_declared_release(
    const std::vector<openral_msgs::msg::AttachedCollisionObject>& wire) {
  // A producer (the HAL's release window, the object tracker) let a payload go and re-attached it
  // to a link FK never moves, naming the link that held it (`released_by_link`). The kernel gives
  // it exactly its own K5 treatment (`apply_tracked_release`): frozen in the base frame, so never
  // checked against the world; the releasing link and the touch links exempt against it only
  // until the kernel measures them clear (`tracked_release_clear_m`) or `tracked_release_timeout_s`
  // passes; a plain obstacle after that. The window is the kernel's, keyed on the record's
  // (object id, epoch, stamp): a heartbeat never reopens a closed one, a new release opens anew.
  // Safety-WG review owed; hazard-log row owed.
  for (auto& r : released_records_) {
    r.seen = false;
  }
  const std::int64_t now = this->now().nanoseconds();
  const bool fresh = measured_state_fresh();
  bool fk_done = false;
  for (std::size_t i = 0; i < attached_model_.n_objects && i < wire.size(); ++i) {
    AttachedObject& obj = attached_model_.objects[i];
    const int released_by = attached_released_by_[i];
    if (released_by < 0) {
      continue;
    }
    const auto& w = wire[i];
    ReleasedRecord* rec = nullptr;
    for (auto& r : released_records_) {
      if (r.used && r.object_id == w.object_id && r.epoch == w.epoch && r.stamp_ns == w.stamp_ns) {
        rec = &r;
        break;
      }
    }
    if (rec == nullptr) {
      for (auto& r : released_records_) {
        if (!r.used) {
          rec = &r;
          break;
        }
      }
      if (rec == nullptr) {
        continue;  // unreachable: one slot per attachable object, every unseen one freed below
      }
      rec->used = true;
      rec->object_id = w.object_id;
      rec->epoch = w.epoch;
      rec->stamp_ns = w.stamp_ns;
      rec->opened_ns = now;
      // A release stamped at or before the last base motion froze the payload at a previous
      // station: the box no longer sits where the object does, so its window opens closed (a
      // plain obstacle), like the windows the motion itself closed.
      rec->closed = predates_base_motion(w.stamp_ns);
      if (rec->closed) {
        RCLCPP_WARN(this->get_logger(),
                    "safety.released_payload_closed object=%s reason=predates_base_motion: a "
                    "plain obstacle from here",
                    w.object_id.c_str());
      } else {
        RCLCPP_WARN(this->get_logger(),
                    "safety.released_payload object=%s by=%s: frozen in base, releasing and touch "
                    "links exempt until %g m clear or %g s",
                    w.object_id.c_str(), w.released_by_link.c_str(), release_clear_m_,
                    release_timeout_s_);
      }
    }
    rec->seen = true;
    // Frozen: the base-frame pose of a link FK never moves (any configuration gives it).
    if (!fk_done) {
      std::copy(q_meas_.begin(), q_meas_.end(), q_fk_.begin());
      for (const int d : collision_base_dofs_) {
        q_fk_[static_cast<std::size_t>(d)] = 0.0;
      }
      forward_kinematics(collision_model_, q_fk_.data(), q_fk_.size(), binding_scratch_);
      fk_done = true;
    }
    obj.pose_in_link = rigid_compose(
        binding_scratch_.link_world[static_cast<std::size_t>(obj.attach_link)], obj.pose_in_link);
    obj.attach_link = -1;
    obj.has_support_witness = false;
    attached_binding_[i].off_hand = "released";  // never a handover, no witness
    obj.release_hand_link = released_by;
    if (!rec->closed) {
      const char* why = nullptr;
      if (static_cast<double>(now - rec->opened_ns) >= release_timeout_s_ * 1e9) {
        why = "timeout";
      } else if (fresh && released_payload_clearance(collision_model_, binding_scratch_,
                                                     attached_model_, obj) > release_clear_m_) {
        why = "separation";
      }
      if (why != nullptr) {
        rec->closed = true;
        RCLCPP_INFO(
            this->get_logger(),
            "safety.released_payload_closed object=%s reason=%s: a plain obstacle from here",
            w.object_id.c_str(), why);
      }
    }
    if (rec->closed) {
      obj.release_hand_link = -1;
      obj.touch_count = 0;  // nothing is exempt against it any more
    }
  }
  for (auto& r : released_records_) {
    if (r.used && !r.seen) {
      r = ReleasedRecord{};  // the producer retired it
    }
  }
}

void SafetyKernelLifecycleNode::apply_tracked_release() {
  // ADR-0121 (API v3): only a loaded provider decides WHEN a bound payload is released (the
  // jaw-open / tracker-release rule lives in OpenRAL Pro's provider); the freeze, the window
  // and its close stay the kernel's own, below. Without a provider nothing is ever released.
  if (provider_ == nullptr) {
    return;
  }
  const std::int64_t now = this->now().nanoseconds();
  const bool fresh = measured_state_fresh();
  bool fk_done = false;
  const auto fk = [&]() {
    if (!fk_done) {
      std::copy(q_meas_.begin(), q_meas_.end(), q_fk_.begin());
      for (const int d : collision_base_dofs_) {
        q_fk_[static_cast<std::size_t>(d)] = 0.0;
      }
      forward_kinematics(collision_model_, q_fk_.data(), q_fk_.size(), binding_scratch_);
      fk_done = true;
    }
  };
  for (std::size_t i = 0; i < attached_model_.n_objects && i < bound_slot_.size(); ++i) {
    if (bound_slot_[i] < 0) {
      continue;
    }
    BoundPayload& e = bound_[static_cast<std::size_t>(bound_slot_[i])];
    AttachedObject& obj = attached_model_.objects[i];
    if (e.release == BoundPayload::Release::kHeld) {
      // A carried payload at a fresh measured state is frozen where its attach link holds it
      // (K3's verdict is quoted, not a precondition).
      if (!fresh || obj.attach_link < 0) {
        continue;
      }
      ReleaseQuery q;
      q.object = i;
      q.attached_model = &attached_model_;
      q.attached = &obj;
      q.object_id_hash = std::hash<std::string>{}(e.object_id);
      q.epoch = e.epoch;
      q.attach_link = obj.attach_link;
      q.on_hand = attached_binding_[i].off_hand == nullptr;
      q.q_measured = q_meas_.data();
      q.n_dof = q_meas_.size();
      q.now_ns = now;
      q.tracked = provider_tracked_.data();
      q.n_tracked = 0;
      for (std::size_t k = 0; k < tracked_n_ && q.n_tracked < provider_tracked_.size(); ++k) {
        provider_tracked_[q.n_tracked++] = tracked_view(tracked_[k]);
      }
      q.memory = &e.release_memory;
      if (provider_->release_payload(q) != ProviderVerdict::kTolerate) {
        continue;  // held: today's rules
      }
      fk();
      e.frozen = rigid_compose(
          binding_scratch_.link_world[static_cast<std::size_t>(obj.attach_link)], obj.pose_in_link);
      e.hand_link = obj.attach_link;
      e.release = BoundPayload::Release::kWindow;
      e.window_opened_ns = now;
      RCLCPP_WARN(this->get_logger(),
                  "safety.tracked_release object=%s epoch=%u by=provider:%s: frozen in base, hand "
                  "and touch links exempt until %g m clear or %g s (ADR-0121)",
                  e.object_id.c_str(), static_cast<unsigned>(e.epoch), provider_->name(),
                  release_clear_m_, release_timeout_s_);
      if (grasp_latched_ && grasp_latched_tracked_ && grasp_latched_object_ == e.object_id &&
          grasp_latched_epoch_ == e.epoch) {
        retire_grasp_declaration("tracked_release");
      }
    }
    // Released: the payload stays where it was let go, whatever the wire says.
    obj.attach_link = -1;
    obj.pose_in_link = e.frozen;
    obj.has_support_witness = false;
    attached_binding_[i].off_hand = "released";  // never a handover, no witness
    if (e.release == BoundPayload::Release::kWindow) {
      obj.release_hand_link = e.hand_link;
      const char* why = nullptr;
      if (static_cast<double>(now - e.window_opened_ns) >= release_timeout_s_ * 1e9) {
        why = "timeout";
      } else if (fresh) {
        fk();
        if (released_payload_clearance(collision_model_, binding_scratch_, attached_model_, obj) >
            release_clear_m_) {
          why = "separation";
        }
      }
      if (why != nullptr) {
        e.release = BoundPayload::Release::kClosed;
        RCLCPP_INFO(this->get_logger(),
                    "safety.tracked_release_closed object=%s epoch=%u reason=%s: a plain "
                    "obstacle from here",
                    e.object_id.c_str(), static_cast<unsigned>(e.epoch), why);
      }
    }
    if (e.release == BoundPayload::Release::kClosed) {
      obj.release_hand_link = -1;
      obj.touch_count = 0;  // nothing is exempt against it any more
      // The frozen box hands over to the map once the map carries the object: the
      // tracker no longer calls this (id, epoch) bound or released (the two statuses the
      // octomap bridge clears an identity's cells for) and the map has cells inside the box.
      // Latched: a hand occluding it on a regrasp must not bring a stale box back around the
      // fingers (Spark R263, 2026-10-22: the orange's frozen box blocked the regrasp for 16 s).
      // Neither, and the box stays. Safety-WG review owed.
      if (!e.in_map && tracked_n_ > 0 && tracked_stream_fresh()) {
        bool cleared = false;
        for (std::size_t k = 0; k < tracked_n_; ++k) {
          const bool bound = tracked_[k].live && !tracked_[k].exemptible;
          cleared = cleared || ((tracked_[k].released || bound) && tracked_[k].epoch == e.epoch &&
                                tracked_[k].object_id == e.object_id);
        }
        std::size_t cover = 0;
        for (int p = 0; !cleared && p < obj.prim_count; ++p) {
          const AttachedPrimitive& prim =
              attached_model_.primitives[static_cast<std::size_t>(obj.prim_first + p)];
          const Vec3 half = prim.kind == AttachedShapeKind::kBox
                                ? prim.half_extents
                                : Vec3{prim.radius, prim.radius, prim.radius + prim.half_length};
          cover +=
              tracked_box_cover(voxel_grid_, rigid_compose(e.frozen, prim.pose_in_object), half);
        }
        if (!cleared && tracked_cover_sufficient(cover, 0)) {
          e.in_map = true;
          RCLCPP_INFO(this->get_logger(),
                      "safety.tracked_release_in_map object=%s epoch=%u cells=%zu: the map "
                      "carries it, the frozen box is dropped",
                      e.object_id.c_str(), static_cast<unsigned>(e.epoch), cover);
        }
      }
      if (e.in_map) {
        obj.prim_count = 0;
      }
    }
  }
}

bool SafetyKernelLifecycleNode::grasp_identity_armed() const noexcept {
  // The live region, or the current declaration's identity having armed before
  // and merely failing its last check (a stale measurement, a passing frame
  // refusal): an edge that ends the scene the region was measured in retires it
  // either way, so it cannot re-arm on the next fresh measurement (HZ-0115-3).
  return grasp_region_.valid ||
         (!grasp_declaration_target_.empty() && grasp_armed_target_ == grasp_declaration_target_ &&
          grasp_armed_stamp_ns_ == grasp_declaration_stamp_ns_);
}

void SafetyKernelLifecycleNode::retire_grasp_declaration(const char* reason, LateLines* late) {
  std::optional<LateLines> here;  // outside a check: written when this returns
  LateLines& lines = late != nullptr ? *late : here.emplace(this->get_logger());
  lines.info("safety.%s reason=%s target=%s",
             grasp_region_.valid ? "grasp_region_dropped" : "grasp_declaration_retired", reason,
             grasp_declaration_target_.c_str());
  grasp_region_ = GraspTargetRegion{};
  voxel_grid_.grasp_region = GraspTargetRegion{};
  // #418 K6: the latched handover's tracked identity retires with it (a no-op
  // when already held), so the same (id, epoch) is never a handover again.
  if (grasp_latched_ && grasp_latched_tracked_) {
    tracked_retired_.insert(std::hash<std::string>{}(grasp_latched_object_), grasp_latched_epoch_);
  }
  const bool evicted = grasp_retired_.insert(std::hash<std::string>{}(grasp_declaration_target_),
                                             grasp_declaration_stamp_ns_);
  if (evicted && !grasp_retired_overflow_logged_) {
    grasp_retired_overflow_logged_ = true;
    lines.warn("safety.grasp_retired_overflow capacity=%zu target=%s: the oldest retired "
               "identity was evicted (still bounded by its goal's timeout_s)",
               kGraspRetiredCapacity, grasp_declaration_target_.c_str());
  }
}

void SafetyKernelLifecycleNode::ingest_grasp_declaration(
    const openral_msgs::msg::WorldStateStamped& msg) {
  const bool was_valid = grasp_region_.valid;
  const bool was_handover = grasp_region_.handover;
  const std::string previous_target = grasp_declaration_target_;
  grasp_region_ = GraspTargetRegion{};
  grasp_declaration_stamp_ns_ = 0;
  grasp_declaration_timeout_s_ = 0.0;
  grasp_declaration_target_.clear();
  grasp_declaration_refused_ = false;

  const auto announce_dropped = [&](const char* reason) {
    grasp_region_refusal_reason_.clear();
    grasp_region_refusal_target_.clear();
    if (was_valid) {
      RCLCPP_INFO(this->get_logger(), "safety.grasp_region_dropped reason=%s target=%s", reason,
                  previous_target.c_str());
    }
  };
  if (!msg.grasp_declaration_valid) {
    announce_dropped("no_declaration");
    return;
  }
  const auto& declaration = msg.grasp_declaration;
  // Attributability first (HZ-0115-2): recorded before any arming decision, so
  // a declaration that never armed is still reconstructible from the trace.
  grasp_declaration_target_ = declaration.target_id;
  grasp_declaration_stamp_ns_ = declaration.stamp_ns;
  grasp_declaration_timeout_s_ = declaration.timeout_s;
  // Has this declaration (target, stamp) latched at a handover? Then its pick is
  // under way: the box is frozen (below), and the declaration losing its region
  // or being retracted ends the pick — it retires rather than merely dropping,
  // so the same identity can never re-arm against a later attachment (HZ-0115-3).
  const bool latched_declaration = grasp_latched_ &&
                                   grasp_latched_target_ == declaration.target_id &&
                                   grasp_latched_stamp_ns_ == declaration.stamp_ns;
  if (!declaration.active) {
    announce_dropped("retracted");
    if (latched_declaration) {
      retire_grasp_declaration("retracted");
    }
    return;
  }
  if (grasp_retired_.contains(std::hash<std::string>{}(declaration.target_id),
                              declaration.stamp_ns)) {
    // The heartbeat of a declaration the kernel already retired — this pick's
    // or any earlier pick's of the goal: it does not re-arm. Only a new
    // declaration can (HZ-0115-3).
    announce_dropped("retired");
    return;
  }
  if (predates_base_motion(declaration.stamp_ns) ||
      (declaration.region_valid && predates_base_motion(declaration.region.stamp_ns))) {
    // Station mode: declared (or measured) at a station the base has since left.
    announce_dropped("base_moved");
    return;
  }
  if (!declaration.region_valid) {
    // Dispatch's own publication, and the state before the producer measures:
    // a declaration with no region exempts nothing. After its handover, the
    // producer dropping the region (its DETACH) ends the pick.
    announce_dropped("no_region");
    if (latched_declaration) {
      retire_grasp_declaration("no_region");
    }
    return;
  }
  const auto& region = declaration.region;
  const auto reject = [&](const char* reason) {
    // A producer error refuses the message's workspace too (#349 review E); a stale
    // measurement is no error, the workspace carries its own confirmation stamp.
    grasp_declaration_refused_ = std::strcmp(reason, "region_stale") != 0;
    if (was_valid) {
      RCLCPP_INFO(this->get_logger(), "safety.grasp_region_dropped reason=%s target=%s", reason,
                  previous_target.c_str());
    }
    if (grasp_region_refusal_reason_ == reason &&
        grasp_region_refusal_target_ == declaration.target_id) {
      return;
    }
    grasp_region_refusal_reason_ = reason;
    grasp_region_refusal_target_ = declaration.target_id;
    RCLCPP_WARN(this->get_logger(),
                "safety.grasp_region_rejected reason=%s target=%s links=%zu half_m=%g,%g,%g "
                "region_frame=%s grid_frame=%s rskill=%s trace=%s evidence=%s",
                reason, declaration.target_id.c_str(), declaration.contact_links.size(),
                region.half_extents.x, region.half_extents.y, region.half_extents.z,
                region.frame_id.c_str(), voxel_frame_id_.c_str(), declaration.rskill_id.c_str(),
                declaration.trace_id.c_str(), region.evidence_ref.c_str());
  };
  // The grasp claim itself was wrong (not a release): its workspace goes with it.
  const auto note_wrong_claim = [&]() {
    grasp_wrong_claim_ = true;
    grasp_wrong_claim_hash_ = std::hash<std::string>{}(declaration.target_id);
    grasp_wrong_claim_stamp_ns_ = declaration.stamp_ns;
  };
  if (declaration.target_id.empty()) {
    reject("no_target");
    return;
  }
  if (!std::isfinite(declaration.timeout_s) || declaration.timeout_s <= 0.0 ||
      declaration.timeout_s > kMaxGraspDeclarationTimeoutS) {
    reject("timeout_out_of_range");
    return;
  }
  if (voxel_frame_id_.empty() || region.frame_id != voxel_frame_id_) {
    reject("frame_mismatch");
    return;
  }
  if (!region.geometry.empty()) {
    reject("geometry_not_supported");  // v1: a grasp region is a box only
    return;
  }
  // Measurement age. Exempt once this declaration has latched at its handover
  // edge: the box is frozen there (producer updates are ignored), the fingers
  // occlude the target so nothing can re-measure it, and the exemption is
  // bounded instead by the carried payload's measured origin staying in the
  // latched box, the stream deadline and timeout_s. Requiring a fresh
  // re-measurement would retire a valid handover with the fingers closed on
  // the target. Up to and including the handover edge the box must be fresh.
  if (!latched_declaration && !region_measurement_fresh(region.stamp_ns, grasp_region_max_age_s_)) {
    reject("region_stale");
    return;
  }
  // The declaration's contact links must be a non-empty subset of the
  // launch-derived allowlist; the exempt mask is exactly that subset. One name
  // off the allowlist refuses the whole declaration rather than trimming it: a
  // producer naming a link the deployment never allowed is not one to trust
  // with the rest (HZ-0115-5).
  if (declaration.contact_links.empty()) {
    reject("no_contact_links");
    return;
  }
  std::bitset<kMaxGraspMaskLinks> mask;
  for (const auto& name : declaration.contact_links) {
    const auto it = std::find(collision_link_names_.begin(), collision_link_names_.end(), name);
    const auto index = static_cast<std::size_t>(it - collision_link_names_.begin());
    if (it == collision_link_names_.end() || index >= kMaxGraspMaskLinks ||
        !grasp_allowlist_[index]) {
      reject("link_not_allowed");
      return;
    }
    mask.set(index);
  }
  // The other jaw of the same gripper: a link posed from the SAME joint column
  // as a declared contact link (the follower finger, a `kMimic*` link of the
  // gripper joint, or the leader when the producer named the follower) is the
  // same hand's finger and is exempt with it — the exemption is per gripper,
  // not per jaw. Only an allowlisted link joins; one off the allowlist stays
  // checked (and fails the declaration if named, above).
  for (std::size_t c = 0; c < kMaxGraspMaskLinks && c < collision_model_.n_links; ++c) {
    const int d = collision_model_.dof_index[c];
    if (!mask[c] || d < 0) {
      continue;
    }
    for (std::size_t k = 0; k < kMaxGraspMaskLinks && k < collision_model_.n_links; ++k) {
      if (collision_model_.dof_index[k] == d && grasp_allowlist_[k]) {
        mask.set(k);
      }
    }
  }
  // One hand per declaration. The producer may infer the target from the
  // robot's own approach instead of a named one, and it arms one hand at a
  // time; the kernel holds it to that rather than trusting it (HZ-0115-12).
  if (!grasp_links_one_hand(collision_model_.parent, grasp_allowlist_, mask)) {
    reject("links_span_hands");
    return;
  }
  const Transform pose = transform_from_translation_quat(
      region.pose.position.x, region.pose.position.y, region.pose.position.z,
      region.pose.orientation.x, region.pose.orientation.y, region.pose.orientation.z,
      region.pose.orientation.w);
  const Vec3 half{region.half_extents.x, region.half_extents.y, region.half_extents.z};
  const GraspRegionStatus status = is_unit_quaternion(region.pose.orientation)
                                       ? ingest_grasp_region(pose, half, mask, grasp_region_)
                                       : GraspRegionStatus::kBadPose;
  if (status != GraspRegionStatus::kOk) {
    reject(grasp_region_status_reason(status));
    return;
  }
  // Handover: the declared object (or, for an empty object_id, the first one
  // carried on the declaring gripper) is attached. From here the per-candidate
  // rule applies — the exemption lives only while that payload's origin stays
  // in the region. Only an attachment on the declaring gripper's own chain can
  // be the handover: its attach link is a declared contact link or an ancestor
  // of one, and never the collision root (a released payload frozen in the
  // base frame, `freeze_released_attachment`, is attached there, and the root
  // is an ancestor of every link). Bimanual: the other hand's payload is on
  // neither chain, so it can neither stand in for the handover nor keep it.
  const std::string* attached_on_gripper = nullptr;
  const char* binding_refusal = nullptr;
  const std::size_t objects = attached_model_.n_objects;
  for (std::size_t i = 0; i < objects && i < attached_labels_.size(); ++i) {
    if (!attachment_on_grasp_chain(attached_model_.objects[i].attach_link, mask)) {
      continue;
    }
    attached_on_gripper = &attached_labels_[i];
    if (declaration.object_id.empty() || attached_labels_[i] == declaration.object_id) {
      // #418 K3/K6: a tracked binding is the handover only while it is at the
      // hand, and never under a (id, epoch) a past handover retired.
      const AttachedBinding& binding = attached_binding_[i];
      if (binding.off_hand != nullptr) {
        binding_refusal = "binding_off_hand";
      } else if (binding.tracked &&
                 tracked_retired_.contains(std::hash<std::string>{}(attached_labels_[i]),
                                           binding.epoch)) {
        binding_refusal = "object_retired";
      } else {
        grasp_region_.handover = true;
        grasp_region_.object_index = i;
      }
      break;
    }
  }
  if (binding_refusal != nullptr) {
    // A claim the kernel cannot verify: refused and retired for good (only a
    // new declaration re-arms), its workspace with it. The payload itself stays
    // a checked payload.
    RCLCPP_WARN(this->get_logger(),
                "safety.grasp_region_rejected reason=%s target=%s object=%s rskill=%s trace=%s",
                binding_refusal, declaration.target_id.c_str(), attached_on_gripper->c_str(),
                declaration.rskill_id.c_str(), declaration.trace_id.c_str());
    note_wrong_claim();
    retire_grasp_declaration(binding_refusal);
    return;
  }
  if (latched_declaration && !grasp_region_.handover) {
    // This declaration's handover latched, and nothing is attached on the
    // declaring chain any more: the gripper released its payload. The pick is
    // over even when the attachment set is not empty — the other hand still
    // holds, or the released payload is frozen on the base through its release
    // window — so the declaration retires now (HZ-0115-3), not at timeout_s.
    retire_grasp_declaration("released");
    return;
  }
  if (attached_on_gripper != nullptr && !grasp_region_.handover) {
    // The declaring gripper attached something the declaration does not name.
    // Whatever it grasped, it is not the scene the region was measured for, and
    // without a handover the exemption would live on to timeout_s. Fail closed:
    // retire it for good (HZ-0115-3: only a new declaration re-arms). A
    // producer contradicting the attachment stream is a rejection, not a
    // routine disarm, so it is WARNed with what was declared vs attached. Once
    // per declaration: its later heartbeats take the `retired` path above.
    RCLCPP_WARN(this->get_logger(),
                "safety.grasp_region_rejected reason=handover_object_mismatch target=%s "
                "object=%s attached=%s rskill=%s trace=%s",
                declaration.target_id.c_str(), declaration.object_id.c_str(),
                attached_on_gripper->c_str(), declaration.rskill_id.c_str(),
                declaration.trace_id.c_str());
    note_wrong_claim();
    retire_grasp_declaration("handover_object_mismatch");
    return;
  }
  // Latch at the handover edge: the first snapshot that sees the declared object
  // attached freezes the box for this (target, stamp). Later snapshots of the
  // same declaration keep the latched box whatever region they carry — the
  // producer cannot extend the exemption by moving the box with the payload.
  // Before any handover the region still updates on every snapshot.
  if (grasp_latched_ && grasp_latched_target_ == declaration.target_id &&
      grasp_latched_stamp_ns_ == declaration.stamp_ns) {
    // The latch froze who the box exempts as well as where it is: the same
    // (target, stamp) naming the other hand, or another object that happens to
    // sit in the frozen box, is not the pick that latched. Fail closed.
    const std::string& held = attached_labels_[grasp_region_.object_index];
    if (grasp_region_.link_mask != grasp_latched_region_.link_mask ||
        held != grasp_latched_object_ ||
        attached_binding_[grasp_region_.object_index].epoch != grasp_latched_epoch_) {
      RCLCPP_WARN(this->get_logger(),
                  "safety.grasp_region_rejected reason=latch_mismatch target=%s latched_object=%s "
                  "object=%s latched_links=%zu links=%zu rskill=%s trace=%s",
                  declaration.target_id.c_str(), grasp_latched_object_.c_str(), held.c_str(),
                  grasp_latched_region_.link_mask.count(), grasp_region_.link_mask.count(),
                  declaration.rskill_id.c_str(), declaration.trace_id.c_str());
      note_wrong_claim();
      retire_grasp_declaration("latch_mismatch");
      return;
    }
    double moved = 0.0;
    for (std::size_t k = 0; k < 9; ++k) {
      moved = std::max(moved, std::abs(grasp_region_.pose.r[k] - grasp_latched_region_.pose.r[k]));
    }
    const Vec3& t = grasp_region_.pose.t;
    const Vec3& lt = grasp_latched_region_.pose.t;
    const Vec3& h = grasp_region_.half_extents;
    const Vec3& lh = grasp_latched_region_.half_extents;
    moved = std::max({moved, std::abs(t.x - lt.x), std::abs(t.y - lt.y), std::abs(t.z - lt.z),
                      std::abs(h.x - lh.x), std::abs(h.y - lh.y), std::abs(h.z - lh.z)});
    if (moved > kGraspRegionLatchNoise && !grasp_latched_moved_warned_) {
      grasp_latched_moved_warned_ = true;
      RCLCPP_WARN(this->get_logger(),
                  "safety.grasp_region_moved_after_handover target=%s max_delta=%g ignored",
                  declaration.target_id.c_str(), moved);
    }
    grasp_region_.pose = grasp_latched_region_.pose;
    grasp_region_.half_extents = grasp_latched_region_.half_extents;
  } else if (grasp_region_.handover) {
    grasp_latched_ = true;
    grasp_latched_target_ = declaration.target_id;
    grasp_latched_stamp_ns_ = declaration.stamp_ns;
    grasp_latched_region_ = grasp_region_;
    grasp_latched_object_ = attached_labels_[grasp_region_.object_index];
    grasp_latched_epoch_ = attached_binding_[grasp_region_.object_index].epoch;
    grasp_latched_tracked_ = attached_binding_[grasp_region_.object_index].tracked;
    grasp_latched_moved_warned_ = false;
    RCLCPP_INFO(this->get_logger(), "safety.grasp_region_latched target=%s at handover",
                declaration.target_id.c_str());
  }
  grasp_region_refusal_reason_.clear();
  grasp_region_refusal_target_.clear();
  grasp_region_stamp_ns_ = region.stamp_ns;
  grasp_armed_target_ = declaration.target_id;
  grasp_armed_stamp_ns_ = declaration.stamp_ns;
  if (!was_valid || previous_target != declaration.target_id) {
    RCLCPP_INFO(this->get_logger(),
                "safety.grasp_region_armed target=%s links=%zu half_m=%g,%g,%g rskill=%s trace=%s "
                "evidence=%s",
                declaration.target_id.c_str(), mask.count(), half.x, half.y, half.z,
                declaration.rskill_id.c_str(), declaration.trace_id.c_str(),
                region.evidence_ref.c_str());
  }
  if (grasp_region_.handover && !was_handover) {
    RCLCPP_INFO(this->get_logger(), "safety.grasp_region_handover target=%s object=%s",
                declaration.target_id.c_str(),
                attached_labels_[grasp_region_.object_index].c_str());
  }
}

void SafetyKernelLifecycleNode::ingest_tracked_declaration_key(
    const openral_msgs::msg::WorldStateStamped& msg) {
  tracked_decl_active_ = false;
  if (!msg.grasp_declaration_valid) {
    return;
  }
  const auto& d = msg.grasp_declaration;
  // The same identity rules as the region path: active, a target, a bounded
  // backstop, and never a declaration the kernel retired (HZ-0115-3).
  if (!d.active || d.target_id.empty() || !std::isfinite(d.timeout_s) || d.timeout_s <= 0.0 ||
      d.timeout_s > kMaxGraspDeclarationTimeoutS ||
      grasp_retired_.contains(std::hash<std::string>{}(d.target_id), d.stamp_ns) ||
      predates_base_motion(d.stamp_ns)) {
    return;
  }
  // The tracker's `declaration_key(target_id, stamp_ns)`: "<target_id>@<stamp_ns>".
  tracked_decl_key_ = d.target_id + "@" + std::to_string(d.stamp_ns);
  tracked_decl_key_hash_ = std::hash<std::string>{}(tracked_decl_key_);
  tracked_decl_stamp_ns_ = d.stamp_ns;
  tracked_decl_timeout_s_ = d.timeout_s;
  tracked_decl_active_ = true;
}

bool SafetyKernelLifecycleNode::refresh_tracked_cover(LateLines& late) {
  const bool frame_ok = !voxel_frame_id_.empty() && tracked_set_frame_ == voxel_frame_id_;
  if (tracked_cover_dirty_) {
    // Once per grid (or set): the kernel's own cover check, on its own grid.
    const std::int64_t now = this->now().nanoseconds();
    const auto max_age_ns = static_cast<std::int64_t>(grasp_region_max_age_s_ * 1e9);
    bool fk_done = false;
    std::array<CoverPass, kMaxTrackedObjects> next{};
    std::size_t next_n = 0;
    for (std::size_t k = 0; k < tracked_n_; ++k) {
      TrackedEntry& e = tracked_[k];
      const bool usable = frame_ok && !voxel_overflow_;
      e.cover_ok = usable && tracked_cover_sufficient(
                                 tracked_box_cover(voxel_grid_, e.box.pose, e.box.half_extents),
                                 e.visible_cells);
      const CoverPass* prev = nullptr;
      for (std::size_t p = 0; p < cover_pass_n_; ++p) {
        if (cover_pass_[p].id_hash == e.id_hash && cover_pass_[p].epoch == e.epoch) {
          prev = &cover_pass_[p];
        }
      }
      CoverPass rec{e.id_hash, e.epoch, e.cover_ok ? now : 0, false};
      // ADR-0121 (API v3): the provider may hold a cover the kernel no longer measures, inside the
      // kernel's own bounds — a usable grid, a pass of the kernel's OWN check within
      // `grasp_region_max_age_s`, never re-stamped, a fresh measured state.
      if (!e.cover_ok && usable && provider_ != nullptr && prev != nullptr && prev->pass_ns > 0 &&
          now - prev->pass_ns >= 0 && now - prev->pass_ns <= max_age_ns && measured_state_fresh()) {
        if (!fk_done) {
          std::copy(q_meas_.begin(), q_meas_.end(), q_fk_.begin());
          for (const int d : collision_base_dofs_) {
            q_fk_[static_cast<std::size_t>(d)] = 0.0;
          }
          forward_kinematics(collision_model_, q_fk_.data(), q_fk_.size(), binding_scratch_);
          fk_done = true;
        }
        CoverHoldQuery q;
        q.object = tracked_view(e);
        q.last_pass_ns = prev->pass_ns;
        q.now_ns = now;
        q.max_age_ns = max_age_ns;
        q.measured = &binding_scratch_;
        q.workspace = workspace_live() ? &workspace_region_ : nullptr;
        q.resolution = voxel_grid_.resolution;
        if (provider_->hold_cover(q) == ProviderVerdict::kTolerate) {
          e.cover_ok = true;
          rec.pass_ns = prev->pass_ns;  // never re-stamped: the hold ends at the age bound
          rec.held = true;
          if (!prev->held) {
            late.warn("safety.exemption_provider_cover_held provider=%s object=%s epoch=%u "
                      "last_pass_age_s=%.3f max_age_s=%.3f (ADR-0121)",
                      provider_->name(), e.object_id.c_str(), e.epoch,
                      static_cast<double>(now - prev->pass_ns) * 1e-9, grasp_region_max_age_s_);
          }
        }
      }
      if (rec.pass_ns > 0 && next_n < next.size()) {
        next[next_n++] = rec;
      }
    }
    cover_pass_ = next;
    cover_pass_n_ = next_n;
    tracked_cover_dirty_ = false;
  }
  return frame_ok;
}

bool SafetyKernelLifecycleNode::tracked_stream_fresh() const noexcept {
  const double age_s = (this->now() - attached_stamp_).seconds();
  return attached_received_ && !attached_overflow_ && age_s >= 0.0 &&
         age_s <= attached_collision_deadline_s_;
}

bool SafetyKernelLifecycleNode::tracked_declaration_live() const noexcept {
  const std::int64_t elapsed_ns = this->now().nanoseconds() - tracked_decl_stamp_ns_;
  return tracked_decl_active_ && elapsed_ns >= 0 &&
         elapsed_ns <= static_cast<std::int64_t>(tracked_decl_timeout_s_ * 1e9) &&
         tracked_stream_fresh();
}

void SafetyKernelLifecycleNode::refresh_static_cells() {
  if (static_points_.empty()) {
    return;
  }
  const VoxelGrid& g = voxel_grid_;
  const VoxelGrid& c = static_cells_for_;
  bool same = static_cells_for_valid_ && g.sx == c.sx && g.sy == c.sy && g.sz == c.sz &&
              g.resolution == c.resolution && g.pose.t.x == c.pose.t.x &&
              g.pose.t.y == c.pose.t.y && g.pose.t.z == c.pose.t.z;
  for (int i = 0; same && i < 9; ++i) {
    same = g.pose.r[i] == c.pose.r[i];
  }
  if (same) {
    return;
  }
  static_cells_for_ = voxel_grid_;
  static_cells_for_.occupancy = nullptr;
  static_cells_for_valid_ = true;
  // The file names cells of the base frame's `resolution` lattice (the launch
  // writes one centre per cell the bridge marks; a fixed-base octree accumulates
  // in the base frame). On any other lattice a centre could land in a
  // neighbouring cell, which would explain a cell that is not static: none then.
  const auto on_lattice = [&](double v) {
    const double k = v / g.resolution;
    return std::isfinite(k) && std::fabs(k - std::round(k)) <= 1e-6;
  };
  bool aligned = on_lattice(g.pose.t.x) && on_lattice(g.pose.t.y) && on_lattice(g.pose.t.z);
  for (int i = 0; aligned && i < 9; ++i) {
    aligned = std::fabs(g.pose.r[i] - ((i % 4 == 0) ? 1.0 : 0.0)) <= 1e-9;
  }
  static_cells_lattice_ok_ = aligned;
  if (!aligned) {
    static_cells_marked_ = 0;
    RCLCPP_WARN(this->get_logger(),
                "safety.workspace_static_cells refused reason=lattice: the grid is not the base "
                "frame's %g m lattice, so no cell is explained as declared static geometry",
                g.resolution);
    return;
  }
  static_cells_marked_ = mark_static_cells(voxel_grid_, static_points_, static_cells_.data(),
                                           static_cells_.size(), kExplainedStaticPadCells);
  RCLCPP_INFO(this->get_logger(),
              "safety.workspace_static_cells marked=%zu of %zu points (+%zu cell pad)",
              static_cells_marked_, static_points_.size(), kExplainedStaticPadCells);
}

bool SafetyKernelLifecycleNode::load_static_points(const std::string& path, std::vector<Vec3>& out,
                                                   std::string& error) {
  // The octomap bridge's `load_points_file` format: one `x y z` per line, blank
  // lines and `#` comments skipped; anything else refuses the whole file.
  out.clear();
  std::ifstream in(path);
  if (!in) {
    error = "cannot open " + path;
    return false;
  }
  std::string line;
  std::size_t lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const auto first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    std::istringstream fields(line);
    Vec3 p{};
    if (!(fields >> p.x >> p.y >> p.z) || !std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(p.z)) {
      error = path + ":" + std::to_string(lineno) + ": expected three finite numbers";
      out.clear();
      return false;
    }
    out.push_back(p);
  }
  if (out.empty()) {
    error = path + ": no points";
    return false;
  }
  return true;
}

bool SafetyKernelLifecycleNode::attachment_on_grasp_chain(
    int attach_link, const std::bitset<kMaxGraspMaskLinks>& mask) const noexcept {
  const auto& parent = collision_model_.parent;
  if (attach_link < 0 || static_cast<std::size_t>(attach_link) >= parent.size()) {
    return false;
  }
  const auto a = static_cast<std::size_t>(attach_link);
  if (a < kMaxGraspMaskLinks && mask[a]) {
    return true;  // attached to a declared contact link itself
  }
  if (parent[a] < 0) {
    return false;  // the root: every link's ancestor, and where released payloads are frozen
  }
  // Is `attach_link` an ancestor of a declared contact link? Parents index
  // below their children, so each walk ends at the root in < n_links steps.
  for (std::size_t c = 0; c < kMaxGraspMaskLinks && c < parent.size(); ++c) {
    if (!mask[c]) {
      continue;
    }
    for (int l = parent[c]; l >= 0; l = parent[static_cast<std::size_t>(l)]) {
      if (l == attach_link) {
        return true;
      }
    }
  }
  return false;
}

bool SafetyKernelLifecycleNode::grasp_declaration_live() const noexcept {
  if (!grasp_region_.valid || grasp_declaration_timeout_s_ <= 0.0) {
    return false;
  }
  const std::int64_t now_ns = this->now().nanoseconds();
  // Backstop and future stamps, exactly as for the place declaration.
  const std::int64_t elapsed_ns = now_ns - grasp_declaration_stamp_ns_;
  if (elapsed_ns < 0 ||
      elapsed_ns > static_cast<std::int64_t>(grasp_declaration_timeout_s_ * 1e9)) {
    return false;
  }
  // The stream that carries the region must itself be fresh. Stale means no
  // exemption — never a drop by itself; with attached checking on, the
  // attachment gate has already refused the chunk before this is read.
  const double age_s = (this->now() - attached_stamp_).seconds();
  if (!(attached_received_ && !attached_overflow_ && age_s >= 0.0 &&
        age_s <= attached_collision_deadline_s_)) {
    return false;
  }
  // The region's own measurement, ageing between messages; not applied once
  // the handover has latched the box (see ingest_grasp_declaration).
  return grasp_region_.handover ||
         region_measurement_fresh(grasp_region_stamp_ns_, grasp_region_max_age_s_);
}

void SafetyKernelLifecycleNode::drop_workspace(const char* reason) {
  if (workspace_region_.valid) {
    RCLCPP_INFO(this->get_logger(), "safety.workspace_region_dropped reason=%s target=%s", reason,
                workspace_target_.c_str());
    if (!workspace_contact_enabled_ && provider_ != nullptr) {
      // A provider owns #349 (ADR-0121): the in-tree counters are idle, so name the owner and
      // its tolerated pairs (since load) rather than a misleading pairs=0.
      RCLCPP_INFO(
          this->get_logger(),
          "safety.workspace_contact_summary target=%s owner=provider:%s provider_pairs=%llu",
          workspace_target_.c_str(), provider_->name(),
          static_cast<unsigned long long>(provider_pairs_total_));
    } else {
      RCLCPP_INFO(
          this->get_logger(),
          "safety.workspace_contact_summary target=%s pairs=%llu max_depth_mm=%.1f "
          "max_speed_mps=%.3f max_speed_source=%s max_mps=%g max_lead_m=%.3f "
          "lead_bound_m=%g",
          workspace_target_.c_str(), static_cast<unsigned long long>(workspace_pairs_total_),
          workspace_pairs_total_ > 0 ? std::max(0.0, -workspace_min_distance_total_) * 1e3 : 0.0,
          workspace_speed_max_seen_, workspace_speed_max_measured_ ? "measured" : "commanded",
          workspace_max_speed_mps_, workspace_lead_max_seen_, workspace_max_lead_m_);
    }
    clear_workspace_commands(ResetReason::kDeclarationChanged);  // start the chain afresh
  }
  workspace_region_ = WorkspaceContactRegion{};
  voxel_grid_.workspace_region = WorkspaceContactRegion{};
  workspace_pairs_total_ = 0;
  workspace_min_distance_total_ = std::numeric_limits<double>::infinity();
  workspace_speed_max_seen_ = 0.0;
  workspace_speed_max_measured_ = false;
  workspace_lead_max_seen_ = 0.0;
}

void SafetyKernelLifecycleNode::ingest_workspace_contact(
    const openral_msgs::msg::WorldStateStamped& msg) {
  const std::string previous_target = workspace_target_;
  const bool was_valid = workspace_region_.valid;
  // A refusal the producer keeps re-sending is a standing state: WARN once per
  // change of (reason, target), drop silently after.
  const auto reject = [&](const char* reason, const std::string& target) {
    drop_workspace(reason);
    const std::string key = std::string(reason) + ":" + target;
    if (workspace_refusal_reason_ == key) {
      return;
    }
    workspace_refusal_reason_ = key;
    RCLCPP_WARN(this->get_logger(), "safety.workspace_region_rejected reason=%s target=%s", reason,
                target.c_str());
  };
  if (!msg.grasp_declaration_valid) {
    drop_workspace("no_declaration");
    return;
  }
  const auto& declaration = msg.grasp_declaration;
  if (!declaration.active) {
    drop_workspace("retracted");
    return;
  }
  if (!declaration.workspace_region_valid) {
    drop_workspace("no_workspace");
    workspace_refusal_reason_.clear();
    return;
  }
  if (grasp_declaration_refused_) {
    // The kernel refused this declaration's grasp part (e.g. a link off the
    // allowlist): the same producer's workspace is not trusted either (#349 review E).
    reject("grasp_refused", declaration.target_id);
    return;
  }
  if (grasp_wrong_claim_ &&
      grasp_wrong_claim_hash_ == std::hash<std::string>{}(declaration.target_id) &&
      grasp_wrong_claim_stamp_ns_ == declaration.stamp_ns) {
    // Retired because its grasp claim was wrong (the gripper holds another object, or
    // the latched pick changed): the workspace it armed goes too, for good. A correct
    // handover's retirement keeps it (p12_mix04, above).
    reject("grasp_claim_wrong", declaration.target_id);
    return;
  }
  if (declaration.target_id.empty()) {
    reject("no_target", declaration.target_id);
    return;
  }
  if (!std::isfinite(declaration.timeout_s) || declaration.timeout_s <= 0.0 ||
      declaration.timeout_s > kMaxGraspDeclarationTimeoutS) {
    reject("timeout_out_of_range", declaration.target_id);
    return;
  }
  const std::int64_t elapsed_ns = this->now().nanoseconds() - declaration.stamp_ns;
  if (elapsed_ns < 0 || elapsed_ns > static_cast<std::int64_t>(declaration.timeout_s * 1e9)) {
    drop_workspace("expired");
    return;
  }
  if (predates_base_motion(declaration.stamp_ns) ||
      predates_base_motion(declaration.workspace_region.stamp_ns)) {
    reject("base_moved", declaration.target_id);  // station mode: a previous station's box
    return;
  }
  // A retired identity (handover exit, a release) ends its GRASP REGION, which
  // belonged to that pick — not the workspace (a REFUSED grasp part does, above): carry, place and
  // a regrasp happen in the same declared, map-confirmed workspace (#349 p12_mix04 / p12_mix07
  // stopped right after a handover_exit / detach dropped it). The workspace ends
  // with the declaration itself: retraction, expiry, a stale confirmation.
  const std::size_t target_hash = std::hash<std::string>{}(declaration.target_id);
  const auto& region = declaration.workspace_region;
  if (voxel_frame_id_.empty() || region.frame_id != voxel_frame_id_) {
    reject("frame_mismatch", declaration.target_id);
    return;
  }
  if (!region.geometry.empty()) {
    reject("geometry_not_supported", declaration.target_id);
    return;
  }
  if (!region_measurement_fresh(region.stamp_ns, grasp_region_max_age_s_)) {
    reject("region_stale", declaration.target_id);
    return;
  }
  const Transform pose = transform_from_translation_quat(
      region.pose.position.x, region.pose.position.y, region.pose.position.z,
      region.pose.orientation.x, region.pose.orientation.y, region.pose.orientation.z,
      region.pose.orientation.w);
  const Vec3 half{region.half_extents.x, region.half_extents.y, region.half_extents.z};
  WorkspaceContactRegion candidate;
  const GraspRegionStatus status =
      is_unit_quaternion(region.pose.orientation)
          ? ingest_workspace_region(
                pose, half, workspace_contact_enabled_ ? workspace_links_ : provider_link_bits_,
                workspace_max_speed_mps_, workspace_max_lead_m_, candidate)
          : GraspRegionStatus::kBadPose;
  if (status != GraspRegionStatus::kOk) {
    reject(grasp_region_status_reason(status), declaration.target_id);
    return;
  }
  if (was_valid && previous_target != declaration.target_id) {
    drop_workspace("target_changed");  // the summary belongs to the previous identity
  }
  const bool announce = !workspace_region_.valid;
  workspace_region_ = candidate;
  workspace_region_stamp_ns_ = region.stamp_ns;
  workspace_declaration_stamp_ns_ = declaration.stamp_ns;
  workspace_declaration_timeout_s_ = declaration.timeout_s;
  workspace_target_ = declaration.target_id;
  workspace_target_hash_ = target_hash;
  workspace_refusal_reason_.clear();
  if (announce) {
    clear_workspace_commands(ResetReason::kDeclarationChanged);  // start the chain afresh
    // owner: who decides #349 on this region; a provider-owned rule leaves the in-tree bounds
    // idle (0 unless the provider enabled the kernel's brake on its own bounds).
    const bool by_provider = !workspace_contact_enabled_ && provider_ != nullptr;
    RCLCPP_INFO(this->get_logger(),
                "safety.workspace_region_armed target=%s links=%zu half_m=%g,%g,%g "
                "max_speed_mps=%g max_lead_m=%g owner=%s%s rskill=%s trace=%s evidence=%s",
                declaration.target_id.c_str(), workspace_links_.count(), half.x, half.y, half.z,
                workspace_max_speed_mps_, workspace_max_lead_m_,
                by_provider ? "provider:" : "in_tree", by_provider ? provider_->name() : "",
                declaration.rskill_id.c_str(), declaration.trace_id.c_str(),
                region.evidence_ref.c_str());
  }
}

const char* SafetyKernelLifecycleNode::grasp_exemption_source() const noexcept {
  if (provider_ != nullptr && provider_replaces_region_) {
    return tracked_declaration_live() ? "provider" : "none";
  }
  return voxel_grid_.grasp_region.valid ? "region" : "none";
}

const char* SafetyKernelLifecycleNode::workspace_gate() const noexcept {
  if (voxel_grid_.workspace_region.valid) {
    return "in_tree";
  }
  return voxel_grid_.provider_gate.workspace != nullptr ? "provider" : "none";
}

bool SafetyKernelLifecycleNode::workspace_live() const noexcept {
  if (!workspace_ingest_enabled_ || !workspace_region_.valid ||
      workspace_declaration_timeout_s_ <= 0.0) {
    return false;
  }
  const std::int64_t elapsed_ns = this->now().nanoseconds() - workspace_declaration_stamp_ns_;
  if (elapsed_ns < 0 ||
      elapsed_ns > static_cast<std::int64_t>(workspace_declaration_timeout_s_ * 1e9)) {
    return false;
  }
  // A retirement (e.g. `handover_exit`) ends the grasp region, not the workspace
  // (see `ingest_workspace_contact`).
  const double age_s = (this->now() - attached_stamp_).seconds();
  if (!(attached_received_ && !attached_overflow_ && age_s >= 0.0 &&
        age_s <= attached_collision_deadline_s_)) {
    return false;
  }
  return region_measurement_fresh(workspace_region_stamp_ns_, grasp_region_max_age_s_);
}

void SafetyKernelLifecycleNode::workspace_snapshot(std::vector<Transform>& out) const noexcept {
  for (const int l : workspace_link_index_) {
    out[static_cast<std::size_t>(l)] = collision_scratch_.link_world[static_cast<std::size_t>(l)];
  }
}

double SafetyKernelLifecycleNode::workspace_hand_speed(std::vector<Transform>& prev) noexcept {
  double moved = 0.0;
  for (const int l : workspace_link_index_) {
    const auto i = static_cast<std::size_t>(l);
    const Transform& now = collision_scratch_.link_world[i];
    moved = std::max(moved, link_displacement_bound(prev[i], now, workspace_reach(i)));
    prev[i] = now;
  }
  const double speed = moved / workspace_control_period_s_;
  return std::isfinite(speed) ? speed : std::numeric_limits<double>::infinity();
}

double SafetyKernelLifecycleNode::workspace_reach(std::size_t link) const noexcept {
  double reach = workspace_link_reach_[link];
  if (attached_collision_enabled_) {
    for (std::size_t i = 0; i < attached_model_.n_objects; ++i) {
      const AttachedObject& obj = attached_model_.objects[i];
      if (obj.attach_link == static_cast<int>(link)) {
        reach = std::max(reach, attached_object_reach(attached_model_, obj));
      }
    }
  }
  return reach;
}

double SafetyKernelLifecycleNode::workspace_hand_lead() const noexcept {
  double lead = 0.0;
  for (const int l : workspace_link_index_) {
    const auto i = static_cast<std::size_t>(l);
    lead = std::max(lead, link_displacement_bound(workspace_meas_pose_[i],
                                                  collision_scratch_.link_world[i],
                                                  workspace_link_reach_[i]));
  }
  return std::isfinite(lead) ? lead : std::numeric_limits<double>::infinity();
}

void SafetyKernelLifecycleNode::clear_workspace_commands(ResetReason why) noexcept {
  std::fill(workspace_cmd_set_.begin(), workspace_cmd_set_.end(), std::uint8_t{0});
  // The hold anchor is the command the robot is still executing: a refused chunk was never
  // published, and a brake re-records only the joints it held (pro#51: either one wiped
  // the other arm's and the jaw slot's anchor, and the next brake held at measured). Every
  // other reset forgets it.
  if (why != ResetReason::kRefusal && why != ResetReason::kOther) {
    std::fill(workspace_hold_set_.begin(), workspace_hold_set_.end(), std::uint8_t{0});
  }
  workspace_cmd_drops_seen_ = chunks_dropped_;
  if (provider_ != nullptr) {
    provider_->on_reset(why);  // ADR-0121: the provider forgets its chain on the same events
  }
}

bool SafetyKernelLifecycleNode::workspace_command_fresh(std::size_t d,
                                                        std::int64_t now_ns) const noexcept {
  if (d >= workspace_cmd_set_.size() || workspace_cmd_set_[d] == 0) {
    return false;
  }
  const double window_ns = kWorkspaceCommandFreshPeriods * workspace_control_period_s_ * 1e9;
  const std::int64_t since_due = now_ns - workspace_cmd_due_ns_[d];
  // Not yet due: the robot is still on an earlier row of that chunk, which the
  // kernel cannot name — fall back to measured.
  return since_due >= 0 && static_cast<double>(since_due) <= window_ns;
}

void SafetyKernelLifecycleNode::record_workspace_hold(const double* flat, std::uint16_t horizon,
                                                      std::size_t stride, bool full_row) noexcept {
  if (horizon == 0 || flat == nullptr) {
    return;
  }
  const std::int64_t start_ns = this->now().nanoseconds();
  const std::size_t kept = std::min<std::size_t>(horizon, kWorkspaceHoldMaxRows);
  for (std::size_t d = 0; d < stride && d < workspace_hold_set_.size(); ++d) {
    if (full_row || slot_commanded_[d] != 0) {
      for (std::size_t s = 0; s < kept; ++s) {
        workspace_hold_rows_[d * kWorkspaceHoldMaxRows + s] = flat[s * stride + d];
      }
      workspace_hold_start_ns_[d] = start_ns;
      workspace_hold_horizon_[d] = horizon;
      workspace_hold_set_[d] = 1;
    }
  }
}

const double* SafetyKernelLifecycleNode::workspace_hold_q(std::size_t d, std::int64_t now_ns,
                                                          const char** why) const noexcept {
  const auto miss = [why](const char* reason) noexcept -> const double* {
    if (why != nullptr) {
      *why = reason;
    }
    return nullptr;
  };
  if (d >= workspace_hold_set_.size() || workspace_hold_set_[d] == 0) {
    return miss("no_command");
  }
  const double period_ns = workspace_control_period_s_ * 1e9;
  const double since_start = static_cast<double>(now_ns - workspace_hold_start_ns_[d]);
  const double last = static_cast<double>(workspace_hold_horizon_[d] - 1);
  if (!(period_ns > 0.0)) {
    return miss("no_period");
  }
  if (since_start < 0.0) {
    return miss("early");
  }
  if (since_start - last * period_ns > kWorkspaceHoldFreshPeriods * period_ns) {
    return miss("stale");
  }
  // The row due now: floor, never a later row (holding ahead would be a motion command).
  const auto row = static_cast<std::size_t>(std::min(std::floor(since_start / period_ns), last));
  if (row >= kWorkspaceHoldMaxRows) {
    return miss("past_rows");  // past the kept rows: the measured pose, as before
  }
  return &workspace_hold_rows_[d * kWorkspaceHoldMaxRows + row];
}

}  // namespace openral_safety_kernel

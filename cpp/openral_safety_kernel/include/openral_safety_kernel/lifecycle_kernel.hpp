// SPDX-License-Identifier: Apache-2.0
// SafetyKernelLifecycleNode: the rclcpp_lifecycle::LifecycleNode
// that owns /openral/{candidate_action,safe_action,estop,failure/safety}
// and the /openral/estop_reset service. Replaces the F5 Python pass-
// through behind the same topic contract.

#pragma once

#include "openral_safety_kernel/collision.hpp"
#include "openral_safety_kernel/envelope.hpp"
#include "openral_safety_kernel/exemption_provider.hpp"
#include "openral_safety_kernel/force_observer.hpp"
#include "openral_safety_kernel/otel.hpp"
#include "openral_safety_kernel/output.hpp"
#include "openral_safety_kernel/stop_record.hpp"
#include "openral_safety_kernel/validator.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <pluginlib/class_loader.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <openral_msgs/msg/action_chunk.hpp>
#include <openral_msgs/msg/estop_cleared.hpp>
#include <openral_msgs/msg/failure_trigger.hpp>
#include <openral_msgs/msg/jog_step.hpp>
#include <openral_msgs/msg/occupancy_voxels.hpp>
#include <openral_msgs/msg/safety_status.hpp>
#include <openral_msgs/msg/world_state_stamped.hpp>
#include <openral_msgs/srv/jog_session.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <rclcpp_lifecycle/lifecycle_publisher.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/u_int64.hpp>
#include <std_srvs/srv/trigger.hpp>

namespace openral_safety_kernel {

/// Default cooldown between an estop publish and the first successful
/// /openral/estop_reset call. Mirrors the Python F5 default.
inline constexpr double kDefaultEstopResetCooldownSec = 0.5;

/// Default chunk-validation deadline. The validator p99 must come in
/// well under this on the reference host (≤1 ms target).
inline constexpr std::int64_t kDefaultChunkValidationDeadlineUs = 1000;

/// #847 operator jog: hard caps on its parameters, enforced at configure.
/// A value above a cap is refused, never clamped.
inline constexpr double kJogMaxStepCapRad = 0.05;    ///< one jog step's joint travel
inline constexpr double kJogMaxSpeedCapRadS = 0.25;  ///< a jog row's joint speed
inline constexpr double kJogIdleTimeoutCapS = 300.0;
/// Rows per jog step at most: bounds `jog_max_step_rad / (speed * period)`.
inline constexpr double kJogMaxRows = 1000.0;
/// One jog step's ramp at most (its last row's due time, `ceil(step / (speed * period)) *
/// period`, s): its rows are checked once, at admission, so a world change while they play is
/// only seen by the next step. A row that would publish later than this is never played.
inline constexpr double kJogMaxRampS = 1.0;
/// Configure keeps a full step's last row this far inside kJogMaxRampS, so ordinary timer
/// latency never drops the last row of an accepted ramp (#877 review).
inline constexpr double kJogRampHeadroomS = 0.05;
/// #847: how far past its position limit a jog holds a joint at the limit (encoder noise at a
/// stop; the OpenArm sim settles 4 urad past). 1 mrad: 250x that, and an unramped
/// correction of at most 1 mrad. Further past, the joint is held where it measures, and no
/// jog row may command it further out (jog_envelope_).
inline constexpr double kJogLimitNoiseRad = 1e-3;
/// #847: a jog_cmd_set_ value: the jaw's last command was gripper-mode, in HAL units.
inline constexpr std::uint8_t kJogHoldUnknown = 2;
/// #847: a jog_cmd_set_ value: the jaw's last command moved within one multi-row chunk, and
/// HALs execute different rows of a chunk (ALOHA row 0, the MuJoCo twin the last), so the
/// kernel cannot tell which target the HAL holds (#877 review).
inline constexpr std::uint8_t kJogHoldAmbiguous = 3;

/// Hard caps on the world-voxel freshness parameters, enforced at configure
/// whenever `world_voxel_enabled` (hazard log Entries 033/034). Mirror
/// `openral_core.DeployRuntime`'s caps (`world_voxel_deadline_s <= 2.0`,
/// `world_voxel_data_age_budget_s <= 3.0`, default 1.5) so a node launched
/// outside `openral deploy` cannot run looser than a validated scene;
/// `tests/unit/test_perception_caps_mirror.py` pins both sides equal.
inline constexpr double kMaxWorldVoxelDeadlineMs = 2000.0;
inline constexpr double kMaxWorldVoxelDataAgeBudgetMs = 3000.0;
/// Peer grid (ADR-0137): receipt deadline and data-age budget defaults. A peer
/// moves on its own, so its cells must be far younger than the octomap's. The
/// producer sweeps each peer along its measured velocity over at least the data-age
/// budget, so a peer can not have left its cells before they are refused as stale.
/// Configure caps both at the world grid's caps.
inline constexpr double kDefaultPeerVoxelDeadlineMs = 300.0;
inline constexpr double kDefaultPeerVoxelDataAgeBudgetMs = 300.0;
inline constexpr double kDefaultWorldVoxelDataAgeBudgetMs = 1500.0;

/// Cap on `grasp_region_max_age_s` / `place_region_max_age_s` — how old a
/// producer-measured region's `stamp_ns` may be and still exempt anything. A
/// region is measured from the voxel grid, so it may never be trusted for
/// longer than twice the oldest grid the kernel will check against
/// (`kMaxWorldVoxelDeadlineMs`). `0` (the default) derives the bound as
/// `2 x world_voxel_deadline_ms`; configure refuses anything outside
/// (0, cap] once resolved while the matching allowance is enabled.
inline constexpr double kMaxRegionMeasurementAgeS = 2.0 * kMaxWorldVoxelDeadlineMs / 1000.0;

/// Station mode: how far a mobile base may sit from the pose its allowances were
/// declared at before they describe the wrong place. Every allowance lives in the
/// base frame, so a base displacement of d shifts it by d (translation) or by
/// r * dyaw at reach r (rotation). 20 mm / 0.02 rad (~1.1 deg, 20 mm at 1 m
/// reach) is the order of the 25 mm voxel and the grasp region's own tolerance,
/// and an order of magnitude above standstill noise of wheel odometry (encoders
/// do not tick at rest) or sim contact jitter (sub-mm). Displacement from an
/// anchor, not per-tick velocity, so noise never accumulates into a trip while
/// a drive trips once it is the threshold from the anchor (planar distance for
/// x/y, wrapped delta for yaw). The anchor is the pose the first live allowance
/// armed at, else the last trip's. Tunable per robot, never off: the caps keep
/// the rule armed (configure refuses anything not in (0, cap]). The shipped
/// launch files pass no `station_motion_*` parameter: deployments run these.
/// One joint's measured position path over a sliding window of source (header) time: the
/// rate a reported velocity is corroborated by (#349 workspace speed). The rate is the path
/// length the position travelled across the window divided by the time it spans, so a joint
/// whose positions arrive in bursts (a sim slower than real time republishing a stale
/// position, then the whole step at once: aisle m47-m49) reads the speed it moved at over the
/// window, not the burst over one message interval; a back-and-forth inside the window still
/// counts in full. Fixed capacity, no allocation: at a high joint-state rate the oldest
/// samples drop and the window shortens, which only reads the rate over fewer samples.
class JointRateWindow {
public:
  static constexpr std::size_t kCapacity = 128;

  void reset() noexcept {
    size_ = 0;
    path_ = 0.0;
  }

  /// Fold in one stamped position. Unstamped (0) and repeated stamps are ignored. A stamp
  /// that goes back (a restarted clock) or comes more than a window after the last one (a
  /// paused stream) starts the window over: its old rate says nothing about the motion now.
  void push(std::int64_t stamp_ns, double q, std::int64_t window_ns) noexcept {
    if (stamp_ns <= 0 || (size_ > 0 && stamp_ns == t_[at(size_ - 1)])) {
      return;
    }
    if (size_ > 0 && (stamp_ns < t_[at(size_ - 1)] || stamp_ns - t_[at(size_ - 1)] > window_ns)) {
      reset();
    }
    if (size_ == kCapacity) {
      drop_front();
    }
    if (size_ > 0) {
      path_ += std::abs(q - q_[at(size_ - 1)]);
    }
    t_[at(size_)] = stamp_ns;
    q_[at(size_)] = q;
    ++size_;
    // Keep the newest sample at or before the window's start, so the span reaches it.
    while (size_ >= 2 && t_[at(1)] <= stamp_ns - window_ns) {
      drop_front();
    }
  }

  /// Path length per second over the window; negative when fewer than two samples span it.
  [[nodiscard]] double rate() const noexcept {
    if (size_ < 2) {
      return -1.0;
    }
    const auto span_ns = t_[at(size_ - 1)] - t_[at(0)];
    return span_ns > 0 ? path_ / (static_cast<double>(span_ns) * 1e-9) : -1.0;
  }

private:
  [[nodiscard]] std::size_t at(std::size_t k) const noexcept { return (head_ + k) % kCapacity; }
  void drop_front() noexcept {
    path_ -= std::abs(q_[at(1)] - q_[at(0)]);
    path_ = std::max(path_, 0.0);
    head_ = at(1);
    --size_;
  }
  std::array<std::int64_t, kCapacity> t_{};
  std::array<double, kCapacity> q_{};
  std::size_t head_{0};
  std::size_t size_{0};
  double path_{0.0};
};

/// Whether `payload_world_contact_refuses` answers a reported hit with a refusal instead of
/// a latch: only an attached payload ('a') against a world voxel ('v'), outside the advisory
/// band. The contact-force gate ('f') and a declared place target ('p') keep their own
/// verdicts, and an advisory hit keeps the advisory band's cap.
constexpr bool payload_world_refusal_applies(bool enabled, char a_tag, char b_tag, bool advisory,
                                             bool world_kind) {
  return enabled && world_kind && a_tag == 'a' && b_tag == 'v' && !advisory;
}

/// Whether a joint-state message may be corroborated by the rate window: only one the window
/// took, stamped past the joint's last stamp. An unstamped (0) or repeated message keeps its
/// raw reading; older samples' rate says nothing about it.
constexpr bool rate_window_corroborates(std::int64_t src_ns, std::int64_t last_src_ns) {
  return src_ns > 0 && src_ns > last_src_ns;
}

inline constexpr double kDefaultStationTranslationM = 0.01;
inline constexpr double kDefaultStationRotationRad = 0.01;
inline constexpr double kMaxStationTranslationM = 0.05;
inline constexpr double kMaxStationRotationRad = 0.05;

class LateLines;  // log lines held back until a check is over (lifecycle_kernel.cpp)

class SafetyKernelLifecycleNode : public rclcpp_lifecycle::LifecycleNode {
public:
  /// Test seam (#349 review F): when set, called with `true` as the workspace brake
  /// starts deciding on a refused chunk and `false` when it has decided — before any
  /// report, log or publish — so a test can count the decision's allocations (zero).
  /// Unset in production: one relaxed atomic load per refused chunk.
  static inline std::atomic<void (*)(bool)> workspace_brake_probe{nullptr};

  explicit SafetyKernelLifecycleNode(const std::string& node_name = "openral_safety_kernel",
                                     const rclcpp::NodeOptions& options = rclcpp::NodeOptions{});

  ~SafetyKernelLifecycleNode() override = default;
  SafetyKernelLifecycleNode(const SafetyKernelLifecycleNode&) = delete;
  SafetyKernelLifecycleNode& operator=(const SafetyKernelLifecycleNode&) = delete;
  SafetyKernelLifecycleNode(SafetyKernelLifecycleNode&&) = delete;
  SafetyKernelLifecycleNode& operator=(SafetyKernelLifecycleNode&&) = delete;

  // ── Lifecycle callbacks ────────────────────────────────────────────────────

  using CallbackReturn = rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn;

  CallbackReturn on_configure(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_cleanup(const rclcpp_lifecycle::State& state) override;
  CallbackReturn on_shutdown(const rclcpp_lifecycle::State& state) override;

  // ── Inspection helpers (for tests only) ────────────────────────────────────

  bool fault_latched() const noexcept { return fault_latch_; }
  std::uint64_t chunks_passed() const noexcept { return chunks_passed_; }
  std::uint64_t chunks_dropped() const noexcept { return chunks_dropped_; }
  /// Accepted chunks republished at a reduced rate by the #188 band. A subset
  /// of `chunks_passed()`, never a subset of `chunks_dropped()`.
  std::uint64_t chunks_scaled() const noexcept { return chunks_scaled_; }
  const EnvelopeIntersection& envelope() const noexcept { return envelope_; }
  bool self_collision_active() const noexcept { return self_collision_enabled_; }
  std::size_t collision_link_count() const noexcept { return collision_model_.n_links; }
  /// ADR-0121: the exemption provider's load outcome ("none", "loaded: <name>",
  /// "refused: <why>") and whether one is live.
  const std::string& exemption_provider_status() const noexcept { return provider_status_; }
  bool exemption_provider_loaded() const noexcept { return provider_ != nullptr; }
  /// The extra fixed jaws in the provider's hands (0 when no provider or no hands).
  std::size_t exemption_provider_extra_jaws() const noexcept {
    return provider_ != nullptr && provider_hands_valid_ ? provider_hands_.extra_links.count() : 0U;
  }
  /// #847: an operator jog session is open (only `/openral/jog_step` moves the robot).
  bool jog_active() const noexcept { return jog_active_; }
  bool jog_playing() const noexcept { return jog_playing_; }
  std::uint64_t jog_steps_admitted() const noexcept { return jog_steps_admitted_; }
  std::uint64_t jog_steps_refused() const noexcept { return jog_steps_refused_; }

private:
  // Topic callbacks.
  void on_candidate_action(const openral_msgs::msg::ActionChunk::SharedPtr msg);
  /// Every /openral/estop message: tells the kernel's own from a foreign one.
  void on_estop_message(const std_msgs::msg::Empty::SharedPtr msg, const rclcpp::MessageInfo& info);
  /// `own`: the kernel's own latch publication, heard back on the topic it subscribes to
  /// (not a new stop: it never restarts the reset / jog cooldown).
  /// `counted`: false when the kernel could not tell whether it was its own (ADR-0140): the
  /// stop latches as usual but does not advance stop_epoch_ (a low count only refuses).
  void on_external_estop(const std_msgs::msg::Empty::SharedPtr msg, bool own = false,
                         bool counted = true);
  /// /openral/stop_held: the stop count a latched HAL or runner holds. Above stop_epoch_ it is
  /// a stop this kernel missed: take the count and latch. Never releases anything.
  void on_stop_held(const std_msgs::msg::UInt64::SharedPtr msg);
  /// ADR-0140: tell the HAL and runner the kernel released, naming the newest stop it
  /// covers (stop_epoch_). `reason`: "estop_reset", "jog_start" or "not_latched".
  void publish_estop_cleared(const char* reason);
  /// #847: an open session past jog_idle_timeout_s ends here and re-latches; true when it
  /// did. Checked before a step, a Done or a played row takes effect, not only at 1 Hz.
  bool end_jog_if_idle();
  /// Open `stop_record_file` and come up latched unless the last kernel exited cleanly and
  /// unlatched, none of `other_stop_records` says otherwise, no `unplanned_end_records` exist
  /// and this kernel can write its own record. False (configure fails) only when another running
  /// kernel holds the record.
  bool restore_stop();
  /// Make the record say "running", and nothing more, which this kernel must have on disk before
  /// it is unlatched, at every reset: a disk can fail later. A kernel that configures stopped notes
  /// that stop with it (`stopped_by`); the reset or jog start that ends the stop writes it again
  /// without. False with the reason in `why`: the latch must stay.
  bool mark_record_running(const std::string& stopped_by, std::string& why);
  /// Leave the record for the next kernel: clear, or stopped with its reason.
  void record_stop_at_exit();
  void on_estop_reset(const std_srvs::srv::Trigger::Request::SharedPtr request,
                      const std_srvs::srv::Trigger::Response::SharedPtr response);

  // #847 operator jog. `on_jog_start` opens a session from a latched stop (same
  // cooldown as a reset); `on_jog_step` turns one bounded single-joint step into a
  // full-row JOINT_POSITION chunk from the measured pose and runs it through every
  // check `on_candidate_action` runs, where a refusal drops the step without
  // latching. `end_jog` closes the session; `relatch` re-latches the stop.
  void on_jog_start(const openral_msgs::srv::JogSession::Request::SharedPtr request,
                    const openral_msgs::srv::JogSession::Response::SharedPtr response);
  void on_jog_stop(const openral_msgs::srv::JogSession::Request::SharedPtr request,
                   const openral_msgs::srv::JogSession::Response::SharedPtr response);
  void on_jog_step(const openral_msgs::msg::JogStep::SharedPtr msg);
  void end_jog(const char* reason, bool relatch);
  static std::string new_jog_session_id();
  // An accepted chunk to the HAL; under a jog step, its rows are played one per period.
  void publish_safe(const openral_msgs::msg::ActionChunk& chunk);
  /// Measure a published joint-position chunk's steps against `joint_velocity_max` over
  /// `step_row_period_s`: each row against the previous one, and the first row against the
  /// measured joints. Observation only: it runs after the publish and refuses nothing.
  void measure_steps(const openral_msgs::msg::ActionChunk& chunk) noexcept;
  void play_jog_row();
  void stop_jog_playback() noexcept;
  /// A stop (E-stop, force trip, any latch) ends the open session: id cleared, its unplayed
  /// rows dropped. The stop itself latches; this never re-latches or publishes.
  /// @return whether a session was open: `log_jog_ended` once the stop is out.
  bool end_jog_on_stop();
  void log_jog_ended(const char* reason, bool relatch);
  void record_jog_hold(const openral_msgs::msg::ActionChunk& chunk);
  // Refuse one jog step: counted, logged, on /openral/safety_status; never latches.
  void refuse_jog_step(const std::string& detail);
  // #847: "jog step <n>" plus " id=<step_id>" when the step carried one: a verdict's label.
  std::string jog_verdict_label() const;
  // Clear the latch exactly as /openral/estop_reset does (cooldown checked by the caller).
  void clear_latch();
  // Whether a reset or a jog may end the latch: the post-stop cooldown has elapsed and somebody
  // still reads the output. `why` names what is missing.
  bool release_allowed(std::string& why) const;
  // Latch once nobody can read the output any more: whoever started this kernel is gone.
  void watch_output();

  // Diagnostics heartbeat (1 Hz).
  void publish_diagnostics();

  // Publish a FailureTrigger on /openral/failure/safety for `violation`.
  void publish_failure_trigger(const openral_msgs::msg::ActionChunk& chunk,
                               const Violation& violation);

  // ADR-0096 — record the CURRENT safety state and, when it changed,
  // publish it on the latched /openral/safety_status.
  //
  // Transition-gated on the (latched, drop_reason) pair: a fail-closed drop
  // repeats for every chunk while its cause persists (the envelope is still
  // unconfigured, the world model is still stale), and this is called from
  // the chunk callback — republishing per chunk would put a publish on the
  // 30-200 Hz path for no new information. `publish_safety_status_now`
  // refreshes header.stamp at the 1 Hz diagnostics cadence instead, which is
  // what lets a consumer tell a live latch from a dead publisher's leftover
  // durable sample (hazard-log HZ-0096-1).
  //
  // The member message is reused across calls so a transition assigns into
  // already-owned string capacity rather than building a fresh message; the
  // pass-through path returns on the two integer comparisons without
  // touching a string at all. Returns whether it was a transition.
  bool set_safety_status(bool latched, std::uint8_t drop_reason, const char* detail,
                         const std::string& rskill_id, const std::string& trace_id);

  // openral-pro#131 — `set_safety_status` for a chunk refused without a latch, naming its
  // tick (`SafetyStatus.refused_*`). The one status that is not transition-gated: the runner
  // waits on this very tick, so a repeat of the same refusal on the next tick is news. At most
  // one publish more per refused tick; the accept path never comes here.
  void report_refusal(const openral_msgs::msg::ActionChunk& chunk, std::uint8_t drop_reason,
                      const char* detail);

  // Stamp and publish `status_msg_` as-is (no transition gate). Used for the
  // activation publish (HZ-0096-1 mitigation 1 — a restarted publisher must
  // overwrite any stale durable value within one activation cycle) and the
  // 1 Hz liveness refresh. No-op while the publisher is deactivated.
  void publish_safety_status_now();

  // Load the self-collision model from ROS parameters (configure
  // time; allocation OK). Returns false with `error` set on a malformed model.
  bool load_collision_model(std::string& error);

  // Issue #373 — load the external-torque observer's dynamics model and the
  // per-joint `joint_external_torque_max` ceilings (configure time; allocation
  // OK). Needs the collision model, whose kinematic tree it shares. Returns
  // false with `error` set on a malformed model, or on a ceiling with no model
  // to enforce it.
  bool load_force_observer(std::string& error);

  // One observer sample from the message `on_joint_state` just folded in
  // (`sample_ns` is its header stamp, or the receive time when unstamped).
  // Resets the estimate when any input is stale or a monitored joint is
  // inside its limit margin; trips the collision tier otherwise.
  void run_force_observer(std::int64_t sample_ns);

  // Latch + FailureTrigger(KIND_FORCE) + E-stop for monitored dof `dof`.
  void trip_force_limit(std::size_t dof, double residual_nm, double limit_nm);

  // Publish a FailureTrigger(KIND_COLLISION) carrying CollisionEvidence.
  // `collision_kind` is "self", "world" or "peer" (another robot's grid, ADR-0137);
  // `link_a`/`link_b` name the colliding
  // entities (robot links, or an occupied voxel cell for the voxel check).
  // `hit` is the exact pair and sweep result adjudicated by the kernel. Its
  // fields are copied as diagnostic evidence only; they do not alter the
  // collision decision. `joint_positions` is the configuration forward
  // kinematics was run on for the reported step (`q_fk_`).
  void publish_collision_failure(const openral_msgs::msg::ActionChunk& chunk,
                                 const char* collision_kind, const std::string& link_a,
                                 const std::string& link_b, int horizon_step,
                                 const CollisionHit& hit,
                                 const std::vector<double>& joint_positions);

  // Voxel phase — ingest a dense occupancy grid into a pre-sized buffer.
  void on_world_voxels(const openral_msgs::msg::OccupancyVoxels::SharedPtr msg);
  // Peer phase (ADR-0137, hazard Entry 103) — the other robots of the workcell as
  // occupied cells, from their own geometry. A second grid, never the octomap's:
  // no contact exemption reads it, so a peer is refused even inside a grasp region.
  void on_peer_voxels(const openral_msgs::msg::OccupancyVoxels::SharedPtr msg);

  // Attached-payload phase — ingest attached collision objects carried on
  // /openral/world_state_fast into the fixed-capacity attached model. A grasped
  // payload leaves world occupancy and becomes collision-active robot geometry.
  // Malformed / over-capacity / unknown-link attachments fail closed (the next
  // candidate action is dropped until a clean message lands). Single-threaded
  // executor → direct write, no lock.
  void on_world_state(const openral_msgs::msg::WorldStateStamped::SharedPtr msg);

  // Place-phase declaration (ADR-0097 + its 2026-08-14 amendment) — resolve the
  // declaration riding the world state into the payload-scoped approach region
  // the attached-voxel check reduces its margin inside. Every refusal path
  // yields NO region, i.e. exactly the pre-amendment margins: a bad region can
  // only ever make the kernel more permissive, so dropping it is the
  // conservative direction (unlike a malformed support witness, which fails the
  // whole message closed). Called from on_world_state, never on the hot path.
  void ingest_place_declaration(const openral_msgs::msg::WorldStateStamped& msg);

  // Is the ingested declaration still in force at `now`? Retraction, the
  // dispatcher's own timeout backstop, and a stamp from the future all read as
  // dead (HZ-0097-3/4). Re-evaluated per candidate action, so an allowance
  // cannot outlive its declaration between world-state messages.
  bool place_declaration_live() const noexcept;

  // Is a producer-measured region stamped `stamp_ns` young enough to exempt
  // anything at `now`? False when older than `max_age_s`, stamped in the
  // future, or when `max_age_s` is not positive (fails closed). Same clock as
  // every other freshness check here (`this->now()`).
  bool region_measurement_fresh(std::int64_t stamp_ns, double max_age_s) const noexcept;

  // Grasp-phase declaration (ADR-0115 draft, hazard HZ-0115) — resolve the
  // producer-measured grasp declaration riding the world state into the
  // contact-link-scoped region `check_voxel_collision` exempts. Only called
  // with `grasp_allowance_enabled`. Every refusal yields NO region, i.e. the
  // unchanged world-voxel margin. Transition-only logs.
  void ingest_grasp_declaration(const openral_msgs::msg::WorldStateStamped& msg);

  // Issue #418 K1 — ingest the tracker's `tracked_objects` set into the
  // fixed-capacity table `tracked_`. The WHOLE set is refused (every object
  // ineligible, `safety.tracked_objects_rejected reason=<r>` on a change) on a
  // frame mismatch with the grid, a cap breach (box past the grasp-region caps,
  // box geometry, a hull past kMaxTrackedHullVertices), a revision below the
  // last accepted one, or a stamp in the future. Data only: K3 reads it.
  void ingest_tracked_objects(const openral_msgs::msg::WorldStateStamped& msg);
  // Issue #418 K3 — the binding check. For every accepted attachment whose
  // evidence kind is TRACKED_OBJECT, record in `attached_binding_` whether it
  // names a live (confirmed / occluded / bound), non-provisional object of the
  // last accepted set, same id and epoch, whose box meets the hand (`tracked_box_meets_hand`) at
  // the MEASURED configuration. If not, the binding is off the hand: the payload
  // stays checked, but it is never a grasp handover and arms no support
  // witness. WARN (<= 1 Hz) `safety.attachment_binding_off_hand`.
  void check_attachment_bindings(const openral_msgs::msg::WorldStateStamped& msg);
  // Issue #418 K4 — the monotone bound geometry. Rewrites every TRACKED_OBJECT
  // input in `attached_ingest_scratch_` (parallel to `msg.attached_objects`) to
  // the union `bound_` holds for its (object_id, epoch, attach link), in the
  // frame of that binding's first `pose_in_link`. New geometry is unioned in
  // (exact duplicates dropped), never replaces; past kMaxBoundPrimitives it is
  // refused whole, the union kept, WARN <= 1 Hz (`safety.tracked_geometry_cap`).
  // A lower or equal revision never removes anything; one that carries new
  // geometry is still unioned and WARNed (`safety.tracked_geometry_unrevised`).
  // A new epoch starts fresh. Legacy inputs are untouched. Ingest path only.
  void union_bound_geometry(const openral_msgs::msg::WorldStateStamped& msg);
  // Issue #418 K5 — the release window. NOT monotone (hazard OT-7). For each
  // TRACKED_OBJECT binding a loaded exemption provider decides to release
  // (`ExemptionProvider::release_payload`; the jaw-open rule lives in OpenRAL Pro),
  // the kernel freezes the payload in the base frame at its measured pose and
  // opens the (id, epoch) release window: the hand and touch links stay exempt
  // against it until FK separation > `tracked_release_clear_m` or
  // `tracked_release_timeout_s`, after which it is a plain obstacle (no exemption)
  // while the wire carries that binding. The frozen payload is checked against
  // everything else throughout, is never a handover and arms no witness; a
  // handover latched on it retires. Called after `check_attachment_bindings`, on
  // every world-state message. No-op without a provider: the open kernel never
  // releases on its own decision.
  void apply_tracked_release();
  /// A producer-released record (`released_by_link`): frozen, its window kept by the kernel.
  void apply_declared_release(const std::vector<openral_msgs::msg::AttachedCollisionObject>& wire);
  // Issue #418 — record the live grasp declaration's `declaration_key`
  // (active, a target, `timeout_s` in range, not retired), for a provider's
  // DeclarationView. Ingest path only.
  void ingest_tracked_declaration_key(const openral_msgs::msg::WorldStateStamped& msg);
  // Issue #418 — the kernel's cover check on the current grid, re-run once per
  // new grid or set (a provider's `cover_ok`, and the provider cover hold).
  // Returns whether the set's frame is still the grid's.
  bool refresh_tracked_cover(LateLines& late);
  // The tracked set's stream (world_state_fast) is received, accepted and within
  // the attached-collision deadline.
  bool tracked_stream_fresh() const noexcept;
  // Issue #418 — re-mark `static_cells_` from `static_points_` when the grid's
  // lattice (pose, resolution, size) changed, for a loaded provider's view.
  // World-voxel callback only.
  void refresh_static_cells();
  // Issue #418 — the octomap bridge's points-file format (`x y z` per line,
  // blank lines and `#` comments skipped). False, `out` empty, on any malformed
  // line, an unreadable file or no points. Configure-time.
  static bool load_static_points(const std::string& path, std::vector<Vec3>& out,
                                 std::string& error);

  // Is the ingested grasp region in force at `now`, before the handover rule?
  // Dead on: no region, retracted (no region is ingested), `timeout_s`
  // lapsed, a future stamp, or a world-state stream older than
  // `attached_collision_deadline` (stale is "no exemption", never a drop by
  // itself). Re-evaluated per candidate action.
  bool grasp_declaration_live() const noexcept;
  /// The tracked declaration's liveness: accepted, within its backstop, no future stamp, and
  /// the attached stream carrying it fresh (`grasp_declaration_live`'s rules).
  bool tracked_declaration_live() const noexcept;

  // Retire the current grasp declaration for good: the region is dropped and
  // the declaration's identity joins the retired set so its heartbeat cannot
  // re-arm it. Only a new declaration (new target or stamp) can arm again.
  // Logs `safety.grasp_region_dropped reason=<reason>` when a region was armed,
  // else `safety.grasp_declaration_retired` (an armed identity failing its last check).
  // Allocation-free: it runs on the candidate path (`handover_exit`).
  void retire_grasp_declaration(const char* reason, LateLines* late = nullptr);
  // Station mode. A mobile manipulator standing still is a fixed-base station:
  // every allowance (grasp region, place region, #349 workspace, the tracked
  // grasp key, K5 release windows) is declared in the base frame and holds only
  // while the base keeps the pose it had. Fed from /joint_states: once the
  // measured base pose leaves the station anchor by more than its threshold
  // (`station_motion_translation_m` on the planar distance of the prismatic
  // dofs together, `station_motion_rotation_rad` on each revolute dof's delta
  // wrapped to [-pi, pi]), the base has moved: every live allowance is retired
  // with reason `base_moving`, the anchor moves to the new pose, and
  // `base_moved_ns_` is stamped. A clock that runs backwards (a sim reset) does
  // the same with reason `clock_reset`. No-op without base dofs.
  void update_station(std::int64_t now_ns);
  /// Retire every allowance, close every release window and drop the cover passes
  /// (`reason` names why in each log); stamps `base_moved_ns_ = now_ns`. When it retired
  /// anything, bumps `SafetyStatus.station_epoch` and publishes it (issue #790).
  void leave_station(std::int64_t now_ns, const char* reason, int dof, double delta, double limit);
  /// Any allowance live that the station anchor guards (see `update_station`).
  bool station_allowance_live() const noexcept;
  /// The grasp region, or an armed declaration identity not yet retired (issue #790).
  bool grasp_allowance_live() const noexcept;
  /// Anchor the station at the measured base pose; false (unchanged) until every
  /// base dof has been measured.
  bool anchor_station() noexcept;
  /// Re-anchor at the measured base pose when an allowance goes live after none was.
  void note_station_allowances();
  /// A declaration or region measurement stamped at or before the last base
  /// motion describes a previous station: it allows nothing.
  bool predates_base_motion(std::int64_t stamp_ns) const noexcept {
    return base_moved_ns_ != 0 && stamp_ns <= base_moved_ns_;
  }
  /// True while a region is live, or the current declaration armed one before.
  bool grasp_identity_armed() const noexcept;
  // Is a payload attached at `attach_link` on the declaring gripper's chain —
  // a link in `mask` or a non-root ancestor of one? Only such an attachment can
  // be a grasp handover (or retire the declaration as the wrong object).
  bool attachment_on_grasp_chain(int attach_link,
                                 const std::bitset<kMaxGraspMaskLinks>& mask) const noexcept;

  // Manipulation-workspace contact (issue #349, draft; Safety-WG review
  // pending). Resolve the producer-confirmed `workspace_region` riding the
  // grasp declaration into `workspace_region_`. Only called with
  // `workspace_contact_enabled`, after `ingest_grasp_declaration`. Every refusal
  // yields NO workspace, and so does a declaration whose grasp part that ingest
  // refused (a producer error such as a non-allowlisted link: the same message's
  // workspace is not trusted either), and so does one retired because its grasp
  // claim was wrong (`handover_object_mismatch`, `latch_mismatch`). A grasp identity
  // retired by a normal handover exit or release does not end the
  // workspace: carry and place happen after the handover (#349 p12_mix04), so it
  // lives to the declaration's own end — retraction, `timeout_s`, a stale
  // confirmation.
  void ingest_workspace_contact(const openral_msgs::msg::WorldStateStamped& msg);
  // Drop the ingested workspace (no-op when none): logs
  // `safety.workspace_region_dropped reason=<reason>` and the declaration's
  // `safety.workspace_contact_summary` once, then resets the tallies.
  void drop_workspace(const char* reason);
  // Is the ingested workspace in force at `now`? Dead on: no workspace, the
  // declaration's `timeout_s` lapsed or stamped in the future (a retired grasp
  // identity does not end it), the world-state stream older than `attached_collision_deadline`,
  // or the confirmation older than `grasp_region_max_age_s`.
  bool workspace_live() const noexcept;
  /// The grasp exemption this candidate ran under, for the stop line and the FailureTrigger:
  /// "provider" (a provider replacing the region, with a tracked declaration live), "region"
  /// (the ADR-0115 region) or "none".
  const char* grasp_exemption_source() const noexcept;
  /// The #349 workspace gate the current candidate runs under, for the stop line and span:
  /// "in_tree" (the kernel's own rule), "provider" (the provider's verdict region,
  /// `ProviderGate::workspace`, ADR-0121 API v5) or "none". Disclosure only.
  const char* workspace_gate() const noexcept;
  // Hand speed bound (m/s) of the configuration FK'd into `collision_scratch_`,
  // relative to `prev` (the hand links' poses at the previous row; updated to
  // this row's): max over the workspace links of `link_displacement_bound` /
  // `workspace_control_period_s_`.
  double workspace_hand_speed(std::vector<Transform>& prev) noexcept;
  // Hand lead (m) of the configuration FK'd into `collision_scratch_` over the
  // measured configuration (`workspace_meas_pose_`): max over the workspace
  // links of `link_displacement_bound`, NOT divided by the period. On a
  // joint-PD arm commanded-minus-measured is what the drives push with.
  double workspace_hand_lead() const noexcept;
  /// Hand link `link`'s reach for the SPEED bound: its geometry reach, or a payload
  /// it carries (`attached_object_reach`) when that reaches further — a carried
  /// box's corners strike at their own speed. The lead (push) keeps the hand's own
  /// reach: the drives' push is set by the joint error, which a longer lever only
  /// magnifies on paper (#349 p3_mix02: 95.6 mm with the payload's reach).
  double workspace_reach(std::size_t link) const noexcept;
  // Forget every previously accepted command (row 0 falls back to measured).
  /// Also the provider's `on_reset(why)` (ADR-0121), at every site that forgets the chunk chain.
  /// The brake's hold anchor survives `kRefusal` and `kOther` (a brake re-records the joints
  /// it held); every other reason forgets it too.
  void clear_workspace_commands(ResetReason why = ResetReason::kOther) noexcept;
  // Is joint `d`'s previously accepted command still row 0's previous row at
  // `now_ns`? Recorded, not cleared since, its last row due (acceptance +
  // (horizon-1) periods) at or before now, and at most
  // `kWorkspaceCommandFreshPeriods` periods ago.
  bool workspace_command_fresh(std::size_t d, std::int64_t now_ns) const noexcept;
  // pro#51: record each commanded joint's published rows (`flat`, `horizon` rows of
  // `stride`, row s due s periods from now; at most `kWorkspaceHoldMaxRows` kept) as the
  // workspace brake's hold anchor.
  void record_workspace_hold(const double* flat, std::uint16_t horizon, std::size_t stride,
                             bool full_row) noexcept;
  // Joint `d`'s hold anchor at `now_ns`: the recorded row due now (the last row due at or
  // before now — never a later one), while recorded, not forgotten since, and at most
  // `kWorkspaceHoldFreshPeriods` periods past the last row's due time; else nullptr.
  // `why` (optional) names the miss when it returns nullptr: no_command, early, stale,
  // past_rows or no_period (static strings; logged as the brake's anchor_why).
  const double* workspace_hold_q(std::size_t d, std::int64_t now_ns,
                                 const char** why = nullptr) const noexcept;
  // Copy the workspace links' current FK poses into `out`.
  void workspace_snapshot(std::vector<Transform>& out) const noexcept;

  // Measured joint-state seed for non-position-mode collision checks.
  // /joint_states feeds q_meas_ (in the action's dof order, mapped by joint
  // name) so a velocity chunk can be reconstructed into the configurations FK
  // can place. Single-threaded executor → direct write, no lock.
  void on_joint_state(const sensor_msgs::msg::JointState::SharedPtr msg);

  // True iff a measurement has landed within `collision_state_deadline_s_` AND
  // every FK-relevant dof has been observed at least once. Fail-closed gate for
  // seed-requiring modes: an incomplete/stale seed must reject, never check a
  // wrong (zero-filled) configuration.
  bool measured_state_fresh() const noexcept;
  /// Every dof measured, each within the state deadline (a jog step, and its opening pose).
  bool every_dof_fresh();
  // Age in ms of an input last received at `stamp`; never received → age since
  // activation. Feeds the PerceptionStaleEvidence of a freshness drop.
  double input_age_ms(bool received, const rclcpp::Time& stamp) const;
  // Age in ms of the oldest FK-relevant dof in the measured state (same
  // never-received rule as input_age_ms).
  double measured_state_age_ms() const;
  // True iff every FK-relevant dof has a finite measured velocity from a
  // /joint_states message at most `collision_state_deadline_s_` old at
  // `now_ns`. A message naming a joint without a velocity entry forgets it.
  bool measured_velocity_fresh(std::int64_t now_ns) const noexcept;

  // Subscriptions / publishers / service / timer.
  rclcpp::Subscription<openral_msgs::msg::ActionChunk>::SharedPtr candidate_sub_;
  rclcpp::Subscription<openral_msgs::msg::OccupancyVoxels>::SharedPtr voxel_sub_;
  rclcpp::Subscription<openral_msgs::msg::OccupancyVoxels>::SharedPtr peer_voxel_sub_;
  rclcpp::Subscription<openral_msgs::msg::WorldStateStamped>::SharedPtr world_state_sub_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr estop_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt64>::SharedPtr stop_held_sub_;
  rclcpp_lifecycle::LifecyclePublisher<openral_msgs::msg::ActionChunk>::SharedPtr safe_pub_;
  rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::Empty>::SharedPtr estop_pub_;
  rclcpp_lifecycle::LifecyclePublisher<openral_msgs::msg::FailureTrigger>::SharedPtr failure_pub_;
  rclcpp_lifecycle::LifecyclePublisher<openral_msgs::msg::SafetyStatus>::SharedPtr status_pub_;
  // ADR-0140: the only publisher of /openral/estop_cleared; see publish_estop_cleared().
  rclcpp_lifecycle::LifecyclePublisher<openral_msgs::msg::EstopCleared>::SharedPtr
      estop_cleared_pub_;
  rclcpp::Publisher<std_msgs::msg::UInt64>::SharedPtr attachment_applied_pub_;
  rclcpp_lifecycle::LifecyclePublisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr
      diagnostics_pub_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr estop_reset_srv_;
  rclcpp::Service<openral_msgs::srv::JogSession>::SharedPtr jog_start_srv_;
  rclcpp::Service<openral_msgs::srv::JogSession>::SharedPtr jog_stop_srv_;
  rclcpp::Subscription<openral_msgs::msg::JogStep>::SharedPtr jog_step_sub_;
  rclcpp::TimerBase::SharedPtr diagnostics_timer_;
  rclcpp::TimerBase::SharedPtr output_timer_;
  const OutputReaders output_;
  bool output_gone_{false};

  // Every parameter is configuration, fixed once the node leaves UNCONFIGURED:
  // `ros2 param set` on a running kernel (joint_velocity_max, workspace_box_*,
  // ...) would otherwise be re-read on the next configure. `params_locked_`
  // latches on a configure that fails and on cleanup, so neither set -> retry
  // nor cleanup -> set -> configure relaxes them.
  // Declaring a new parameter (an exemption provider's own) stays allowed.
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr param_guard_;
  bool params_locked_{false};
  // on_configure's body; on_configure latches params_locked_ when it does not succeed.
  CallbackReturn configure_from_params(const rclcpp_lifecycle::State& state);

  // Loaded envelope (populated on_configure).
  EnvelopeIntersection envelope_;
  // #847: the envelope a jog step's rows are validated against: envelope_, each joint's
  // position range widened to include the step's row-0 value, so a joint resting past its
  // limit may be held there (or stepped back in), never commanded further out. Sized at
  // configure; written per step without allocating.
  EnvelopeIntersection jog_envelope_;
  bool envelope_loaded_{false};

  // Self-collision model (populated on_configure; disabled by
  // default so manifests without collision geometry behave exactly as before).
  CollisionModel collision_model_;
  CollisionScratch collision_scratch_;
  std::vector<std::string> collision_link_names_;
  bool self_collision_enabled_{false};
  double self_collision_margin_m_{0.0};
  std::size_t collision_required_dof_{0};

  /// ADR-0121 exemption provider (`exemption_provider`, empty = none; sim only). The
  /// loader is declared before the instance so the instance is destroyed first.
  /// Loading never fails configure: any refusal leaves the kernel with no provider.
  void load_exemption_provider();
  /// The #349 hand speed / lead measurement setup; "" on success, else why it is refused.
  /// `param` names the list in the refusal (`exemption_provider_links` for the provider).
  std::string configure_workspace_measurement(const std::vector<std::string>& names,
                                              std::string& listed,
                                              const char* param = "workspace_contact_links");
  std::unique_ptr<pluginlib::ClassLoader<ExemptionProvider>> provider_loader_;
  std::shared_ptr<ExemptionProvider> provider_;
  std::string provider_status_{"none"};
  std::vector<std::uint8_t> provider_links_;  ///< per collision link: relaxable (hand) link
  std::array<TrackedObjectView, kMaxTrackedObjects> provider_tracked_{};
  std::array<int, kMaxTrackedObjects> provider_view_index_{};  ///< tracked_ k -> view index
  std::vector<AttachmentView> provider_attachments_;  ///< sized at load (no per-chunk alloc)
  std::uint64_t provider_pairs_total_{0};
  std::chrono::steady_clock::time_point provider_last_warn_{};
  std::bitset<kMaxGraspMaskLinks> provider_link_bits_{};  ///< `provider_links_` as a link mask
  TrackedGraspTable provider_hands_{};  ///< the hands, for the provider's DeclarationView
  bool provider_hands_valid_{false};
  /// tracked_grasp_extra_contact_links, resolved: the provider's extra fixed jaws.
  std::bitset<kMaxGraspMaskLinks> grasp_extra_links_{};
  CollisionScratch provider_meas_scratch_;  ///< FK at the measured state (sized at load)
  std::vector<double> provider_q_fk_;       ///< its FK input (sized at load)
  /// The workspace region is ingested for the in-tree #349 rule OR for a loaded provider; the
  /// in-tree rule still needs `workspace_contact_enabled_`.
  bool workspace_ingest_enabled_{false};
  bool ws_provider_measure_{false};     ///< this candidate: measure the hand for the provider only
  bool provider_task_box_live_{false};  ///< this candidate: the provider was handed a live box
  /// API v5: the provider enabled the #349 rule (`workspace_contact_config`) with the in-tree one
  /// off, and the region its per-pair verdict is computed on (`ProviderGate::workspace`).
  bool provider_workspace_on_{false};
  WorkspaceContactRegion provider_workspace_{};
  std::uint64_t voxel_grid_seq_{0};       ///< bumped on every grid ingest (provider view)
  bool provider_replaces_region_{false};  ///< ExemptionProvider::replaces_grasp_region()

  // Voxel phase — dense occupancy grid (octomap path). `voxel_grid_`
  // is a view into the pre-sized `voxel_occupancy_` buffer.
  VoxelGrid voxel_grid_;
  std::vector<std::uint8_t> voxel_occupancy_;
  bool world_voxel_enabled_{false};
  double world_voxel_margin_m_{0.0};
  double world_voxel_deadline_s_{0.5};
  std::size_t world_voxel_max_cells_{0};
  bool voxel_received_{false};
  bool voxel_overflow_{false};
  // ROS clock type, like this->now(): every age check subtracts before it
  // looks at the received flag, and a default (system-time) stamp throws.
  rclcpp::Time voxel_stamp_{0, 0, RCL_ROS_TIME};
  /// `world_voxel_data_age_budget_ms` in seconds; in (0, 3] s whenever the
  /// world check is enabled (configure refuses anything else).
  double world_voxel_data_age_budget_s_{kDefaultWorldVoxelDataAgeBudgetMs / 1000.0};
  /// The grid's `source_stamp` (capture of the newest cloud in it), when set.
  bool voxel_source_known_{false};
  rclcpp::Time voxel_source_stamp_{0, 0, RCL_ROS_TIME};
  /// Frame the occupancy grid is published in. A place region declared in any
  /// other frame is refused: a region measured in one frame and applied in
  /// another is a relaxation aimed at the wrong volume.
  std::string voxel_frame_id_;

  // Peer phase (ADR-0137). `peer_grid_` is a view into `peer_occupancy_`, sized
  // like the world grid. It stays default-constructed apart from its lattice and
  // cells: no place, grasp or workspace region and no provider, ever.
  VoxelGrid peer_grid_;
  /// Per link of `collision_model_`: 1 for a link no chunk moves (fixed to the root or
  /// moved only by base dofs), which the peer check skips (`check_voxel_collision`'s
  /// `unchecked_links`).
  std::vector<std::uint8_t> peer_unchecked_links_;
  /// Per link: 1 = a scene carrier (`collision_carrier_links`), not checked against the
  /// world grid or an attached payload (held or frozen after release); empty = no carrier.
  std::vector<std::uint8_t> carrier_links_;
  std::vector<std::uint8_t> peer_occupancy_;
  bool peer_voxel_enabled_{false};
  double peer_voxel_deadline_s_{kDefaultPeerVoxelDeadlineMs / 1000.0};
  double peer_voxel_data_age_budget_s_{kDefaultPeerVoxelDataAgeBudgetMs / 1000.0};
  bool peer_received_{false};
  bool peer_overflow_{false};
  rclcpp::Time peer_stamp_{0, 0, RCL_ROS_TIME};
  bool peer_source_known_{false};
  rclcpp::Time peer_source_stamp_{0, 0, RCL_ROS_TIME};
  std::string peer_frame_id_;

  // Attached-payload phase — grasped objects moved out of world occupancy and
  // re-checked as collision-active robot geometry (ADR-0092). Fixed-capacity
  // preallocated storage sized at configure; the hot path never allocates.
  AttachedModel attached_model_;
  std::vector<std::string> attached_labels_;  ///< per-object id label, capacity = max objects
  // Wire provenance parallel to accepted attached objects. Exposed only as
  // bounded diagnostic evidence when that payload is part of a reported pair.
  std::vector<std::string> attached_evidence_kinds_;
  std::vector<std::string> attached_evidence_refs_;
  bool attached_collision_enabled_{false};
  double attached_collision_margin_m_{0.0};
  double attached_collision_deadline_s_{0.5};
  std::size_t attached_max_objects_{0};
  std::size_t attached_max_primitives_{0};
  std::size_t attached_max_touch_links_{0};
  bool attached_received_{false};
  bool attached_overflow_{false};
  // ROS clock type, like this->now(): every age check subtracts before it
  // looks at the received flag, and a default (system-time) stamp throws.
  rclcpp::Time attached_stamp_{0, 0, RCL_ROS_TIME};
  std::uint64_t attached_revision_{0};
  /// Hash of the accepted attached set's (object_id, epoch, attach_link): a revision edge retakes
  /// the embedded-residue snapshot only when it changes (or a provider is loaded).
  std::size_t attached_set_identity_{0};
  /// Per accepted object, in slot order: the same (object_id, epoch, attach_link) hash. On a
  /// set change a payload found here keeps its attach-time residue in its new slot.
  std::array<std::size_t, 8> attached_object_identity_{};
  std::size_t attached_object_identity_n_{0};
  /// Bit i: object i's embedded-residue baseline is (re)taken on the next tick — only
  /// payloads new to the set, so a carried one never re-baselines what it overlaps now.
  std::uint8_t attached_contact_snapshot_mask_{0};
  bool attached_contact_active_{false};
  /// Identity of the support-contact attestation currently armed for one
  /// payload slot. The attachment set is heartbeated, so the kernel re-arms a
  /// witness only when this key changes — otherwise a republished snapshot
  /// would resurrect an exemption that separation had already killed.
  struct SupportWitnessKey {
    std::string object_id;
    std::string support_id;
    std::int64_t stamp_ns{0};
    bool valid{false};
    bool operator==(const SupportWitnessKey& other) const noexcept {
      return valid == other.valid && stamp_ns == other.stamp_ns && object_id == other.object_id &&
             support_id == other.support_id;
    }
  };
  /// Issue #418 K1: the last accepted tracked-object set (`tracked_n_ == 0`
  /// when none was published or the last one was refused). Fixed capacity.
  struct TrackedEntry {
    std::string object_id;
    std::uint32_t epoch{0};
    bool live{false};       ///< status confirmed / occluded / bound
    bool released{false};   ///< status released: the tracker let go of it (K5 trigger)
    GraspTargetRegion box;  ///< the containing box, validated as a grasp region
    // Issue #418 eligibility inputs, recorded at ingest (a provider's TrackedObjectView).
    bool target{false};       ///< role == "target"
    bool contact{false};      ///< role "target" or "destination": touched by design
    bool exemptible{false};   ///< status confirmed / occluded (never bound / split / …)
    bool provisional{false};  ///< exemption geometry only, never a K3 binding
    std::string declaration_key;
    std::size_t id_hash{0};          ///< std::hash of object_id (the K6 retirement key)
    std::int64_t confirmed_ns{0};    ///< last_confirmed_stamp_ns (source clock)
    std::uint32_t visible_cells{0};  ///< the tracker's expected-cell count
    bool cover_ok{false};            ///< the kernel's own cover check on the current grid
    /// Issue #418: measured support top less one cell (grid frame z), for a provider; NaN = none.
    double support_z{std::numeric_limits<double>::quiet_NaN()};
    /// Issue #418: the clearing floor (support top + one cell, base z), for a provider; NaN = none.
    double floor_z{std::numeric_limits<double>::quiet_NaN()};
  };
  std::array<TrackedEntry, kMaxTrackedObjects> tracked_{};
  /// The provider's read-only view of one tracked entry (ADR-0121).
  TrackedObjectView tracked_view(const TrackedEntry& e) const noexcept;
  std::size_t tracked_n_{0};
  bool tracked_have_revision_{false};
  std::uint64_t tracked_revision_{0};
  std::string tracked_refusal_reason_;  ///< last announced refusal (logged on change)
  std::string
      tracked_set_frame_;  ///< frame of the last accepted set (the cover check re-checks it)
  bool tracked_cover_dirty_{true};  ///< a new grid or set: re-run the cover check once
  /// Issue #418: per tracked identity, the kernel time (ROS clock) its OWN cover check last
  /// passed. A loaded provider may hold a box whose cover falls short (`hold_cover`) only
  /// until that pass is older than `grasp_region_max_age_s`; then it fails closed.
  struct CoverPass {
    std::size_t id_hash{0};
    std::uint32_t epoch{0};
    std::int64_t pass_ns{0};
    bool held{false};  ///< the last refresh held it (logs the transition once)
  };
  std::array<CoverPass, kMaxTrackedObjects> cover_pass_{};
  std::size_t cover_pass_n_{0};
  /// The live grasp declaration's key, `<target_id>@<stamp_ns>` (what the tracker
  /// stamps on the tracks it grounds or re-keys for that declaration).
  bool tracked_decl_active_{false};
  std::string tracked_decl_key_;
  std::size_t tracked_decl_key_hash_{0};  ///< std::hash of tracked_decl_key_ (provider view)
  std::int64_t tracked_decl_stamp_ns_{0};
  double tracked_decl_timeout_s_{0.0};
  /// The declared static colliders (`static_points_file`), marked per grid for a provider.
  std::vector<Vec3> static_points_;         ///< `static_points_file`, base frame
  std::vector<std::uint8_t> static_cells_;  ///< pre-sized to world_voxel_max_cells
  std::size_t static_cells_marked_{0};      ///< cells marked for `static_cells_for_`
  VoxelGrid static_cells_for_{};            ///< the lattice `static_cells_` was marked on
  bool static_cells_for_valid_{false};
  bool static_cells_lattice_ok_{false};  ///< `static_cells_for_` is the base frame's lattice
  /// Issue #418: an `untracked_grasp` pinch hold's floor (the pinch box's lowest point at the
  /// bind), kept per held object for a provider's view (`AttachmentView::bind_low_z`).
  struct PinchFloor {
    std::string object_id;
    std::string attach_link;
    double floor_z{0.0};
    bool used{false};
    bool seen{false};
  };
  std::array<PinchFloor, 8> pinch_floor_{};
  /// Issue #418 K3: per accepted attachment, its binding. `off_hand` is the
  /// refusal reason (nullptr = a legacy payload or a binding at the hand).
  struct AttachedBinding {
    bool tracked{false};
    std::uint32_t epoch{0};
    const char* off_hand{nullptr};
    /// ADR-0121 (provider view): the kernel's identity match.
    AttachmentView::Evidence evidence{AttachmentView::Evidence::kLegacy};
    std::size_t id_hash{0};
    int track_k{-1};                                              ///< indexes `tracked_`; -1 = none
    double bind_low_z{std::numeric_limits<double>::quiet_NaN()};  ///< untracked hold's floor
  };
  std::vector<AttachedBinding> attached_binding_;  ///< capacity = max objects
  CollisionScratch binding_scratch_;  ///< measured-configuration FK, sized at configure
  std::chrono::steady_clock::time_point binding_last_warn_{};
  std::uint8_t support_witness_live_{0};  ///< bit i: object i's witness is still live
  std::vector<SupportWitnessKey> support_witness_keys_;
  std::vector<SupportWitnessKey> support_witness_keys_next_;  ///< same capacity, swapped in
  /// A producer-released record's window (`apply_declared_release`), keyed on the record's
  /// (object id, epoch, stamp). Capacity = max attached objects, assigned at configure.
  struct ReleasedRecord {
    bool used{false};
    bool seen{false};  ///< on the last accepted wire
    bool closed{false};
    std::string object_id;
    std::uint32_t epoch{0};
    std::int64_t stamp_ns{0};
    std::int64_t opened_ns{0};
  };
  std::vector<ReleasedRecord> released_records_;
  /// Per accepted attachment, the wire's `released_by_link` resolved to a collision link (-1 =
  /// held). Node-side, so the provider-visible `AttachedObject` keeps its layout.
  std::vector<int> attached_released_by_;
  /// Per collision link: FK never moves it (no dof on its chain but the zeroed mobile-base ones).
  std::vector<std::uint8_t> link_static_;
  double support_witness_max_patch_radius_m_{0.0};
  double support_witness_max_penetration_m_{0.0};
  /// Place-phase declaration state (ADR-0097 + its 2026-08-14 amendment).
  /// `place_region_` is the resolved, validated region; the stamp/timeout pair
  /// is the liveness key the kernel re-evaluates itself rather than trusting the
  /// producer to stop publishing (HZ-0097-3 mitigation 2's backstop, which
  /// HZ-0097-4 inherits). `place_declaration_target_` exists only so a stop at a
  /// reduced margin can name the declaration that reduced it (HZ-0097-2
  /// mitigation 1); nothing branches on it.
  PlaceApproachRegion place_region_{};
  /// Backing store for `place_region_.geometry` (ADR-0098). Sized once at
  /// configure to `kMaxPlaceTargetPrimitives` and never resized, so the view the
  /// region hands the hot path can never dangle behind a reallocation; the
  /// scratch is the by-name decode of the same list, reused across messages so
  /// the ingest allocates nothing per world-state beat.
  std::vector<AttachedPrimitive> place_geometry_;
  std::vector<AttachedPrimitiveInput> place_geometry_scratch_;
  std::int64_t place_declaration_stamp_ns_{0};
  /// Measurement age bounds for the producer regions (`*_region_max_age_s`,
  /// resolved at configure) and the ingested place region's own `stamp_ns`.
  double place_region_max_age_s_{0.0};
  double grasp_region_max_age_s_{0.0};
  std::int64_t place_region_stamp_ns_{0};
  std::int64_t grasp_region_stamp_ns_{0};
  double place_declaration_timeout_s_{0.0};
  std::string place_declaration_target_;
  /// Last announced place-region refusal, as (reason token, target). The
  /// attachment set is heartbeated, so a refusal is normally a standing state
  /// rather than an event — the pre-grasp `no_object` case holds for the entire
  /// approach — and re-announcing it per message buries the transitions that do
  /// matter. Refusals are logged on a change of this pair only; the standing
  /// state stays readable on the 1 Hz `/diagnostics` `place_region` key.
  std::string place_region_refusal_reason_;
  std::string place_region_refusal_target_;
  /// Grasp-phase declaration state (ADR-0115 draft). Off unless
  /// `grasp_allowance_enabled`; `grasp_allowlist_` is the launch-derived set of
  /// contact links (`grasp_contact_links`, resolved at configure — an unknown
  /// name fails configure). `grasp_region_` is the validated region whose mask
  /// is the declaration's `contact_links` (all of which must be allowlisted).
  bool grasp_allowance_enabled_{false};
  std::bitset<kMaxGraspMaskLinks> grasp_allowlist_{};
  GraspTargetRegion grasp_region_{};
  std::int64_t grasp_declaration_stamp_ns_{0};
  double grasp_declaration_timeout_s_{0.0};
  std::string grasp_declaration_target_;
  /// Identities (target, stamp) of every retired declaration, up to
  /// `kGraspRetiredCapacity` (oldest evicted, logged once per activation). The
  /// world state is heartbeated, so without this a retired exemption would
  /// re-arm on the next beat; a retired identity never arms again — for every
  /// pick of a multi-pick goal, not only the last one.
  RetiredGraspSet grasp_retired_{};
  /// Issue #418 K6: tracked identities (object_id hash, epoch) whose handover
  /// latched and then retired. A retired (id, epoch) is never a handover again;
  /// the tracker re-grounds a released object under a new epoch, which may arm.
  /// Coexists with `grasp_retired_`, which still keys every declaration.
  RetiredGraspSet tracked_retired_{};
  bool grasp_retired_overflow_logged_{false};
  /// Region latched at the handover edge, keyed by (target, stamp) like the
  /// retirement memory. Later snapshots of that declaration cannot move or
  /// resize it, so a producer re-measuring the carried payload at its live pose
  /// cannot extend the exemption by dragging the box along with it; nor change
  /// its contact links or held object (`grasp_latched_object_`), which retires it.
  GraspTargetRegion grasp_latched_region_{};
  std::string grasp_latched_object_;
  std::uint32_t grasp_latched_epoch_{0};  ///< the latched payload's epoch (#418; 0 = legacy)
  bool grasp_latched_tracked_{false};     ///< the latched payload is a TRACKED_OBJECT binding
  /// Identity (target, stamp) of the declaration that last armed a region; see
  /// `grasp_identity_armed`.
  std::string grasp_armed_target_;
  std::int64_t grasp_armed_stamp_ns_{0};
  std::string grasp_latched_target_;
  std::int64_t grasp_latched_stamp_ns_{0};
  bool grasp_latched_{false};
  bool grasp_latched_moved_warned_{false};
  /// Last announced refusal (reason, target): refusals are logged on a change
  /// only; the standing state is on the 1 Hz `/diagnostics` `grasp_region` key.
  std::string grasp_region_refusal_reason_;
  std::string grasp_region_refusal_target_;
  /// Manipulation-workspace contact (#349, draft). Off unless
  /// `workspace_contact_enabled` (which requires `grasp_allowance_enabled`).
  /// `workspace_links_` is the launch-derived hand-link mask
  /// (`workspace_contact_links`, resolved at configure); `workspace_link_index_`
  /// lists the same links, `workspace_link_reach_` their geometry reach (per
  /// link index). The control period is the chunk row spacing the hand speed
  /// is measured over (`workspace_contact_control_period_s`, from the
  /// manifest's `action_spec.control_freq_hz`).
  bool workspace_contact_enabled_{false};
  std::bitset<kMaxGraspMaskLinks> workspace_links_{};
  std::vector<int> workspace_link_index_;
  std::vector<double> workspace_link_reach_;
  double workspace_max_speed_mps_{0.0};
  double workspace_max_lead_m_{0.0};  ///< `workspace_contact_max_lead_m` (push bound)
  double workspace_control_period_s_{0.0};
  // Lead allowance of the row last checked: `step` periods at the speed bound (0 for
  // row 0, the measured state, and every row while `ws_hand_contact_`). Disclosure only.
  double ws_lead_allow_m_{0.0};
  // The measured hand (or its payload) already touches something: a blocked hand does
  // not travel with the command, so no row gets the per-row allowance (#349 review A).
  bool ws_hand_contact_{false};
  // The checked row's hand speed came from the measured velocity (true) or from the
  // commanded row-to-row motion (false): the larger of the two governs (#349 review B).
  bool ws_speed_measured_row_{false};
  std::chrono::steady_clock::time_point attached_fail_closed_last_warn_{};
  // The row that set the last creep scale and its lead (disclosure only).
  double ws_creep_lead_m_{0.0};
  int ws_creep_row_{-1};
  WorkspaceContactRegion workspace_region_{};
  std::int64_t workspace_region_stamp_ns_{0};
  std::int64_t workspace_declaration_stamp_ns_{0};
  double workspace_declaration_timeout_s_{0.0};
  std::string workspace_target_;
  std::size_t workspace_target_hash_{0};
  std::string workspace_refusal_reason_;  ///< last announced refusal (logged on change)
  /// The last grasp declaration ingested was refused (a producer error, not a stale
  /// measurement): its workspace is refused with it (#349 review E).
  bool grasp_declaration_refused_{false};
  /// The last declaration (target hash, stamp) retired because its grasp claim was
  /// wrong — `handover_object_mismatch`, `latch_mismatch` — not a normal release or
  /// handover exit: its workspace is disarmed and does not re-arm on its heartbeat
  /// (#349 review E). A new declaration arms afresh.
  bool grasp_wrong_claim_{false};
  std::size_t grasp_wrong_claim_hash_{0};
  std::int64_t grasp_wrong_claim_stamp_ns_{0};
  /// Disclosure tallies for the armed declaration (summary on drop).
  std::uint64_t workspace_pairs_total_{0};
  double workspace_min_distance_total_{std::numeric_limits<double>::infinity()};
  double workspace_speed_max_seen_{0.0};
  double workspace_lead_max_seen_{0.0};
  /// Per-link last WARN time (≤ 1 Hz per link), sized to the model's links.
  std::vector<std::chrono::steady_clock::time_point> workspace_last_warn_;
  /// Hand-link poses at the previous checked row (plain / tick-partner rows),
  /// sized to the model's links at configure; never allocated on the hot path.
  std::vector<Transform> workspace_prev_plain_;
  std::vector<Transform> workspace_prev_partner_;
  /// An ungrouped slot row's as-published chain: seeded from row 0's previous row, advanced by
  /// the published rows only (their zero padding never advances the plain chain).
  std::vector<Transform> workspace_prev_published_;
  std::vector<Transform> workspace_creep_prev_;  ///< the brake creep's previous scaled row
  std::vector<double> q_workspace_;              ///< row 0's previous configuration (n_dof)
  /// The jaw columns (`workspace_contact_jaw_joints`) and the row they are reset
  /// to measured in, for the lead:
  /// the lead bounds the ARM's push, a closing jaw's squeeze is the gripper's own
  /// effort limit (#349 p_mix02: a closure stroke read as an 80 mm lead).
  std::vector<int> workspace_jaw_cols_;
  std::vector<double> q_lead_;
  /// Hand-link poses at the measured configuration (the lead's reference).
  std::vector<Transform> workspace_meas_pose_;
  /// The last ACCEPTED JOINT_POSITION command per joint (its chunk's last row),
  /// when its last row is due (node clock, ns), and whether one is held. Sized
  /// n_dof at configure. `workspace_cmd_drops_seen_` is `chunks_dropped_` as of
  /// the last candidate: any refusal since forgets every command.
  std::vector<double> workspace_cmd_q_;
  std::vector<std::int64_t> workspace_cmd_due_ns_;
  std::vector<std::uint8_t> workspace_cmd_set_;
  std::uint64_t workspace_cmd_drops_seen_{0};
  /// pro#51: the workspace brake's hold anchor — the last command the kernel PUBLISHED per
  /// joint (an accepted chunk's or a brake's rows: joint d's row s at
  /// `[d * kWorkspaceHoldMaxRows + s]`), when its row 0 was due, its row count, and whether
  /// one is held. Recorded on every accepted chunk, whoever owns the workspace rules.
  /// Unlike `workspace_cmd_q_` neither a brake nor a refusal forgets it (the robot is
  /// still executing it), so consecutive holds keep one anchor; every other reset does.
  /// Usable `kWorkspaceHoldFreshPeriods` past its last row's due time. Sized at configure.
  std::vector<double> workspace_hold_rows_;
  std::vector<std::int64_t> workspace_hold_start_ns_;
  std::vector<std::uint16_t> workspace_hold_horizon_;
  std::vector<std::uint8_t> workspace_hold_set_;
  std::vector<double> q_anchor_;     ///< this brake's hold configuration (n_dof)
  bool ws_hold_anchored_{false};     ///< whether it is (partly) the anchor, not measured
  const char* ws_anchor_why_ = "-";  // why the last brake held at measured
  /// The candidate's hand speed source: true = measured (FK of q_meas_ +
  /// dq_meas_ * period vs q_meas_, row-independent, in
  /// `workspace_measured_speed_mps_`); false = the commanded-speed fallback.
  bool workspace_speed_measured_{false};
  /// #349 workspace brake (`workspace_contact_brake_enabled`, needs the workspace
  /// rule): a JOINT_POSITION chunk whose ONLY reasons to stop are the workspace's
  /// measured hand speed and/or lead is replaced by a hold at the measured pose
  /// (jaws keep their command) instead of an E-stop. `ws_dry_run_` runs the
  /// checks without reporting; `ws_quiet_` also skips the workspace disclosure;
  /// `ws_speed_override_` reads the workspace hand speed and lead as 0.
  bool workspace_brake_enabled_{false};
  bool ws_dry_run_{false};
  bool ws_quiet_{false};
  bool ws_speed_override_{false};
  std::uint64_t workspace_brakes_{0};
  /// Holds answering a COMMAND the relaxed check still refuses (the measured pose
  /// passing): consecutive count and its cap (`workspace_contact_hold_max_consecutive`,
  /// 0 = such commands stop as before). Counted per commanded joint (length n_dof,
  /// sized at configure): a chunk passing as-is resets only the joints it commands,
  /// so another arm's slot passing never resets this arm's run (#349 review).
  std::vector<std::uint64_t> workspace_command_holds_;
  /// Whether `HOLD_WORKSPACE` is published and some joint's run of holds still stands at
  /// half the cap: a chunk accepted for OTHER joints (another arm's slot) must not publish
  /// `DROP_NONE` over it, or the status alternates every tick. Only within the goal
  /// (`trace_id`) the hold was published for: the next goal's first accept clears it.
  bool workspace_hold_standing(const std::string& trace_id) const noexcept {
    if (status_msg_.drop_reason != openral_msgs::msg::SafetyStatus::HOLD_WORKSPACE ||
        status_msg_.trace_id != trace_id) {
      return false;
    }
    for (const std::uint64_t holds : workspace_command_holds_) {
      if (2 * holds >= workspace_hold_max_consecutive_) {
        return true;
      }
    }
    return false;
  }
  std::uint64_t workspace_hold_max_consecutive_{0};
  /// A named geometry of a trip, formatted only when reported or logged: `tag` 'l'
  /// robot link, 'a' attached payload, 'v' voxel cell, 'r' peer-grid cell, 'p' place-target
  /// primitive, 'f' place force gate.
  struct WsName {
    char tag{'l'};
    int idx{-1};
  };
  /// A trip recorded during a brake dry run without allocating (#349 review F).
  struct WsTrip {
    bool set{false};
    const char* kind{""};
    WsName a{};
    WsName b{};
    int step{0};
    CollisionHit hit{};
    double hand_speed_mps{0.0};
    double hand_lead_m{0.0};
    bool speed_measured{false};
  };
  /// The as-is dry run's first trip (and `q_fk_` at it, sized n_dof at configure):
  /// the verdict reported when the brake does not answer it — never re-checked.
  WsTrip ws_first_trip_{};
  std::vector<double> ws_trip_q_;
  /// The first trip of the speed/lead-relaxed pass: why a brake was refused.
  WsTrip ws_refused_trip_{};
  std::chrono::steady_clock::time_point workspace_brake_last_warn_{};
  double workspace_measured_speed_mps_{std::numeric_limits<double>::infinity()};
  bool workspace_speed_max_measured_{false};  ///< source of `workspace_speed_max_seen_`
  std::vector<std::uint8_t> attached_contact_mask_;
  std::vector<double> attached_contact_distance_;
  std::vector<double> attached_contact_temp_block_;  ///< one stride: breaks a slot-move cycle
  std::vector<AttachedObjectInput> attached_ingest_scratch_;  ///< reused across messages
  /// Issue #418 K4: the held bound geometry per TRACKED_OBJECT binding, fixed
  /// capacity. An entry outlives a message that omits it (a dropped-and-re-added
  /// record keeps its union); a slot not on the last wire is reused when needed.
  static constexpr std::size_t kMaxBoundPrimitives = 16;
  struct BoundPayload {
    bool used{false};
    bool seen{false};  ///< on the last accepted wire
    std::string object_id;
    std::string attach_link;
    std::uint32_t epoch{0};
    std::uint64_t revision{0};
    Transform frame{};  ///< the first revision's pose_in_link: the union's object frame
    std::array<AttachedPrimitiveInput, kMaxBoundPrimitives> prims{};
    std::size_t n{0};
    // K5, per binding.
    enum class Release : std::uint8_t { kHeld, kWindow, kClosed };
    Release release{Release::kHeld};
    std::int64_t window_opened_ns{0};
    Transform frozen{};              ///< base-frame pose at release
    int hand_link{-1};               ///< the attach link that held it
    bool in_map{false};              ///< closed and the map carries it: the frozen box is dropped
    ReleaseMemory release_memory{};  ///< the provider's release-rule memory (API v5), never read
  };
  std::array<BoundPayload, kMaxTrackedObjects> bound_{};
  std::chrono::steady_clock::time_point bound_cap_last_warn_{};
  std::vector<int> bound_slot_;  ///< per accepted attachment, its `bound_` slot (-1 = none)
  /// Issue #418 K5 window bounds (`tracked_release_clear_m` / `_timeout_s`), resolved at configure.
  double release_clear_m_{0.0};
  double release_timeout_s_{0.0};

  // Measured joint-state seed (Phase 1) + velocity-mode reconstruction
  // (Phase 2). All sized to n_dof at configure; the hot path never allocates.
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  std::vector<std::string> collision_joint_names_;  ///< action-dof-order joint names
  std::unordered_map<std::string, int> joint_name_to_dof_;
  std::vector<double> q_meas_;     ///< latest measured config, dof order
  std::vector<bool> q_meas_seen_;  ///< per-dof: a measurement has landed
  /// Latest measured joint velocity per dof (dof order), whether the last
  /// message naming that joint carried a finite one, and when it landed (ns).
  /// The stamp is also the receipt time of the joint's last accepted (finite)
  /// position: `measured_state_fresh` holds every FK joint to the deadline by it.
  std::vector<double> dq_meas_;
  std::vector<std::uint8_t> dq_meas_seen_;
  std::vector<std::int64_t> dq_meas_stamp_ns_;
  std::vector<std::int64_t> q_meas_src_ns_;  ///< per-dof header stamp of q_meas_ (0 = none)
  /// Per-dof measured position path over `workspace_speed_window_s` (`JointRateWindow`);
  /// empty when the window is 0 (each velocity corroborated by its previous message only).
  std::vector<JointRateWindow> q_rate_window_;
  std::int64_t workspace_speed_window_ns_{0};
  // Issue #373 external-torque observer (collision tier). Off unless the launch
  // emits `force_observer_enabled` with a model; ceilings are per dof, 0 =
  // that joint is not monitored. All buffers sized at configure.
  bool force_observer_enabled_{false};
  ForceObserverModel force_model_;
  ForceObserverState force_state_;
  std::vector<double> joint_external_torque_max_;  ///< per dof (N·m); 0 = unmonitored
  double force_limit_margin_rad_{0.0};
  /// Measured effort per dof, and when the last finite reading landed (ns).
  std::vector<double> tau_meas_;
  std::vector<std::int64_t> tau_meas_stamp_ns_;
  /// The reported joint velocity, uncapped: the #349 corroboration clamp on
  /// `dq_meas_` would put quantisation spikes into the observer's momentum.
  std::vector<double> dq_raw_;
  std::int64_t force_last_sample_ns_{0};
  bool force_estimate_valid_{false};
  double force_peak_ratio_{0.0};  ///< max |r|/ceiling since the last diagnostics tick
  std::int64_t force_last_publish_ns_{0};
  rclcpp_lifecycle::LifecyclePublisher<sensor_msgs::msg::JointState>::SharedPtr
      external_torque_pub_;
  sensor_msgs::msg::JointState external_torque_msg_;
  std::vector<int> collision_fk_dofs_;    ///< dof indices FK actually consumes
  std::vector<int> collision_base_dofs_;  ///< mobile-base dofs zeroed for base-relative FK
  /// Station mode (see `update_station`): per base dof, 1 when revolute (yaw).
  std::vector<std::uint8_t> base_dof_angular_;
  std::vector<double> station_anchor_;  ///< base dof positions of the current station
  bool station_anchor_set_{false};
  double station_translation_m_{kDefaultStationTranslationM};
  double station_rotation_rad_{kDefaultStationRotationRad};
  /// Kernel time of the last detected base motion; 0 = never moved since configure.
  std::int64_t base_moved_ns_{0};
  bool station_allowance_live_{false};  ///< an allowance was live at the last note
  std::int64_t station_last_ns_{0};     ///< kernel time of the last station update

  std::vector<double> q_check_;  ///< velocity-integration accumulator (no alloc)
  std::vector<double> q_fk_;     ///< per-config FK input (base zeroed; no alloc)
  // ADR-0102 slot rows (a JOINT_POSITION chunk whose joint_names leave an FK
  // dof uncommanded): those joints are checked at their measured pose, and
  // again at the target an accepted slot of the SAME tick committed for them.
  // Sized to n_dof at configure; the hot path never allocates.
  std::vector<std::uint8_t> slot_commanded_;   ///< per-dof: this chunk commands it
  std::vector<double> tick_target_;            ///< per-dof: same-tick accepted slot target
  std::vector<std::uint8_t> tick_target_set_;  ///< per-dof: tick_target_ holds a value
  std::uint64_t tick_target_session_{0};       ///< (session, tick) tick_target_ belongs to
  std::uint32_t tick_target_tick_{0};
  bool q_meas_received_{false};
  rclcpp::Time q_meas_stamp_{0, 0, RCL_ROS_TIME};
  /// Last on_configure / on_activate; ages never-received inputs. ROS clock type, like
  /// this->now(): a default (system-time) stamp made the subtraction throw for a
  /// candidate between configure and activate.
  rclcpp::Time activated_stamp_{0, 0, RCL_ROS_TIME};
  double collision_seed_dt_s_{0.0};         ///< velocity-integration step (s); 0 → reactive only
  double collision_state_deadline_s_{0.2};  ///< max measured-state age for seed-modes

  // Phase 3 — predictive Cartesian (CARTESIAN_DELTA) look-ahead via the
  // damped-least-squares Jacobian. Reconstructs the per-step joint config the EE
  // deltas drive toward and checks the full capsule boundary at each step (last
  // step always; intermediate steps up to the budget). Reactive measured-config
  // check is the guaranteed floor, so this is purely additive early warning.
  int collision_ee_link_{-1};              ///< EE collision-link index; <0 disables predict
  double collision_predict_lambda_{0.05};  ///< DLS damping (rad/m near singularities)
  double collision_predict_margin_growth_m_{
      0.01};  ///< margin growth after first step (bounds accumulated DLS residual)
  std::size_t collision_predict_max_steps_{0};  ///< cap on look-ahead steps; 0 → all rows
  std::vector<double> q_predict_;               ///< predictive-IK accumulator (no alloc)
  std::vector<double> dq_;                      ///< per-step joint increment (no alloc)
  std::vector<std::uint8_t> dof_blocked_;       ///< base dofs excluded from the arm Jacobian

  // Runtime parameters.
  double estop_reset_cooldown_s_{kDefaultEstopResetCooldownSec};

  // #847 operator jog (refusal-only: a jog step passes every open check or is dropped).
  bool jog_enabled_{false};
  double jog_max_step_rad_{0.02};
  double jog_max_speed_rad_s_{0.1};
  double jog_control_period_s_{0.0};  ///< the HAL's row period; required when enabled
  double jog_idle_timeout_s_{60.0};
  bool jog_active_{false};
  /// The open session's id: only its holder steps or ends it (#847 review). Empty when none.
  std::string jog_session_id_;
  // #847: the step being judged's JogStep.step_id (validated; empty if none), echoed in its
  // verdict so the sender matches its own (the dashboard does).
  std::string jog_step_tag_;
  bool jog_in_flight_{false};  ///< on_candidate_action is checking a jog step
  /// API v7 (#847): the provider recorded this session's latched pairs (the first measured-pose
  /// pass of the session ran); reset whenever a session opens or ends.
  bool jog_latched_{false};
  /// The measured pose when the session opened: the latching pass runs at it, never at a later
  /// pose, so what the arm sagged into before the first step is not "parked in". Invalid (no
  /// measured state at the start): nothing is latched and the jog keeps the open verdicts.
  std::vector<double> jog_q_start_;
  bool jog_q_start_valid_{false};
  std::uint32_t jog_step_id_{0};  ///< counts the session's steps, for the provider's `step_id`
  /// The deepest contact the provider tolerated in this step's passes (m, +inf = none): the
  /// latch, the measured pose, row 0 and the later rows. Logged per step (`safety.jog_depths`),
  /// the evidence the provider's sag budget and step tolerance are sized from.
  std::array<double, 4> jog_depth_m_{};
  /// Open or end the provider's jog session and clear the jog gates (idempotent, noexcept).
  void jog_provider_session(bool open) noexcept;
  /// 0 = none, 1 = latching pass, 2 = a step's rows (`ProviderGate::jog_phase`), on both grids.
  void jog_provider_phase(std::uint8_t phase) noexcept;
  std::chrono::steady_clock::time_point jog_last_at_{};
  std::uint64_t jog_steps_admitted_{0};
  std::uint64_t jog_steps_refused_{0};
  std::vector<int> jog_hold_dofs_;  ///< jog_hold_command_joints as dofs (the grippers)
  /// Each held dof's last published command (a single value: a one-row chunk, a played jog
  /// row, or a chunk whose rows all agree). A chunk whose jaw rows differ leaves the target
  /// the HAL executes unknown (kJogHoldAmbiguous): a jog of any other joint is then refused,
  /// never held at a guess that could loosen a grip (#877 review).
  std::vector<double> jog_cmd_lo_;
  std::vector<double> jog_cmd_hi_;
  std::vector<std::uint8_t> jog_cmd_set_;  ///< jog_cmd_lo_/hi_ hold a command for that dof
  /// jog_row_ is this session's last played row: a later step holds the joints it does not
  /// move there (their command), not at measured, so tracking error never accumulates.
  bool jog_row_valid_{false};
  // #847: an admitted jog ramp, played one row per jog_control_period_s (every HAL holds one
  // command for one control period: ALOHA sends row 0, the MuJoCo twin applies the last row).
  openral_msgs::msg::ActionChunk jog_play_;
  openral_msgs::msg::ActionChunk jog_row_;  ///< the row being played, sized once per step
  std::size_t jog_play_next_{0};
  bool jog_playing_{false};
  /// When the playing ramp was admitted: no row publishes after this + kJogMaxRampS.
  std::chrono::steady_clock::time_point jog_play_admitted_at_{};
  rclcpp::TimerBase::SharedPtr jog_play_timer_;

  // Latch + counters.
  bool fault_latch_{false};
  // Step measurement (`measure_steps`): sized at configure, observation only.
  double step_row_period_s_{0.0};  ///< 0 = off
  std::vector<double> step_prev_;  ///< each joint's last commanded target
  std::vector<std::uint8_t> step_prev_set_;
  double step_ratio_{0.0};                   ///< last chunk: largest row-to-row ratio
  double step_start_ratio_{0.0};             ///< last chunk: first row against measured
  std::vector<double> step_ratio_by_joint_;  ///< largest since configure
  std::vector<double> step_start_by_joint_;
  std::uint64_t steps_over_limit_{0};
  std::uint64_t step_starts_over_limit_{0};
  StopRecord stop_record_;
  std::vector<std::string> other_stops_;  ///< records and notes that a reset deletes
  std::string latched_by_;  ///< what latched the present stop first, in any process; "" if none
  std::string restored_detail_;  ///< why an earlier process's stop is latched; "" otherwise
  std::chrono::steady_clock::time_point last_estop_at_{};
  // ADR-0140: one count per /openral/estop message on the wire, seeded from the wall clock
  // (microseconds) at configure so a restarted kernel never counts below its predecessor.
  // Each self-latch counts the one /openral/estop it publishes (its echo is not counted
  // again); a foreign /openral/estop counts on receipt; a higher count reported on
  // /openral/stop_held replaces it. Carried on SafetyStatus.stop_epoch
  // and every EstopCleared, so a HAL or runner refuses a release older than a stop it holds.
  std::uint64_t stop_epoch_{0};
  // Whether a stop was in effect at any time since this process started. Never cleared: not
  // by a reset, not by a reconfigure. Carried, negated, on SafetyStatus.never_stopped.
  bool ever_stopped_{false};
  std::uint64_t chunks_passed_{0};
  std::uint64_t chunks_dropped_{0};
  std::uint64_t chunks_scaled_{0};
  std::string last_drop_reason_;
  /// Consecutive advisory refusals (#176) — a payload contact inside its own
  /// declared place region, refused without latching. Reset by any accepted
  /// chunk; at `place_advisory_max_consecutive_` the next one latches like any
  /// other stop, so a robot cannot sit in the band shoving a shelf forever.
  std::uint64_t advisory_refusals_{0};
  std::uint64_t place_advisory_max_consecutive_{0};
  /// `payload_world_contact_refuses`: a carried payload's world contact refuses the chunk
  /// without latching (the robot's own links still latch). Consecutive count, for the log;
  /// reset by any accepted chunk.
  bool payload_world_refuses_{false};
  std::uint64_t payload_world_refusals_{0};

  /// Distance-graded velocity scaling (issue #188 — "Path A").
  ///
  /// 2026-08-26 five-round battery measured the cost of accept/drop/latch at
  /// a fixed margin: 11 of 15 stops were inside what 25 mm voxel
  /// quantisation alone explains, each mission-ending. Slowing along the
  /// policy's own path is the response the evidence supports (PACS,
  /// arXiv:2511.06385: 0.70 unfiltered / 0.04 under reactive projection /
  /// 0.72 under chunk-level graded braking).
  ///
  /// collision_scale_proximity_m_ == 0.0 disables the mechanism, restoring
  /// today's behaviour exactly — same rollback shape as
  /// place_advisory_max_consecutive: 0. Default: WG-gated enforcement
  /// surface, the A/B battery is what turns it on.
  double collision_scale_proximity_m_{0.0};
  double collision_scale_k_{0.0};
  double collision_scale_min_{1.0};
  /// Last scale actually logged. The accept path runs at chunk rate, so the
  /// `safety.collision_scaled` line is transition-gated on this rather than
  /// emitted per chunk; the 1 Hz `/diagnostics` counter carries the continuous
  /// signal.
  double last_logged_scale_{1.0};
  /// Reused scale target, so a scaled republish does not allocate after the
  /// first one (the vector keeps its capacity). Untouched while scale == 1.
  openral_msgs::msg::ActionChunk scaled_chunk_;

  /// Velocity scale for a chunk whose nearest checked pair cleared its own
  /// gate margin by `slack_m`. 1.0 outside the band; floored at
  /// `collision_scale_min_` so the band slows the robot but cannot stall it.
  [[nodiscard]] double velocity_scale_for(double slack_m) const noexcept;

  // ADR-0096 — the current /openral/safety_status value, kept as a reusable
  // member so transitions do not build a message from scratch. Default
  // `drop_reason` is 0 (== KIND_TIMEOUT) which is never a state this kernel
  // reports; the activation publish overwrites it with DROP_NONE before any
  // consumer can read it.
  openral_msgs::msg::SafetyStatus status_msg_;
};

}  // namespace openral_safety_kernel

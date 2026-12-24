// Copyright 2026 OpenRAL Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The exemption-provider seam (ADR-0121). A provider is a pluginlib plugin the
// kernel loads at configure time (parameter `exemption_provider`, empty = none).
// It may only RELAX a verdict the open kernel is about to reach, and only inside
// bounds the kernel itself enforces:
//
//  * the kernel asks only after every open check and every open exemption
//    (ADR-0115, ADR-0092) has run, and only about a pair that would otherwise
//    trip;
//  * only on a link in the kernel's relaxable-link mask (the manifest's hand
//    links, `exemption_provider_links`), ANDed with every answer;
//  * self and payload pairs only when every robot link of the pair is in the mask, or (API v6,
//    self pairs) one is in the mask and the other is a carrier link (`collision_carrier_links`):
//    the hand reaching into what the robot carries is the provider's to tolerate, by phase;
//  * never for a joint/speed/torque limit, the
//    workspace envelope, a lead bound or a watchdog;
//  * the #349 workspace-contact rule's verdict is the kernel's own (API v5): with the in-tree
//    rule off, a provider that enables it (`workspace_contact_config`) gets the kernel's verdict
//    for each pair in the query (`workspace_exempt`) and may only narrow it, never re-derive it;
//  * API v7 (#847, operator jog): while a jog session is open the kernel also asks `jog_pair`
//    about self pairs and peer-grid cell pairs, whatever the mask. The kernel never asks about a
//    world cell or a payload, never during a policy chunk, and a refusal keeps the open verdict;
//  * sim only: the kernel refuses to load any provider off `hal_mode: sim`;
//  * fail closed: no provider, a failed load, an API-version mismatch or a
//    `false` from `initialize` all leave the kernel exactly as with no provider.
//
// Every hook on the per-chunk path is `noexcept`, must not allocate, and is
// timed against the kernel's own per-chunk budget. Nothing a hook returns is
// trusted beyond "tolerate this one pair": the kernel keeps the accounting and
// the disclosure (`CollisionHit::provider_pairs`).

#ifndef OPENRAL_SAFETY_KERNEL__EXEMPTION_PROVIDER_HPP_
#define OPENRAL_SAFETY_KERNEL__EXEMPTION_PROVIDER_HPP_

#include "openral_safety_kernel/collision.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <rclcpp/logger.hpp>
#include <rclcpp/node_interfaces/node_parameters_interface.hpp>

namespace openral_safety_kernel {

/// Bumped on any change to this header's layout or hook semantics. A provider
/// built against another version is refused at load (fail closed).
inline constexpr std::uint32_t kExemptionProviderApiVersion = 7;

/// A provider's answer for one pair. Anything but `kTolerate` keeps the open
/// kernel's verdict.
enum class ProviderVerdict : std::uint8_t {
  kRefuse = 0,
  kTolerate = 1,
};

/// Read-only snapshot of one tracked object as the kernel accepted it (after
/// the open K1 ingest; never a K6-retired identity).
struct TrackedObjectView {
  std::size_t id_hash{0};  ///< std::hash of object_id (the K6 key)
  std::uint32_t epoch{0};
  bool live{false};                ///< confirmed / occluded / bound
  bool released{false};            ///< the tracker let go of it
  bool target{false};              ///< role == "target"
  bool contact{false};             ///< role target or destination
  bool exemptible{false};          ///< confirmed / occluded
  bool provisional{false};         ///< exemption geometry only, never payload
  bool cover_ok{false};            ///< the kernel's OWN cover check on this grid
  std::uint32_t visible_cells{0};  ///< the tracker's expected visible cells
  std::int64_t confirmed_ns{0};    ///< last confirmation, source clock
  /// The kernel's own `region_measurement_fresh` on `confirmed_ns` against
  /// `grasp_region_max_age_s` (API v5): the age verdict a provider must not re-derive.
  bool confirmed_fresh{false};
  double support_z{0.0};                ///< NaN = none
  double floor_z{0.0};                  ///< NaN = none
  std::size_t declaration_key_hash{0};  ///< std::hash of the track's declaration_key (API v2)
  GraspTargetRegion box{};              ///< the validated containing box
};

/// One accepted attachment (same index as the kernel's AttachedModel) and the kernel's identity
/// match for it (API v4). The kernel keeps only the identity matching (refusal-type ingest);
/// whether a binding owns its cells is the provider's rule.
struct AttachmentView {
  enum class Evidence : std::uint8_t {
    kLegacy = 0,             ///< any other evidence kind
    kTracked = 1,            ///< evidence_kind "tracked_object"
    kProvisionalSingle = 2,  ///< "pinch_fallback" naming exactly one `provisional:<id>`
    kUntrackedGrasp = 3,     ///< "pinch_fallback" with evidence_ref "untracked_grasp"
  };
  std::size_t object_id_hash{0};  ///< std::hash of the wire object_id
  std::uint32_t epoch{0};
  int attach_link{-1};
  Evidence evidence{Evidence::kLegacy};
  bool on_hand{false};  ///< kTracked: the kernel's K3 binding check holds it on the hand
  /// Index into `CandidateView::tracked`: the bound track (kTracked: live, same id and epoch) or
  /// the single live provisional track the evidence names (kProvisionalSingle); -1 = none.
  int track_index{-1};
  /// kUntrackedGrasp: the lowest base-frame z of the payload's primitives at the first ingest that
  /// saw this hold (measured FK at that ingest), kept while the hold lasts; NaN = unknown.
  double bind_low_z{std::numeric_limits<double>::quiet_NaN()};
};

/// The live grasp declaration as the kernel's OWN ingest validated it (API v2). The refusal-type
/// checks (frames, ages, backstop, retirement, refusal, wrong claim) stay in the open kernel; a
/// provider reads only their verdicts.
struct DeclarationView {
  bool live{false};            ///< the kernel's ADR-0115 verdict (`grasp_declaration_live`)
  bool refused{false};         ///< the kernel refused the declaration
  bool wrong_claim{false};     ///< the kernel matched a wrong claim to this identity
  bool tracked_active{false};  ///< the K2 identity checks passed (active, target, not retired)
  std::size_t key_hash{0};     ///< std::hash of "<target_id>@<stamp_ns>" (tracked_active only)
  std::int64_t stamp_ns{0};
  double timeout_s{0.0};
  const GraspTargetRegion* grasp_region{nullptr};    ///< kernel-ingested; null when not live
  const WorkspaceContactRegion* workspace{nullptr};  ///< kernel-ingested; null when not live
  /// The robot's hands (per-hand finger link sets and TCP samples), built by the kernel from
  /// `grasp_contact_links` at configure; boxes empty. Null without `grasp_allowance_enabled`.
  const TrackedGraspTable* hands{nullptr};
};

/// Why the kernel reset its per-chunk state (API v2). A provider that keeps command memory forgets
/// it on every reason.
enum class ResetReason : std::uint8_t {
  kOther = 0,
  kConfigure,
  kActivate,
  kCleanup,
  kRefusal,
  kLatch,
  kExternalEstop,
  kEstopReset,
  kDeclarationChanged,
};

/// A JOINT_POSITION chunk the kernel accepted (API v2): its last row, which joints it commanded,
/// its length and when it was accepted (it plays out over `horizon - 1` control periods).
struct CandidateOutcome {
  const double* q_last_row{nullptr};       ///< n_dof
  const std::uint8_t* commanded{nullptr};  ///< n_dof, 1 = commanded; null = every joint
  std::size_t n_dof{0};
  int horizon{0};
  std::int64_t accepted_ns{0};  ///< kernel clock
};

/// Everything a provider may read for one candidate chunk. All pointers are
/// kernel-owned and valid only for the duration of the call that receives the
/// view (or until the next `begin_candidate`). `measured` is the kernel's FK at
/// the same measured state its own checks use (base dofs zeroed).
struct CandidateView {
  const CollisionModel* model{nullptr};
  const VoxelGrid* grid{nullptr};             ///< null = no fresh grid this chunk
  const CollisionScratch* measured{nullptr};  ///< FK at the measured state; null = stale
  const double* q_measured{nullptr};          ///< n_dof, null = stale
  const double* dq_measured{nullptr};         ///< n_dof, null = no fresh velocity
  std::size_t n_dof{0};
  const TrackedObjectView* tracked{nullptr};  ///< tracked set after K1
  std::size_t n_tracked{0};
  const std::uint8_t* relaxable_links{nullptr};  ///< per link index; the kernel's mask
  std::int64_t now_ns{0};                        ///< kernel clock (ROS time)
  bool position_mode{false};                     ///< JOINT_POSITION chunk
  double control_period_s{0.0};
  DeclarationView declaration{};      ///< API v2
  std::int64_t region_max_age_ns{0};  ///< `grasp_region_max_age_s` (API v2)
  bool tracked_frame_ok{false};       ///< the tracked set and the grid share a frame (API v2)
  bool tracked_stream_fresh{false};   ///< the kernel's verdict on the tracked set's stream (API v2)
  std::uint64_t grid_seq{0};          ///< bumped on every grid the kernel ingests (API v2)
  double workspace_period_s{0.0};     ///< the hand-speed measurement's control period (API v2)
  /// The declared static colliders' cells on THIS grid (one byte per cell, non-zero = static),
  /// `static_cells_n` = the grid's cell count; null when there are none or the lattice does not
  /// match (API v2).
  const std::uint8_t* static_cells{nullptr};
  std::size_t static_cells_n{0};
  const AttachedModel* attached_model{nullptr};  ///< API v4: primitives, hulls, touch links
  const AttachmentView* attachments{nullptr};    ///< API v4; same index as the AttachedModel
  std::size_t n_attachments{0};
  bool static_points_declared{false};  ///< declared static colliders exist (API v4)
  bool voxel_overflow{false};          ///< the last grid overflowed the kernel's buffer (API v4)
};

/// One (robot link, occupied cell) pair the open kernel is about to trip on.
struct VoxelPairQuery {
  int link{-1};                             ///< robot link index (always in the mask)
  std::size_t cell{0};                      ///< occupancy index
  Vec3 cell_center_base{};                  ///< cell centre, robot base frame
  double distance{0.0};                     ///< surface distance the open check computed
  int row{0};                               ///< checked row of the chunk (0 = measured)
  const CollisionScratch* row_fk{nullptr};  ///< FK at that row
  /// The kernel's own #349 measurement of the hand at this row (API v2; +inf = unknown). The lead
  /// is raw, before any per-row allowance. `row` is the chunk step (-1 = the measured pass).
  double hand_speed_mps{std::numeric_limits<double>::infinity()};
  double hand_lead_m{std::numeric_limits<double>::infinity()};
  bool hand_contact{false};  ///< the measured hand (or its payload) already touches
  /// The kernel's own #349 workspace-contact verdict for this pair (API v5): the hand slow and
  /// close to its measured pose (the per-row lead allowance applied) on the provider's bounds
  /// (`workspace_contact_config`), its link(s) in the workspace's mask, and the cell (or, for a
  /// self pair, both links' origins) inside the live workspace. False whenever the provider has
  /// not enabled the rule, the in-tree rule is on (it decided first) or no workspace is live.
  bool workspace_exempt{false};
};

/// Two robot links of one self-collision pair about to trip: both in the mask, or (API v6) one in
/// the mask and the other a carrier link.
struct SelfPairQuery {
  int link_a{-1};
  int link_b{-1};
  /// API v6: the pair's carrier link (`collision_carrier_links`; the other link is in the mask),
  /// or -1 when both links are in the mask.
  int carrier_link{-1};
  double distance{0.0};
  int row{0};
  const CollisionScratch* row_fk{nullptr};
  /// The kernel's own #349 measurement of the hand at this row (API v2; +inf = unknown). The lead
  /// is raw, before any per-row allowance. `row` is the chunk step (-1 = the measured pass).
  double hand_speed_mps{std::numeric_limits<double>::infinity()};
  double hand_lead_m{std::numeric_limits<double>::infinity()};
  bool hand_contact{false};  ///< the measured hand (or its payload) already touches
  /// The kernel's own #349 workspace-contact verdict for this pair (API v5): the hand slow and
  /// close to its measured pose (the per-row lead allowance applied) on the provider's bounds
  /// (`workspace_contact_config`), its link(s) in the workspace's mask, and the cell (or, for a
  /// self pair, both links' origins) inside the live workspace. False whenever the provider has
  /// not enabled the rule, the in-tree rule is on (it decided first) or no workspace is live.
  bool workspace_exempt{false};
};

/// Which kind of pair a jog query is about (API v7).
enum class JogPairKind : std::uint8_t {
  kSelf = 0,  ///< two robot links: `link_a`, `other` = the other link
  kPeer = 1,  ///< a robot primitive against the peer grid: `other` = a cell it trips on
};

/// One pair about to trip while an operator jog session is open (API v7). Three passes per step,
/// told apart by `latching` and `measured`:
///  * latching: the session's pass at the pose the session opened at. The provider records the
///    pair and its `distance` and returns `kTolerate` (the kernel ignores that pass's verdict);
///  * measured: each step's pass at the measured pose, before its rows. The provider may tolerate
///    only a recorded pair, and takes this pass's `distance` as the step's own reference;
///  * rows (neither flag): the step's rows. The provider may tolerate only a recorded pair that
///    tripped in this step's measured pass (`step_id`), and only without going deeper than it.
/// A self pair is named by its collision primitives (`prim_a`, `prim_b`: capsule index, boxes
/// after the capsules). A peer pair is the primitive `prim_a` against the whole peer grid
/// (`prim_b` -1), asked once per check: its `distance` is the primitive's own depth into the
/// grid's occupied cells (the deepest of points sampled through it, plus a capsule's radius; a
/// box with tight geometry is sampled through its hull, the shape it trips on, never its box), not
/// a cell's, because inside a solid body every cell reads about the same and a primitive leaving
/// it must cross cells it never touched. The depth is searched up to 0.10 m: a primitive deeper
/// than that reads `-infinity`, too deep to measure, and a provider must refuse it (past the
/// search, a step deeper would read the same as the latch). `other` and `other_center` name the
/// first cell it trips on, for disclosure only.
struct JogPairQuery {
  JogPairKind kind{JogPairKind::kSelf};
  int link_a{-1};
  int other{-1};  ///< kSelf: the other link. kPeer: a tripping cell's index (disclosure only)
  int prim_a{-1};
  int prim_b{-1};
  double other_center[3]{0.0, 0.0, 0.0};  ///< kPeer: that cell's centre (disclosure only)
  double distance{0.0};  ///< surface distance (negative = penetration); kPeer: the primitive's
  int row{0};            ///< checked row of the step (0 = the measured pose)
  bool latching{false};
  bool measured{false};
  std::uint32_t step_id{0};  ///< the session's step counter: the measured pass and rows share it
};

/// A carried payload about to trip against an occupied cell (`payload_voxel_pair`) or against a
/// robot link (`payload_self_pair`). Its attach link (and, for a self pair, `other_link`) are in
/// the mask. A frozen payload is offered only to `payload_self_pair`, only in its release window,
/// on the hand that let it go (`release_hand_link`, masked).
struct PayloadPairQuery {
  std::size_t object{0};                         ///< index into the kernel's AttachedModel
  const AttachedModel* attached_model{nullptr};  ///< its primitives and hulls
  const AttachedObject* attached{nullptr};
  Transform object_xf{};  ///< the payload's pose, robot base frame
  int attach_link{-1};
  /// payload_self_pair only: a FROZEN payload (attach_link -1) in its K5 release window, offered
  /// on the hand that let it go; -1 otherwise.
  int release_hand_link{-1};
  int other_link{-1};       ///< payload_self_pair only
  std::size_t cell{0};      ///< payload_voxel_pair only
  Vec3 cell_center_base{};  ///< payload_voxel_pair only
  Vec3 cell_center_grid{};  ///< payload_voxel_pair only, grid axes
  double distance{0.0};
  int row{0};
  const CollisionScratch* row_fk{nullptr};
  /// The kernel's own #349 measurement of the hand at this row (API v2; +inf = unknown). The lead
  /// is raw, before any per-row allowance. `row` is the chunk step (-1 = the measured pass).
  double hand_speed_mps{std::numeric_limits<double>::infinity()};
  double hand_lead_m{std::numeric_limits<double>::infinity()};
  bool hand_contact{false};  ///< the measured hand (or its payload) already touches
  /// The kernel's own #349 workspace-contact verdict for this pair (API v5): the hand slow and
  /// close to its measured pose (the per-row lead allowance applied) on the provider's bounds
  /// (`workspace_contact_config`), its link(s) in the workspace's mask, and the cell (or, for a
  /// self pair, both links' origins) inside the live workspace. False whenever the provider has
  /// not enabled the rule, the in-tree rule is on (it decided first) or no workspace is live.
  bool workspace_exempt{false};
};

/// One tracked object whose kernel cover check fell short this grid, while the kernel's OWN check
/// passed for it within `max_age_ns` (API v3). Holding it keeps `cover_ok` until that pass ages
/// out; the kernel never re-stamps a held pass.
struct CoverHoldQuery {
  TrackedObjectView object{};
  std::int64_t last_pass_ns{0};  ///< the kernel's own last passing check, kernel clock
  std::int64_t now_ns{0};
  std::int64_t max_age_ns{0};
  const CollisionScratch* measured{nullptr};  ///< FK at the fresh measured state
  /// The kernel-ingested workspace (its hand-link mask and box), null when not live.
  const WorkspaceContactRegion* workspace{nullptr};
  double resolution{0.0};  ///< this grid's cell size
};

/// Per-binding memory of a provider's release rule (API v5): kernel-owned, one per bound
/// payload (the kernel's `BoundPayload`), reset whenever a binding starts (a new identity, epoch
/// or slot) and never read by the kernel. A provider keeps its jaw hold and dwell here instead of
/// a table of its own.
struct ReleaseMemory {
  int jaw{-1};  ///< the provider's jaw index for this binding, -1 = not resolved yet
  bool hold_set{false};
  double hold{0.0};                ///< the jaw's position when the hold was first read
  std::int64_t open_since_ns{-1};  ///< kernel clock; -1 = not open
};

/// A bound (carried) tracked payload at a fresh measured state (API v3). Releasing it
/// freezes it in the base frame where it is; the kernel then keeps its own release window (the
/// hand and touch links exempt against it until `tracked_release_clear_m` clear by FK or
/// `tracked_release_timeout_s`) and closes it, exactly as the in-tree K5 does.
struct ReleaseQuery {
  std::size_t object{0};
  const AttachedModel* attached_model{nullptr};
  const AttachedObject* attached{nullptr};
  std::size_t object_id_hash{0};  ///< std::hash of the binding's object_id
  std::uint32_t epoch{0};
  int attach_link{-1};
  bool on_hand{false};                ///< the kernel's K3 binding check holds it on the hand
  const double* q_measured{nullptr};  ///< n_dof, fresh
  std::size_t n_dof{0};
  std::int64_t now_ns{0};
  const TrackedObjectView* tracked{nullptr};  ///< the tracked set (its `released` flags)
  std::size_t n_tracked{0};
  ReleaseMemory* memory{nullptr};  ///< this binding's memory (API v5); never null when asked
};

/// The #349 workspace-contact rule and its brake, requested by a provider while the in-tree rule
/// is off (API v5; v3's `BrakeConfig`). The rule and the brake MECHANISM stay the kernel's: with
/// `enabled` the kernel computes its own #349 verdict on these bounds for every pair it asks about
/// (`workspace_exempt`); with `brake_enabled`, on a refused JOINT_POSITION chunk it re-checks the
/// rows with the hand read as still (speed and lead 0) and, if that passes, holds the measured pose
/// or creeps toward it, every replacement re-checked by every open check. Read once at load and
/// validated by the kernel; an unsound one refuses the provider.
struct WorkspaceContactConfig {
  bool enabled{false};
  double max_speed_mps{0.0};              ///< finite, > 0
  double max_lead_m{0.0};                 ///< finite, (0, kMaxWorkspaceContactLeadM]
  bool brake_enabled{false};              ///< needs `enabled` and the hand measurement
  std::uint64_t hold_max_consecutive{0};  ///< refused commands held in a row before the stop
};

/// The interface. Default implementations refuse everything, so a provider
/// overrides only the hooks it relaxes.
class ExemptionProvider {
public:
  virtual ~ExemptionProvider() = default;

  /// Must return `kExemptionProviderApiVersion` as compiled into the provider.
  virtual std::uint32_t api_version() const noexcept = 0;

  /// Name and version, quoted in every disclosure.
  virtual const char* name() const noexcept = 0;

  /// Configure time, off the hot path; may allocate. `params` lets the provider
  /// declare and read its own parameters (prefix them with its name). Return
  /// false to decline: the kernel then runs with no provider.
  virtual bool initialize(const CollisionModel& model,
                          rclcpp::node_interfaces::NodeParametersInterface::SharedPtr params,
                          const rclcpp::Logger& logger) = 0;

  /// True: the provider REPLACES the open ADR-0115 grasp region as the grasp exemption source
  /// (API v2), as in-tree K2 does today. The kernel then stops applying the region (it only
  /// narrows the open kernel); read once at load and logged.
  virtual bool replaces_grasp_region() const noexcept { return false; }

  /// The #349 rule and brake this provider wants while the in-tree rule is off (API v5); disabled
  /// by default. Read once at load and validated by the kernel; the brake needs the hand
  /// measurement (`workspace_contact_control_period_s`).
  virtual WorkspaceContactConfig workspace_contact_config() const noexcept { return {}; }

  /// Per candidate chunk, before any pair query. Preallocated state only.
  virtual void begin_candidate(const CandidateView& view) noexcept { (void)view; }

  /// A JOINT_POSITION chunk was accepted (API v2). A refusal surfaces as
  /// `on_reset(kRefusal)` before the next candidate.
  virtual void end_candidate(const CandidateOutcome& outcome) noexcept { (void)outcome; }

  /// The kernel reset its per-chunk state (API v2).
  virtual void on_reset(ResetReason why) noexcept { (void)why; }

  /// May this robot link touch this occupied cell?
  virtual ProviderVerdict voxel_pair(const VoxelPairQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// May these two robot links touch? (API v2)
  virtual ProviderVerdict self_pair(const SelfPairQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// A jog session opened (`true`: forget every recorded pair) or ended (`false`). API v7.
  virtual void jog_session(bool open) noexcept { (void)open; }

  /// May this pair touch while the operator jogs out of it? (API v7; self and peer pairs only)
  virtual ProviderVerdict jog_pair(const JogPairQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// May this carried payload touch this occupied cell? (API v2)
  virtual ProviderVerdict payload_voxel_pair(const PayloadPairQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// Is this bound payload released now? (API v3; world-state ingest path, not per chunk)
  virtual ProviderVerdict release_payload(const ReleaseQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// May this object keep a cover the kernel no longer measures? (API v3)
  virtual ProviderVerdict hold_cover(const CoverHoldQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }

  /// May this carried payload touch this robot link? (API v2)
  virtual ProviderVerdict payload_self_pair(const PayloadPairQuery& q) noexcept {
    (void)q;
    return ProviderVerdict::kRefuse;
  }
};

}  // namespace openral_safety_kernel

#endif  // OPENRAL_SAFETY_KERNEL__EXEMPTION_PROVIDER_HPP_

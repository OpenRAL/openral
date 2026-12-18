// SPDX-License-Identifier: Apache-2.0
// Octomap clearing by identity (issue #418, "Octomap clearing by identity").
//
// When the Layer-2 tracker binds a tracked object to a hand it publishes the
// attachment with `evidence_kind == "tracked_object"` and its `(object_id, epoch)`,
// and the object itself in `WorldStateStamped.tracked_objects`. Only such a binding,
// unambiguous (`identity_clearing_track`), clears by identity:
//
// * current pose: grid cells whose centre lies within half a cell of the bound
//   geometry, refined by its tight hull when the producer ships one;
// * sweep: the same test at every pose since `t_attach` (TF history backfill),
//   interpolated half a cell apart, cleared from the octree cell by cell;
// * vacated cells: once, when a tracked object has left its last confirmed box;
// * release window: the box of a just-RELEASED track the bridge had been clearing by
//   identity, while the wire still carries its binding (the kernel's frozen payload,
//   K5), until the track leaves RELEASED or `released_clear_timeout_s`.
//
// Every clear excludes, always: cells centred below the object's `floor_z`, cells
// meeting any OTHER track's box, and cells holding declared static geometry.
// `PINCH_FALLBACK` and ambiguous bindings get none of it: their cells stay obstacles.
//
// Hazard OT-8 (issue #418): this erases occupancy. Every ambiguity resolves to
// clearing less — see the package README, "Clearing by identity".

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <octomap/OcTree.h>
#include <tf2/LinearMath/Transform.h>

#include <openral_msgs/msg/attached_collision_object.hpp>
#include <openral_msgs/msg/occupancy_voxels.hpp>
#include <openral_msgs/msg/tracked_object.hpp>
#include <openral_msgs/msg/tracked_object_set.hpp>
#include <openral_msgs/msg/world_state_stamped.hpp>

#include "openral_octomap_bridge/payload_clearing.hpp"
#include "openral_octomap_bridge/self_filter.hpp"

namespace openral_octomap_bridge {

/// `AttachmentEvidenceKind.TRACKED_OBJECT` / `.PINCH_FALLBACK` wire values.
inline const std::string kTrackedObjectEvidence = "tracked_object";
inline const std::string kPinchFallbackEvidence = "pinch_fallback";

/// Backfill reaches at most this far before the first grid that carries a binding.
inline constexpr double kIdentityBackfillMaxS = 5.0;
/// TF-history sampling step of the backfill.
inline constexpr double kIdentityBackfillStepS = 0.05;
/// Two pose samples further apart in time are not interpolated (the path between
/// them is unknown, and a straight chord could clear where the object never was).
inline constexpr double kIdentityMaxInterpGapS = 0.25;
/// `clear_bbox` requests per clear at most (each one makes `octomap_server`
/// republish the whole map); cells past it stay in the octree.
inline constexpr std::size_t kIdentityMaxClearBoxes = 64;

/// Default `released_clear_timeout_s`: the safety kernel's `tracked_release_timeout_s`
/// default, which this must track (the kernel's release window, K5).
inline constexpr double kReleasedClearTimeoutS = 3.0;
/// Upper bound on `released_clear_timeout_s`, the kernel's own bound on its timeout.
inline constexpr double kReleasedClearTimeoutMaxS = 10.0;

/// `(object_id, epoch)`.
using IdentityKeys = std::set<std::pair<std::string, std::uint32_t>>;

/// One open release window: a RELEASED track's box being cleared.
struct ReleaseClear {
  std::uint32_t epoch{0};
  std::int64_t opened_ns{0};
};
/// Open release windows, by `object_id`.
using ReleaseClears = std::map<std::string, ReleaseClear>;

/// Is the tracked set on `state` one the bridge may act on? Valid, and the set and
/// every box in `grid_frame` (the kernel's own frame rule).
bool tracked_set_usable(const openral_msgs::msg::WorldStateStamped& state,
                        const std::string& grid_frame);

/// The bound track that licenses identity clearing of `object`, or null.
///
/// Null unless: `evidence_kind == "tracked_object"`; the set is usable; exactly one
/// track carries `object.object_id`, with status `bound`, the same `epoch` and
/// `attach_link`, and a finite `floor_z`; no other track is bound to that link and no
/// other attachment rides it (either is an ambiguous binding). On null, `why` (when
/// given) names the first condition that failed, a static snake_case token.
const openral_msgs::msg::TrackedObject*
identity_clearing_track(const openral_msgs::msg::AttachedCollisionObject& object,
                        const openral_msgs::msg::WorldStateStamped& state,
                        const std::string& grid_frame, const char** why = nullptr);

/// A track's box as a `SHAPE_BOX` primitive in the grid frame. `false` on a
/// non-positive or non-finite extent or a degenerate pose.
bool track_box(const openral_msgs::msg::TrackedObject& track, PayloadPrimitive& out);

/// Advance the release windows to `now_ns` and return the RELEASED tracks whose box
/// to clear now (pointers into `state`).
///
/// A window opens for a track that is `released` now and whose `(object_id, epoch)` is
/// in `was_bound` (bindings the bridge cleared by identity on its previous tick, so
/// only unambiguous `tracked_object` ones). It stays open while: the set is usable;
/// exactly one track carries the id, `released`, same epoch, finite `floor_z`, a valid
/// box; exactly one attachment carries the id, with `evidence_kind == "tracked_object"`
/// and the same epoch (the kernel freezes the payload only while the wire carries the
/// binding: without it the box would be in neither the map nor the payload); and
/// `now_ns - opened_ns <= timeout_s`. Otherwise it is erased, and only a new binding
/// the bridge clears can reopen it.
std::vector<const openral_msgs::msg::TrackedObject*>
advance_release_clears(ReleaseClears& windows, const IdentityKeys& was_bound,
                       const openral_msgs::msg::WorldStateStamped& state,
                       const std::string& grid_frame, std::int64_t now_ns, double timeout_s);

/// One convex piece of a bound object's clearing geometry, placed in one frame.
struct IdentityPiece {
  PayloadPrimitive prim;            ///< placed in the clearing frame
  tf2::Transform local_from_frame;  ///< `prim.pose.inverse()`
  bool has_tight{false};
  SelfHull tight;  ///< the box's tight refinement, box frame
};

/// Place `object`'s primitives and their tight refinement (`tight_dop_*`,
/// `tight_hull_vertices`) through `frame_from_link`, replacing `out`. Fails closed
/// (`false`, `out` empty) wherever `place_attached_object` does, and on malformed
/// tight geometry: refinement on a non-box, a DOP not 13 + 13 finite non-inverted
/// slabs, vertices without a DOP, a ragged or non-finite vertex list, or more than
/// `kSelfMaxHullVertices` vertices.
bool place_identity_pieces(const openral_msgs::msg::AttachedCollisionObject& object,
                           const tf2::Transform& frame_from_link, std::vector<IdentityPiece>& out);

/// Does the cell centred at `c` lie in the pieces ⊕ `half_cell`? Each piece is
/// its primitive AND, when present, its tight hull: the hull only ever narrows.
bool identity_covers(const std::vector<IdentityPiece>& pieces, const tf2::Vector3& c,
                     double half_cell);

/// What an identity clear never takes, in the clearing frame.
struct IdentityKeepOut {
  tf2::Vector3 floor_point{0.0, 0.0, 0.0};   ///< a point of the `floor_z` plane
  tf2::Vector3 floor_normal{0.0, 0.0, 1.0};  ///< its up direction
  std::vector<PayloadPrimitive> boxes;       ///< boxes no cleared cell may meet
};

/// The keep-out for clearing `self`'s cells, carried into the clearing frame by
/// `frame_from_grid`: its `floor_z` plane and the box of every other track in
/// `set`, whatever its status, plus `self`'s own box when `keep_own_box`. `false`
/// (clear nothing) when any of those boxes cannot be placed.
bool identity_keep_out(const openral_msgs::msg::TrackedObjectSet& set,
                       const openral_msgs::msg::TrackedObject& self,
                       const tf2::Transform& frame_from_grid, bool keep_own_box,
                       IdentityKeepOut& out);

/// A RELEASED track's clearing piece (its box, no tight refinement) and keep-out (its
/// `floor_z`, every other track's box), in the frame `frame_from_grid` maps into.
/// `false` (clear nothing) wherever `track_box` or `identity_keep_out` fails.
bool released_clear_pieces(const openral_msgs::msg::TrackedObjectSet& set,
                           const openral_msgs::msg::TrackedObject& track,
                           const tf2::Transform& frame_from_grid,
                           std::vector<IdentityPiece>& pieces, IdentityKeepOut& keep);

/// Must the cell centred at `c` stay? Centre below the floor plane, or within the
/// cell's circumradius of a keep-out box (a superset of the cells meeting it).
bool identity_keeps(const IdentityKeepOut& keep, const tf2::Vector3& c, double resolution);

/// Clear from `grid` (cell centres in its own frame, the base frame) every occupied
/// cell `identity_covers` and `identity_keeps` does not. Returns cells cleared.
/// Never marks; a grid that does not describe itself is left untouched.
std::size_t clear_identity_cells(openral_msgs::msg::OccupancyVoxels& grid,
                                 const std::vector<IdentityPiece>& pieces,
                                 const IdentityKeepOut& keep);

/// The robot's own body, MoveIt's occupancy-map convention: clear from `grid` every
/// occupied cell the safety kernel's world-voxel check would stop one of `body` on at
/// `margin` (its `world_voxel_margin_m`): `self_cell_trips` on the cell cube in the grid's
/// own axes, against the robot's collision primitives (`body`, posed in the grid's frame,
/// the base frame; `hulls[i]` box `i`'s tight geometry or null) — unless a `keep` piece (a
/// held payload) covers it ⊕ half a cell or `keep_out` keeps it (`identity_keeps`: every
/// tracked object's box). A primitive whose `unchecked[i]` is set (a scene carrier link the
/// kernel never checks against the world) clears nothing: no cell latches it. So a cell is
/// cleared only once the kernel has stopped on it and every cell it stops on is cleared:
/// nothing ahead of the body is erased (#868, #869) and nothing the body sits in latches it
/// (#796). `hulls` (and a non-empty `unchecked`) must match `body`, the margin be in [0,
/// kMaxSelfFilterPaddingM] and the grid describe itself; otherwise nothing is cleared.
/// Never marks. Returns cells cleared.
/// Hazard row owed, Safety-WG review pending: this removes occupancy.
std::size_t clear_self_body_cells(openral_msgs::msg::OccupancyVoxels& grid,
                                  const std::vector<PayloadPrimitive>& body,
                                  const std::vector<const SelfHull*>& hulls,
                                  const std::vector<std::uint8_t>& unchecked, double margin,
                                  const std::vector<IdentityPiece>& keep,
                                  const IdentityKeepOut& keep_out);

/// A carrier's contents box (issue #844) and how far it reaches over the carrier's rim: its
/// top `above_m` (local +z) is open space over the rim, the rest the carrier's own volume.
struct ContentsBox {
  PayloadPrimitive box;
  double above_m{0.0};
};

/// Whether `c` (a cell centre) is what a carrier's contents left behind when the carrier
/// moved (issue #844). Never within a cell of a `now` box (where the contents are). Else
/// within half a cell of a `past` box (where the contents were over the last seconds), and
/// either at or under that box's rim, the carrier's own volume, where nothing but what it
/// carried can have been; or over the rim and within half a cell of a `carried` box (an
/// object the tracker placed in the carrier then), so world geometry reaching over the rim
/// (a shelf lip) is never taken for contents. All in one frame.
bool stranded_contents_cell(const tf2::Vector3& c, const std::vector<ContentsBox>& past,
                            const std::vector<PayloadPrimitive>& carried,
                            const std::vector<PayloadPrimitive>& now, double resolution);

/// Clear every occupied cell of `grid` whose centre (the grid's base frame) lies within
/// `margin` of one of `boxes` (base frame) and passes `clear`. Returns the cells cleared.
std::size_t clear_cells_within(openral_msgs::msg::OccupancyVoxels& grid,
                               const std::vector<PayloadPrimitive>& boxes, double margin,
                               const std::function<bool(const tf2::Vector3&)>& clear);

/// Append to `out` the poses from `a` (exclusive) to `b` (inclusive), interpolated
/// so no point within `reach_m` of the link origin moves more than `step_m` between
/// two of them: the hull sweep between consecutive samples.
void append_swept_poses(std::vector<tf2::Transform>& out, const tf2::Transform& a,
                        const tf2::Transform& b, double reach_m, double step_m);

/// The occupied leaves of `tree` inside `window` whose centre `clear` accepts, as
/// `clear_bbox` boxes that each cover only accepted cells (x-runs merged along y),
/// at most `max_boxes` (`truncated` set when more were needed; the rest stay).
///
/// Only finest-resolution leaves qualify: a pruned (coarser) occupied leaf is never
/// cleared, since `clear_bbox` frees a whole leaf it touches.
std::vector<SweptBox> octree_clear_boxes(const octomap::OcTree& tree, const SweptBox& window,
                                         const std::function<bool(const tf2::Vector3&)>& clear,
                                         std::size_t max_boxes, bool& truncated);

}  // namespace openral_octomap_bridge

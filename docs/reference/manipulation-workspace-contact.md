# Manipulation-workspace contact — completing contact-rich tasks without giving up collision safety

!!! note "Historical design note"
    Phase-1 design for contact-rich manipulation; current allowance rules are in [decisions](../decisions.md). Kept as a record; it is not maintained against master.


Status: **phase 1 (the grasp phase / source tote) implemented, default off, sim-only, pending
Safety-WG review**, 2026-10-11. Issue #349, PR #370. Builds on the grasp-target exemption
(ADR-0115), the place allowance (ADR-0097) and the measured-region rule
(`DeployScene._reject_scene_supplied_place_region`). §6 is what is implemented, §7 the ADR draft,
§8 the owed hazard rows and calibration points. The ADR and the hazard-log rows are owed in
`OpenRAL/management` (no ids assigned here).

## 1. Problem

A learned manipulation policy (π0.5 pick-and-place, bimanual OpenArm, joint chunks at 30 Hz)
completes its task only by touching the world. The safety kernel stops on any overlap between
conservative link geometry and the occupied voxel map (15 mm cells, margin 0 in sim, 20 mm real),
with one scoped relaxation per declared, measured region: the grasp target (fingers) and the place
target (carried payload). Every Isaac deploy-sim run of the task ended in a kernel stop
before the grasp, while the same prompts place the box without the kernel.

## 2. Evidence (Isaac Sim 6.1, tote scene, 2026-10-11)

**Kernel stops, adjudicated against PhysX ground truth** (`sim.estop_ground_truth_snapshot`,
`docs/reference/sim-environments.md`): 44 stops over 40 deploy-sim trials, 8 prompts. In all but
one, PhysX reported **0 mm penetration** at the stop; the nearest real surface was 0.6–10 mm away
or nothing within the contact band. Causes, in the order they were removed:

| cause | fix | effect |
|---|---|---|
| no grasp region before contact (VLA never pauses) | prompt-grounded `grasp_declaration.search_box` | 8/8 regions before contact |
| finger model = both fingers swept over the stroke (84 mm max excess) | rigid leader + mimic-joint follower (`docs/reference/finger-mimic-geometry.md`) | 16.9 mm max excess |
| occluded camera re-fits retracting the held region at contact | freeze a map-confirmed region for the declaration (`object-primitives-design.md` Rev. 4) | no camera-driven retractions |
| 15 mm cell quantisation | 10 mm cells measured: no fewer stops, 3.4× grid bandwidth, 2× octomap CPU | kept 15 mm |
| a 1 cm finger penetration cap | measured: delays stops 0.3–1.3 s, moves two to the wrist | dropped |

**What a task actually needs** (`openral sim run`, no kernel, `EpisodeResult.contact_stats` —
PhysX robot-vs-world contacts every step; 8 episodes, 3 placed completely):

- **Only the hand touches the world:** the fingers (`ee_link1/2`) and the hand body
  (`ee_base_link`, the kernel's `link7`). **No arm link (link1–link6) touched anything in any
  episode.**
- The hand touches: the target carton (19–41 mm PhysX penetration: soft cartons, the grasp
  squeeze, all 8); **neighbouring cartons** (7–27 mm, 6/8 — in a packed tote the policy squeezes
  the neighbour to get the target out); the staging board under the cartons (0 mm, 8/8); tote walls
  and rims (0–0.5 mm, 4/8); shelf rails while placing (0 mm, 7/8).

So neither exempting the target alone nor a depth tolerance can let the task complete
(commanded poses run 20–40 mm into soft cartons that physics blocks). The data shows a clean
partition: **contact is needed only by the hand, only inside the volumes the task works in.**

**Contact speeds** (`EpisodeResult.contact_stats.onset_speed_mps` / `max_speed_mps`, link body
speed over the control period; 16 sim-run episodes, 4 placed completely in the second batch):
only cartons and tote walls/rims exchange force with the hand — every shelf and board "contact"
carries zero impulse (the fingers skim inside PhysX's contact-offset band). For the pairs that
exchanged force:

| hand-class contact | fastest onset | peak while in contact |
|---|---|---|
| finger vs carton | 0.135 m/s | 0.66 m/s (carrying the target — grasp/attach path) |
| finger vs tote | 0.135 m/s | 0.32 m/s |
| hand vs carton | 0.160 m/s | 0.51 m/s (holding) |
| hand vs tote | 0.090 m/s | 0.22 m/s |

The only non-hand body ever in contact was `openarm_body_link0` (the fixed base), once, at zero
speed and zero impulse, touched by the carried carton.

## 3. Rule

Contact classes, per (robot link, world cell, task state):

| robot link | target region (ADR-0115) | **declared, map-confirmed manipulation workspace** | everything else |
|---|---|---|---|
| arm links, torso, base | stop | **stop** | stop |
| hand links (fingers, follower, `link7`) | exempt | **exempt while a task declaration is live and the hand is slow** | stop |

- **Hand links** = the manifest's gripper leader/follower links plus the link that carries them —
  derived from the manifest (`RobotDescription.grasp_contact_links()` + the gripper's parent),
  never configured by name.
- **Manipulation workspace** = a box the scene declares per task phase (the source tote interior
  for a pick, the shelf slot for a place) — like `search_box`, the scene may *declare* it but never
  supply the exemption. A producer **confirms** it against the voxel map before it reaches the
  kernel (the declared fixture walls are occupied where declared, within one voxel, on a fresh
  grid) and retracts it when the map disagrees — the same "declared, then measured" rule as the
  grasp and place targets.
- **Slow** = two bounds, both required:
  - **Speed** (impact energy): at most `v_contact`. Row 0 reads the hand's Cartesian speed as
    **measured** — the `/joint_states` velocity carried one control period forward from the
    measured pose (§6): its commanded step is the chunk executor's 0.5–1 rad chunk-boundary jump,
    which the arm smooths and the lead bounds (#349 r41: reading it as speed held the arm still,
    2013 brakes in one run, mix02 0/3). Rows s ≥ 1 read the larger of the measured and the
    **commanded** speed between consecutive rows, so a fast command within a chunk does not read
    slow (#349 review B); under the brake (§6) such a speed-only violation creeps at the bounded
    speed. Without a fresh measured velocity the commanded speed governs every row.
    Calibration: §8.
  - **Lead** (push force): the hand's displacement from its **measured** pose to the checked row,
    at most `workspace_contact_max_lead_m`. On a joint-PD position-controlled arm the
    commanded-minus-measured gap is proportional to the force the joint drives apply, so this
    bounds how hard the hand may push into what it touches. The speed bound alone would let a
    hand whose stationary target is buried deep in a carton keep pushing. Calibration: §8.

  Both are set explicitly by the scene; there is no default. Faster or further-leading motion
  inside the workspace is checked as today.
- **Self-collision, the arm links, any hand contact outside the workspace, and any contact after
  the declaration ends are unchanged.** This is what keeps catastrophic collisions — arm into
  shelf/table/person, fast hand strikes, hand outside the task volume — stopped.

### 3.1 Static geometry: what the camera has not seen is not free

**Evidence (deliberate-collision probes, 2026-10-11).** Joint sweeps from the task start
pose, published on `/openral/candidate_action` with no goal active, kernel and Isaac live. The
probe E-stops the graph itself when the kernel has not, so the sim HAL logs PhysX ground truth
at the end pose either way. Single-joint sweeps either hit joint-envelope limits
(`safety.envelope_violation`) or were stopped by the world check before contact. **Correction:**
two of them (`right_joint1` → +1.5, `left_joint2` → −1.5) were first read as "blocked by the side
wall, unchecked" because the joint ended far short of its command; with the arm's TF link poses
recorded, both arms were ≥ 18 cm from the walls — the joint was still converging (drive lag
against gravity), not blocked. Commit `66e7e766`'s message repeats that misreading.

The real case is a two-joint move that abducts the left arm and extends the elbow
(`left_joint2` → −1.5 then `left_joint4` → 0), carrying the hand out of the head camera's view
toward the cell's left wall (y = +0.55 m):

| | kernel | PhysX at the end pose |
|---|---|---|
| no static geometry | **no stop** | left `ee_base_link` and **`link6`** pressed against `Cell/LeftWall`: 0 mm separation, impulse 1.33 and 0.14 N·s |
| with static geometry | stopped at 2.7 s, before any contact | none — the finger reached the declared shelf-rack post first |

Unobserved space is free end to end (octomap → bridge → kernel); for the tote stage the
declared fixtures add about **59 400 cells the camera map lacks**.

**Rule:** a scene declares its static fixtures (walls, shelf frame, table, tote shell) as
geometry in the robot's base frame, and the world grid the kernel checks is the union of the
camera's occupancy and that declared geometry, always — regardless of what the camera has seen
or cleared. A scene may only **add** occupancy (the fail-closed direction), so declared static
geometry needs no measurement before it counts, unlike an exemption. The workspace rule then
applies to it like any other cell: hand links may graze the declared tote/shelf inside a live,
confirmed workspace, slowly; arm links stop on it everywhere. For sim scenes the fixtures come
from the backend's static colliders (§3.2); for a real cell, from its measured cell description. This
layer is where declared geometry becomes enforced; the safety envelope's old `no_go_zones`
field was read by nothing and is now refused.

### 3.2 Scene inputs are derived, not hand-written

The rule needs three per-scene inputs: the declared static geometry (§3.1), the grasp
declaration's `search_box`, and its `workspace_box`. None has to be written by hand:
`tools/derive_scene_inputs.py` boots the scene's sim (any backend) and writes them into a derived
scene. A value the scene already declares wins unless `--replace`, which prints both.

- **Static geometry** — the backend's static colliders in `base_frame`: Isaac, the USD collision
  prims of non-robot, non-dynamic fixtures (`static_colliders`); MuJoCo, every world-welded
  collision geom except the robot's own bodies (`openral_sim.backends.mujoco_geometry`). Each is
  a superset of its collider. Fixed-base robots only: on a mobile base, base-frame fixtures are
  true only at the reset pose, so none are declared. (Declared place zones, `PlaceZone`, are
  the exception that can follow a mobile base: a zone declared in the robot's `map` / `odom`
  frame is re-expressed in the base frame through tf2 at the grid's stamp each publish, and
  yields no region without that transform; a base-frame zone on a mobile robot is refused.)
- **`search_box`** — the reasoner's own grounding (`ground_grasp_target`), fed the sim's object
  boxes as detections instead of perception's: the target's bound padded on every side.
- **`workspace_box`** — `openral_reasoner.grounding.ground_workspace`: the hull of the source
  fixture (the collider group the target rests on: a tote's floor, walls and rims; members
  wholly below the support's top, such as a table's legs, are left out) and the
  instruction's destination (Isaac: the prompt's `placement_success` region and the regions it
  grades as adjacent; RoboCasa: the task's destination fixture), padded, plus headroom on top for
  a hand riding above its payload. An axis wider than the workspace cap is cut to the cap around
  the target, never widened past it; a box still over the volume cap is not declared.
  The support may be a dynamic fixture. Arena's maple table is an enabled, non-kinematic
  rigid body (Arena resets it each episode), so the Isaac sidecar exports it flagged
  `dynamic`. It grounds the workspace but is never declared static geometry, and the box
  still relaxes nothing until the map confirms it. That the support can move is a
  hazard-log line.

Restock `mix_02` (Isaac, 2026-10-13), hand-written → derived, base-frame x / y / z ranges (m):
`search_box` [0.167, 0.356] / [−0.012, 0.200] / [−0.613, −0.373] → [0.178, 0.350] / [0.016, 0.154]
/ [−0.628, −0.458] (the producer's region, (0.262, 0.078) ± (0.063, 0.042), lies inside);
`workspace_box` [0.039, 0.735] / [−0.221, 0.278] / [−0.660, −0.214] → [0.027, 0.735] /
[−0.229, 0.302] / [−0.612, −0.204]; static geometry 43 → 45 colliders, the 33 shared ones
identical; the rest is shelf stock — 10 of the hand file's boxes are not in the current `mix_02`
stage, which has 12 it lacks (the hand file predates the scene's last edit). One
deploy each: hand-written complete, 0 kernel stops, 2 brakes; derived complete, 0 stops, 0
brakes (the r37 baseline: 4/4 complete, 0 stops, 0–4 brakes). RoboCasa `robocasa_pnp`: the
target lies 2.3 m behind the base on the island, so the island-to-cabinet hull exceeds the
volume cap and no `workspace_box` is derived; `front_depth` publishes depth only, because the
panda_mobile intrinsics (fx = width, 53°) disagree with the MJCF camera's 60° `fovy`.

Ground truth is a sim-only source (`scene_ground_truth`); the functions take plain boxes, so a
real cell supplies the same boxes from its scene graph.

**One perception contract.** Every backend publishes depth through one registered RGB-D frame
(`openral_sim.depth_frames.depth_frame`: depth, colour from the same render, K, optical pose in
`base_frame`): Isaac renders it; the MuJoCo bridge builds it from its ray-cast and the same
MJCF camera's colour. Both are ground truth; no estimated depth reaches octomap or the kernel
through it.

## 4. Why this is sound enough to propose

- **Scope is measured, not asserted:** the exemption volume is map-confirmed, bounded by the
  declaration's lifetime and the grid's freshness deadline (as ADR-0115).
- **The relaxed class is the one the task needs and nothing else:** the sim-run data shows zero
  arm-link contacts; arm links lose nothing.
- **Energy, not geometry, bounds the relaxed contacts:** inside the workspace the limit is hand
  speed (the ISO/TS 15066 power-and-force-limiting idea, applied to objects — the standard itself
  covers people only, so this needs its own hazard analysis).
- **Fail-closed:** no confirmed workspace, a stale grid, a missing measured state (speed unknown),
  or no live declaration → today's behaviour.

## 5. What is given up (hazard-log input)

- A person's hand inside the declared tote or shelf slot, touched by the robot's hand at or below
  `v_contact`, is not stopped by the geometric check. Mitigations to evaluate: the speed bound; the
  force/current collision tier ([`external-torque-observer.md`](external-torque-observer.md), #373 —
  a per-joint external-torque ceiling that stops the arm whatever the geometry says, with no
  real-hardware ceiling set yet); operator presence rules on the real cell.
- Unknown space inside the workspace is treated as free, as everywhere today (record as an
  explicit assumption).

## 6. What is implemented (phase 1: the grasp phase, source tote)

| piece | where | what |
|---|---|---|
| schema | `GraspDeclaration.workspace_box` / `.workspace_region` (`openral_core`), `GraspDeclaration.msg` (`workspace_box_valid`, `workspace_box`, `workspace_region_valid`, `workspace_region`) | Backward-compatible addition, no `schema_version` bump. A scene may declare `workspace_box` (like `search_box`); `workspace_region` is producer-only: `_reject_scene_supplied_place_region` refuses it from a scene and the rSkill runner strips it from every goal. Caps `MAX_WORKSPACE_HALF_EXTENT_M` 0.50 m / `MAX_WORKSPACE_VOLUME_M3` 0.25 m³ (WG placeholders, mirrored by the kernel); `geometry` must be empty. |
| producer | `GraspTargetLeg._confirm_workspace` / `published_workspace` (`openral_hal/_grasp_target_leg.py`) | Every leg tick: the live declaration's `workspace_box` is **confirmed** on a fresh grid (the region's freshness rules, `_fresh_grid`) when occupied cells centred in it cover ≥ `WORKSPACE_MIN_COVER` (10 %) of its footprint (`region_covers_occupied`), and published as `workspace_region` — the same box, never grown, stamped with the grid's `source_stamp` — on the attachment envelope the kernel already ingests (`fill`). Retracted at once when the map no longer holds it or is in another frame; on a stale/missing grid the last confirmation ages out `freeze_s` after its stamp. Independent of the target region. Each state change is logged once. |
| producer (`tracking` / `on`) | `TrackerSession.workspace_region` (`openral_world_state.object_tracker`) | The same confirmation on the tracker's own grid while the HAL producer stands down. A `workspace_box` declared in the robot's `map` / `odom` frame (a mobile base's pallet or shelf, e.g. `isaac_panda_mobile_warehouse.yaml`) is re-expressed in the grid frame through tf2 at the grid's stamp, once per grid (`rebase_box`, the place zones' rule and frames), and the tracker's locates crop to it there. Without that transform, with a tilted one, or in any other frame, nothing is confirmed and `object_tracker.workspace_unresolved` says why (once per target and reason). A re-expressed box that arrives yawed is not grown over a place slot (`rotated_box`). |
| hand links | `RobotDescription.hand_links()` | `grasp_contact_links()` (leaders + mimic followers), the link each gripper hangs off, every link welded onto that carrier through `fixed_attachments` (one rigid body with it: panda_mobile's palm `panda_hand`, openral#867, refused 18.6 mm clear of the can while it was no hand link; for the same reason the kernel never checks a payload against a link welded onto its attach link), and the wrist the carrier hangs off (never a root link). OpenArm: `openarm_{left,right}_finger_pair`, `_finger_follower`, `_link7`, `_link6`. The wrist joined after r23: 8/8 stops were link6 at the tote rim, PhysX ~10 mm clear, the 15 mm cells reading −4 mm; the forearm and everything behind it still always stop. `hand_links(wrist_links=2)` (`DeployRuntime.workspace_contact_wrist_links: 2`, the DROID banana scene) adds the next actuated link up as a second wrist link for this rule only: DROID's `panda_link6`, the wrist housing (2026-10-21 decision; Isaac R50–R82 stopped on it commanded 1–2 cm into the table or bowl rim with no physical contact; capped at 2; Safety-WG review and hazard-log row owed). |
| runtime | `DeployRuntime.workspace_contact_enabled` / `workspace_contact_max_speed_mps` / `workspace_contact_max_lead_m` | Enabled requires `grasp_allowance_enabled`, a speed bound in (0, 1] m/s and a lead bound in (0, 0.10] m (no defaults). `workspace_contact_wrist_links` (1–2, default 1) sets `hand_links(wrist_links=)`. `openral deploy sim` forwards all four; **`openral deploy run` and `deploy_e2e` on a non-sim HAL refuse it** (`ROSConfigError`, sim-only until Safety-WG review). The launch passes the kernel `workspace_contact_links` = `hand_links()` and `workspace_contact_control_period_s` = 1 / `action_spec.control_freq_hz`. |
| kernel | `check_voxel_collision`, `workspace_contact_exempts`, `ingest_workspace_region`, `link_displacement_bound`, `link_geometry_reach`; `SafetyKernelLifecycleNode::ingest_workspace_contact` / `workspace_live` / `workspace_hand_speed` / `workspace_hand_lead` / `workspace_command_fresh` / `measured_velocity_fresh` | See the rule below. Params validated at configure (refuse otherwise); WARN when on. |

**The trip rule as coded.** For a (link, occupied cell) pair at a checked row, after the ADR-0115
exemption (which keeps precedence), the pair does not trip iff the link is in
`workspace_contact_links`, the cell centre lies inside the live `workspace_region` (exact
point-in-OBB), the **hand speed** of that row is ≤ `workspace_contact_max_speed_mps` **and** the
**hand lead** of that row is ≤ `workspace_contact_max_lead_m`:

  D_l(A, B) = |Δp_l| + θ_l · reach_l   (link_displacement_bound)
  v_meas            = max over hand links l of D_l(q_meas, q_meas + dq_meas · control_period)
                      / control_period                      (measured; the same for every row)
  v_cmd(row s)      = max over hand links l of D_l(row s−1, row s) / control_period
  hand_speed(row 0) = v_meas;  hand_speed(row s ≥ 1) = max(v_meas, v_cmd(row s))
                                                  (v_cmd on every row without a fresh velocity)
  hand_lead(row s)  = max(0, max over hand links l of D_l(measured, row s with the jaws at measured)
                           − s · max_speed · control_period)         (row allowance;
                                                   0 while the measured hand touches)

with Δ, θ the translation and rotation of link l's frame between the two configurations and reach_l
the radius of its collision geometry about its origin — an upper bound on how far any point of the
hand moved. The lead holds the jaw joints (`workspace_contact_jaw_joints`, the manifest's `role:
gripper` joints) at their measured value: it bounds the arm's push. A jaw still closing on a held
object has the rest of its stroke as commanded-minus-measured, which is a grasp squeeze bounded by
the gripper's effort limit, not by the arm (p_mix02: 72–80 mm follower "lead" while the leader read
32 mm, stopped at 80.2 mm against the 80 mm bound, fingers on the target). The measured hand speed
likewise leaves out the jaw joints' velocity (p4_mix00: a jaw squeezed past its closed limit
jittered the fingertip speed 0.11 → 0.38 m/s within a second while the arm was slow); the commanded
fallback keeps it, reading faster, never slower. Row s runs s control periods from now, so a free
hand may legitimately be s periods of travel at the speed bound away from where it is measured; only
the lead past that allowance is a push. Row 0 and the measured state get none: a blocked hand is
re-judged against the fresh measured pose at every chunk. A hand that **already touches** at the
measured pose (any hand-link or payload pair within the margin, or any hit) gets no allowance on any
row (#349 review A): a blocked hand does not travel with its command, and one open-loop chunk could
otherwise push it `max_lead + s · v · T` (≈ 0.18 m) past measured. A hand free now that meets
something mid-chunk keeps the allowance until the next chunk's re-check sees it touching: that push
is bounded by one chunk's allowance. Why the allowance: r30/r31 mix07 braked 50–77 times per run
with `creep` 0.03–0.17 on a plain carry to the shelf — a 50-row chunk at 30 Hz is 1.7 s of motion,
its last row led 0.48 m at 0.29 m/s, and the whole chunk was compressed into one period's travel;
the policy stalled and 0/4 placed where the kernel-free baseline placed 2/4 at 26 s. The WARN
carries the allowance (`lead_allow_m=`). Hazard-log assumption owed: the gripper's effort limit
bounds the squeeze on real hardware.

**Measured velocity.** `/joint_states` `velocity[i]`, stored per dof with the message's arrival
time. A message naming a joint without a finite velocity entry (no `velocity` field, a shorter one,
NaN) forgets that joint's velocity. The measured speed is used iff every FK-relevant dof has a
velocity at most `collision_state_deadline_ms` old (the positions' deadline); else the commanded
speed below governs alone. It is computed once per candidate: FK at q_meas, FK at q_meas + dq_meas ·
period.

**Row −1** of the commanded speed (row 0's previous row), per joint the row commands: that joint's
**previously accepted command** — the last row of the last JOINT_POSITION chunk the kernel
*accepted* that commanded it, from any earlier tick or slot — while it is **fresh**, else the
joint's **measured** value. Fresh means: held, not cleared since, its last row due (acceptance +
(horizon − 1) control periods) at or before now, and due at most `kWorkspaceCommandFreshPeriods` =
**2** control periods ago (node clock). Held commands are **cleared** on any refused chunk (every
drop path: an `unavailable`, an advisory or a latching refusal — detected once per candidate from
the drop counter), an external E-stop latch, an E-stop reset, configure, activate, cleanup, and
whenever the live workspace declaration is armed or dropped (a new or ended declaration starts the
chain afresh). Joints the row does not command keep the value the check places them at (the measured
state; for the tick-partner check, the partner's committed target), so they add no phantom motion.
Why: the runner sends `horizon = 1` slot rows, so with the measured state as row −1 every row 0
compared the command with an arm that trails it by several control periods — the measured Isaac
stops read 0.99–1.20 m/s while PhysX had the hands at ≤ 0.66 m/s; the fallback can only read the
hand faster. Rows s ≥ 1 chain from row s − 1 as before. The tick-partner check uses the same rule
(partner joints at their committed targets in both configurations, the moving joints' row −1 as
above).

One max over all hand links (both hands of a bimanual robot), so a fast or far-leading other hand
revokes the exemption for both: conservative.

**Fail-closed (today's stop):** feature off; no live declaration (retracted, `timeout_s` lapsed,
future stamp; a **retired** identity — `handover_exit`, `released` — ends the grasp region only, not
the workspace, since p12: carry, place and regrasp share it); a declaration whose grasp part the
kernel **refused** as a producer error (e.g. a contact link off the allowlist; not a stale region
measurement) — `safety.workspace_region_rejected reason=grasp_refused` (#349 review E); a
declaration retired because its grasp claim was wrong (`handover_object_mismatch`, `latch_mismatch`)
— `reason=grasp_claim_wrong`, and its heartbeat does not re-arm it; no `workspace_region`; a
workspace in another frame, with geometry, a non-unit quaternion, over the caps, or confirmed longer
ago than `grasp_region_max_age_s` (also between messages); a world-state stream past its deadline; a
stale or incomplete measured state; any control mode but JOINT_POSITION; a speed or lead above its
bound or non-finite. A missing or stale measured velocity is not a refusal: the commanded speed
governs alone. A reported joint velocity is capped at the rate its own measured position moved
since that joint's previous stamped `JointState` (PhysX reported a wrist at its 10 rad/s limit
while it sat 6 mrad from its command, a 1.88 m/s "hand"; Spark R262, 2026-10-22); unstamped,
repeated or out-of-order messages keep the raw reading. With `workspace_speed_window_s` (kernel
parameter, default 0 = the previous message only; the launch sets 0.1 s with this sim-only rule) the cap is the joint's position path over
that window of header time instead (`JointRateWindow`): a sim slower than real time republishes a
stale position, then the whole step at once, and over one message interval that step read a still
wrist as a 2-4 m/s hand, so every contact at the shelf lip lost its allowance (aisle m47-m49). A path
inside the window counts in full, back-and-forth included; a motion shorter than the window is
averaged over it, which reads a brief spike lower than one message would. Safety-WG review owed. Arm links, cells outside the box, self-collision and the attached checks unchanged.

**Disclosure.** Tolerated pairs within the margin are counted per check
(`CollisionHit::workspace_pairs`); `safety.workspace_contact link= cell= depth_mm= speed_mps=
speed_source= max_mps= lead_m= lead_allow_m= max_lead_m= pairs= step= target=` WARN ≤ 1 Hz per link;
`safety.workspace_region_armed` (both bounds) / `_dropped` / `_rejected`;
`safety.workspace_contact_summary` (pairs, max depth, max speed tolerated and its
`max_speed_source`, max lead, both bounds) when the workspace drops; span attributes
`safety.workspace_contact_active` / `_pairs` / `_max_depth_m` / `safety.workspace_hand_speed_mps` /
`safety.workspace_hand_speed_source` / `safety.workspace_hand_lead_m` / `safety.workspace_gate`; and the
`safety.collision` stop line carries `workspace_gate_active=<0|1> hand_speed_mps=<v>
hand_lead_m=<d> workspace_denied=<0..4> hand_speed_source=<measured|commanded>
workspace_gate=<in_tree|provider|none>` (`workspace_denied`, from
`CollisionHit::workspace_denied`, says why the live workspace did not tolerate the reported
pair: 1 not a hand link, 2 over speed, 3 over lead, 4 cell outside the box). With the rule handed
to an exemption provider (ADR-0121) the gate reported is the provider's verdict region
(`workspace_gate=provider`), so a provider stop names its failing conjunct too; disclosure only. The configure WARN
states both bounds and the freshness window.

**Deviations from the plan above, and why.**
- *Measured hand speed, not checked-row-vs-measured over one period, nor commanded speed.* The
  measured-relative form divides tracking lag (several control periods on a position-controlled arm)
  by one period: in Isaac every stop inside the workspace read 0.99–1.20 m/s against the 0.35 bound
  while PhysX had the hands at ≤ 0.66 m/s, even carrying a carton (force-bearing contact onsets ≤
  0.16 m/s). The next step, the speed between consecutive commanded rows (row 0 from the previously
  accepted command), let the exemption fire (2–5 tolerated pairs per run, 4/4 runs) but every stop
  inside the workspace still read 0.91–1.10 m/s with a 3.0–3.7 cm lead: the chunk executor's non-RTC
  prefetch jumps 0.5–1 rad at chunk boundaries, spikes the arm smooths (the executor can now stitch
  those boundaries upstream of the kernel — opt-in `policy_extras.chunk_boundary_blend`,
  openral/openral#378 — which this bound does not rely on). The bound is about impact energy, so it
  uses the measured velocity; a commanded jump into an obstacle is caught by the lead bound. The
  commanded speed stayed as the fallback until the
  #349 review (B): with the brake turning a speed-only violation into a creep, the larger of the
  two now governs, so a fast command from rest no longer reads slow.
- *A dedicated period param* (`workspace_contact_control_period_s`): the kernel's only other dt
  (`collision_seed_dt_s`) is the velocity look-ahead step and the launch deliberately keeps it 0.
- *Confirmation is a cover test* (≥ 10 % of the footprint occupied), not the "declared fixture
  walls occupied within one voxel" test sketched in §3 — simpler, and still "declared, then
  measured"; the wall test remains an option for the WG.

**Phase 2 (carried payload, sim):** a payload attached to a hand link is part of that hand. In
`check_attached_voxel_collision`, after the support-witness and attach-residue exemptions, a payload
cell is exempt by the same predicate on the payload's attach link (`workspace_contact_exempts`),
disclosed as `safety.workspace_contact link=payload@<attach link>`. The SPEED bound uses the
payload's reach for its attach link (`attached_object_reach`: the farthest primitive point from the
link origin), so a carried box's far corners count, not just the hand's. The lead keeps the hand's
own reach: it stands for the drives' push, set by the joint error, which a longer lever only
magnifies on paper (p3_mix02 read 95.6 mm with the payload's reach and stopped on it).
Why: p2_mix02 carried
the box to the shelf and stopped on the middle deck (payload vs a deck cell, −36 mm of a crude
box), while the place leg refused a region (62/323 footprint cells occupied — a box sliding onto a
shelf edge never has its whole footprint supported). The scene's `workspace_box` covers the source
tote and the prompt's target slot (one box — the hull of both; neighbouring slots inside the hull
are in it too, two boxes are the follow-up). Arm links still always stop; a payload against the
robot itself (`check_attached_self_collision`) is unchanged.

**Two hands meeting (sim):** `check_self_collision` takes the live workspace; a pair of two hand
links whose link origins both lie inside the box does not trip while the hands are slow (same speed
and lead predicate), counted and disclosed as `link=self@<a> cell=<b index>`. Why: across the place
batches at least 6 stops were the two OpenArm hands touching inside the tote/shelf workspace, real
on the MuJoCo meshes (0.07–1.9 mm overlap) at 0.10–0.20 m/s — Isaac runs with self-collision off, so
PhysX cannot see them. Arm links, and hands outside the box, stop as before. A carried payload
against the OTHER hand's links gets the same rule on its attach link
(`check_attached_self_collision`, `link=payload-self@<attach link>`; p8_mix04); against its own
arm's links it still stops.

**Brake instead of stop (sim):** `workspace_contact_brake_enabled` (the launch sets it with the
rule; it needs a fresh measured velocity). A JOINT_POSITION chunk that trips as-is but passes with
the measured hand speed AND lead read as within bound — every exemption and every other check
unchanged, and the measured pose itself passing — has speed and/or push as its ONLY reasons to stop.
The kernel then publishes the chunk with every commanded non-jaw joint set to its hold anchor: a
hold, i.e. a controlled stop with power kept and no latch (the jaws keep their command so the
payload is not dropped); the next chunk is judged afresh. The anchor is the last command the kernel
published for the joint at its row due now (the robot's live target: mid-chunk the row it is
tracking, never a later row, which would be a motion command), while at most
`kWorkspaceHoldFreshPeriods` periods past that chunk's last row, leading the measured hand by at most the lead bound and passing the relaxed
check; else the measured value. pro#51: a position-controlled arm under gravity rests below its
command (OpenArm joint 4 ≈ 0.07–0.1 rad), so a hold at the measured pose commanded it down, each next
hold re-anchored lower, and the twin dropped a lifted carton 12–14 cm back into the tote while the
policy was swinging it to the shelf. The anchor is recorded on every accepted chunk whoever owns the
rules (the exemption provider's brake never recorded one), survives a refused chunk and another
slot's brake (neither changes what the robot tracks) but not an accepted velocity, Cartesian or torque
chunk (which does), and outlives the speed chain's 2-period window
(one slot tick in six carries no candidate on the twin). WARN `safety.workspace_brake` ≤ 1 Hz with
a running count. Why: across 9 place batches the most common remaining stop was contact at 0.35–0.41
m/s while 809 tolerated contact samples had p99 0.26 m/s, and the next was a lead of 80–96 mm while
tolerated contact had p99 63 mm — both the tail, which a hold answers (no motion, no push) and
higher bounds would not (follow-up 3, PACS-style braking). The checks run first as a dry run, so the
no-trip case costs what it did. Any other reason (arm link, outside the box, no measured velocity)
stops as before — on the dry run's own first trip, recorded as (kind, geometry indices, step, hit,
configuration, hand readings) without building strings and reported as recorded, not re-checked
(#349 review F: no third pass, no second disclosure; text is formatted only for the report and the
rate-limited WARNs). The decision on a refused chunk (relaxed pass, hold check, creep scan, jaw
hold) runs before any report, log or publish and allocates nothing
(`TheWorkspaceBrakeDecisionDoesNotAllocate`, counted through the `workspace_brake_probe` test seam).

**Creep instead of freeze (sim):** for a speed/lead-only stop the commanded rows are scaled from
the hold anchor toward the command so the tightest row leads by one control period at the speed bound while the
measured hand is over its speed bound, else by half the lead bound (r32: scaling a 0.12 m lead to
one period, 0.017 m, stalled the policy as a hold did), plus its row allowance (none while the
measured hand touches), and rows s ≥ 1 also so their row-to-row speed is within the bound. The
arm keeps moving toward the policy's target at the bounded speed. The scaled rows must pass their
own lead, speed and relaxed check; on an overshoot (the lead is not linear in the joint deltas)
the creep halves and is re-checked, up to three times, else the anchor is held (r41: a
creep of 0 on every overshoot held the arm still). Why: r24/r25 runs logged 200–1700 holds each —
a frozen policy re-issues the same command and stalls (a 120 s deadline only reached the 70 s
declaration timeout). WARN `creep=<factor>` (0 = held).

**Payload vs the robot: the measured box (sim + real):** a box payload with a stage-2 refinement
is checked against the robot's own links as the refinement's box (its 26-DOP's first three slabs);
the region payload ships the measured (unpadded) region as that refinement (`region_attachment(
inner_region=...)`). The padding is for the map's quantisation, not for exact robot geometry:
r24–r29 cartons 1 cm from the torso read −15 to −40 mm against it with the padded box; the
like-for-like baseline (world-voxel check off, payload checks with it) placed 5/8 vs 3/24.

**Hold a refused command (sim):** `workspace_contact_hold_max_consecutive` (launch: 2 s of chunks at
the control rate). When the relaxed pass still refuses the COMMANDED rows but the hold passes,
the command is never executed and the kernel holds the anchor instead (MoveIt Servo's
halt on an imminent collision), up to that many consecutive chunks. From half the cap the status
reads `HOLD_WORKSPACE` (the reasoner is shown the hold). Past the cap the chunk is dropped with
`DROP_WORKSPACE_HOLD_EXHAUSTED` and collision evidence, without a latch (openral-pro#109): the arm
is at its last hold and clear, so the goal ends and the reasoner decides, with no operator reset;
the run of holds starts again. A hold pose that itself trips is still the latched stop. r20:
the policy commanded the carried box from the shelf back toward the tote floor (lead 0.2–0.28 m) —
refusing those rows was right, latching on them was not needed while the arm stood clear. WARN
`safety.workspace_brake ... reason=command_refused refused=<pair>`.

**Not implemented:** a separate place-side box (`PlaceDeclaration.workspace_box`), velocity /
Cartesian control modes, a force-bounded contact tier.

**Force/current layer (#373):** the collision tier is implemented
([`external-torque-observer.md`](external-torque-observer.md)): a per-joint external-torque
ceiling the kernel enforces on every `/joint_states` sample, independent of this rule — a
tolerated workspace contact that loads a joint past its ceiling still stops. It only adds stops.
A contact tier (tolerating contact under a measured force) is not built: the real OpenArm's
effort is the PD law plus stiction and cannot resolve it (that page, §3).

### 6.x With an exemption provider

With `object_tracking: on` (which requires an exemption provider, ADR-0121) the provider
decides this rule: the launch mirrors its bounds and brake under `contact_exemptions.` and turns
the in-tree switches off. The hand measurement and the brake stay in the open kernel. The
#418 K7 narrowing to *explained* cells was a rule of the deleted `ContactExemptions` provider
(openral-pro#115); `DeployRuntime.workspace_explained_cells` is retired (loads with a
`FutureWarning` and is ignored).

## 7. ADR draft — "Declaration-scoped manipulation-workspace contact for hand links"

*Draft for the `OpenRAL/management` ADR log; no number assigned here.*

- **Context.** §1–§2: the ADR-0115 target exemption cannot complete a packed-tote pick; every stop
  in 40 Isaac deploy-sim trials was a hand link in the tote with no PhysX contact; `sim run`
  contact statistics show only hand links ever touch the world.
- **Decision.** Add a second, declaration-scoped relaxation of the arm-vs-world voxel check: hand
  links (manifest-derived) vs cells centred in a scene-declared, producer-confirmed workspace box,
  only while the hand's speed (the larger of the joint-state velocity's and the commanded row-to-row
  speed) and its lead over the measured pose (the push bound, which also catches a commanded jump)
  are each at most a calibrated bound. Default off, sim-only until this ADR is accepted, ADR-0115
  keeps precedence, every tolerated contact disclosed.
- **Layer impact.** Schema (Layer 0/2 boundary IDL: `GraspDeclaration`), HAL producer (Layer 0),
  safety kernel (Layer 5). No new layer dependency: the workspace rides the existing grasp
  declaration on the attachment envelope.
- **Consequences.** Contact by a slow hand inside the declared box is no longer stopped by the
  geometric check — including a person's hand there (§5). Arm links, fast hands and anything
  outside the box are unchanged.
- **Alternatives rejected.** A depth tolerance (commanded poses run 20–40 mm into soft cartons);
  exempting neighbours by identity (no per-object map); finer voxels (§2 table).

## 8. Owed before this leaves simulation

**Hazard-log rows (owed in `OpenRAL/management`, no ids assigned here):**
1. A person's hand (or any body not in the scene) inside the declared workspace, touched by the
   robot's hand at ≤ `v_contact`, is not stopped by the geometric check.
2. A wrong `workspace_box` in a scene (wrong pose or size) that the map still confirms (it holds
   ≥ 10 % occupied cells) relaxes contact in the wrong volume.
3. The hand-speed bound trusts the joint-state velocity: a biased or lagging velocity estimate
   (filtered encoder differencing, a simulator's reported velocity) reads the hand slower than it
   is. A commanded jump is bounded by the lead bound, not the speed bound; the lead
   bound limits push force only as far as the arm is joint-PD controlled (a torque/impedance
   controller with other gains, or a gravity-loaded joint, changes the force per metre of lead).
   With a `max_external_joint_torque_nm` ceiling set (#373), the measured joint torque bounds it
   too; no real-hardware ceiling is set until the load-cell go/no-go
   ([`external-torque-observer.md`](external-torque-observer.md) §6).
4. Unknown space inside the workspace reads as free, as everywhere today (explicit assumption).
5. Both hands share one max-speed test and one mask: the idle hand entering the declared box while
   slow is exempt too.

**Calibration points.** This table is the single source for the two bounds' values; the
`DeployRuntime` field docstrings and the safety-kernel README point here. Both bounds are set
explicitly by the scene (no default).

| bound | deploy-sim scenes | earlier sim evaluation value | real hardware (Safety-WG decision, issue #374) |
|---|---|---|---|
| `workspace_contact_max_speed_mps` (`v_contact`; schema cap `le=1.0`) | **0.5 m/s** | **0.35 m/s**, derived from the §2 `openral sim run` contact speeds (no kernel in the loop): just above the fastest sustained non-target contact, a finger sliding on the tote at 0.32 m/s | candidate **0.25 m/s**, ISO 10218-1's reduced speed |
| `workspace_contact_max_lead_m` (schema cap `le=0.10`, mirrored by the kernel's `kMaxWorkspaceContactLeadM`) | **0.10 m** (the cap) | **0.05 m**, from the 3.3–4 cm free-motion tracking lag the Isaac kernel stops measured, plus margin | **open Safety-WG question**: issue #374 names the candidate as "a lead below the sim value" without saying which sim value (0.10 m deploy-sim or 0.05 m earlier evaluation); at most 0.10 m either way |

The deploy-sim values are those of the local (gitignored) deploy scenes the Isaac deploy-sim
runs use, checked on 2026-10-14: every one sets `workspace_contact_max_speed_mps: 0.5` and
`workspace_contact_max_lead_m: 0.1`. The §6 measurements predate them: the stops
quoted there ("against the 0.35 bound"; across 9 place batches, contact at 0.35–0.41 m/s and a
lead of 80–96 mm) could only fire under a speed bound ≤ 0.35 m/s and a lead bound < 80 mm, which
is consistent with the earlier 0.35 m/s / 0.05 m values; the exact bounds of each batch were not
recorded. Under the deploy-sim 0.5 m/s / 0.10 m those readings would be tolerated, so §6's stop
tails do not describe the deploy-sim bounds.

Other calibration points: the freshness window `kWorkspaceCommandFreshPeriods` (2 periods);
`WORKSPACE_MIN_COVER` (10 %); the workspace caps (0.50 m half-extent, 0.25 m³).

**Validation owed:** the 8 task prompts in Isaac deploy sim with ground truth (completion rate
vs `sim run`, zero arm-link stops missed, a deliberate arm/shelf collision still stopped); the
Safety-WG review; then the real-cell posture (the `deploy run` refusal lifts only with the ADR).

## 9. Original plan (for reference)

1. ADR draft + hazard rows (management repo).
2. Schema: a declared `workspace_box` per task phase on `GraspDeclaration` / `PlaceDeclaration`
   (scene-declarable, like `search_box`; region rejected from scenes as today).
3. Producer: confirm/retract the workspace against the voxel map (HAL leg, next to the grasp and
   place producers); publish it with the declaration.
4. Kernel: hand-link mask from the manifest; per-cell workspace containment; hand speed from the
   checked row; disclosure on every exempted contact (log + span), never silent.
5. Measure `v_contact` from the sim-run contact data (hand speed at the contact steps).
6. Validate: the same 8 task prompts in deploy sim with ground truth — target: completion rate
   approaching `sim run`'s, zero arm-link stops missed, and a deliberate arm/shelf collision still
   stopped.

# openral_safety

The Python helpers the C++ safety kernel uses at configure time, plus a Python
stand-in for the kernel that tests use. The real-time enforcer is `cpp/openral_safety_kernel/`;
this package is the Python seam around it.

## Contents

* **`SafetyPassthroughNode`** (`openral_safety/supervisor_node.py`) —
  test stand-in for the kernel, on the same topics. **Not installed as an
  executable**: it checks less than the kernel, so it must never run on a robot.
  Subscribes `/openral/candidate_action`, gates to
  `/openral/safe_action`, fires `/openral/estop` on stub envelope
  violation (n_dof + per-joint position), and serves
  `/openral/estop_reset` with a cooldown. Subscribes to
  `/openral/estop` itself (defense in depth; safety-first, CLAUDE.md §1.1).
  Like the kernel, it forwards only while its lifecycle state is active; configured
  or deactivated it still checks each chunk and stops on a violation.
  No deploy starts it, and on a real robot the skill runner refuses every goal while only
  this node, and not the C++ kernel, is heard.
* **`SafetySupervisorNode`** — back-compat alias for
  `SafetyPassthroughNode`.
* **`envelope_loader`** (`openral_safety/envelope_loader.py`) — pure
  Python helper that tightens a `RobotDescription.safety` ceiling with
  `DeployScene.safety` and returns the ROS parameters the C++ safety
  kernel reads at `on_configure()`. Rejects loosening with
  `ROSConfigError`. It can also intersect an `RSkillManifest.envelope`,
  but no deploy path passes one: the kernel does **not enforce** a skill's
  `envelope`, so a skill that sets it is refused at dispatch. Use
  `DeployScene.safety` to tighten a deployment.
* **`kernel_predicates`** (`openral_safety/kernel_predicates.py`) — the
  Python mirror of the C++ kernel's narrow phase
  (`cpp/openral_safety_kernel/src/collision.cpp`): the 15-axis SAT
  `box_box_distance`, `box_capsule_distance`, `capsule_distance` and the
  `shape_distance` dispatch, batched over configurations. Offline tools
  that decide what the kernel will do must use the kernel's geometry
  (issue #155 is what happens otherwise). **The C++ is normative — when it changes, this changes in the same
  PR** (`docs/methods/14-duplication-watch.md` item 12).
* **`urdf_lowering`** / **`mjcf_lowering`**
  (`openral_safety/urdf_lowering.py`, `mjcf_lowering.py`) — offline
  lowering of a URDF(+SRDF) or MJCF into a manifest's
  `collision_geometry` + `allowed_collision_pairs`. An ACM entry
  *removes* a self-collision check, so every rule fails toward **fewer**
  entries; "always-colliding" is established as a proof over each pair's
  relative-DoF subspace, never by sampling — and is **withheld outright**
  for a pair whose links both declare `tight_geometry`, because the
  kernel decides those on the exact hulls and this module reasons with
  the box (issue #191).
  `mjcf_lowering` numbers links by movable-joint order, one joint per body, so
  `openral deploy` refuses its result (and keeps the manifest's name-indexed
  model, loudly) when a body carries several joints (a planar base) or an MJCF
  joint named like a manifest joint (its `sim_joint_name`, else its `name`) lands
  on another column
  (`deploy_e2e.launch.py::_mjcf_dof_mismatches`).
* **`dynamics_lowering`** (`openral_safety/dynamics_lowering.py`) — offline
  MJCF → `RobotDescription.force_observer` lowering for the kernel's
  external-torque observer (issue #373): inertials re-expressed in the
  manifest's link frames, refused unless every link's zero-configuration
  pose is its MJCF body's; joint terms from `armature` / `damping` /
  `frictionloss`. Run through `tools/lower_force_observer.py`
  ([`external-torque-observer.md`](../../docs/reference/external-torque-observer.md)).
* **`static_geometry`** (`openral_safety/static_geometry.py`) — samples a
  cell's declared `StaticGeometry` (walls, shelf frame, table, tote shell) into
  base-frame surface points the octomap bridge marks occupied, so a fixture the
  camera has not seen still exists for the kernel. It only ever adds occupancy.
* **`tight_geometry`** (`openral_safety/tight_geometry.py`) — derives a box's
  `tight_geometry` (26-DOP + exact convex hull) from the geometry it bounds.
  Containment is by construction (`mesh ⊆ hull ⊆ DOP ⊆ box`), so the kernel's
  broad phase never moves. Used by `urdf_lowering` and
  `tools/generate_tight_geometry.py`.
* **`cumotion_config`** (`openral_safety/cumotion_config.py`) — renders a
  cuRobo/cuMotion `robot_cfg` from the **manifest's** geometry. Its
  plan-time model deliberately **over**-covers the kernel's: a planner
  that believes the arm is thinner than it is emits trajectories the
  kernel then has to E-stop. That over-covering is why it re-derives its
  own ACM (`sphere_model_geometry` + `acm_for_geometry`) rather than
  copying the kernel's: a pair the kernel separates at hull fidelity can
  be genuinely always-colliding for spheres, and
  `panda_link5`↔`panda_link7` is exactly that.

## One kernel per robot, and the exemption seam

Each robot has its own kernel instance. With `peer_voxel_enabled` (set by the
deploy launch when the scene lists other robots; ADR-0137) a kernel also reads
the other robots of its workcell from `/openral/peer_voxels` and stops a move
into one of them, with no exemption. It needs the world grid (same lattice cap
and frame).

The open kernel is refusal-only. Relaxing a contact verdict is possible only
through the exemption-provider seam
(`cpp/openral_safety_kernel/include/openral_safety_kernel/exemption_provider.hpp`,
ADR-0121): a pluginlib plugin named by the `exemption_provider` parameter that
may only relax a verdict the kernel is about to reach, on links in the
kernel's `exemption_provider_links` mask (the launch derives it from the manifest's hand links), in sim only, and fails closed (no
provider, a failed load or an API-version mismatch leaves the kernel exactly as
with none). The only providers in this repository are test doubles; the real ones are
OpenRAL Pro.

## The collision tree must be connected

`collision_params_from_description` lowers the robot's kinematic tree for the
kernel's forward kinematics. That tree is the union of two manifest lists:

* **`joints`** — the robot's *movable* joints, and only those. It is consumed
  **unfiltered** elsewhere as the action-vector width, the sim `qpos` map, the
  reasoner's rSkill state-contract filter and the runner's joint permutation,
  so a zero-DoF entry here corrupts all four. Never add a fixed joint to it.
* **`fixed_attachments`** — the rigid, zero-DoF mounts (`FixedAttachment`):
  a hand bolted to a flange, a bimanual rig's arm pedestals. No DoF, no limits,
  never a command channel, invisible to every `joints` consumer.

Together they must describe **exactly one connected tree**. A manifest that
leaves a rigid mount out is *refused* with `ROSConfigError` naming the
disconnected roots — it is not lowered.

Treating a link no joint reaches as a second base at the identity frame would
silently place the orphaned subtree on the robot's origin. That is wrong both
ways: it fabricates impossible contacts, and (the hazard) leaves the subtree's
real swept volume unmodelled, so a genuine self-collision is never detected.
There is no safe default for a link of unknown pose, so the loader refuses.

Every attachment origin must be read out of the robot's real URDF/MJCF at the
zero configuration (composed, where the source model inserts intermediate
links), exactly as `joints`' own origins are. Never estimate a mount transform.
`tests/sim/safety/test_collision_fk_matches_source_model.py` enforces this: it
runs the kernel's FK over the lowered parameters and asserts every link lands
within 10 µm of the same body in the robot's **normative** model — the one its
manifest was lowered from. Which model that is matters: a robot's URDF and its
MJCF can describe the same machine with different intermediate frames (`g1`'s
`torso_link` sits 10 mm apart between the two while both agree on every link
above it), so checking against the wrong one measures a convention, not a
defect.

Per CLAUDE.md §3 (Safety) and §1.1, any PR that **extends** enforcement here
requires:

1. Explicit reviewer assignment to the safety working group.
2. An update to the safety hazard log in the private OpenRAL/management
   repo (`safety/hazard-log.md`).
3. Tests proving the new behaviour is at least as conservative as
   the old.

## Layer

CLAUDE.md §3 Layer 5 (Safety). There is no in-process Python check: every action
that reaches hardware passes the C++ kernel. This
package is the **chunk-rate topic boundary** the `rskill_runner_node` and
`<robot>_hal_node` peer with.

## Topic surface (locked)

| Direction | Topic | Type | QoS |
|---|---|---|---|
| sub | `/openral/candidate_action` | `openral_msgs/ActionChunk` | RELIABLE · VOLATILE · KL=50 (Python stand-in: 1) |
| pub | `/openral/safe_action` | `openral_msgs/ActionChunk` | RELIABLE · VOLATILE · KL=50 (Python stand-in: 1) |
| pub | `/openral/estop` | `std_msgs/Empty` | RELIABLE · VOLATILE · KL=10 |
| sub | `/openral/stop_held` | `std_msgs/UInt64` (a stop count a HAL or runner holds; above its own it latches, ADR-0140) | RELIABLE · VOLATILE · KL=10 |
| pub | `/openral/safety_status` | `openral_msgs/SafetyStatus` | RELIABLE · **TRANSIENT_LOCAL** · KL=1 |
| pub | `/openral/failure/safety` | `openral_msgs/FailureTrigger` (C++ kernel; feeds the `FailureTrigger` bus) | RELIABLE · VOLATILE · KL=50 |
| pub | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` (1 Hz) | RELIABLE · VOLATILE · KL=10 (C++ kernel: 1) |
| srv | `/openral/estop_reset` | `std_srvs/Trigger` | — |

`/openral/safety_status` (ADR-0096) is the only **latched** topic here:
current safety state (`latched`, `drop_reason`, `detail`, `rskill_id`,
`trace_id`, `header.stamp`) rather than an event, so a dashboard opened
mid-mission or a reconnecting runner reads the truth immediately. Published
on every latch transition, every clear/recovery transition, on **every
activation** (hazard-log HZ-0096-1 mitigation 1 — a restarted node must
overwrite the stale durable sample a still-connected consumer holds), and
re-stamped at 1 Hz as liveness evidence. The C++ kernel publishes the
identical contract, so either can replace the other behind the same topic
surface. Observability only: no enforcement path changed.

`/openral/estop` is subscribed by **both** the HAL and the
skill_runner (defense in depth, CLAUDE.md §1.1).

## Day-1 envelope checks (stub, but real)

* `n_dof` mismatch vs the node's `n_dof` parameter
  (default `-1` ≡ "do not enforce", set to the robot's DOF in
  production launches).
* First-row joint targets vs `min_joint` / `max_joint` per-joint
  position limits (both empty ≡ "do not enforce").
* Per-control-mode bounds, each `-1.0` ≡ "do not enforce" by default:
  Cartesian delta step (`max_cartesian_step_m` / `_rad`), EE twist speed
  (`max_ee_speed_m_s` / `max_ee_angular_speed_rad_s`), base twist speed
  (`max_base_linear_speed_m_s` / `max_base_angular_speed_rad_s`) and gripper
  width (`gripper_min` / `gripper_max`).

No check here or in the kernel bounds the step or the speed of a `JOINT_POSITION` /
`JOINT_TRAJECTORY` row
([what is checked](../../cpp/openral_safety_kernel/README.md#per-control-mode-magnitude-bounds)).

Joint-velocity, force, workspace-AABB and collision enforcement live only in
the C++ kernel, intentionally **not** in Python (CLAUDE.md §3: a divergent
Python-side enforcer would have to be re-validated against the kernel).

On envelope violation:

1. The candidate `ActionChunk` is dropped (not republished).
2. `std_msgs/Empty` is published on `/openral/estop`.
3. The node latches into an estop state; subsequent chunks are dropped
   until `/openral/estop_reset` is called and the 500 ms cooldown has
   elapsed. `ROSEStopRequested` (CLAUDE.md §5) is never
   auto-cleared.

## The kernel and its test stand-in

Every deploy runs the C++ safety kernel; no launch file can select the Python
node. It has the same publishers, subscribers and `/openral/estop_reset`
service, so tests can use it where the kernel is not built.
It is never a second check in front of the kernel.

```python
from openral_safety.supervisor_node import SafetyPassthroughNode
# Back-compat alias still exported:
from openral_safety.supervisor_node import SafetySupervisorNode
```

`SafetyPassthroughNode` is a managed-lifecycle node with the standard
five transition callbacks; the heartbeat is wired via
`openral_observability.DiagnosticsHeartbeat`.

## Why a Python pass-through *and* a C++ kernel

CLAUDE.md operating principles forbid (§1.1 safety-first, §1.5 the hot path is C++):

* Catching `ROSSafetyViolation` and continuing.
* Hidden retries or fallbacks.
* Python proposing **and** disposing — actuation-side enforcement must
  be C++ to meet the real-time guarantees.

The Python pass-through locked the topic contract end-to-end before the kernel
landed. It remains as a test stand-in; every deploy, sim or real, runs the kernel.

## Related

* `cpp/openral_safety_kernel/` — the real-time C++ enforcer.
* `packages/openral_safety_watchdog/` — deadman + hardware-estop
  watchdog nodes.
* `packages/openral_human_estop/` — human estop forwarder.
* CLAUDE.md §1.1, §3, §5 (`ROSSafetyViolation` /
  `ROSEStopRequested`).

# `openarm_v2` — Robot description

Canonical `RobotDescription` manifest for the **Enactic OpenArm v2**, an
open-hardware bimanual humanoid arm platform (per side: 7 revolute arm joints +
1 hinge-jaw gripper). Designed by Enactic with upstream LeRobot integration;
CAD, firmware and control software are open source (`enactic/openarm`,
[openarm.dev](https://openarm.dev/)).

One manifest covers the real OpenArm (`OpenArmRealHAL` over `openarm_bringup`'s
`ros2_control` stack and the Damiao CAN FD buses, not lerobot's upstream
driver) and the MuJoCo digital twin (`OpenArmMujocoHAL` on the
`enactic/openarm_mujoco` **v2** bimanual MJCF, PR #19 on master).

## At a glance

| Field | Value |
| --- | --- |
| `name` | `openarm_v2` |
| `embodiment_kind` | `bimanual` |
| Joints | 16 actuated (2 × (7 revolute arm + 1 hinge gripper)) |
| End-effectors | 2 × parallel-jaw grippers (hinge-driven, one per side) |
| Per-side payload | ~2 kg |
| Per-side reach | ~0.7 m |
| Embodiment tags | `openarm`, `openarm_v2`, `enactic`, `bimanual` |
| Supported VLA embodiments | `openarm_v2`, `openarm` |
| Supported control modes | `joint_position`, `gripper_position` (the gripper only inside an ADR-0102 slot group, staged into one 16-DoF command by both HALs) |
| `sdk_kind` | `open` (Enactic OpenArm + upstream MJCF) |
| `hal.sim` | `null`: `build_hal` derives `MujocoArmHAL.from_description` from the manifest's `sim:` block (`deploy sim`; same wiring as `OpenArmMujocoHAL`). The tabletop arena (table + cubes + drawer + overview camera) is **not** in this manifest — it lives on the scene (`scenes/deploy/openarm_tabletop.yaml` `composition:`; `scenes/sim/openarm_tabletop.yaml` `backend_options.top_camera_*`), per the scene-composition / robot-manifest separation convention. |
| `hal.real` | `openral_hal.openarm_real:OpenArmRealHAL` (`deploy run`) |

## What v2 fixes vs the v1 era

The upstream `enactic/openarm_mujoco` **v2** MJCF replaces v1's draft
actuator setup:

- **Native `<position>` actuators** with per-class PD gains in the MJCF
  (DM8009: kp=230 kv=2.7; DM4340: kp=190 kv=2.2; DM4310: kp=30 kv=1.5;
  fingers: kp=30 kv=0.2). The HAL has no software PD loop; `send_action`
  writes target → ctrl and steps.
- **Proper `ctrlrange` and `forcerange`** on every actuator (no
  `ctrlrange=[0, 0]` workaround).
- **Symmetric LEFT / RIGHT finger gains** (kp=30, kv=0.2), fixing v1's
  asymmetric-gain bug (LEFT gain=1, RIGHT gain=100).
- **One driven finger per side.** The follower tracks via an `<equality>`
  constraint in the MJCF, so the HAL sees one actuator slot per gripper;
  16 actuators total.
- **Hinge grippers** (rotating jaws) instead of v1's prismatic fingers.

## v2 fetch path

`robot_descriptions` still pins `enactic/openarm_mujoco` to a pre-v2 commit,
so `openral_hal._openarm_v2_assets.ensure_openarm_v2_mjcf` keeps a clone under
`$OPENRAL_CACHE_DIR/openarm_v2/` pinned to a known-good v2 SHA. Once
`robot_descriptions` bumps its pin past PR #19, the helper goes and
`OpenArmMujocoHAL` uses `from robot_descriptions import openarm_v2_mj_description`.

## Pair with

| Component | Path |
| --- | --- |
| Python HAL adapter | `openral_hal.openarm.OpenArmMujocoHAL` (MuJoCo digital twin) |
| Python description | `openral_hal.OPENARM_DESCRIPTION` |
| Sim test | `tests/sim/test_openarm_hal_mujoco.py` |
| v2 fetch helper | `openral_hal._openarm_v2_assets.ensure_openarm_v2_mjcf` |
| Real-HW HAL | `openral_hal.openarm_real.OpenArmRealHAL` |
| Real-HW bench scene | `scenes/deploy/openarm_bench.yaml` (`openral deploy run`) |
| Real-HW world-voxel scenes | `scenes/deploy/openarm_real_world_voxels.yaml` (direct dispatch) and `scenes/deploy/openarm_real_autonomous.yaml` (reasoner + open-vocab detector + spatial memory, language goals like "pick up the boxes"; needs a language-conditioned pick/place policy, none exists for the OpenArm yet) — launch only via `tools/openarm_world_voxel_run.sh [--autonomous]` ([runbook](../../docs/tutorials/deploy/openarm-real-world-voxel-check.md)) |
| Real-HW bringup | `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST .venv/bin/python "$(command -v ros2)" launch openral_hal_openarm real_bringup.launch.py` (refuses a networked graph) |
| Full-graph HIL gate | `tests/hil/test_openarm_deploy.py` (`just hil-openarm-deploy`) |
| Upstream URDF | [enactic/openarm](https://github.com/enactic/openarm) |
| Upstream MJCF | [enactic/openarm_mujoco](https://github.com/enactic/openarm_mujoco) (v2 on master) |

### Vendored URDF deviations

`openarm.urdf` is vendored from the upstream xacro and differs from it in two places:

- **The `<ros2_control>` mimic finger joints carry no command interface**, which
  `controller_manager` requires to load the file.
- **The left fingers' joint limits are sign-flipped.** Upstream mirrors the left hand's
  finger meshes (`scale="1 -1 1"`) and hinge origins but keeps the right hand's limits
  (`finger_joint1` `[-1.5708, 0]`, `finger_joint2` `[0, 1.5708]`), so their only allowed
  travel swings the left fingers inward through each other. On the shared hinge axis
  (`-x`) the left jaw opens positive, as in the MJCF (`[0, 0.7854]`) and the manifest's
  `left_gripper` range, so the vendored file uses `[0, 1.5708]` / `[-1.5708, 0]`. The
  Isaac scene imports this URDF and writes the manifest's jaw values unchanged
  (`write_mode: passthrough`), so with upstream's limits its left jaw opened crossed.
  `tests/unit/test_isaac_environment_usd.py` checks that each finger opens outward.
  Re-vendoring must keep both.

## Real hardware

`hal.real` is `OpenArmRealHAL`, which publishes to the four `ros2_control`
controllers `openarm_bringup` spawns (per-side arm + gripper) and refuses to
`connect()` unless both udev-pinned SocketCAN links (`openarm_left`,
`openarm_right`) are up. It never starts `controller_manager` itself — that
graph is C++ at 750 Hz and belongs under a vendor bringup (CLAUDE.md §1.5).

Real deploys use `scenes/deploy/openarm_bench.yaml`, which starts the ZED
driver and pins `runtime.octomap_cloud_topic` to the topic the ZED SDK actually
publishes. `head_zed` in `robot.yaml` auto-enables the octomap leg, and on a real
deploy no in-tree node publishes a cloud for it, so `deploy run` refuses to start
unless the scene pins that topic (or sets `runtime.enable_octomap: false`).

> **Bringup energises both arms.** Upstream's `OpenArmHW::on_activate` drives them to zero,
> unramped, before it knows where they are. OpenRAL's `patches/0002-…` makes activation hold the
> present pose instead, and the bringup refuses a plugin built without it, but the patch **has
> not been tried on a real arm yet**. Until the attended test in
> [`packages/openral_hal_openarm/README.md`](../../packages/openral_hal_openarm/README.md) has
> passed on yours, treat every bringup as motion: clear the cell and keep a hand on the hardware
> E-stop. The deploy graph's three software E-stop sources (deadman watchdog, `hardware_estop`
> bridge, `human_estop` forwarder) do not cover bringup: the watchdog arms only once a skill
> goal is accepted, and the other two have no producer on this cell.

The manifest's collision primitives are what the C++ kernel checks every
chunk against. They are **generated from the MJCF**, not hand-authored
(hazard-log Entry 045: the hand capsules were never measured, and the finger
meshes reached 83.7 mm outside the finger sphere). Regenerate them with

```bash
openral collision lower --robot robots/openarm/robot.yaml --write
```

which fits every link with the same fitter the URDF robots use, from every
MJCF geom of its body (collision **and** visual). The second finger is its own
link, `openarm_<side>_finger_follower`, posed by the manifest's `mimic_joints`
row (the URDF `<mimic>`) at the gripper's value — issue #349,
`docs/reference/finger-mimic-geometry.md`. Every link is lowered as a box
plus its exact convex hull (`tight_geometry`); a refined link stays refined on
re-lowering, and the kernel re-asks a box pair of the two hulls. Measured over
seeded in-limit poses (`docs/reference/collision-geometry-review.md` §11):
the kernel refuses 4.0 % of poses (1000-pose kernel run), against 16.7 % for
the first fit (#325) and 26.4 % for the hand capsules, and it costs up to
~0.1 ms per configuration.

The torso (`openarm_body_link0`) is the one link the MJCF does not carry — its
worldbody hangs the two arm base links directly — so until issue #356 the
kernel could not see a hand swung into the body between the arms. It is a
*static link* now: a `fixed_attachments` row places it 0.698 m under
`openarm_base` (the URDF's `world -> body_link0 -> *_base_link` chain), and
the lowering takes its geometry from `openarm.urdf` (collision **and** visual
meshes, fetched from the pinned `openarm_description` clone). It is lowered as
eight box + hull slabs (`--tight-link openarm_body_link0=8`, sticky on
re-lower). One hull of the whole pedestal has 5.6× the mesh volume and reaches
0.12 m past the column, right across the bimanual workspace. Three slabs
(foot plate, 60 mm column, shoulder block) still reached 55 mm past the mesh,
and a carried carton passing the chest touched that phantom by 1-2 mm with no
physical contact (restock rs2/rs3/rs5, Spark sp1: each a latched e-stop). Eight
cut the worst reach to 36 mm and the volume outside the mesh from 3.8 to 2.8 L;
twelve or sixteen gain nothing more. The only new exemptions are the two arm pedestals, which are bolted
inside the shoulder block (51 mm overlap, rigid); link1 clears the torso by
7 mm at rest and link2 by 11.5 mm, and both stay checked. On 1000 seeded
in-limit poses the kernel refused 8.2 % instead of 4.0 % (measured with three slabs). Of the 42 new
refusals, 29 put an arm vertex inside the real torso mesh (poses the old model
accepted) and 13 are slab false stops (review §11.1).

`tests/unit/test_collision_geometry_enclosure.py` places the meshes with
MuJoCo and the primitives with the kernel's own model and FK, and fails if a
mesh vertex sits outside its primitives or its hull at 300 random poses.
`tests/unit/test_collision_geometry_zero_pose.py` asserts no non-allowed pair
trips at the zero configuration.

`openarm.srdf` carries the exemptions no convex representation can separate
(finger_pair ↔ link5/link6, link5 ↔ link7), each with certified collision-mesh
clearances; the follower finger ↔ its leader and ↔ link7 are exempt by the
lowering's adjacency rule (the two jaws of one gripper), and follower ↔
link5/link6 stay checked (no trip in 500 seeded poses). The leader's rows were
measured against the old swept hull (`openral_hal.convex_distance`;
`mj_geomDistance` is wrong on these pairs under MuJoCo 3.8.0) and are up for WG
re-measurement against its rigid hull. The link1 ↔ link3 exemption was retired: the two
hulls are at least 12 mm apart, so the pair is checked again.

### Running a π0.5 policy

The cell runs a π0.5 OpenArm rSkill whose Hub id the operator supplies (for
example a lerobot-format π0.5, ~8 GB BF16, three RGB views in, 35-step chunks
of 16-D actions out). It is installed per host rather than shipped in
`rskills/`. If its manifest says
`license: gemma` (π0.5, commercial OK) nothing else is needed. If it says
`permissive_research`, as π0.5 rSkills did before that label existed, add `--non-commercial`
here; a commercial deployment also needs `OPENRAL_ALLOW_NONCOMMERCIAL=1` at load:

```bash
openral rskill install <rskill_id> --yes
openral rskill check <rskill_id> --robot robots/openarm/robot.yaml
```

A plain `just sync` already installs the π0.5 runtime (the default `vla` group:
`transformers`, `accelerate`, `num2words`); no simulator group is needed on the
cell's host. `deploy run` checks the scene's `preload_rskill_id` against the venv
before bringup and refuses to launch, with the install command, when the policy
cannot import. A missing package therefore stops the deploy before the arms move.

The cell's cameras are bound in `robot.yaml` itself (each sensor's `deploy_binding`, used
only by `deploy run`), together with the calibrated `head_zed` mount
(`static_transform_calibrated: true`) and the wrist Arducams' calibrated intrinsics: pinhole +
plumb_bob from the 2026-10-02 calibration at 960x600, so the wrists capture at 960x600 too.
There is one OpenArm and one manifest; no unit to select. `top` is the ZED's RECTIFIED left image at VGA, pixel-aligned with the
registered depth (the driver override grabs VGA; the pick-and-place policy was trained on the unrectified stream) —
`head_zed` its SDK depth, the two Arducams are
`wrist_left` / `wrist_right`. Their bus topic (`/openral/cameras/wrist_*/image`) is the
sensor leg's 320x240 thumbnail at 3 Hz; for a calibration pass that needs the 960x600 capture
on the bus, add `topic_native: true` to the wrist binding (left off by default: each native
publish holds the GIL ~55 ms, which the Orin's policy thread cannot spare). `top` is already
native on the driver's own `/zed/zed_node/rgb/color/rect/image`. To record what the policy saw, use
`openral deploy run --dataset-out <file.mcap>`: it bags each tick's native frames straight
from the aggregator, paired with that tick's state and action, with no bus hop. The manifest's
`observation.images.top` key is what the skill requires: its published
`rskill.yaml` lists `observation.images.top` / `wrist_left` / `wrist_right` in
`sensors_required` and maps the checkpoint's `observation.images.context` input
onto the `top` slot through `image_preprocessing.aliases: {top: "context"}`, so
no deploy-time key override is needed. The PaliGemma tokenizer
(`google/paligemma-3b-pt-224`) must also be in the default Hugging Face
cache for an offline load; `openral rskill install` does not fetch it.

**Preload, not dispatch-time load.** Set `runtime.preload_rskill_id` and
`preload_prompt` in the bench scene (unset by default), so the skill runner
resolves and loads the policy right after it activates, in a worker thread,
and rejects goals until `rskill_runner.preload_done` is logged. This is not
an optimisation: the deadman watchdog opens its 120 s first-chunk window
the moment a goal is accepted, and even the fast bf16 load (meta-device
build, weights streamed onto the GPU, one warm-up forward) takes ~33 s on
the Orin under the live graph (measured 2026-09-23) — before it, ~350 s idle
and ~1230 s live. A cold load inside a goal is E-stopped, correctly. The
policy stays resident per `(id, revision)`: `preload_prompt` only warms the
inference path, and each goal's own prompt is passed to the loaded policy
per step, so a subtask policy switching between its trained prompts does
not reload. A different id or revision evicts the warm skill and pays the
cold load inside the watchdog window. `preload_done` names the time.

**Not yet usable end to end (2026-09-23).** A dispatched goal executes its
first 35-step chunk on the real arms, then the deadman watchdog E-stops
the cell: one π0.5 forward takes 6–7 s inside the live graph (1.6 s in an
idle process), the runner proposes nothing while it infers the next chunk,
and a `safe_action` gap past 5 s is a stall by the watchdog's contract.

Once it is resident, the operator dispatches the single goal directly, with
the training instruction **verbatim** — a drifted prompt is an
out-of-distribution instruction to real arms:

```bash
ros2 action send_goal /openral/execute_rskill openral_msgs/action/ExecuteRskill \
    "{rskill_id: <rskill_id>, prompt: <training instruction>, deadline_s: 60.0}"
```

Arm joints come out of the checkpoint as per-step deltas and the grippers as
absolutes; the integration to absolute targets happens inside lerobot's π0.5
postprocessor (`use_relative_actions` with the gripper dims excluded by
`action_feature_names`), not in the runner. The runner's slot dispatch then
clamps every joint target strictly inside the manifest's joint limits before
proposing it — the C++ kernel validates open intervals, and the policy's very
first tick put one joint 0.019 rad past its limit — and the kernel remains the
authority on what actually reaches the arm.

**What has run, and where each layer was proven (2026-09-22).** Until this
branch no VLA had ever produced a chunk through the deploy graph on any
robot: the Hub resolver returned a packaging handle instead of a runtime
skill, and the goal aborted with an empty `failure_reason`. Getting the
first chunk to the kernel took seven stacked fixes, each masked by the one
before it (resolver binding, the rSkill cache split, the preload above, the
expandable-segments allocator on Tegra, the warm-up's device/dtype and
autocast, the slot-dispatch clamp, and for the MuJoCo twin its slot-group
reassembly plus the attachment heartbeat). On the digital twin the chain
now runs goal → preloaded policy → 35×16 chunk → slot dispatch → kernel,
where the kernel's self-collision check refuses the first chunk: the
tabletop twin starts with both elbows at −π/2 and the policy sees a MuJoCo
table instead of the real shelf, so its actions are out of distribution
there. The real cell is the only in-distribution proving ground; its first
dispatch aborted in the observation decoder on the ZED depth frame, which
is fixed (`decode_inline_frame`). On 2026-09-23 the real cell executed its
first chunk on the arms; the per-forward latency that then trips the
deadman is the open item above. That chunk was produced **without the head
view**: the scene's `context` key reached the camera readers but not the
runner, which kept the manifest's `top` → `base` slot, so lerobot fed a
masked blank in its place. `compose_runtime` now merges the scene's
`sensors:` (workcell cameras only, since the robot's own are bound in
`robot.yaml`) into the one description every consumer reads.

## Action layout (16 DoF)

| Slot | Joint | Unit | Range |
| ---: | --- | --- | --- |
| 0 | `left_joint1` | rad | -3.491, 1.396 |
| 1 | `left_joint2` | rad | -3.316, 0.175 |
| 2 | `left_joint3` | rad | ±1.571 |
| 3 | `left_joint4` | rad | 0.0, 2.443 |
| 4 | `left_joint5` | rad | ±1.571 |
| 5 | `left_joint6` | rad | ±0.785 |
| 6 | `left_joint7` | rad | ±1.571 |
| 7 | `left_gripper` | rad | 0.0, 0.7854 (closed → open) |
| 8 | `right_joint1` | rad | -1.396, 3.491 (mirrored) |
| 9 | `right_joint2` | rad | -0.175, 3.316 (mirrored) |
| 10 | `right_joint3` | rad | ±1.571 |
| 11 | `right_joint4` | rad | 0.0, 2.443 |
| 12 | `right_joint5` | rad | ±1.571 |
| 13 | `right_joint6` | rad | ±0.785 |
| 14 | `right_joint7` | rad | ±1.571 |
| 15 | `right_gripper` | rad | -0.7854, 0 (mirrored: closed → open) |

### Asymmetric joint conventions

The v2 mechanism mirrors across the centreline, and the MJCF ctrlranges
reflect it: arm ranges mirror L/R (`left_joint1` ∈ [-3.49, 1.40] vs
`right_joint1` ∈ [-1.40, 3.49]; LEFT joint1/2 lean negative, RIGHT positive),
and the jaws mirror too: both close at 0.0 rad (`closure_calibration.closed_position`),
the LEFT jaw opens toward +0.7854 (closes via negative rotation), the RIGHT toward
-0.7854 (closes via positive rotation). The same
numeric value on LEFT and RIGHT homologous slots is therefore a mirrored pose,
not a HAL bug. Tests validate each side independently or use sign-aware
sentinels.

## Tests

`tests/sim/test_openarm_hal_mujoco.py` runs `OpenArmMujocoHAL` against real
MuJoCo physics on the **v2** MJCF: full lifecycle, an upstream schema-drift
guard (all 16 actuators remain `<position>` with symmetric L/R finger gains),
exact closed-loop convergence on every arm and gripper slot, simultaneous
multi-joint targets, the `<equality>` follower-finger invariant, and a per-slot
identity sweep with alternating signs to catch wiring slips.

HIL for the real arm lives in `tests/hil/`: `test_openarm_can_live.py`
(CAN transport gates plus a read-only motor round-trip — it never
energises) passes on the wired cell, and so does
`tests/integration/test_openarm_bringup_agreement.py` (the HAL's
controller/joint table against `openarm_bringup`'s own YAML, no hardware
needed). `test_openarm_slot_group_motion.py`
is the command→motion gate and is double-gated on
`OPENRAL_OPENARM_ALLOW_MOTION=1` + `OPENRAL_OPENARM_ATTENDED=1`; it has no
recorded run. Nothing in CI runs `tests/hil/`; use `just hil <name>`, which passes `--hil`.

`test_openarm_deploy.py` is the full-graph gate and **passed green on the
wired cell for the first time on 2026-09-22** (lab Orin, attended, hand on the
hardware E-stop): 7 passed in 28.5 s against a live `deploy run` of
`scenes/deploy/openarm_bench.yaml`. What that run proved, on real hardware —
all four `JointTrajectoryController`s plus `joint_state_broadcaster` active;
`/joint_states` carrying all 16 ros2_control joints at 684 Hz; the TF tree
complete to both end effectors; the C++ kernel ACTIVE at 16 DoF with
self-collision armed over 20 links (the torso included since #356) and
emitting no `safe_action` unbidden;
and a non-empty `/openral/world_voxels` fed by the real ZED cloud, which is
the silent `octomap_cloud_topic` failure the bench scene exists to pin. The
scene's `drivers:` block brought the ZED up as part of the graph, so there
was no second terminal. The gate's teardown E-stop latched the HAL
(`hal.estop`) as designed.

## E-stop and recovery

`/openral/estop` reaches `OpenArmRealHAL.estop()` through the lifecycle node
(issue #295). The stop deactivates all four controllers —
`left_joint_trajectory_controller`, `left_gripper_controller`,
`right_joint_trajectory_controller`, `right_gripper_controller` — in one
STRICT `controller_manager/switch_controller`, read back via
`list_controllers`; a deactivated `JointTrajectoryController` holds
position, drops any trajectory it is sent, and writes nothing until
re-activated. Any half-staged ADR-0102 slot group is dropped first.

**Recovery is `RESETTABLE`.** The controllers hold and the CAN buses stay
configured, so `/openral/estop_cleared` (published by the reset authority
after the kernel's cooldown-gated `estop_reset` succeeds) makes the node call
`reset_estop()`, which re-activates the four controllers through the same
seam and reconnects the HAL **only** once the manager confirms every one
`active`. A refused re-activation keeps the latch.

Evidence: `tests/unit/test_openarm_real_hal.py::TestSafety`,
`tests/integration/test_real_hal_estop_ros2_control_live.py` (the RESETTABLE
branch), and — for the bus itself — `tests/hil/test_openarm_can_live.py`.

## See also

- [openarm.dev](https://openarm.dev/) — project landing page.
- [`python/hal/README.md`](../../python/hal/README.md) — `OpenArmMujocoHAL`, supported robots.
- [`packages/openral_hal_openarm/README.md`](../../packages/openral_hal_openarm/README.md) — real-hardware bringup (`real_bringup.launch.py`) and the committed real-HW scene.
- [LeRobot OpenArm docs](https://huggingface.co/docs/lerobot/openarm) — upstream driver (not the path OpenRAL takes).
- [enactic/openarm_mujoco PR #19](https://github.com/enactic/openarm_mujoco/pull/19) — the v2 introduction.
- [`robots/anvil_openarm_v2/README.md`](../anvil_openarm_v2/README.md) — the Anvil OpenARM 2.0 (this same v2 design with Anvil's J1/J6 range deltas and the wrist support bracket).
- [`robots/aloha_bimanual/README.md`](../aloha_bimanual/README.md) — sibling bimanual twin (different gripper convention).

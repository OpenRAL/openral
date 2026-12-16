# `panda_mobile` — Robot description

RoboCasa's default robot: a Franka Panda 7-DoF arm on a 3-DoF holonomic base, with a
1-DoF parallel gripper (`panda_gripper`). Sim-only (`hal.real` is `null`); it runs in
RoboCasa (MuJoCo) and in Isaac Sim through the manifest layout
(`scenes/deploy/isaac_panda_mobile_warehouse.yaml`, `scenes/deploy/isaac_panda_mobile_urdf.yaml`).
See the header of [`robot.yaml`](robot.yaml) for the kinematics and safety notes.

Both Isaac scenes feed gravity forward on the arm (`gravity_compensation:
{"panda_joint[1-7]": 1.0}`), as the real Franka's controller compensates gravity. Without it
the twin rests ~17 mm below its command on the sidecar's stock drives (kp 1000), so the
kernel stops moves the real arm would make (#864). The fingers and the base keep their drives.

## Gripper units

| Side | Unit |
| --- | --- |
| Command (`end_effectors[panda_gripper].command_convention`) | `normalized_close_symmetric`: `+1` closed, `-1` open (robosuite's gripper action) |
| Measured position (`joints[panda_gripper]`, `position_limits: [0, 1]`), Isaac | fraction of the fingers' 0.04 m travel: `0` closed, `1` open (8 cm between the fingers) |
| Measured position, RoboCasa (MuJoCo) | `gripper0_right_finger_joint1`'s raw qpos, 0–0.04 m |

The `panda_gripper` column of a `JOINT_POSITION` row is the jaw position everywhere
(`[0 closed, 1 open]`, `position_limits`, what the safety kernel envelopes). A command in
`normalized_close_symmetric` (an rSkill's `GRIPPER_POSITION` slot) is converted once, where
it becomes a column or a jaw target, by `openral_core.gripper_command_to_position`
(`(1 - c) / 2` here; the identity on every other robot, pinned by
`tests/unit/test_gripper_jaw_position_contract.py`), #864:

| Path | The one conversion |
| --- | --- |
| Isaac `GRIPPER_POSITION` | `pack_isaac_action` (the scene's slot is a jaw position) |
| PandaMobileHAL `GRIPPER_POSITION` | `send_action` |
| Slot group -> grasp trigger record | `slot_group_targets` (`openral_core.jaw_position_maps`). On RoboCasa / LIBERO robosuite's jaw integrates the command's sign, so the HAL records the target the gripper holds (`held_gripper_commands`), on every path |
| Slot group -> object tracker | `object_tracker.commands.jaw_commands`, with the same `jaw_position_maps` under the scene's `gripper_convention`; on a `gripper_sign_only` scene the tracker reads the HAL's applied jaw record (`/openral/applied_jaw`) instead of the commands |
| RoboCasa `GRIPPER_POSITION` -> robosuite | none: robosuite consumes the command natively |

A `JOINT_POSITION` column is never converted: Isaac, the grasp trigger and the tracker read it
as is. A row holding the jaw open is `1.0`; the command's `-1` would be refused by the kernel.

## Hand and finger collision model

Both fingers are rigid links of the kernel's collision model, the OpenArm pattern
([`finger-mimic-geometry.md`](../../docs/reference/finger-mimic-geometry.md), #861):

- `panda_finger_pair` is the left finger, the `panda_gripper` joint's child. Its frame is
  robosuite's `leftfinger` body in `panda_link7` (z 0.1589, yaw -45°), sliding along its y.
  `urdf_curve: [[0, 0], [1, 0.04]]` maps the `[0, 1]` channel to the 0.04 m slide, the same
  line the Isaac sidecar drives the URDF finger by, so the kernel, the octomap self-filter,
  `/tf` and core FK pose the finger at the measured opening.
- `panda_finger_follower` is the right finger, a `mimic_joints` row at `-1 ×` that slide.
  RoboCasa couples no joints: its two finger actuators take mirrored targets.
- Each finger is one box + 26-DOP + exact hull from `tools/generate_tight_geometry.py emit`,
  fitted to the union of robosuite's finger and pad bodies and the URDF finger, which sits
  6.5 mm further out along the approach (box half extents 12.0 × 14.3 × 31.7 mm; the hull
  overhangs the union by up to 4.8 mm).
- ACM: the follower is exempt against the leader and `panda_link7` only. The leader against
  `panda_link7`, and both fingers against `panda_link5` / `panda_link6`, stay checked: they
  trip only with the wrist folded flat (joint6 ≲ 0.16 rad), where robosuite's own finger
  mesh is inside link5's (−26 to −33 mm), a real self-collision.
- A grasp is admitted by the grasp-region exemption (ADR-0115); `grasp_contact_links()` is
  both fingers.
- The hand is modelled too (#864): a `fixed_attachments` row `panda_link7 -> panda_hand` in
  the URDF's frame (z 0.107, yaw -45°; RoboCasa's mount is 0.5 mm nearer the flange) and one
  box + 26-DOP + exact hull fitted to robosuite's hand and the URDF hand at once. Without it
  the self-filter kept the hand's own depth points and their voxels stopped the open fingers
  at rest. It is exempt against `panda_link7`, both fingers (two rows in
  `panda_mobile.srdf`) and MoveIt's `Never` rows (`panda_link3` / `4` / `6`).

Channel unit, both backends: `/joint_states` carries the `[0, 1]` fraction on Isaac (the
sidecar) and on RoboCasa/MuJoCo, where the manifest's `sim.grippers` entry
(`read_mode: affine_low_high`, `ctrl_range: [0, 0.04]`, the MakerMods Metal convention) makes
`SimAttachedHAL.read_state` publish finger_joint1's qpos / 0.04 instead of metres. Before it,
RoboCasa published metres and the kernel drew the jaw 25x too closed (#861).

## Grasp-trigger calibration

`joints[panda_gripper].closure_calibration` holds the position-stall grasp-trigger
thresholds, in the measured `[0, 1]` fraction. They are sim-measured (2026-12-15, #861) in
the Isaac Sim 6.1 import of this manifest (the same robot the warehouse deploy scene
spawns), driven through `SimAttachedHAL` at the deploy's 30 Hz control and joint-state rate,
on the sim clock. RoboCasa reports the same fraction (the `sim.grippers` entry below), but
the thresholds were measured in Isaac only, not re-measured on RoboCasa's jaw dynamics.

- **Empty closes** at the Panda ready pose, nothing between the fingers: open → closed three
  times, half-open → closed, and part-closed commands the jaw tracks.
- **Closes on objects:** three dynamic YCB props standing on the floor, each turned so its
  thin side lies across the jaws. The open hand is lowered over the prop (IK on the
  manifest chain), closes, holds, is commanded to 0.2, closes again and opens. Two trials
  per prop.

Steady state is a phase's samples after its first second. The span is the jaw's spread
over each 5-sample window, the trigger's settle window (0.133 s at 30 Hz). The gap is the
measured jaw minus the command in joint units.

| Phase | Command (joint units) | Measured | Gap | Span |
| --- | --- | --- | --- | --- |
| empty close, from open / half-open (4 closes) | 0.0 | 0.00000–0.00004 | ≤ 0.00004 | ≤ 0.000033 |
| empty, part-closed command | 0.2 / 0.4 / 0.6 | at the command | ≤ 0.00003 | ≤ 0.000022 |
| soup can held (6.8 cm), trials 1–2 | 0.0 | 0.807–0.834 | 0.807–0.834 | 0.0004–0.0025 |
| mustard bottle held (5.8 cm), trials 1–2 | 0.0 | 0.671–0.712 | 0.671–0.712 | 0.0009–0.0021 |
| sugar box held (4.5 cm), trials 1–2 | 0.0 | 0.484–0.553 | 0.484–0.553 | 0.0012–0.0036 |
| any prop held, commanded 0.2 | 0.2 | 0.508–0.832 | 0.308–0.632 | 0.0002–0.0023 |
| closing (moving jaw) | — | — | — | 0.04–0.17 per tick |

One 5-sample window reached 0.022 while sugar box trial 2 slid in the jaws after the close.
The box was moving, not settled, so that window is not counted as a settled hold.

| Value | Setting | Why |
| --- | --- | --- |
| `closed_position` | 0.0 | the channel's closed end (`position_limits[0]`) |
| `closed_rest_offset` | 0.0 | every empty close settles at 0.00000–0.00004 |
| `close_band` | 0.20 | a command of `+0.6` or tighter arms; the smallest hold gap at that edge is 0.308 (same band as DROID) |
| `stall_gap` | 0.15 | 0.49× the smallest hold gap at the band edge (0.308), 0.31× commanded closed (0.484). Its half (0.075), the slip / release hysteresis, is over 1000× the empty-close and tracking error. |
| `settle_tolerance` | 0.01 | about 3× the largest settled hold span (0.0036); a closing jaw steps 0.04–0.17 per tick |

An object narrower than `stall_gap` × 8 cm = 1.2 cm does not stall far enough to read as
held. This is the trigger's documented false negative.

**These values are sim-measured and unverified on a real Panda** (no real `panda_mobile`
HAL exists). Re-measure them on hardware before any real `grasp_allowance_enabled` deploy.
The calibration feeds the grasp trigger, and so the kernel's grasp allowance. This is a
Safety-WG item, and a hazard-log row is owed.

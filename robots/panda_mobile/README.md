# `panda_mobile` — Robot description

RoboCasa's default robot: a Franka Panda 7-DoF arm on a 3-DoF holonomic base, with a
1-DoF parallel gripper (`panda_gripper`). Sim-only (`hal.real` is `null`); it runs in
RoboCasa (MuJoCo) and in Isaac Sim through the manifest layout
(`scenes/deploy/isaac_panda_mobile_warehouse.yaml`, `scenes/deploy/isaac_panda_mobile_urdf.yaml`).
See the header of [`robot.yaml`](robot.yaml) for the kinematics and safety notes.

## Gripper units

| Side | Unit |
| --- | --- |
| Command (`end_effectors[panda_gripper].command_convention`) | `normalized_close_symmetric`: `+1` closed, `-1` open (robosuite's gripper action) |
| Measured position (`joints[panda_gripper]`, `position_limits: [0, 1]`), Isaac | fraction of the fingers' 0.04 m travel: `0` closed, `1` open (8 cm between the fingers) |
| Measured position, RoboCasa (MuJoCo) | `gripper0_right_finger_joint1`'s raw qpos, 0–0.04 m |

The two differ, so anything that compares a command with the measured jaw maps the command
first: `openral_core.gripper_command_to_position` gives `(1 - c) / 2` here (the identity on
DROID, the SO-101 and the OpenArm, whose commands are already in joint units). The HAL's
position-stall grasp trigger maps it (#861). The object tracker's stalled-jaw read maps it
too, but the tracker cannot model this hand yet: `panda_finger_pair` carries no collision
geometry, so its `HandModel` refuses ("no pad carries collision geometry").

## Grasp-trigger calibration

`joints[panda_gripper].closure_calibration` holds the position-stall grasp-trigger
thresholds, in the measured `[0, 1]` fraction. They are sim-measured (2026-12-15, #861) in
the Isaac Sim 6.1 import of this manifest (the same robot the warehouse deploy scene
spawns), driven through `SimAttachedHAL` at the deploy's 30 Hz control and joint-state rate,
on the sim clock. They hold for Isaac only: RoboCasa reports the finger in metres.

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

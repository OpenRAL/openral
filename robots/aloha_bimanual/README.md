# `aloha_bimanual` — Robot description

Canonical `RobotDescription` manifest for the **Trossen ALOHA** bimanual
teleop platform: two 6-DoF arms with parallel grippers (14-DoF action space)
and one top-down RGB camera. Two execution paths share it: `AlohaHAL` for the
real Interbotix XS hardware (via `interbotix_xs_sdk`, not
`ros2_control`/`controller_manager`; under `hal_mode:=real` the lifecycle node
attaches the production `InterbotixXSTransport` before `connect()` — never run
against a rig, #250) and the MuJoCo digital twin on the
[`gym-aloha`](https://github.com/huggingface/gym-aloha) bimanual MJCF
(`hal.sim: null`, so `build_hal` derives `MujocoArmHAL.from_description` from
the `sim:` block; `AlohaMujocoHAL` is the class form).

## At a glance

| Field | Value |
| --- | --- |
| `name` | `aloha_bimanual` |
| `embodiment_kind` | `bimanual` |
| Joints | 14 (2 × 6 revolute + 2 grippers) |
| End-effector | parallel grippers (one per arm) |
| Sensors | 1× top-down RGB camera (640 × 480 @ 50 Hz, key `observation.images.top`) |
| Embodiment tags | `aloha`, `lerobot` |
| Supported control modes | `joint_position` |
| `sdk_kind` | `closed_with_api` (Trossen `interbotix_xs_sdk`; the in-code sim baseline `ALOHA_DESCRIPTION` keeps `open`) |

> **Note.** Joint kinematics are approximate (`gym-aloha` does not expose the
> URDF through its gym API), but sufficient for capability matching and
> `SafetyEnvelope` authoring; if a HAL adapter ever drives a real ALOHA, the
> URDF wins.

## Pair with

| Component | Path |
| --- | --- |
| Python HAL adapters | `openral_hal.aloha.AlohaHAL` (real HW; Interbotix XS), `openral_hal.aloha.AlohaMujocoHAL` (MuJoCo digital twin; gym-aloha) |
| Compatible rSkill | [`rskills/act-aloha/`](../../rskills/act-aloha/README.md) — ACT cube transfer |
| BenchmarkScene config | [`scenes/benchmark/aloha_transfer_cube.yaml`](../../scenes/benchmark/aloha_transfer_cube.yaml) |
| Eval adapter | `openral_sim.backends.aloha` |
| Sim test | `tests/sim/test_aloha_bimanual_act_aloha.py` (VLA rollout), `tests/sim/test_aloha_bimanual_hal_mujoco.py` (`AlohaMujocoHAL` end-to-end) |

## Tests

- Unit: covered indirectly via `tests/unit/test_eval_adapters_helpers.py`
  and the `RobotDescription` schema fuzz suite.
- Sim: `tests/sim/test_aloha_bimanual_act_aloha.py` (real `gym-aloha` MuJoCo with
  contact dynamics, routed through `openral_sim.SimRunner`);
  `tests/sim/test_aloha_bimanual_hal_mujoco.py` exercises `AlohaMujocoHAL`
  end-to-end against the gym-aloha MJCF (lifecycle, schema-drift guard,
  closed-loop per-arm convergence, independent per-side gripper drive,
  identity check against the `AlohaHAL` 6/1/6/1 action split).

## Reproduction

```bash
just sim-act-aloha
# which runs:
#     openral benchmark scene --config scenes/benchmark/aloha_transfer_cube.yaml \
#         --rskill rskills/act-aloha --no-write-eval --n-episodes 1 --save-dir example_videos
```

## E-stop and recovery

`/openral/estop` reaches `AlohaHAL.estop()` through the lifecycle node
(issue #295). A real ALOHA runs `xs_sdk` per follower arm — no
`controller_manager` — so the stop is Interbotix's own:
`/<namespace>/torque_enable` (`interbotix_xs_msgs/srv/TorqueEnable`,
`cmd_type='group'`, `name='all'`, `enable=false`) on each of
`follower_left` and `follower_right`, through the production
`InterbotixXSTransport`. Every arm is attempted even if one refuses, and the
report is acknowledged only when every arm answered. **Torque off leaves the
ViperX arms limp** (Dynamixels have no brakes): they settle under gravity,
the same outcome as the rig's hardware e-stop and the only stop the SDK offers.

The outcome is on `/diagnostics` (`downstream_stop=acknowledged|unacknowledged`,
per-arm `torque_off` / `torque_unknown`) and in the lifecycle log.

**Recovery is `RESTART_REQUIRED`.** Re-torque and re-home both arms with the
Interbotix tooling, then relaunch the HAL lifecycle node. The same
`InterbotixXSTransport` carries the commands and joint states; confirming
them on a real cell is still the #250 on-rig work.

Evidence: `tests/unit/test_aloha.py::TestSafety` (in-memory torque seam),
`tests/integration/test_aloha_hal_xs_sdk_sim.py` (the whole real-mode chain
against two of Interbotix's `xs_sdk_sim` followers: the stock
`linear_position` gripper refused, both arms driven, one arm silenced → stale
and refused, e-stop torques the live arm off and reports the silent one
unacknowledged; skips without `xs_sdk_sim.py`) and the attended
`tests/hil/test_aloha.py::TestAlohaDownstreamEStop`. The sim stands in for the
`xs_sdk` interface only: the cell's namespaces and `motor_config`, the physical
gripper range and servo speed at `profile_velocity: 0` stay rig-only.

## See also

- [`rskills/act-aloha/README.md`](../../rskills/act-aloha/README.md) — ACT rSkill.
- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) — VLA × Robot × Sim matrix.

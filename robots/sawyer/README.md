# `sawyer` — Robot description

Canonical `RobotDescription` manifest for the **Rethink Robotics Sawyer**
7-DoF arm (4 kg payload, 1.26 m reach, joint torque sensors, parallel
gripper). The MetaWorld MT50 benchmark simulates this robot through
`metaworld` / `robosuite` MuJoCo wrappers. Per the robot/sim split convention
(as for `franka_panda`), the manifest describes the physical Sawyer, and the
sim-imposed contract (4-D `agent_pos` state, 4-D delta-XYZ-plus-gripper action)
lives in the scene adapter
[`python/sim/src/openral_sim/backends/metaworld.py`](../../python/sim/src/openral_sim/backends/metaworld.py),
which translates inside the runner. No Sawyer-specific sim HAL ships in tree.

**Simulation only.** Real hardware is unsupported: OpenRAL has never driven a physical Sawyer.

## At a glance

| Field | Value |
| --- | --- |
| `name` | `sawyer` |
| `embodiment_kind` | `manipulator` |
| Joints | 7 revolute (`right_j0`–`right_j6`) + 1 synthetic gripper (`right_gripper`) |
| End-effector | `right_hand` parallel gripper (1 DoF, 35 N max grip force, 4 kg payload) |
| Embodiment tags | `sawyer`, `rethink` |
| Supported control modes | `joint_position` |
| `sdk_kind` | `closed_with_api` (Rethink's `intera_sdk`; vendor dissolved in 2018; community forks remain the reference) |
| `hal.sim` | `null` and no `sim:` block — no MuJoCo twin (`deploy sim` raises `ROSCapabilityMismatch`); sim runs through the `fixed_robot="sawyer"` MetaWorld scene adapter |
| `hal.real` | `openral_hal.sawyer_real:SawyerRealHAL`; unsupported, `openral deploy run` refuses it ([#57](https://github.com/OpenRAL/openral/issues/57)) |

The arm's `joint_state_broadcaster` does not publish `right_gripper`, so
`SawyerRealHAL.read_state` refuses (`ROSPerceptionStale`) until the manifest
maps the gripper to a joint the driver reports.

## Wiring

| Layer | Where |
| --- | --- |
| Python HAL adapter (sim) | none — sim is the `openral_sim.backends.metaworld` scene adapter |
| Real-HW adapter | `openral_hal.sawyer_real:SawyerRealHAL` |
| ROS 2 lifecycle node | `ManifestHALLifecycleNode` ([`packages/openral_hal_node/`](../../packages/openral_hal_node/README.md)), `hal_mode:=real` |
| Sim test | none yet — `scenes/benchmark/metaworld_push.yaml` is referenced only by unit-level guard tests (`tests/unit/test_benchmark_scene_writeback_guard.py`, `tests/unit/test_sim_run_fixed_robot_guard.py`), not a closed-loop sim rollout test |
| Example configs | [`scenes/benchmark/metaworld_push.yaml`](../../scenes/benchmark/metaworld_push.yaml) (pass `--rskill rskills/smolvla-metaworld`) |

## E-stop and recovery

`/openral/estop` reaches `SawyerRealHAL.estop()` through the lifecycle node
(issue #295). Two steps, in order:

1. `controller_manager/switch_controller` deactivates
   `sawyer_arm_controller` (STRICT), read back via `list_controllers` — the
   acknowledged half.
2. `std_msgs/Empty` on `/robot/set_super_stop` — intera's super stop, the
   software equivalent of the pendant e-stop ("Robot must be reset to clear
   the stopped state"). The topic carries no acknowledgement; the stopped
   state is observable on `/robot/state` (`RobotAssemblyState.stopped`).

The outcome is on `/diagnostics` (`downstream_stop=acknowledged|unacknowledged`)
and in the lifecycle log.

**Recovery is `RESTART_REQUIRED`.** `/openral/estop_cleared` is rejected by
this HAL. To resume: publish `/robot/set_super_reset`, re-enable the robot
(`/robot/set_super_enable`), re-activate the controller, then relaunch the
HAL lifecycle node and re-align.

Evidence: `tests/unit/test_sawyer_real.py::TestSafety`,
`tests/integration/test_real_hal_estop_ros2_control_live.py`, and the attended
`tests/hil/test_sawyer.py::TestSawyerDownstreamEStop`.

## See also

- [`docs/reference/vla_compatibility.md`](../../docs/reference/vla_compatibility.md) §3.3 — MetaWorld VLA matrix.
- [`python/sim/src/openral_sim/backends/metaworld.py`](../../python/sim/src/openral_sim/backends/metaworld.py) — sim-side IO contract.

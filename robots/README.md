# Robot manifests (`robots/`)

One `RobotDescription` manifest (`robot.yaml`) per embodiment: the normative
joint / sensor / capability / safety / HAL contract every other layer (rSkills,
scenes, the eval registry, the HAL itself) validates against. The
`openral_sim.policies.robots` adapter scans `robots/*/robot.yaml` at import
time and auto-registers each one; `$OPENRAL_ROBOTS_DIR/<id>/robot.yaml` is
looked up first, for out-of-tree manifests.

There are 27 robot directories, each with a `robot.yaml` and most with a
`README.md` of provenance notes (kinematic source, MJCF wiring, sim-vs-real
caveats). The inventory (real HAL, sim HAL, deploy scenes, status per robot)
lives in one place: [`docs/reference/robots.md`](../docs/reference/robots.md).

`hal.real` is the source of truth for real-hardware support: `null` or absent
means no HAL and no physical rig. `hal.sim` being `null` does not mean no sim
support: when the manifest has a `sim:` block, `openral_hal.build_hal` derives
`MujocoArmHAL.from_description` from it. Some embodiments (`gr1`, `pusht_2d`,
`sawyer`) run only through a scene adapter's `fixed_robot=` binding, some in an
out-of-process sidecar. `google_robot` has no working sim path today.

## Robot manifests name code — load them from trusted sources only

`hal.sim` and `hal.real` are `"module.path:Attribute"` strings that
`openral_hal.build_hal` imports and calls with the manifest's HAL parameters, so a
manifest is code, not just data. Only OpenRAL's own packages are admitted
(top-level module `openral_*`, which includes OpenRAL Pro's `openral_pro_*`),
checked when the manifest loads and again before the import
(`openral_core.code_refs`); anything else is a `ROSConfigError` naming the field.
`OPENRAL_ALLOW_EXTERNAL_PLUGINS=1` admits another module with a warning on every
use. Load a manifest (including one from `$OPENRAL_ROBOTS_DIR` or the Hub) only from
a source you trust.

## Add a new robot

```bash
openral detect         # probe the host and write robots/<name>/robot.yaml directly
```

or author `robots/<name>/robot.yaml` by hand against the `RobotDescription`
schema (`python/core/src/openral_core/schemas.py`), using any manifest above for
the shape (joints, `capabilities.embodiment_tags`, `safety`, `hal.{sim,real}`,
optional `sim:` MuJoCo wiring). A new manifest is auto-registered on next
import, visible to `openral sim list` / `openral rskill check` / the eval
registry with no code change.

A manifest with `hal.real` set must declare every value the real path reads —
the schema refuses it otherwise, naming each gap: `action_spec.control_freq_hz`,
the kernel's `safety` thresholds, `safety.joint_state_staleness_limit_s` (the
HAL's and the runner's joint-state window, measured on the raw stream; measure
it with `tools/joint_state_staleness_probe.py --robot`. A runner that reads the
HAL's rate-limited `~/joint_states` republish gets two republish periods on top,
capped at 0.5 s), and the starting-pose approach
per joint type — `safety.starting_pose_max_joint_speed_rad_s` /
`starting_pose_tolerance_rad` for revolute joints, `..._m_s` / `..._m` when the
robot has a prismatic joint (the runner also caps each joint at its
`velocity_limit`). A value copied from another robot rather than measured on
this one is marked `provisional` in the manifest comment.

A key that is not a setting is refused at load in every block (`safety`, `joints`,
`end_effectors`, `sensors` and their `intrinsics`, `capabilities`, `observation_spec`,
`action_spec`, `compute_*`). The error gives the file, the full path of the key and the
closest real name. A misspelled setting would otherwise leave the default in force.
A key under `hal.parameters.defaults` that neither the robot's real nor its simulated driver
takes is refused when the robot starts, with the settings they do take. `openral deploy`
checks a scene's `hal.defaults` and `--hal` the same way. If `--robot` picks another robot than
the scene was written for, `deploy sim` drops the scene defaults that this robot does not take,
with a warning that names them; `deploy run` refuses them. `--hal` is always strict.

These blocks are free-form: a key that nothing reads is not reported. They are
`onboard_compute`, `sensors[].deploy_binding.backend_params`, `sensors[].metadata` and the
maps in `sim`. The same holds for the settings of a driver outside OpenRAL that accepts any.

Two of these blocks are used by other files too, which now refuse unknown keys as well:

- **Deploy, sim and benchmark scenes:** each camera under `sensors` and its `intrinsics`,
  and `safety`.
- **Unit files** (`units/<unit>.yaml`): each sensor's `intrinsics`. The rest of a unit file
  already refused unknown keys.

Correct the key or delete it. `openral robot convert` checks a scene but cannot correct a
camera for you, and does not read unit files. An rSkill's `envelope` follows the same rule.

Five `safety` fields were removed because nothing ever read them: `no_go_zones`,
`human_in_loop_required`, `e_stop_topic` and `e_stop_qos` (the e-stop topic is always
`/openral/estop`), and `cycle_time_violation_threshold_ms`. A manifest that sets one is
refused; guard the cell by other means. A manifest that only holds the old default
(`openral detect` used to write them all) still loads.

Three more are required on a real robot and passed to the safety kernel, but no check
uses them yet: `max_force_n`, `max_ee_accel_m_s2` and `deadman_required` (the deadman
watchdog always runs). `end_effectors[].max_grip_force_n` and `max_payload_kg` are
datasheet information, not limits.

Robot manifests are at `schema_version: "0.3"`. A `"0.2"` manifest still loads if it
holds only real settings. Five keys that OpenRAL's own robot files held by mistake up to
0.4.0 give a warning instead of an error in a `"0.2"` manifest, so a robot that runs a copy
of one keeps starting: `capabilities.has_humanoid_balance`, and `grasp_force_n`,
`origin_xyz`, `origin_rpy` and `axis_xyz` under `end_effectors`. One value was replaced: a
`"0.2"` WidowX file with `assets.mjcf: menagerie:trossen_wx250s` is read as
`rd:widow_mj_description`, the same model, with a warning. Update an older manifest with:

```bash
openral robot convert robots/<id>/robot.yaml           # show the changes
openral robot convert robots/<id>/robot.yaml --write   # apply; keeps robot.yaml.bak
```

It turns the dead fields and those five keys into comments, writes the replaced value, moves the `"0.1"` staleness limit
(`hal.parameters.defaults.staleness_limit_s`) to `safety.joint_state_staleness_limit_s`,
and sets the version. It keeps comments and never changes a limit or invents one: for a
real robot it lists the values you still have to measure and declare. Any other unknown key
stops it before it writes, because only you know which setting you meant. A driver setting
that the driver does not take is listed too: `openral deploy` would refuse the robot.

An rSkill's `envelope` and a deploy scene's `safety` refuse unknown keys too, but those
formats kept their version. OpenRAL 0.4.0 refuses an rSkill version it does not know, so a
bump would make newly published skills unreadable on 0.4.0 robots, and no published skill
has an `envelope`. Scene files have no version, and 0.4.0 would refuse the added key.

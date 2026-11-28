---
language:
- en
license: apache-2.0
pipeline_tag: robotics
tags:
- OpenRAL
- rskill
- ros2
- moveit
- aloha_agilex
- droid_franka_robotiq
- franka_panda
- makermods_metal
- makermods_metal_station
- openamrobot_v2
- panda_mobile
- r1pro
- rizon4
- rizon_dual
- so100_follower
- so101_follower
- ur10e
- ur5e
- rskill-kind:ros_action
- rskill-role:s1
- embodiment:aloha_agilex
- embodiment:droid_franka_robotiq
- embodiment:franka_panda
- embodiment:makermods_metal
- embodiment:makermods_metal_station
- embodiment:openamrobot_v2
- embodiment:panda_mobile
- embodiment:r1pro
- embodiment:rizon4
- embodiment:rizon_dual
- embodiment:so100_follower
- embodiment:so101_follower
- embodiment:ur10e
- embodiment:ur5e
- rskill-license:apache-2.0
inference: false
openral:
  description: 'Move an arm or camera with MoveIt, collision-free. target: "named_pose"
    (e.g. "home", the robot''s declared pose), "pose" (an end effector''s tip to a
    position/orientation), "look_at" (aim `camera` at a point, or a direction like
    [1, 0, -0.5]), or "joints". Name the end effector with `arm` when the robot has
    several.'
  model_family: null
  min_vram_gb: null
  latency_ms: 2000.0
  runtime: pytorch
  dtype: fp32
---

# rskill-moveit

One MoveIt rSkill for every robot OpenRAL ships. The reasoner says what it wants in the
robot's own terms and the skill plans it with `move_group` on a MoveIt model generated from
the robot's manifest (`openral_core.moveit_config`): no per-robot MoveIt package.

| `target` | Goal | Group planned in |
|---|---|---|
| `named_pose` | `"home"`: the manifest's `home_pose` | `openral_home` |
| `pose` | `pose.position` (+ `orientation_rpy` / `orientation_xyzw`, `frame_id`) for `arm`'s tip link | the end effector's name |
| `look_at` | `look_at.target_xyz` (a point) or `look_at.direction` (from the camera) for `camera` | the camera's name |
| `joints` | `joints: {name: value}` | `openral_home`, or `arm` |

Examples:

```json
{"target": "named_pose", "named_pose": "home"}
{"target": "pose", "arm": "left_gripper", "pose": {"position": [0.45, 0.2, 0.9], "orientation_rpy": [0, 1.57, 0]}}
{"target": "look_at", "camera": "head", "look_at": {"direction": [1, 0, -0.5]}}
```

Plan-only: the runner replays every waypoint through the safety kernel. `move_group` sees
the kernel's own collision geometry and world voxels (`moveit_scene_node`).

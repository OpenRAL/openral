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
- g1
- makermods_metal
- makermods_metal_station
- openamrobot_v2
- openarm_v2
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
- embodiment:g1
- embodiment:makermods_metal
- embodiment:makermods_metal_station
- embodiment:openamrobot_v2
- embodiment:openarm_v2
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


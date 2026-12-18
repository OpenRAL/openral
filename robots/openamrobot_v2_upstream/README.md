# OpenAMRobot 2.0, as upstream ships it

The OpenAMRobot 2.0 (open-source differential base, 350 mm DOLD lift, two Enactic OpenArm
v2.0 arms) with nothing of OpenRAL's changed: upstream's own URDF and its four cameras.
It is the robot of upstream's embodied-ai grocery-pick-lift recordings, and the grocery
scenes run on it (`scenes/deploy/openamrobot_v2_upstream_grocery.yaml`,
`scenes/sim/openamrobot_v2_upstream_grocery_pick_lift.yaml`). Sim-only.

[`robots/openamrobot_v2`](../openamrobot_v2/README.md) is OpenRAL's restock robot: the same
robot with the cameras moved to the views the OpenArm rSkills were trained on. Everything
but the cameras is shared, and documented there: joints, limits, dynamics, collision
geometry, the base, the sim HAL (`OpenAMRobotV2MujocoHAL`) and the MuJoCo twin build.
This robot has no real HAL (`hal.real: null`): the hardware deploys as `openamrobot_v2`.

## Provenance

| Part | Source | License |
|---|---|---|
| Combined URDF | [`openAMRobot/openamr-upperbody-sw`](https://github.com/openAMRobot/openamr-upperbody-sw) @ `ea20059` with #169 (`a9d0451`) and #109 (`e8a5d29`, `d2985a2`), the pin of embodied-ai's `bp000` robot config, `combined_robot.xacro` | MIT; CAD-derived geometry CERN-OHL-P-2.0 |
| Base meshes | [`openAMRobot/openamr-platform-sw`](https://github.com/openAMRobot/openamr-platform-sw) @ `2ac4070` | MIT; CERN-OHL-P-2.0 |
| Arm and gripper meshes | [`enactic/openarm_description`](https://github.com/enactic/openarm_description) (upstream pins `14ff67b`; the twin resolves meshes at OpenRAL's `c103041`, byte-identical) | Apache-2.0 |

`upstream/combined_robot.urdf` is upstream's xacro expansion (defaults plus
`sim_dynamics:=on`), vendored byte-for-byte. `openamrobot_v2_upstream.urdf` drops only its
`<ros2_control>` and `<transmission>` blocks. At this pin it differs from
`robots/openamrobot_v2/upstream/combined_robot.urdf` (upperbody `6687f65`) only in #109's two
wrist-camera joints. Regenerate both with `python tools/openamrobot_v2_urdf.py`;
re-vendor this one with `--expand UPPERBODY PLATFORM OPENARM_DESC --robot
openamrobot_v2_upstream` (ROS 2 `xacro`).

## Cameras

One camera on each URDF optical frame, at the field of view upstream's MuJoCo generator
gives it (`simulation/openamr_sim/mjcf.py`) and the 640x480 the embodied-ai Gym renders
every camera at. At the start pose (`L1000_home`, lift 0):

| Camera | Frame | World position (m) | View | Vertical FOV |
|---|---|---|---|---|
| `base_camera` | `base_camera_color_optical_frame` (Orbbec Gemini 336L) | (0.387, 0, 0.144) | forward, 10° up | 68° (datasheet) |
| `head_camera` | `head_camera_optical_frame` (ZED Mini on the carriage) | (0.300, 0, 1.223) | forward, 30° down | 45° (unknown upstream) |
| `left_wrist_camera` | `left_wrist_camera_optical_frame` (#109, provisional) | (0.262, 0.178, 0.477) | down at the fingers | 45° (unknown upstream) |
| `right_wrist_camera` | `right_wrist_camera_optical_frame` (#109, provisional) | (0.262, −0.178, 0.477) | down at the fingers | 45° (unknown upstream) |

None is calibrated. Policies trained on upstream's recordings read them as
`observation.images.<camera>`.

## Collision

`collision_geometry` and the SRDF are `openamrobot_v2`'s. The allowed-collision pairs are
re-lowered for this robot (`openral collision lower --acm-only`): with the head camera at
upstream's mount it no longer reaches into the Getac tablet or the arm profile, so three
rows of the restock robot (`arm_profile_link`/`getac_tablet_link` against the head camera
parts) are not exempted here.

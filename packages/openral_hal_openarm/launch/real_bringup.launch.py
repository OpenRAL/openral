r"""Real-hardware ros2_control bringup for the OpenArm v2 bimanual arm.

``OpenArmRealHAL`` (``python/hal/src/openral_hal/openarm_real.py``) only speaks to four
already-running ``ros2_control`` controllers over topics — same pattern as every other real-HW
HAL in this repo (``FrankaPandaRealHAL`` assumes ``franka_ros2``'s ``franka.launch.py`` is
already up). It never has and never will start ``controller_manager`` itself: that graph is C++,
runs at 750 Hz, and belongs under a vendor bringup launch, not under a Python HAL (CLAUDE.md
§1.5).

Before this file, nothing in this repo started that graph on real CAN hardware: an operator had
to bring it up out-of-band from a separate workspace, and OpenRAL simply assumed it was there.
This file is a standalone include of upstream's ``openarm_bringup``, so the launch below
(Usage) is sufficient on a provisioned rig — no other repo's overlay needs to be sourced.

Provisioning ``openarm_bringup`` itself (the vendor package this include resolves via
``FindPackageShare``) is a one-time host setup step, documented in this package's ``README.md``
next to the CAN xacro patch under ``patches/`` — the same "vendor SDK lives outside the repo,
OpenRAL only ships the glue" posture as the Franka/UR real adapters.

Defaults match ``OpenArmRealHAL``'s constants exactly (``_LEFT_CAN_INTERFACE`` /
``_RIGHT_CAN_INTERFACE`` = ``openarm_left`` / ``openarm_right``, the udev names the OpenArm CAN
setup assigns) so the launch with no arguments and the HAL agree without any argument overrides;
``tests/integration/test_openarm_bringup_agreement.py`` guards the controller/joint side
of that agreement, and ``tests/unit/test_openarm_real_bringup_launch.py`` guards
this file's defaults against drifting from those constants.

**Host-confined graph first.** Before anything is included, the launch applies
``openral_core.ros_graph_scope.require_host_confined_real_bringup`` to its own environment: an
unset or ``SUBNET`` ``ROS_AUTOMATIC_DISCOVERY_RANGE`` (``setup.bash`` exports ``SUBNET``) is
refused unless ``OPENRAL_ALLOW_NETWORK_ROS=1`` under SROS2 Enforce (ADR-0130), so a hand-run
bringup does not join the LAN graph; an opted-in scope is logged on a hand run. That check needs
``openral_core``, so a hand run uses the OpenRAL venv interpreter (``openral deploy run`` already
does).

**Patched plugin only.** Upstream's ``openarm_hardware`` drives both arms to zero, unramped, as
soon as it is activated. ``patches/0002-…`` makes activation hold the present pose; the launch
refuses an ``openarm_hardware`` whose library was not compiled with it.

Usage::

    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
        .venv/bin/python "$(command -v ros2)" launch openral_hal_openarm real_bringup.launch.py \
        left_can_interface:=openarm_left right_can_interface:=openarm_right
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare

# Must match `openral_hal.openarm_real._LEFT_CAN_INTERFACE` / `_RIGHT_CAN_INTERFACE` — the udev
# names the OpenArm CAN setup assigns to the USB CAN-FD adapter's two channels.
_LEFT_CAN_INTERFACE = "openarm_left"
_RIGHT_CAN_INTERFACE = "openarm_right"

# Must match the controller type `OpenArmRealHAL` publishes `JointTrajectory` messages to
# (`left_joint_trajectory_controller` / `right_joint_trajectory_controller`), not
# `forward_position_controller` (which takes `Float64MultiArray`, not `JointTrajectory`).
_ROBOT_CONTROLLER = "joint_trajectory_controller"

# What only a plugin compiled with patches/0002 logs on activation.
_HOLDS_ITS_POSE = "activated, holding its present pose"


def _require_host_confined_graph(context: LaunchContext) -> list[Any]:
    """Refuse a networked ROS graph before the vendor bringup is included (issue #556)."""
    try:
        from openral_core.dds_loopback import bind_launch_graph, require_closed_launch_graph
        from openral_core.ros_graph_scope import require_host_confined_real_bringup
    except ImportError as exc:
        # Fail closed: without openral_core the graph's scope cannot be checked.
        raise ImportError(
            f"openral_hal_openarm real_bringup.launch.py checks the ROS graph scope with "
            f"openral_core.ros_graph_scope.require_host_confined_real_bringup ({exc}): run "
            f'it under an OpenRAL venv with a current openral_core (`.venv/bin/python "$(command '
            f'-v ros2)" launch openral_hal_openarm real_bringup.launch.py`) or via '
            f"`openral deploy run`."
        ) from exc
    require_host_confined_real_bringup(
        "openral_hal_openarm",
        os.environ,
        included_by_deploy="hal_mode" in context.launch_configurations,
    )
    bind_launch_graph(os.environ, launch="openral_hal_openarm")
    require_closed_launch_graph(os.environ)  # ros2_control opens the motors itself
    return []


def _require_hold_on_activate(context: LaunchContext) -> list[Any]:
    """Refuse an `openarm_hardware` built without patches/0002: it moves both arms to zero."""
    from ament_index_python.packages import get_package_prefix
    from openral_core.exceptions import ROSConfigError

    # The library, not a file beside it: `colcon build --symlink-install` links those to the
    # source, which may be patched and not rebuilt.
    library = Path(get_package_prefix("openarm_hardware")) / "lib/libopenarm_hardware.so"
    if not library.is_file() or _HOLDS_ITS_POSE.encode() not in library.read_bytes():
        raise ROSConfigError(
            f"{library} is missing or was built without openral_hal_openarm's "
            "patches/0002-openarm-hardware-hold-present-pose-on-activate.patch: activating it "
            "moves both arms to zero, unramped. Apply the patch to openarm_ros2 and rebuild "
            "(packages/openral_hal_openarm/README.md)."
        )
    return []


def generate_launch_description() -> LaunchDescription:
    """Include upstream `openarm_bringup`'s real-hardware bimanual launch."""
    real_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("openarm_bringup"), "launch", "openarm.bimanual.launch.py"]
            )
        ),
        launch_arguments={
            "use_fake_hardware": "false",
            "right_can_interface": LaunchConfiguration("right_can_interface"),
            "left_can_interface": LaunchConfiguration("left_can_interface"),
            "robot_controller": _ROBOT_CONTROLLER,
        }.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "left_can_interface",
                default_value=_LEFT_CAN_INTERFACE,
                description="SocketCAN interface for the left arm's motor bus.",
            ),
            DeclareLaunchArgument(
                "right_can_interface",
                default_value=_RIGHT_CAN_INTERFACE,
                description="SocketCAN interface for the right arm's motor bus.",
            ),
            OpaqueFunction(function=_require_host_confined_graph),
            OpaqueFunction(function=_require_hold_on_activate),
            real_bringup,
        ]
    )

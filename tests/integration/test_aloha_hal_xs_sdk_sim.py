"""The real-mode ALOHA path, end to end, against Interbotix's own ``xs_sdk_sim``.

There is no ALOHA rig (#250). ``xs_sdk_sim.py`` (``interbotix_ros_core``, package
``interbotix_xs_sdk``) is Interbotix's stand-in for the ``xs_sdk`` driver: the same
``commands/joint_group`` / ``commands/joint_single`` topics, ``joint_states`` and
``get_robot_info`` / ``set_operating_modes`` / ``torque_enable`` services, set up from
the same motor and mode yaml. Two of them (one per follower namespace) take the place
of the cell, and the production chain drives them: ``ManifestHALLifecycleNode``
(``hal_mode:=real``, ``robots/aloha_bimanual/robot.yaml``) → ``InterbotixXSTransport``
→ ``AlohaHAL``.

Pinned:

1. The stock bring-up (gripper in ``linear_position``) fails the configure.
2. After ``set_operating_modes`` to ``current_based_position`` (upstream
   ``setup_follower_bot``) the configure succeeds.
3. Both arms reach the chunk's first step on ``joint_group``; the gripper's 0 / 1 land
   on ``gripper_cmd_range`` on ``joint_single``; the two streams merge in manifest order.
4. One arm going silent makes ``read_state`` stale and ``send_action`` refuse.
5. ``estop`` cuts the live arm's torque and reports the silent one unacknowledged.

Not covered (rig only): the cell's namespaces and ``motor_config``, the physical
gripper range, servo speed at ``profile_velocity: 0``.

Skips unless ROS 2, ``interbotix_xs_msgs`` and ``xs_sdk_sim.py`` are present. The
script is found in the ament index (``interbotix_xs_sdk`` installed) or at
``OPENRAL_XS_SDK_SIM``, e.g. a checkout of ``interbotix_ros_core`` (``jazzy``)::

    OPENRAL_XS_SDK_SIM=<core>/interbotix_ros_xseries/interbotix_xs_sdk/scripts/xs_sdk_sim.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_ARM = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")


def _find_xs_sdk_sim() -> Path | None:
    env = os.environ.get("OPENRAL_XS_SDK_SIM")
    if env:
        return Path(env) if Path(env).is_file() else None
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_prefix
    except ImportError:
        return None
    try:
        script = (
            Path(get_package_prefix("interbotix_xs_sdk")) / "lib/interbotix_xs_sdk/xs_sdk_sim.py"
        )
    except PackageNotFoundError:
        return None
    return script if script.is_file() else None


_XS_SDK_SIM = _find_xs_sdk_sim() if os.environ.get("ROS_DISTRO") else None

pytestmark = pytest.mark.skipif(
    _XS_SDK_SIM is None
    or importlib.util.find_spec("interbotix_xs_msgs") is None
    or importlib.util.find_spec("openral_msgs") is None,
    reason="needs ROS 2, interbotix_xs_msgs, openral_msgs and xs_sdk_sim.py "
    "(installed interbotix_xs_sdk or OPENRAL_XS_SDK_SIM).",
)

# Interbotix/interbotix_ros_manipulators (jazzy) interbotix_xsarm_control/config/
# aloha_vx300s.yaml: the fields xs_sdk_sim reads (the motor register table is the
# real driver's; the sim needs only the IDs).
_MOTOR_CONFIG = {
    "joint_order": [*_ARM, "gripper"],
    "sleep_positions": [0, -2.05, 1.7, 0, -2.0, 0, 0],
    "joint_state_publisher": {
        "update_rate": 100,
        "publish_states": True,
        "topic_name": "joint_states",
    },
    "groups": {"arm": list(_ARM)},
    "grippers": {
        "gripper": {
            "horn_radius": 0.0275,
            "arm_length": 0.035,
            "left_finger": "left_finger",
            "right_finger": "right_finger",
        }
    },
    "motors": {name: {"ID": i + 1} for i, name in enumerate([*_ARM, "gripper"])},
}

# Interbotix/aloha config/follower_modes_{left,right}.yaml (the stock bring-up).
_MODE_CONFIG = {
    "groups": {
        "arm": {
            "operating_mode": "position",
            "profile_type": "velocity",
            "profile_velocity": 0,
            "profile_acceleration": 0,
            "torque_enable": True,
        },
    },
    "singles": {
        "gripper": {
            "operating_mode": "linear_position",
            "profile_type": "velocity",
            "profile_velocity": 0,
            "profile_acceleration": 0,
            "torque_enable": True,
        },
    },
}


def _urdf() -> str:
    """Joint limits for ``get_robot_info`` (the sim refuses an empty description).

    The HAL reads only the mode from that service, so the limits are not under test.
    """
    joints = "".join(
        f'<link name="{n}_l"/><joint name="{n}" type="revolute"><parent link="base"/>'
        f'<child link="{n}_l"/><limit lower="-3.14" upper="3.14" velocity="3.14" effort="10"/>'
        "</joint>"
        for n in (*_ARM, "left_finger", "right_finger")
    )
    return f'<robot name="vx300s"><link name="base"/>{joints}</robot>'


@pytest.fixture
def xs_sim(tmp_path: Path) -> Iterator[dict[str, subprocess.Popen[bytes]]]:
    """Two ``xs_sdk_sim`` followers in namespaces unique to this run."""
    import yaml

    motor = tmp_path / "aloha_vx300s.yaml"
    modes = tmp_path / "follower_modes.yaml"
    motor.write_text(yaml.safe_dump(_MOTOR_CONFIG))
    modes.write_text(yaml.safe_dump(_MODE_CONFIG))
    tag = f"xs{os.getpid()}"
    procs: dict[str, subprocess.Popen[bytes]] = {}
    logs: list[Any] = []  # reason: binary file handles
    try:
        for side in ("left", "right"):
            ns = f"{tag}_follower_{side}"
            log = (tmp_path / f"{side}.log").open("wb")
            logs.append(log)
            procs[ns] = subprocess.Popen(  # reason: our interpreter + a located upstream script
                [
                    sys.executable,
                    str(_XS_SDK_SIM),
                    "--ros-args",
                    "-r",
                    f"__ns:=/{ns}",
                    "-p",
                    f"motor_configs:={motor}",
                    "-p",
                    f"mode_configs:={modes}",
                    "-p",
                    f"robot_description:={_urdf()}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=log,
            )
        yield procs
    finally:
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for log in logs:
            log.close()


def _until(pred: Any, timeout_s: float, what: str) -> None:  # reason: any callable
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def test_aloha_real_mode_drives_xs_sdk_sim(xs_sim: dict[str, subprocess.Popen[bytes]]) -> None:
    import rclpy
    from interbotix_xs_msgs.srv import OperatingModes
    from openral_core import Action, ControlMode
    from openral_core.exceptions import ROSEStopRequested, ROSPerceptionStale
    from openral_hal.lifecycle import _ManifestHALLifecycleNode
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.lifecycle import TransitionCallbackReturn
    from rclpy.parameter import Parameter
    from sensor_msgs.msg import JointState as RosJointState

    left_ns, right_ns = xs_sim
    rclpy.init()
    executor = MultiThreadedExecutor()
    spinner = threading.Thread(target=executor.spin, daemon=True)
    probe = rclpy.create_node("aloha_xs_sim_probe")
    executor.add_node(probe)
    spinner.start()
    sim: dict[str, dict[str, float]] = {}
    for ns in (left_ns, right_ns):
        probe.create_subscription(
            RosJointState,
            f"/{ns}/joint_states",
            lambda m, ns=ns: sim.__setitem__(ns, dict(zip(m.name, m.position, strict=True))),
            10,
        )

    nodes: list[Any] = [probe]  # reason: rclpy node types

    def node(tag: str) -> Any:  # reason: rclpy LifecycleNode
        n = _ManifestHALLifecycleNode(
            f"openral_hal_aloha_{tag}",
            parameter_overrides=[
                Parameter("robot_yaml", value=str(REPO_ROOT / "robots/aloha_bimanual/robot.yaml")),
                Parameter("hal_mode", value="real"),
                Parameter(
                    "hal_transport_json", value=json.dumps({"arm_namespaces": [left_ns, right_ns]})
                ),
            ],
        )
        executor.add_node(n)
        nodes.append(n)
        return n

    def gripper_mode(mode: str) -> None:
        for ns in (left_ns, right_ns):
            client = probe.create_client(OperatingModes, f"/{ns}/set_operating_modes")
            assert client.wait_for_service(timeout_sec=10.0), f"{ns} xs_sdk_sim never came up"
            client.call(
                OperatingModes.Request(
                    cmd_type="single", name="gripper", mode=mode, profile_type="velocity"
                ),
                timeout_sec=5.0,
            )

    try:
        _until(lambda: len(sim) == 2, 15.0, "both xs_sdk_sim joint_states")

        # 1. Stock bring-up: linear_position gripper -> the configure fails.
        stock = node("stock")
        assert stock.trigger_configure() != TransitionCallbackReturn.SUCCESS
        executor.remove_node(stock)

        # 2. setup_follower_bot's switch -> the configure succeeds.
        gripper_mode("current_based_position")
        live = node("live")
        assert live.trigger_configure() == TransitionCallbackReturn.SUCCESS
        hal = live._hal
        names = hal.joint_names()
        idx = {n: i for i, n in enumerate(names)}

        def fresh() -> bool:
            try:
                hal.read_state()
            except ROSPerceptionStale:
                return False
            return True

        _until(fresh, 5.0, "a fresh merged state")

        # 3. First step only; both arms; grippers 0 / 1 onto gripper_cmd_range.
        targets = {
            "left": [0.1, -1.9, 1.5, 0.05, -1.8, 0.2],
            "right": [-0.1, -1.8, 1.4, -0.05, -1.7, -0.2],
        }
        step = [0.0] * len(names)
        for side, tgt in targets.items():
            for joint, value in zip(_ARM, tgt, strict=True):
                step[idx[f"{side}_{joint}"]] = value
        step[idx["left_gripper"]], step[idx["right_gripper"]] = 0.0, 1.0
        hal.send_action(
            Action(
                control_mode=ControlMode.JOINT_POSITION,
                horizon=2,
                joint_targets=[step, [9.0] * len(names)],
                stamp_ns=time.time_ns(),
            )
        )
        closed, opened = hal.gripper_cmd_range

        def reached() -> bool:
            return (
                all(
                    sim[ns][j] == pytest.approx(v, abs=1e-6)
                    for ns, side in ((left_ns, "left"), (right_ns, "right"))
                    for j, v in zip(_ARM, targets[side], strict=True)
                )
                and sim[left_ns]["gripper"] == pytest.approx(closed, abs=1e-6)
                and sim[right_ns]["gripper"] == pytest.approx(opened, abs=1e-6)
            )

        _until(reached, 3.0, "the sim arms at the first-step targets")

        def hal_arms() -> dict[str, list[float]]:
            state = hal.read_state()
            return {side: [state.position[idx[f"{side}_{j}"]] for j in _ARM] for side in targets}

        def hal_reached() -> bool:  # the HAL's own cache, not the probe's
            try:
                got = hal_arms()
            except ROSPerceptionStale:
                return False
            return all(got[s] == pytest.approx(t, abs=1e-6) for s, t in targets.items())

        _until(hal_reached, 3.0, "the HAL read-back at the first-step targets")
        got = hal_arms()
        for side, tgt in targets.items():
            assert got[side] == pytest.approx(tgt, abs=1e-6), f"{side} arm read back out of order"

        # 4. One arm silent -> stale, and the HAL refuses to command.
        xs_sim[right_ns].terminate()
        xs_sim[right_ns].wait(timeout=10)
        _until(lambda: not fresh(), 3.0, "staleness after the right arm stopped")
        with pytest.raises(ROSPerceptionStale):
            hal.send_action(
                Action(
                    control_mode=ControlMode.JOINT_POSITION,
                    horizon=1,
                    joint_targets=[step],
                    stamp_ns=time.time_ns(),
                )
            )

        # 5. E-stop: left torque cut, right reported unacknowledged.
        with pytest.raises(ROSEStopRequested):
            hal.estop()
        report = hal.last_stop_report
        assert report is not None and not report.stopped
        assert report.controller_states == {left_ns: "torque_off", right_ns: "torque_unknown"}
    finally:
        executor.shutdown()
        for n in nodes:
            release = getattr(n, "_release_interbotix_transport", None)
            if callable(release):
                release()  # the live node's transport: helper node + endpoints
            n.destroy_node()
        rclpy.shutdown()

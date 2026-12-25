"""No parameter of the skill runner or the reasoner changes once the node was configured.

Both read their gates (``hal_mode``, ``base_motion_refusal``, ...) at every configure, so a
peer that could set one and then send cleanup + configure would switch it off. Driven
through each node's own parameter and lifecycle services, as a peer reaches them.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    not os.getenv("OPENRAL_TEST_ROS_LIVE"),
    reason="live rclpy node construction — set OPENRAL_TEST_ROS_LIVE=1 and source "
    "install/setup.bash first.",
)

_ROBOT_YAML = Path(__file__).resolve().parents[2] / "robots" / "openamrobot_v2" / "robot.yaml"
_REFUSED = "the kernel would not see its twist"
_CONFIGURE, _CLEANUP, _ACTIVATE, _DEACTIVATE = 1, 2, 3, 4


def _runner() -> Any:
    from openral_core import RobotDescription
    from openral_rskill_ros.rskill_runner_node import RskillRunnerNode
    from openral_world_state import WorldStateAggregator

    description = RobotDescription.from_yaml(str(_ROBOT_YAML))
    return RskillRunnerNode(
        robot_description=description, aggregator=WorldStateAggregator(description)
    )


def _reasoner() -> Any:
    from openral_reasoner_ros import ReasonerNode

    from tests.integration.fakes.fake_llm import FakeToolUseClient

    return ReasonerNode(tick_hz=2.0, client=FakeToolUseClient(responses=[]))


class _Peer:
    """Another node on the graph, using only the target's services."""

    def __init__(self, target: Any) -> None:
        import rclpy
        from lifecycle_msgs.srv import ChangeState
        from rcl_interfaces.srv import SetParameters, SetParametersAtomically
        from rclpy.executors import MultiThreadedExecutor

        self.target = target
        self._node = rclpy.create_node("parameter_peer")
        name = f"/{target.get_name()}"
        self._set = self._node.create_client(SetParameters, f"{name}/set_parameters")
        self._atomic = self._node.create_client(
            SetParametersAtomically, f"{name}/set_parameters_atomically"
        )
        self._change = self._node.create_client(ChangeState, f"{name}/change_state")
        self._executor = MultiThreadedExecutor(num_threads=4)
        self._executor.add_node(target)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()
        assert all(c.wait_for_service(10.0) for c in (self._set, self._atomic, self._change))

    def sets(self, name: str, value: object, *, atomically: bool = False) -> bool:
        from rclpy.parameter import Parameter

        client = self._atomic if atomically else self._set
        request = client.srv_type.Request(
            parameters=[Parameter(name, value=value).to_parameter_msg()]
        )
        answer = client.call(request, timeout_sec=10.0)
        assert answer is not None, f"set {name} never answered"
        return bool(answer.result.successful if atomically else answer.results[0].successful)

    def changes(self, *transitions: int) -> list[bool]:
        done = []
        for transition in transitions:
            request = self._change.srv_type.Request()
            request.transition.id = transition
            answer = self._change.call(request, timeout_sec=30.0)
            assert answer is not None, f"transition {transition} never answered"
            done.append(bool(answer.success))
        return done

    def close(self) -> None:
        self._executor.shutdown()
        self._thread.join(timeout=10.0)
        self.target.destroy_node()
        self._node.destroy_node()


@pytest.fixture(params=[_runner, _reasoner], ids=["runner", "reasoner"])
def peer(request: pytest.FixtureRequest) -> Iterator[_Peer]:
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs.msg")
    build: Callable[[], Any] = request.param
    params = {
        "robot_yaml": _ROBOT_YAML,
        "grasp_target_voxel_m": 0.05,
        "joint_state_staleness_limit_s": 0.5,
        "hal_mode": "real",
    }
    rclpy.init(args=["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))])
    try:
        rig = _Peer(build())
        try:
            yield rig
        finally:
            rig.close()
    finally:
        rclpy.shutdown()


def test_a_reconfigure_cannot_switch_a_gate_off(peer: _Peer) -> None:
    assert peer.sets("base_motion_refusal", _REFUSED), "settable before the first configure"
    assert peer.changes(_CONFIGURE, _ACTIVATE) == [True, True]

    def _try_to_open() -> list[bool]:
        return [
            peer.sets("base_motion_refusal", ""),
            peer.sets("hal_mode", "sim"),
            peer.sets("hal_mode", "sim", atomically=True),
        ]

    assert _try_to_open() == [False] * 3
    assert peer.changes(_DEACTIVATE, _CLEANUP) == [True, True]
    assert _try_to_open() == [False] * 3
    assert peer.changes(_CONFIGURE, _ACTIVATE) == [True, True]
    assert peer.target._base_motion_refusal == _REFUSED
    assert getattr(peer.target, "_needs_kernel", True), "the runner's live-kernel gate"


def test_every_parameter_is_fixed(peer: _Peer) -> None:
    """Most of them bound a motion or a wait, so there is no list to keep up to date."""
    assert peer.changes(_CONFIGURE) == [True]
    names = [n for n in peer.target._parameters if peer.target.get_parameter(n).value is not None]
    assert {"hal_mode", "base_motion_refusal", "use_sim_time"} <= set(names)
    changed = [n for n in names if peer.sets(n, peer.target.get_parameter(n).value)]
    assert changed == []


def test_a_failed_configure_fixes_them_too(peer: _Peer) -> None:
    """The kernel's rule: relaunch with new values."""
    runner = hasattr(peer.target, "_needs_kernel")
    assert peer.sets(
        *(("joint_state_staleness_limit_s", 0.0) if runner else ("nav_goals_json", "not JSON"))
    )
    assert peer.changes(_CONFIGURE) == [False]
    assert not peer.sets("hal_mode", "sim")

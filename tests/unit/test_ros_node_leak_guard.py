# SPDX-License-Identifier: Apache-2.0
"""A ROS node that a test file leaves behind does not reach the next file in the process.

``rclpy.shutdown()`` alone leaves its DDS participant alive. One such reader of
``/openral/failure/safety`` made the tests of a later file fail in ``docker-build``, where 18
files share a process. The guard lives in the root ``conftest.py`` and runs after every file.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pytest

if TYPE_CHECKING:
    from rclpy.node import Node

rclpy = pytest.importorskip("rclpy")


class _Leave(Protocol):
    def __call__(self, name: str, *, shut_down: bool, lifecycle: bool = False) -> Node: ...


@pytest.fixture
def release(request: pytest.FixtureRequest) -> Callable[[], list[str]]:
    """The guard. ``import conftest`` can find another package's conftest in a shared process."""
    root = request.config.pluginmanager.get_plugin(str(Path(__file__).parents[2] / "conftest.py"))
    assert root is not None
    return root._release_ros_nodes  # type: ignore[no-any-return]  # reason: a plugin is Any


@pytest.fixture
def leave() -> Iterator[_Leave]:
    """Make a node that a timer callback of its own keeps alive, as most test helpers are."""
    from rclpy.lifecycle import LifecycleNode

    contexts = []

    def _leave(name: str, *, shut_down: bool, lifecycle: bool = False) -> Node:
        context = rclpy.context.Context()
        rclpy.init(context=context)
        contexts.append(context)
        kind = LifecycleNode if lifecycle else rclpy.node.Node
        node = kind(name, context=context)
        node.create_timer(60.0, node.get_name)
        if shut_down:
            rclpy.shutdown(context=context)
        return node

    yield _leave
    for context in contexts:
        context.try_shutdown()


def test_a_node_that_was_only_shut_down_is_destroyed(
    leave: _Leave, release: Callable[[], list[str]]
) -> None:
    from rclpy.exceptions import InvalidHandle

    node = leave("left_shut_down", shut_down=True)
    assert node.get_name() == "left_shut_down"  # the premise: shutting down destroys nothing
    assert release() == []
    with pytest.raises(InvalidHandle):
        node.get_name()


def test_a_node_that_still_runs_is_named(leave: _Leave, release: Callable[[], list[str]]) -> None:
    leave("left_running", shut_down=False)
    assert release() == ["/left_running"]
    assert release() == []


@pytest.mark.parametrize("by", ["the guard", "its own test"])
def test_a_destroyed_lifecycle_node_leaves_the_graph(
    leave: _Leave, release: Callable[[], list[str]], by: str
) -> None:
    """``destroy_node()`` leaves it there with its services, on both RMWs, while anything refers to
    it: its state machine holds the ROS node."""
    from rclpy.exceptions import InvalidHandle

    node = leave("left_lifecycle", shut_down=False, lifecycle=True)
    if by == "its own test":
        node.destroy_node()
    assert node._state_machine.current_state[1] == "unconfigured"  # the premise: it still lives
    assert release() == ([] if by == "its own test" else ["/left_lifecycle"])
    with pytest.raises(InvalidHandle), node._state_machine:  # reading its state would crash
        pass


def test_a_kept_action_client_does_not_keep_its_node_on_the_graph(
    leave: _Leave, release: Callable[[], list[str]]
) -> None:
    """``ros_action_rskill`` keeps its last one on purpose: every test process that ran such a
    skill held a DDS participant until it ended (#381)."""
    from rclpy.action import ActionClient

    actions = pytest.importorskip("openral_msgs.action")
    node = leave("left_with_a_client", shut_down=False)
    kept = ActionClient(node, actions.ExecuteRskill, "left")
    node.destroy_node()
    rclpy.shutdown(context=node.context)
    assert _seen_within("left_with_a_client", leave("looks_before", shut_down=False), 10.0)
    assert release() == ["/looks_before"]
    assert not _seen_within("left_with_a_client", leave("looks_after", shut_down=False), 3.0)
    assert release() == ["/looks_after"]
    with pytest.raises(ValueError):  # what ros_action_rskill suppresses at the next skill
        kept.destroy()


def _seen_within(name: str, witness: Node, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if name in witness.get_node_names():
            return True
        time.sleep(0.05)
    return False

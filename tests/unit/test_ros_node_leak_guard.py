# SPDX-License-Identifier: Apache-2.0
"""A ROS node that a test file leaves behind does not reach the next file in the process.

``rclpy.shutdown()`` alone leaves its DDS participant alive. One such reader of
``/openral/failure/safety`` made the tests of a later file fail in ``docker-build``, where 18
files share a process. The guard lives in the root ``conftest.py`` and runs after every file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pytest

if TYPE_CHECKING:
    from rclpy.node import Node

rclpy = pytest.importorskip("rclpy")


class _Leave(Protocol):
    def __call__(self, name: str, *, shut_down: bool) -> Node: ...


@pytest.fixture
def release(request: pytest.FixtureRequest) -> Callable[[], list[str]]:
    """The guard. ``import conftest`` can find another package's conftest in a shared process."""
    root = request.config.pluginmanager.get_plugin(str(Path(__file__).parents[2] / "conftest.py"))
    assert root is not None
    return root._release_ros_nodes  # type: ignore[no-any-return]  # reason: a plugin is Any


@pytest.fixture
def leave() -> Iterator[_Leave]:
    """Make a node that a timer callback of its own keeps alive, as most test helpers are."""
    contexts = []

    def _leave(name: str, *, shut_down: bool) -> Node:
        context = rclpy.context.Context()
        rclpy.init(context=context)
        contexts.append(context)
        node = rclpy.create_node(name, context=context)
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

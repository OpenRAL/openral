# SPDX-License-Identifier: Apache-2.0
"""A ROS node that a test file leaves behind does not reach the next file in the process.

``rclpy.shutdown()`` alone leaves its DDS participant alive. One such reader of
``/openral/failure/safety`` made the tests of a later file fail in ``docker-build``, where 18
files share a process. The guard lives in the root ``conftest.py`` and runs after every file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

import conftest  # the repo-root conftest; pytest has already imported it

rclpy = pytest.importorskip("rclpy")


@pytest.fixture
def leave() -> Iterator[Callable[..., Any]]:
    """Make a node that a timer callback of its own keeps alive, as most test helpers are."""
    contexts = []

    def _leave(name: str, *, shut_down: bool) -> Any:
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


def test_a_node_that_was_only_shut_down_is_destroyed(leave: Callable[..., Any]) -> None:
    from rclpy.exceptions import InvalidHandle

    node = leave("left_shut_down", shut_down=True)
    assert node.get_name() == "left_shut_down"  # the premise: shutting down destroys nothing
    assert conftest._release_ros_nodes() == []
    with pytest.raises(InvalidHandle):
        node.get_name()


def test_a_node_that_still_runs_is_named(leave: Callable[..., Any]) -> None:
    leave("left_running", shut_down=False)
    assert conftest._release_ros_nodes() == ["/left_running"]
    assert conftest._release_ros_nodes() == []

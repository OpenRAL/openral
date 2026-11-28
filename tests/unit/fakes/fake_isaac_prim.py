"""An Isaac scene-object prim for the manifest scene's grading tests, without Kit.

CLAUDE.md §1.11 boundary double: the Isaac Sim (Kit) process is the boundary. The
grading code reads exactly two things from a scene object's prim, ``prim_path`` and
``get_world_pose()`` (``isaacsim.core.prims.SingleRigidPrim``), and this double
serves those two from a pose the test sets.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class FakeIsaacPrim:
    """A scene object at a settable world pose (``(position, quat_wxyz)``)."""

    def __init__(self, name: str, position: Any = (5.0, 5.0, 0.0)) -> None:
        self.prim_path = f"/World/objects/{name}"
        self.pose: tuple[Any, Any] = (np.asarray(position), np.array([1.0, 0.0, 0.0, 0.0]))

    def get_world_pose(self) -> tuple[Any, Any]:
        return self.pose

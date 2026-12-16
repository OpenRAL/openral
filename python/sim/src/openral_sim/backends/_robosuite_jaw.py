"""The jaw target robosuite's ``PandaGripper`` holds, read from the gripper itself (#864).

robosuite's ``PandaGripper.format_action`` takes only a command's sign: each step it moves
its ``current_action`` by ``0.2 * sign(command)`` toward ``[-1, +1]`` (``+1`` closed), and
the actuators are driven from that integrated value. A recorded jaw target therefore cannot
be rebuilt from the command stream (an exact 0 holds, one +1 moves a fifth of the way, a
reset re-loads the model); the adapters (RoboCasa, LIBERO) read it here instead.
"""

from __future__ import annotations

from typing import Any

__all__ = ["held_gripper_commands"]


def held_gripper_commands(env: Any) -> list[float] | None:
    """Each robosuite gripper's held command, ``normalized_close_symmetric`` (+1 closed).

    Walks the ``_env`` / ``env`` / ``unwrapped`` wrapper chain to the robosuite env (the one
    carrying ``robots``), then reads each robot's grippers (``robot.gripper``: a dict by arm
    in robosuite 1.5, the gripper itself in 1.4) in order. ``current_action[1]`` is the
    finger command whose ``+1`` closes (``format_action`` adds ``[-1, +1] * 0.2 * sign``);
    before the first ``format_action`` it is ``zeros(dof=1)``, the midpoint command 0.

    Returns:
        One value per gripper, or ``None`` when no robosuite env is reachable or a gripper
        is not a ``PandaGripper`` (another gripper's integrated value is not claimed).
    """
    seen: set[int] = set()
    stack: list[Any] = [env]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        robots = getattr(obj, "robots", None)
        if isinstance(robots, (list, tuple)) and robots:
            held: list[float] = []
            for robot in robots:
                grippers: Any = getattr(robot, "gripper", None)
                members: list[Any] = (
                    list(grippers.values()) if isinstance(grippers, dict) else [grippers]
                )
                for gripper in members:
                    if type(gripper).__name__ != "PandaGripper":
                        return None
                    # zeros(dof=1) until the first format_action: the midpoint command 0
                    held.append(float(gripper.current_action[-1]))
            return held or None
        stack.extend(getattr(obj, child, None) for child in ("_env", "env", "unwrapped"))
    return None

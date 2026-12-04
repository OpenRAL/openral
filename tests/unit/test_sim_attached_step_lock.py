"""The sim HAL runs one simulator transition at a time, whichever thread asks.

master's docker-build segfaulted in MuJoCo's renderer with two threads inside it: the bridge's
idle stepper (a ROS timer) and the action path. The real tabletop_push scene, stepped from
several threads at once, must never have two transitions in flight.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

_REPO = Path(__file__).resolve().parents[2]


def test_concurrent_steps_never_overlap() -> None:
    pytest.importorskip("mujoco")
    from openral_core import RobotDescription
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_hal.sim_bringup import build_sim_env_from_yaml

    desc = RobotDescription.from_yaml(str(_REPO / "robots" / "so101_follower" / "robot.yaml"))
    env, seed = build_sim_env_from_yaml(str(_REPO / "scenes" / "sim" / "tabletop_cube_push.yaml"))
    hal = SimAttachedHAL(env, desc, env_reset_seed=seed)
    hal.connect()
    try:
        inside = 0
        overlaps = 0
        steps = 0
        count = threading.Lock()
        name = "idle_step" if callable(getattr(env, "idle_step", None)) else "step"
        real = getattr(env, name)

        def counted(*args: Any, **kwargs: Any) -> Any:
            nonlocal inside, overlaps, steps
            with count:
                inside += 1
                steps += 1
                overlaps += inside > 1
            try:
                return real(*args, **kwargs)
            finally:
                with count:
                    inside -= 1

        setattr(env, name, counted)
        barrier = threading.Barrier(4)

        def worker() -> None:
            barrier.wait()
            for _ in range(10):
                hal.idle_step()

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=120)
        assert steps > 0, "nothing stepped"
        assert overlaps == 0, f"{overlaps} simulator transitions overlapped another"
    finally:
        hal.disconnect()

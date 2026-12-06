#!/usr/bin/env python
"""The real Isaac sidecar wire, minus Omniverse Kit — a process-boundary double.

Runs the real ``tools/isaac_sidecar.py`` argument parsing and ZMQ ``_serve``
loop, standing in only for the Kit-built scene (which needs an RTX GPU and the
~50 GB Isaac venv). Lets a unit test drive the openral-side factory through a
real subprocess spawn + identity-checked ping handshake, and read back the exact
argv the factory launched the sidecar with (written to the JSON file named by
``OPENRAL_TEST_ISAAC_ARGV_OUT``).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from isaac_sidecar import _parse_args, _serve


class _NoKitScene:
    """Answers the sidecar contract with the robot spec's action width + time base.

    ``step`` takes the real scene's ``frames`` mode and, like it, sends no frame keys
    on a ``"none"`` step.

    ``step`` appends every action it receives (NaN kept, as JSON ``null``) to the
    file named by ``OPENRAL_TEST_ISAAC_ACTIONS_OUT`` when set — the exact vector
    Isaac would have applied. ``sim_dt_per_tick_s`` is what the real scene
    reports after ``resolve_time_base``: one control period of the spec's
    ``action.control_freq_hz`` (``None`` when the spec carries none).
    """

    def __init__(self, action_dim: int, sim_dt_per_tick_s: float | None) -> None:
        self.action_dim = action_dim
        self.sim_dt_per_tick_s = sim_dt_per_tick_s
        # The sidecar's reset reply reads the observed cadence; the fake observes the same.
        self._observed_sim_dt_per_tick_s = sim_dt_per_tick_s
        # Like the real scene, the sim clock advances one tick per step (30 Hz when the
        # spec carries no rate) and restarts at reset.
        self._tick_ns = int((sim_dt_per_tick_s or 1.0 / 30.0) * 1e9)
        self._sim_time_ns = 0
        self.holds = 0
        self.gravity_switches: list[bool] = []

    def _obs(self) -> dict[str, Any]:
        return {"images": {}, "state": np.zeros(0, dtype=np.float32), "task": ""}

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        del seed
        self._sim_time_ns = 0
        return self._obs()

    def step(self, action: npt.NDArray[np.float64], frames: str = "render") -> dict[str, Any]:
        out = os.environ.get("OPENRAL_TEST_ISAAC_ACTIONS_OUT")
        if out:
            row = [None if np.isnan(v) else float(v) for v in np.asarray(action).reshape(-1)]
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        self._sim_time_ns += self._tick_ns
        obs = self._obs()
        if frames == "none":  # as the real scene: no frame keys without a render
            del obs["images"]
        return {
            "observation": obs,
            "renders": int(frames != "none"),
            "reward": 0.0,
            "terminated": False,
            "truncated": False,
            "info": {},
            "sim_time_ns": self._sim_time_ns,
        }

    def sim_time_ns(self) -> int:
        return self._sim_time_ns

    def hold_present_pose(self) -> None:
        """The e-stop hold (``IsaacManifestScene.hold_present_pose``): counted, no robot here."""
        self.holds += 1

    def set_gravity_compensation(self, enabled: bool) -> dict[str, Any]:
        """``IsaacManifestScene.set_gravity_compensation``: recorded, no joints here."""
        self.gravity_switches.append(enabled)
        return {"enabled": enabled, "joints": 0}

    def robot(self, name: str) -> _NoKitScene:
        """The scene's one robot, ``""`` (``IsaacSceneBase.robot``)."""
        if name:
            raise KeyError(f"no robot {name!r} in this scene; robots: ['']")
        return self

    def step_many(
        self, requests: dict[str, tuple[npt.NDArray[np.float64], str]]
    ) -> dict[str, dict[str, Any]]:
        """``IsaacSceneBase.step_many`` for the one robot: one ``step``."""
        return {name: self.step(action, frames) for name, (action, frames) in requests.items()}


def main(argv: list[str]) -> int:
    args = _parse_args(argv)
    Path(os.environ["OPENRAL_TEST_ISAAC_ARGV_OUT"]).write_text(json.dumps(argv))
    spawns = os.environ.get("OPENRAL_TEST_ISAAC_SPAWNS_OUT")
    if spawns:  # one line per boot: tells an adopted sidecar from a fresh one
        with open(spawns, "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
    action_dim = 0
    sim_dt_per_tick_s: float | None = None
    if args.robot_spec:
        with open(args.robot_spec, encoding="utf-8") as fh:
            action = json.load(fh)["action"]
        action_dim = int(action["dim"])
        rate = action.get("control_freq_hz")
        sim_dt_per_tick_s = None if rate is None else 1.0 / float(rate)
    return int(
        _serve(
            _NoKitScene(action_dim, sim_dt_per_tick_s),
            host=args.host,
            port=args.port,
            sim_app=None,
            task=args.task,
            layout=args.layout,
            environment=args.environment_usd or "",
            spawn=list(args.spawn_pose),
            robot=args.robot,
            objects=args.objects_json or "",
            robot_spec_hash=hashlib.sha256(Path(args.robot_spec).read_bytes()).hexdigest(),
            launch_id=args.launch_id,
        )
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

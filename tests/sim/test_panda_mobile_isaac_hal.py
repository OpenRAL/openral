"""Sim test: SimAttachedHAL drives the Isaac panda_mobile base via BODY_TWIST.

The deploy-sim HAL generalization amendment. ``SimAttachedHAL`` was
MuJoCo-coupled for the mobile base (``base_pose`` read qpos; a BODY_TWIST raised
without MuJoCo handles). This verifies the obs-fallback path on a real
non-MuJoCo backend (Isaac kinematic base), through the SAME ``SimAttachedHAL``
class (no Mujoco/Isaac subclass split):

* ``base_pose`` reads ``obs["base_pose"]`` (x, y, yaw) — what the ``/odom``
  publisher consumes — instead of returning the neutral (0,0,0);
* a BODY_TWIST ``Action`` (what the ``/cmd_vel`` bridge emits from Nav2) is
  packed into the env action's base slots and stepped, moving the base;
* ``read_state`` stays the 11-joint vector with the base joints tracking the
  kinematic pose.

Skip policy: needs pyzmq/msgpack on the openral venv AND a provisioned Isaac
sidecar venv (RTX GPU). CI without those skips (§1.12).
"""

from __future__ import annotations

import importlib.util
from typing import Any

import pytest

from tests.sim.conftest import _repo_root, _sidecar_python_available

_WIRE_MISSING = [m for m in ("zmq", "msgpack") if importlib.util.find_spec(m) is None]

pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(
        bool(_WIRE_MISSING),
        reason="isaac_sim wire needs " + ", ".join(_WIRE_MISSING) + " (just sync --group isaacsim)",
    ),
    pytest.mark.skipif(
        not _sidecar_python_available(),
        reason="Isaac Sim sidecar venv not provisioned (set OPENRAL_ISAAC_SIDECAR_PYTHON)",
    ),
]


@pytest.fixture(scope="module")
def hal():
    import openral_sim.backends  # noqa: F401 — registers the isaac_sim scene factory
    from openral_core import RobotDescription
    from openral_hal.sim_attached import SimAttachedHAL
    from openral_hal.sim_bringup import build_sim_env_from_yaml

    root = _repo_root()
    description = RobotDescription.from_yaml(str(root / "robots" / "panda_mobile" / "robot.yaml"))
    env, seed = build_sim_env_from_yaml(
        str(root / "scenes" / "deploy" / "isaac_panda_mobile_urdf.yaml"),
        robot_id_fallback="panda_mobile",
    )
    hal = SimAttachedHAL(env, description, env_reset_seed=seed)
    hal.connect()
    yield hal, description
    hal.disconnect()


def test_action_dim_is_11(hal: Any) -> None:
    _hal, _desc = hal
    assert _hal._env_action_dim == 11  # 7 arm + 1 gripper + 3 base twist


def test_read_state_is_11_joints(hal: Any) -> None:
    _hal, description = hal
    state = _hal.read_state()
    assert len(state.position) == len(description.joints) == 11
    assert state.name == [j.name for j in description.joints]


def test_base_pose_reads_obs_not_zero_after_twist(hal: Any) -> None:
    from openral_core import Action
    from openral_core.schemas import ControlMode

    _hal, _desc = hal
    # base_pose starts at the origin (obs base_pose = 0,0,0 after reset).
    assert _hal.base_pose == pytest.approx((0.0, 0.0, 0.0), abs=1e-5)

    # Drive the base forward via BODY_TWIST — exactly what the /cmd_vel bridge
    # emits from a Nav2 Twist. vx = +0.5 m/s (base frame), several commands.
    for _ in range(10):
        state = _hal.read_state()
        action = Action(
            control_mode=ControlMode.BODY_TWIST,
            body_twist=[(0.5, 0.0, 0.0, 0.0, 0.0, 0.0)],
            horizon=1,
            stamp_ns=state.stamp_ns,
        )
        _hal.send_action(action)
    # A BODY_TWIST on the Isaac base is a held setpoint (no step of its own): the idle
    # stepper drives it, as the deploy-sim bridge does between /cmd_vel messages.
    # They must stay inside the setpoint's sim-time hold, or the last step applies zero.
    from openral_hal.sim_attached import _BASE_TWIST_HOLD_NS

    t0 = _hal.sim_time_ns()
    for _ in range(5):
        assert _hal.idle_step()
    t1 = _hal.sim_time_ns()
    assert t0 is not None and t1 is not None
    assert t1 - t0 < _BASE_TWIST_HOLD_NS

    # base_pose now reflects the moved kinematic base (obs-fallback path, no
    # MuJoCo) — and base_twist is the scene's measured motion for /odom (#849).
    x = _hal.base_pose[0]
    assert x > 0.05
    assert _hal.base_twist[0] == pytest.approx(0.5)

    # The base joints in /joint_states track the kinematic pose.
    state = _hal.read_state()
    assert state.position[0] == pytest.approx(x, abs=1e-4)  # base_x

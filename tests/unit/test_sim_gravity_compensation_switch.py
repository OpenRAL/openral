"""The rSkill runner's gravity feed-forward switch reaches the twin (aisle, 2026-12-06).

The aisle's Isaac twin compensates arm gravity, so MoveIt's replays arrive; the restock policy
was trained without it, so its manifest's ``gravity_compensation: false`` has the runner
publish ``/openral/sim/gravity_compensation`` off for its goals. The HAL node hands that to
``SimAttachedHAL.set_gravity_compensation``, which forwards it to the backend.
"""

from __future__ import annotations

from typing import Any

from openral_core.exceptions import ROSRuntimeError
from openral_hal.sim_attached import SimAttachedHAL


class _Env:
    def __init__(self, fail: bool = False, error: Exception | None = None) -> None:
        self.calls: list[bool] = []
        self._fail = fail
        self._error = error or ROSRuntimeError("sidecar gone")

    def set_gravity_compensation(self, enabled: bool) -> dict[str, Any]:
        if self._fail:
            raise self._error
        self.calls.append(enabled)
        return {"enabled": enabled, "joints": 14}


def _hal(env: object, events: list[tuple[str, dict[str, object]]]) -> SimAttachedHAL:
    hal = SimAttachedHAL.__new__(SimAttachedHAL)  # the switch only, no env boot
    hal._env = env  # type: ignore[assignment]
    hal._connected = True
    hal._emit_task_success = lambda event, **fields: events.append((event, fields))  # type: ignore[method-assign]
    return hal


def test_the_switch_reaches_the_backend_and_is_logged() -> None:
    env, events = _Env(), list[tuple[str, dict[str, object]]]()
    hal = _hal(env, events)
    hal.set_gravity_compensation(False)
    hal.set_gravity_compensation(True)
    assert env.calls == [False, True]
    assert events == [
        ("sim.gravity_compensation", {"enabled": False, "joints": 14}),
        ("sim.gravity_compensation", {"enabled": True, "joints": 14}),
    ]


def test_a_backend_without_the_switch_or_a_failing_one_never_raises() -> None:
    events: list[tuple[str, dict[str, object]]] = []
    _hal(object(), events).set_gravity_compensation(False)  # MuJoCo twin: nothing to switch
    assert events == []
    _hal(_Env(fail=True), events).set_gravity_compensation(False)
    assert [e for e, _ in events] == ["sim.gravity_compensation_failed"]
    # A reply timeout is the transport's exception, not a ROSError: contained all the same.
    _hal(_Env(fail=True, error=TimeoutError("no reply")), events).set_gravity_compensation(True)
    assert [e for e, _ in events] == ["sim.gravity_compensation_failed"] * 2

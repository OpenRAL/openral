"""``GET /api/mission`` and its event stream: the few facts a program follows a robot by (#659)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Iterator
from pathlib import Path

import pytest
from openral_observability.dashboard import TelemetryStore, create_app
from openral_observability.dashboard import app as app_mod
from openral_observability.dashboard import store as store_mod
from openral_observability.dashboard.app import mission_view
from openral_observability.dashboard.remote_auth import Principal
from starlette.requests import Request
from starlette.types import Message

from tests.unit.fakes.fake_openral_issuer import FakeIssuer
from tests.unit.test_dashboard_remote import _auth, _remote, _store_with_manifest, _verifier


@pytest.fixture
def issuer() -> Iterator[FakeIssuer]:
    with FakeIssuer().serving() as served:
        yield served


def _snapshot(**reasoner: object) -> dict[str, object]:
    return {
        "topics": {
            "reasoner": reasoner,
            "safety": {"estopped": False, "checks": {"big": "x" * 10_000}},
            "safety_status": {"latched": False, "drop_reason_label": "none"},
            "hal_estop": {"hal": {"estopped": False}, "odd": None},
            "perception": {"cameras": {"top": {"jpeg_b64": "x" * 100_000}}},
        },
        "events": ["e"] * 200,
    }


def test_mission_view_is_small_and_carries_the_mission() -> None:
    mission = {
        "goal": "pick the orange",
        "correlation_id": "fleet-7:step-1",
        "max_attempts": 3,
        "splits": {},
        "tasks": [
            {"id": "t1", "text": "pick", "status": "done", "attempts": 1, "failures": 0,
             "verdict": "ok", "steps": [{"big": "x" * 5000}]},
            {"id": "t2", "text": "place", "status": "active", "attempts": 0, "failures": 0},
        ],
    }  # fmt: skip
    view = mission_view(_snapshot(mission=mission, tick_idx=4, tool="emit_prompt", message="?"))
    assert view["mission"] == {
        "goal": "pick the orange",
        "correlation_id": "fleet-7:step-1",
        "finished": False,
        "tasks": [
            {"id": "t1", "text": "pick", "status": "done", "attempts": 1, "failures": 0,
             "verdict": "ok"},
            {"id": "t2", "text": "place", "status": "active", "attempts": 0, "failures": 0,
             "verdict": None},
        ],
    }  # fmt: skip
    assert view["reasoner"]["tool"] == "emit_prompt" and view["reasoner"]["tick_idx"] == 4
    assert (view["awaiting_operator"], view["question"]) == (None, None)  # an older openral
    assert (view["stopped"], view["estopped"], view["latched"]) == (False, False, False)
    assert view["latch_reason"] is None  # a reason only while latched
    assert len(json.dumps(view)) < 1000


@pytest.mark.parametrize(
    ("statuses", "finished"),
    [(["done", "abandoned"], True), (["done", "verifying"], False), ([], False)],
)
def test_mission_view_says_when_the_mission_is_finished(
    statuses: list[str], finished: bool
) -> None:
    tasks = [{"id": f"t{i}", "status": s} for i, s in enumerate(statuses)]
    view = mission_view(_snapshot(mission={"goal": "g", "tasks": tasks}))
    assert view["mission"]["finished"] is finished


@pytest.mark.parametrize(
    ("topics", "expected"),
    [
        ({}, (False, False, False, None)),
        ({"safety": {"estopped": True}}, (True, True, False, None)),
        ({"hal_estop": {"left": {"estopped": True}}}, (True, True, False, None)),
        (
            {"safety_status": {"latched": True, "drop_reason_label": "collision"}},
            (True, False, True, "collision"),
        ),
        ({"safety": None, "safety_status": None, "hal_estop": None, "reasoner": None},
         (False, False, False, None)),
    ],
)  # fmt: skip
def test_mission_view_stop_state(topics: dict[str, object], expected: tuple[object, ...]) -> None:
    view = mission_view({"topics": topics})
    assert (view["stopped"], view["estopped"], view["latched"], view["latch_reason"]) == expected
    assert view["mission"] is None


@pytest.mark.asyncio
async def test_a_viewer_reads_the_mission_remotely(issuer: FakeIssuer, tmp_path: Path) -> None:
    store = _store_with_manifest()
    store.set_estopped(True)
    app = create_app(store, verifier=_verifier(issuer, tmp_path))
    before = time.time()
    async with _remote(app) as client:
        resp = await client.get("/api/mission", headers=_auth(issuer.mint(role="viewer")))
        anonymous = await client.get("/api/mission")
    body = resp.json()
    assert resp.status_code == 200, resp.text
    assert (body["mission"], body["stopped"], body["estopped"]) == (None, True, True)
    assert body["ts_unix"] >= before
    assert len(resp.content) < 1000
    assert anonymous.status_code == 401


async def _subscribed(store: TelemetryStore) -> None:
    """Until the stream under test has subscribed: a publish before that is in its snapshot."""
    for _ in range(500):
        if store._subscribers:  # reason: test sync on the store's own state
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the stream never subscribed")


@pytest.mark.asyncio
async def test_the_mission_stream_sends_only_changes(issuer: FakeIssuer, tmp_path: Path) -> None:
    store = TelemetryStore()
    app = create_app(store, verifier=_verifier(issuer, tmp_path))
    now = int(time.time())
    token = issuer.mint(iat=now, exp=now + 3)

    async def poke() -> None:
        await _subscribed(store)
        store.set_estopped(False)  # a publish that changes nothing in the view
        await asyncio.sleep(0.3)
        store.set_estopped(True)
        await asyncio.sleep(0.3)
        store.set_estopped(True)  # again: no change

    async with _remote(app) as client:
        task = asyncio.create_task(poke())
        resp = await client.get("/api/mission/stream", headers=_auth(token))
        await task
    frames = [json.loads(f[6:]) for f in resp.text.split("\n\n") if f.startswith("data: ")]
    assert [f["stopped"] for f in frames] == [False, True]
    assert all("ts_unix" not in f and "events" not in f for f in frames)


@pytest.mark.asyncio
async def test_a_busy_unchanged_stream_still_sends_keepalives(
    issuer: FakeIssuer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Telemetry that doesn't change the view must not starve the keepalive."""
    monkeypatch.setattr(app_mod, "_SSE_KEEPALIVE_S", 0.3)
    store = TelemetryStore()
    app = create_app(store, verifier=_verifier(issuer, tmp_path))
    now = int(time.time())
    token = issuer.mint(iat=now, exp=now + 3)

    async def busy() -> None:
        await _subscribed(store)
        for _ in range(25):  # unchanged view, a publish every 0.1 s: never a 0.3 s gap
            await asyncio.sleep(0.1)
            store.set_estopped(False)

    async with _remote(app) as client:
        task = asyncio.create_task(busy())
        resp = await client.get("/api/mission/stream", headers=_auth(token))
        await task
    assert resp.text.count(": keepalive") >= 3
    assert resp.text.count("data: ") == 1


@pytest.fixture(autouse=True)
def _short_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_mod, "_KERNEL_HANDLED_S", 0.05)


def _status(store: TelemetryStore, stop_epoch: int) -> None:
    store.set_safety_status(
        latched=False, drop_reason=255, drop_reason_label="drop_none", detail="", rskill_id="",
        trace_id="", stamp_unix=0.0, stop_epoch=stop_epoch,
    )  # fmt: skip


def _kernel_says(store: TelemetryStore, stop_epoch: int) -> None:
    """A live kernel: it repeats its status, also while a stopped simulation's clock stands."""
    _status(store, stop_epoch)
    time.sleep(0.06)
    _status(store, stop_epoch)


def test_the_last_status_of_a_kernel_that_hangs_is_no_count() -> None:
    """The topic is durable, so a dashboard that starts gets it as if it were new."""
    store = TelemetryStore()
    _status(store, 100)
    assert mission_view(store.snapshot())["stop_epoch"] is None
    _status(store, 100)  # right behind: a kernel that was held up, a stop may wait in its queue
    assert mission_view(store.snapshot())["stop_epoch"] is None
    time.sleep(0.06)
    _status(store, 100)
    assert mission_view(store.snapshot())["stop_epoch"] == 100


def test_the_stop_count_is_the_kernels_or_unknown() -> None:
    """A program that lost sight of the robot must not read "not stopped" out of silence."""
    store = TelemetryStore()
    assert mission_view(store.snapshot())["stop_epoch"] is None  # no kernel heard
    _kernel_says(store, 1_765_000_000_000_007)
    snapshot = store.snapshot()
    assert mission_view(snapshot)["stop_epoch"] == 1_765_000_000_000_007
    snapshot["now_unix"] += 4.0  # the kernel fell silent
    assert mission_view(snapshot)["stop_epoch"] is None
    _kernel_says(store, 0)  # a publisher that does not count
    assert mission_view(store.snapshot())["stop_epoch"] is None


@pytest.mark.parametrize("seen", ["pressed here", "heard on /openral/estop"])
def test_an_old_stop_count_is_never_shown_after_a_newer_stop(seen: str) -> None:
    """Released before the kernel's next status: "not stopped, count 100" would hide the stop."""
    store = TelemetryStore()
    _kernel_says(store, 100)
    if seen == "pressed here":
        store.set_estopped(True)
        assert store.clear_estopped_if(store.estop_generation)
    else:
        store.note_stop()
    view = mission_view(store.snapshot())
    assert (view["stopped"], view["stop_epoch"]) == (False, None)


def _count(store: TelemetryStore) -> int | None:
    count: int | None = mission_view(store.snapshot())["stop_epoch"]
    return count


def test_no_count_is_given_until_every_status_from_before_the_stop_is_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DDS does not order the stop and the status: which count has the stop can't be told."""
    monkeypatch.setattr(store_mod, "_STATUS_BEHIND_STOP_S", 0.3)
    store = TelemetryStore()
    _kernel_says(store, 100)
    store.note_stop()  # stop A
    _kernel_says(store, 100)  # sent before the kernel had it
    assert _count(store) is None
    _kernel_says(store, 101)
    store.note_stop()  # stop B, right after
    _kernel_says(store, 101)  # sent before the kernel had B
    assert _count(store) is None
    time.sleep(0.35)
    assert _count(store) is None  # nothing new from the kernel
    _status(store, 101)  # a kernel that was held up: B is still in its queue
    _status(store, 101)
    assert _count(store) is None
    time.sleep(0.06)
    _status(store, 102)
    assert _count(store) == 102


def test_a_count_that_had_the_stop_already_is_given_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dashboard started during a stop: the first status counts it, then the stop is heard."""
    monkeypatch.setattr(store_mod, "_STATUS_BEHIND_STOP_S", 0.3)
    store = TelemetryStore()
    _kernel_says(store, 101)
    store.note_stop()
    _kernel_says(store, 101)
    assert _count(store) is None
    time.sleep(0.35)
    _kernel_says(store, 101)
    assert _count(store) == 101


@pytest.mark.asyncio
async def test_the_mission_stream_follows_the_stop_count_and_a_silent_kernel(
    issuer: FakeIssuer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_mod, "_SSE_KEEPALIVE_S", 0.3)
    monkeypatch.setattr(app_mod, "_KERNEL_STATUS_STALE_S", 1.0)
    store = TelemetryStore()
    app = create_app(store, verifier=_verifier(issuer, tmp_path))
    now = int(time.time())
    token = issuer.mint(iat=now, exp=now + 4)

    async def kernel() -> None:
        await _subscribed(store)
        for count in (100, 100, 101):  # stopped and reset between two statuses
            _kernel_says(store, count)
            await asyncio.sleep(0.2)

    async with _remote(app) as client:
        task = asyncio.create_task(kernel())
        resp = await client.get("/api/mission/stream", headers=_auth(token))
        await task
    frames = [json.loads(f[6:]) for f in resp.text.split("\n\n") if f.startswith("data: ")]
    assert [f["stop_epoch"] for f in frames] == [None, 100, 101, None]


def _opened(store: TelemetryStore) -> AsyncGenerator[bytes, None]:
    """The mission stream itself, so that a test decides when the client reads."""

    async def connected() -> Message:
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    principal = Principal(mode="local", role="operator")
    scope = {"type": "http", "app": create_app(store), "state": {"principal": principal}}
    stream = app_mod._sse_stream(Request(scope, connected), view=mission_view)
    assert isinstance(stream, AsyncGenerator)
    return stream


async def _next_count(stream: AsyncGenerator[bytes, None]) -> int | None:
    count: int | None = json.loads((await anext(stream))[6:])["stop_epoch"]
    return count


@pytest.mark.asyncio
async def test_the_mission_stream_tells_of_a_stop_at_once() -> None:
    store = TelemetryStore()
    _kernel_says(store, 100)
    stream = _opened(store)
    assert await _next_count(stream) == 100
    store.note_stop()
    async with asyncio.timeout(1):
        assert await _next_count(stream) is None
    await stream.aclose()


@pytest.mark.asyncio
async def test_the_mission_stream_drops_the_count_when_the_kernel_falls_silent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At the limit a poll has too, not at the next keepalive (15 s)."""
    monkeypatch.setattr(app_mod, "_KERNEL_STATUS_STALE_S", 0.5)
    store = TelemetryStore()
    _kernel_says(store, 100)
    stream = _opened(store)
    assert await _next_count(stream) == 100
    async with asyncio.timeout(2):
        assert await _next_count(stream) is None
    await stream.aclose()


@pytest.mark.asyncio
async def test_a_slow_reader_is_not_told_an_old_count_as_a_fresh_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_mod, "_KERNEL_STATUS_STALE_S", 0.5)
    store = TelemetryStore()
    stream = _opened(store)
    assert await _next_count(stream) is None
    _kernel_says(store, 100)  # waits in the stream's queue ...
    await asyncio.sleep(0.8)  # ... until the client reads on
    store.set_estopped(True)  # something to tell
    assert await _next_count(stream) is None
    await stream.aclose()

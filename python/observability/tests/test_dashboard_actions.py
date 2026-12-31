"""``POST /api/actions/{id}`` and ``GET /api/manifest`` on the local listener (ADR-0129).

The manifest is a real one — ``robots/so101_follower`` with the in-tree rSkills —
delivered the way the runtime delivers it: an ``openral.robot.manifest`` OTLP log
record posted to ``/v1/logs``. ``ros2`` and ``openral`` are real executables on PATH
that log their argv (CLAUDE.md §1.11 process-boundary doubles), so each test proves
the dashboard spawned the right child. Remote-listener rules (roles, the
remote-control flag, tokens) are in ``tests/unit/test_dashboard_remote.py``.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import stat
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog
from openral_core import (
    DeployRuntime,
    RobotDescription,
    RobotManifest,
    RSkillManifest,
    build_robot_manifest,
)
from openral_core.stop_epoch import KernelStatus
from openral_observability import semconv
from openral_observability.dashboard import TelemetryStore, create_app
from openral_observability.dashboard import app as dashboard_app
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs

_REPO = Path(__file__).resolve().parents[3]
_SKILL = "OpenRAL/rskill-smolvla-so101-eraser_place"


def _manifest() -> RobotManifest:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml"))
    installed = [
        RSkillManifest.from_yaml(str(p)) for p in sorted(_REPO.glob("rskills/*so101*/rskill.yaml"))
    ]
    return build_robot_manifest(
        robot,
        DeployRuntime(enable_reasoner=True),
        installed,
        bridge_on=True,
        write_controls=True,
        remote_control=False,
    )


def _manifest_logs(manifest: RobotManifest) -> bytes:
    record = LogRecord(
        event_name=semconv.EVENT_ROBOT_MANIFEST,
        body=AnyValue(string_value=manifest.model_dump_json(by_alias=True)),
    )
    req = ExportLogsServiceRequest(
        resource_logs=[ResourceLogs(scope_logs=[ScopeLogs(log_records=[record])])]
    )
    return req.SerializeToString()


def _client(
    store: TelemetryStore | None = None, client: tuple[str, int] = ("127.0.0.1", 50000)
) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(store or TelemetryStore()), client=client)
    return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318", timeout=10.0)


async def _drain_background() -> None:
    """Let the post-E-STOP announcement / skill-result drain finish inside this test's loop."""
    from openral_observability.dashboard.app import _BACKGROUND_TASKS

    await asyncio.gather(*_BACKGROUND_TASKS)


async def _with_manifest(client: httpx.AsyncClient) -> None:
    resp = await client.post("/v1/logs", content=_manifest_logs(_manifest()))
    assert resp.status_code == 200, resp.text


_REFUSALS = {
    "reset_cooldown": "cooldown not elapsed (0.2s < 0.5s)",
    "reset_orphaned": "whoever started this kernel is gone and nobody reads its output: "
    "end this deploy and start it again",
    "reset_quoted": 'can\'t write the stop record: "/x\\y"',  # a repr with escapes
}
_ANSWERS = {**_REFUSALS, "reset_nothing": "no estop to reset"}


@pytest.fixture
def ros2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Put a `ros2` on PATH that appends its argv to a log and answers like ROS would.

    ``mode`` picks the answer to ``action send_goal`` / ``service call``: ``accepted``,
    ``rejected``, ``slow`` (no answer for 5 s), ``reset_ok``, ``slow_ok`` (``reset_ok`` after
    1 s), ``reset_nothing`` (accepted, but nothing was stopped), any mode of ``_REFUSALS``
    (refused, with the kernel's reason), ``no_robot`` (``/openral/estop`` has subscribers, but
    neither the kernel nor a HAL among them), ``hal_only`` (a HAL, no kernel) or ``slow_info``
    (``topic info`` takes 4 s). Each call is
    logged before it answers, so a test can wait for one to be pending.
    """

    def install(mode: str) -> Path:
        log = tmp_path / "ros2_calls.jsonl"
        shim = tmp_path / "ros2"
        shim.write_text(
            f"#!{sys.executable}\n"
            "import json, sys, time\n"
            f"open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
            f"mode = {mode!r}\n"
            "if sys.argv[1:3] == ['action', 'send_goal']:\n"
            "    if mode == 'slow':\n"
            "        time.sleep(5)\n"
            "    elif mode == 'rejected':\n"
            "        print('Goal was rejected :(', flush=True); sys.exit(1)\n"
            "    print('Goal accepted with ID: test-123', flush=True)\n"
            "    if mode == 'failed':\n"
            "        print('  success: False', flush=True)\n"
            '        print("  failure_reason: \'gripper missed the eraser, "\n'
            '              "expected success: True\'", flush=True)\n'
            "    else:\n"
            "        print('  success: True', flush=True)\n"
            "elif sys.argv[1:3] == ['node', 'list']:\n"
            "    print('/openral_safety_kernel\\n/openral_hal_so101_follower')\n"
            "elif sys.argv[1:3] == ['topic', 'info']:\n"
            "    if mode == 'slow_info':\n"
            "        time.sleep(4)\n"
            "    subs = ['openral_dashboard_safety_status', 'rosbag2_recorder']\n"
            "    if mode != 'no_robot':\n"
            "        subs.append('openral_hal_so101_follower')\n"
            "    if mode not in ('no_robot', 'hal_only'):\n"
            "        subs.append('openral_safety_kernel')\n"
            "    print('Type: std_msgs/msg/Empty\\n\\nPublisher count: 1\\n')\n"
            "    print('Node name: openral_hal_publisher_only\\nEndpoint type: PUBLISHER\\n')\n"
            "    print(f'Subscription count: {len(subs)}\\n')\n"
            "    for name in subs:\n"
            "        print(f'Node name: {name}\\nEndpoint type: SUBSCRIPTION\\n')\n"
            # Like ros2cli: it publishes at 10 Hz until --times, or until it is stopped.
            "elif sys.argv[1:3] == ['topic', 'pub'] and '--times' in sys.argv:\n"
            "    for i in range(int(sys.argv[sys.argv.index('--times') + 1])):\n"
            "        print(f'publishing #{i + 1}: std_msgs.msg.Empty()\\n', flush=True)\n"
            "        time.sleep(0.1)\n"
            "elif sys.argv[1:3] == ['service', 'call']:\n"
            "    ok = mode in ('reset_ok', 'slow_ok', 'reset_nothing')\n"
            "    if mode == 'slow_ok':\n"
            "        time.sleep(1.0)\n"
            "    if 'openral_msgs/srv/JogSession' in sys.argv:\n"
            "        sid = 'ab' * 16 if ok and sys.argv[3] == '/openral/jog_start' else ''\n"
            # Like ros2cli: the request is echoed first (session_id='' on a start).
            "        req = json.loads(sys.argv[5])['session_id']\n"
            "        print('requester: making request: openral_msgs.srv.'\n"
            "              f\"JogSession_Request(session_id='{req}')\", flush=True)\n"
            "        print('response:', flush=True)\n"
            '        print(f"openral_msgs.srv.JogSession_Response(success={ok}, "\n'
            "              f\"message='', session_id='{sid}')\", flush=True)\n"
            "    else:\n"
            # Like ros2cli: the repr of the response.
            f"        said = {_ANSWERS!r}.get(mode, '')\n"
            "        print('requester: making request: std_srvs.srv.Trigger_Request()\\n')\n"
            "        print('response:\\nstd_srvs.srv.Trigger_Response('\n"
            "              f'success={ok}, message={said!r})', flush=True)\n"
        )
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
        return log

    return install


def _calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


async def _until(pending: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Wait until ``pending()`` holds: a subprocess double signalled it got there."""
    deadline = time.monotonic() + timeout_s
    while not pending():
        assert time.monotonic() < deadline, "the double never got there"
        await asyncio.sleep(0.01)


def _announced(log: Path) -> list[dict[str, str]]:
    return [json.loads(c[-1]) for c in _calls(log) if "/openral/operator_action" in c]


# ── manifest + config ─────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_manifest_is_404_until_the_runtime_sends_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    store = TelemetryStore()
    async with _client(store) as client:
        assert (await client.get("/api/manifest")).status_code == 404
        before = store.snapshot()["manifest_rev"]
        await _with_manifest(client)
        body = (await client.get("/api/manifest")).json()
    assert store.snapshot()["manifest_rev"] == before + 1
    assert body["schema"] == 1
    assert body["robot_id"] == "so101_follower"
    assert {"cam:top", "cam:wrist", "joints", "viz3d"} <= {p["id"] for p in body["panels"]}
    assert f"skill:{_SKILL}" in {a["id"] for a in body["actions"]}
    # The manifest record is cached, not shown as an event-log row.
    assert all(e["kind"] != "openral.robot" for e in store.snapshot()["events"])


@pytest.mark.asyncio
async def test_served_manifest_follows_this_dashboards_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The emitter had write controls on; this dashboard has them off: skills drop out,
    # and `remote` follows this dashboard's remote-control flag (E-STOP always remote).
    monkeypatch.delenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", raising=False)
    monkeypatch.setenv("OPENRAL_DASHBOARD_REMOTE_CONTROL", "1")
    async with _client() as client:
        await _with_manifest(client)
        actions = {a["id"]: a for a in (await client.get("/api/manifest")).json()["actions"]}
    assert set(actions) == {"estop", "estop_reset", "prompt"}
    assert all(a["remote"] for a in actions.values())


@pytest.mark.asyncio
async def test_lan_client_sees_read_only_plus_estop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    store = TelemetryStore()
    async with _client(store) as local:
        await _with_manifest(local)
        local_config = (await local.get("/api/config")).json()
    async with _client(store, client=("10.0.0.7", 50000)) as lan:
        config = (await lan.get("/api/config")).json()
        actions = (await lan.get("/api/manifest")).json()["actions"]
        prompt = await lan.post("/api/actions/prompt", json={"args": {"text": "go"}})
        # A robot computer exporting to a dashboard on the LAN (ADR-0017), once opted in.
        monkeypatch.setenv("OPENRAL_DASHBOARD_LAN_INGEST", "1")
        otlp = await lan.post("/v1/logs", content=_manifest_logs(_manifest()))
    assert (local_config["mode"], local_config["role"]) == ("local", "operator")
    assert local_config["robot_id"] == "so101_follower"
    assert (config["mode"], config["role"]) == ("lan", "viewer")
    assert config["write_controls"] is True
    assert [a["id"] for a in actions] == ["estop"]
    assert prompt.status_code == 403
    assert otlp.status_code == 200


# ── E-STOP ────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("client_addr", [("127.0.0.1", 1), ("10.0.0.7", 1)])
async def test_estop_fires_without_a_manifest_from_loopback_and_lan(
    ros2: Callable[[str], Path], client_addr: tuple[str, int]
) -> None:
    log = ros2("accepted")
    store = TelemetryStore()
    async with _client(store, client=client_addr) as client:
        resp = await client.post("/api/actions/estop")  # no body: a stop never waits on one
        await _drain_background()
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert store.snapshot()["topics"]["safety"]["estopped"] is True
    assert any("/openral/estop" in c for c in _calls(log))


class _FakeStopNode:
    """The dashboard's persistent publisher on a graph with ``subscribers`` on the stop topic.

    ``appears_after`` publishes pass before the subscribers are discovered, ``first`` are matched
    from the start; ``fails`` is an rclpy publish error.
    """

    available = True
    prompts = False
    started_at = 0.0  # long ago

    def __init__(
        self,
        subscribers: list[str],
        *,
        first: list[str] | None = None,
        appears_after: int = 0,
        fails: bool = False,
    ) -> None:
        self.subscribers = subscribers
        self.first = first or []
        self.appears_after = appears_after
        self.fails = fails
        self.published = 0
        self.heard = 0
        self.first_publish_at = 0.0

    def trigger(self) -> bool:
        if self.fails:
            raise RuntimeError("rcl_publish failed")
        self.first_publish_at = self.first_publish_at or time.monotonic()
        self.published += 1
        if self.published > self.appears_after:
            self.heard += 1
        return True

    def stop_receivers(self) -> list[str]:
        from openral_observability.dashboard.estop_publisher import stop_receivers

        later = self.subscribers if self.published >= self.appears_after else []
        return stop_receivers([*self.first, *later])

    def hal_nodes(self) -> list[str]:
        from openral_observability.dashboard.estop_publisher import hal_nodes

        return hal_nodes(self.stop_receivers())

    def operator_action(self, *_: str) -> bool:
        return True


async def _press_estop(
    node: _FakeStopNode, store: TelemetryStore, robot_hal: str | None = None
) -> tuple[httpx.Response, dict[str, Any]]:
    app = create_app(store)
    app.state.robot_hal = robot_hal  # `openral dashboard --robot`
    app.state.estop = node  # the persistent node server.py creates at launch
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        resp = await c.post("/api/actions/estop")
        await _drain_background()
    return resp, store.snapshot()["topics"]["safety"]


@pytest.mark.asyncio
async def test_an_estop_out_of_sight_of_a_secured_robot_says_so_on_the_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The console shows only ``error``: a dashboard started before a robot under SROS2."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "143")
    monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)
    kernel = await asyncio.create_subprocess_exec(
        "sleep",
        "60",
        env={
            **os.environ,
            "ROS_SECURITY_ENABLE": "true",
            "ROS_SECURITY_ENCLAVE_OVERRIDE": "/openral/safety_kernel",
        },
    )
    try:
        node = _FakeStopNode([])
        with structlog.testing.capture_logs() as logs:
            resp, _ = await _press_estop(node, TelemetryStore(), robot_hal="openral_hal_openarm")
    finally:
        kernel.kill()
        await kernel.wait()
    error = resp.json()["error"]
    assert "It runs under SROS2: see the dashboard's log." in error
    assert "openral_safety_kernel, openral_hal_openarm" in error
    assert len(error) <= 200, "the console cuts an error at 200 characters"
    assert "start it again" in logs[-1]["hint"]


def test_a_log_on_a_full_disk_does_not_hide_an_unconfirmed_estop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from openral_observability.dashboard import app

    full = io.TextIOWrapper(io.FileIO("/dev/full", "w"), write_through=True)
    monkeypatch.setattr(app, "_logger", structlog.wrap_logger(structlog.PrintLogger(full)))
    body = json.loads(bytes(app._estop_unconfirmed([], ["openral_safety_kernel"]).body))
    assert "use its hardware E-stop" in body["error"]


def test_every_unconfirmed_estop_is_in_the_log_the_error_points_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Also one sent with ``ros2 topic pub``, which has no rclpy node to log it."""
    from openral_observability.dashboard.app import _estop_unconfirmed

    monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)
    with structlog.testing.capture_logs() as logs:
        body = json.loads(bytes(_estop_unconfirmed([], ["openral_safety_kernel"]).body))
    assert [log["event"] for log in logs] == ["dashboard.estop_unconfirmed"]
    assert "SROS2" in logs[0]["hint"]
    assert "hint" not in body, "it can name keystore paths, and other hosts may press E-STOP"


@pytest.mark.asyncio
async def test_an_estop_nothing_on_the_robot_hears_is_never_reported_as_a_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A dashboard on another ROS domain: its own status node and a recorder subscribe, no robot."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "5")
    store = TelemetryStore()
    before = store.estop_generation
    node = _FakeStopNode(["openral_dashboard_safety_status", "rosbag2_recorder"])
    pressed = time.monotonic()
    resp, safety = await _press_estop(node, store)
    assert node.published > 1, "published at once, and again while waiting"
    assert node.first_publish_at - pressed < 0.5, "the check never delays the first publish"
    assert resp.status_code == 503
    body = resp.json()
    assert body["ok"] is False
    assert "NOT CONFIRMED" in body["error"]
    assert "ROS_DOMAIN_ID=5" in body["error"]
    assert "hardware E-stop" in body["error"]
    assert len(body["error"]) <= 200, "the console cuts an error at 200 characters"
    assert safety["estopped"] is False
    assert store.estop_generation > before, "a release awaited across the press is still refused"


@pytest.mark.asyncio
async def test_an_estop_is_sent_until_the_kernel_is_among_its_receivers() -> None:
    """The HAL is matched from the start, the kernel later: the HAL alone never ends it."""
    node = _FakeStopNode(["openral_safety_kernel"], first=["openral_hal_openarm"], appears_after=3)
    resp, safety = await _press_estop(node, TelemetryStore())
    assert resp.status_code == 200, resp.text
    assert resp.json()["receivers"] == ["openral_hal_openarm", "openral_safety_kernel"]
    assert node.heard >= 1, "published after the kernel appeared, not only before"
    assert safety["estopped"] is True


@pytest.mark.asyncio
async def test_an_estop_pressed_as_the_dashboard_starts_is_sent_until_discovery_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fast DDS shows a new node the kernel after up to 3.2 s: a stop sent for less is lost.

    The operator is told "not confirmed" no later than before; the stop goes on after that.
    """
    monkeypatch.setattr(dashboard_app, "_ESTOP_CONFIRM_S", 0.2)
    node = _FakeStopNode(["openral_safety_kernel"], appears_after=8)
    resp, _ = await _press_estop(node, TelemetryStore())
    assert (resp.status_code, node.heard) == (503, 0), "an old node knows its graph"

    node = _FakeStopNode(["openral_safety_kernel"], appears_after=8)
    node.started_at = time.monotonic()
    app = create_app(TelemetryStore())
    app.state.robot_hal, app.state.estop = None, node
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        resp = await c.post("/api/actions/estop")
        assert (resp.status_code, node.heard) == (503, 0), "the warning does not wait"
        await _drain_background()
    assert node.heard >= 1, "the kernel heard the stop once it was discovered"
    assert node.published < 20, "and it ended there: a later reset must hold"


@pytest.mark.asyncio
async def test_a_stop_the_kernel_has_is_not_sent_on_for_a_missing_hal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A HAL that waits for the first reset is not subscribed yet: that reset must hold."""
    monkeypatch.setattr(dashboard_app, "_ESTOP_CONFIRM_S", 0.2)
    store = TelemetryStore()
    node = _KernelStopNode(store, ["openral_safety_kernel"])
    node.started_at = time.monotonic()
    resp, _ = await _press_estop(node, store, "openral_hal_openarm")
    assert resp.status_code == 503, resp.text
    assert node.published < 10


@pytest.mark.asyncio
async def test_the_shell_outs_warning_does_not_wait_for_a_slow_look(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dashboard_app, "_ESTOP_SHELL_CONFIRM_S", 1.0)
    ros2("slow_info")
    pressed = time.monotonic()
    resp, _ = await _press_estop(_FakeStopNode([], fails=True), TelemetryStore())
    assert resp.status_code == 503, resp.text
    assert time.monotonic() - pressed < 2.5, "the look takes 4 s here"


@pytest.mark.asyncio
async def test_a_reset_ends_the_repeats_of_a_stop_whose_latch_was_not_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel counted the stop, and a person released it before its status was read."""
    monkeypatch.setattr(dashboard_app, "_ESTOP_CONFIRM_S", 0.0)
    store = TelemetryStore()
    node = _KernelStopNode(store, [], deaf=True, every=1000)
    node.started_at = time.monotonic()
    app = create_app(store)
    app.state.robot_hal, app.state.estop = None, node
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        resp = await c.post("/api/actions/estop")
        assert resp.status_code == 503, resp.text
        answered = node.published
        while node.published < answered + 3:
            assert time.monotonic() < node.started_at + 5.0, "the stop goes on after the answer"
            await asyncio.sleep(0.02)
        node.epoch += 1  # counted, and released by a person
        node._report()
        await _drain_background()
    assert node.published <= answered + 4, "8 s of repeats would undo the reset"


def test_a_kernel_that_restarts_between_two_looks_does_not_end_a_stop() -> None:
    """Its count starts at its own clock: higher than before, without having this stop."""
    before = KernelStatus(1, False, 100)
    restarted = KernelStatus(2, False, 2_000_100)

    looks = iter([before, before, *[restarted] * 9])

    class Store(TelemetryStore):
        @property
        def kernel_status(self) -> KernelStatus:
            return next(looks)

    store = Store()
    store.safety_status_feed = True
    ack = dashboard_app._EstopAck(store)
    assert not any(ack.over() for _ in range(4))


@pytest.mark.asyncio
async def test_the_shell_out_answers_as_soon_as_the_kernel_acknowledges(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    ros2("slow_info")
    store = TelemetryStore()
    node = _KernelStopNode(store, [])
    node.fails = True
    pressed = time.monotonic()

    def acknowledged() -> None:
        node.epoch += 1
        node._report()

    asyncio.get_running_loop().call_later(0.5, acknowledged)
    node.latched = True
    resp, _ = await _press_estop(node, store)
    assert resp.status_code == 200, resp.text
    assert time.monotonic() - pressed < 2.5, "not after the look, which takes 4 s here"


@pytest.mark.asyncio
async def test_the_shell_out_also_looks_for_longer_than_one_announcement_period(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast DDS announces a program every 3 s: only shorter looks can all miss the kernel."""
    monkeypatch.setattr(dashboard_app, "_ESTOP_SHELL_CONFIRM_S", 6.5)
    log = ros2("no_robot")
    resp, _ = await _press_estop(_FakeStopNode([], fails=True), TelemetryStore())
    assert resp.status_code == 503, resp.text
    looks = [c[c.index("--spin-time") + 1] for c in _calls(log) if c[:2] == ["topic", "info"]]
    assert looks[:2] == ["2", "5"]


@pytest.mark.asyncio
async def test_an_estop_only_the_hal_received_is_not_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HAL latches above the kernel's count: the kernel never stopped, so no 200."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "43")
    node = _FakeStopNode(["openral_hal_makermods_metal"])
    pressed = time.monotonic()
    resp, safety = await _press_estop(node, TelemetryStore())
    assert node.first_publish_at - pressed < 0.5, "the check never delays the first publish"
    assert node.published > 3, "published on while the kernel is missing"
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["receivers"] == ["openral_hal_makermods_metal"]
    assert body["missing"] == ["openral_safety_kernel"]
    assert "Not on ROS_DOMAIN_ID=43: openral_safety_kernel" in body["error"]
    assert "Received by: openral_hal_makermods_metal" in body["error"]
    assert len(body["error"]) <= 200, "the console cuts an error at 200 characters"
    assert safety["estopped"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "status"), [("accepted", 200), ("hal_only", 503), ("no_robot", 503)]
)
async def test_an_estop_publisher_that_raises_falls_back_to_the_shell_out(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, mode: str, status: int
) -> None:
    monkeypatch.setattr(dashboard_app, "_ESTOP_SHELL_CONFIRM_S", 1.0, raising=False)
    log = ros2(mode)
    resp, safety = await _press_estop(_FakeStopNode([], fails=True), TelemetryStore())
    assert any(c[:2] == ["topic", "pub"] and "/openral/estop" in c for c in _calls(log))
    assert resp.status_code == status, resp.text
    assert safety["estopped"] is (status == 200)


# ── the kernel's own status acknowledges the stop ─────────────────────────────


class _KernelStopNode(_FakeStopNode):
    """A graph whose kernel publishes ``/openral/safety_status`` as the C++ one does.

    It counts every stop; a stop that latches it is reported at once, a repeated one only by
    the periodic status (``every`` publishes here). ``deaf``: subscribed, but never latches.
    """

    def __init__(
        self,
        store: TelemetryStore,
        subscribers: list[str],
        *,
        latched: bool = False,
        reported: bool = True,
        deaf: bool = False,
        every: int = 4,
    ) -> None:
        super().__init__(subscribers)
        self.store, self.latched, self.deaf, self.every = store, latched, deaf, every
        self.epoch = 100
        self.reports: list[int] = []
        store.safety_status_feed = True  # what a live SafetyStatusSubscriber sets
        if reported:
            self._report()

    def _report(self) -> None:
        self.reports.append(self.epoch)
        self.store.set_safety_status(
            latched=self.latched,
            drop_reason=106 if self.latched else 255,
            drop_reason_label="external_estop" if self.latched else "none",
            detail="",
            rskill_id="",
            trace_id="",
            stamp_unix=time.time(),
            stop_epoch=self.epoch,
        )

    def trigger(self) -> bool:
        super().trigger()
        if self.published % self.every == 0:
            self._report()
        if not self.deaf:
            self.epoch += 1
            if not self.latched:
                self.latched = True
                self._report()
        return True


@pytest.mark.asyncio
async def test_an_estop_is_acknowledged_by_the_kernels_own_latch() -> None:
    store = TelemetryStore()
    node = _KernelStopNode(store, ["openral_safety_kernel", "openral_hal_openarm"])
    resp, safety = await _press_estop(node, store)
    assert resp.status_code == 200, resp.text
    assert resp.json()["acknowledged"] is True
    assert node.published == 1, "nothing left to repeat once the kernel latched"
    assert safety["estopped"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("latched", [False, True])
async def test_a_subscribed_kernel_that_reports_no_new_stop_does_not_confirm_one(
    latched: bool,
) -> None:
    """Its status keeps coming, but its stop count never moves: latched before is not enough."""
    store = TelemetryStore()
    node = _KernelStopNode(
        store, ["openral_safety_kernel", "openral_hal_openarm"], latched=latched, deaf=True
    )
    resp, _ = await _press_estop(node, store)
    assert len(node.reports) > 1
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["acknowledged"] is False
    assert body["missing"] == []
    assert "openral_safety_kernel is on ROS_DOMAIN_ID" in body["error"]
    assert "did not report the stop" in body["error"]
    assert len(body["error"]) <= 200, "the console cuts an error at 200 characters"


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False])
async def test_a_kernel_latched_before_the_press_acknowledges_with_its_stop_count(
    reported: bool,
) -> None:
    """``reported`` False: its first status only comes after the press, and may be older."""
    store = TelemetryStore()
    node = _KernelStopNode(store, ["openral_safety_kernel"], latched=True, reported=reported)
    resp, _ = await _press_estop(node, store)
    assert resp.status_code == 200, resp.text
    assert resp.json()["acknowledged"] is True
    assert len(node.reports) == 2 if reported else len(node.reports) >= 2


@pytest.mark.asyncio
async def test_an_acknowledged_estop_needs_no_discovery_of_the_kernel() -> None:
    store = TelemetryStore()
    resp, _ = await _press_estop(_KernelStopNode(store, []), store)
    assert resp.status_code == 200, resp.text
    assert resp.json()["receivers"] == ["openral_safety_kernel"]


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["persistent", "shell-out"])
async def test_without_a_status_feed_a_received_estop_says_it_is_not_acknowledged(
    ros2: Callable[[str], Path], path: str
) -> None:
    ros2("accepted")
    node = _FakeStopNode(["openral_safety_kernel"], fails=path == "shell-out")
    resp, safety = await _press_estop(node, TelemetryStore())
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["acknowledged"] is False
    assert "received by the safety kernel" in resp.json()["detail"]
    assert "not acknowledged" in resp.json()["detail"]
    assert safety["estopped"] is True


@pytest.mark.asyncio
async def test_the_shell_out_waits_for_the_acknowledgement_when_there_is_a_feed(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dashboard_app, "_ESTOP_SHELL_CONFIRM_S", 1.0)
    ros2("accepted")  # the kernel is listed among the subscribers
    store = TelemetryStore()
    node = _KernelStopNode(store, [], deaf=True)
    node.fails = True
    resp, _ = await _press_estop(node, store)
    assert resp.status_code == 503, resp.text
    assert "did not report the stop" in resp.json()["error"]


# ── the dashboard of one named robot (`--robot`) on a ROS domain another robot shares ─


@pytest.mark.asyncio
async def test_an_estop_that_only_another_robot_received_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """openarm and makermods_metal both derive domain 43: the kernel there is the other's."""
    monkeypatch.setenv("ROS_DOMAIN_ID", "43")
    node = _FakeStopNode(["openral_safety_kernel", "openral_hal_makermods_metal"])
    pressed = time.monotonic()
    resp, safety = await _press_estop(node, TelemetryStore(), "openral_hal_openarm")
    assert node.published > 1, "the stop goes out all the same"
    assert node.first_publish_at - pressed < 0.5, "and at once"
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["missing"] == ["openral_hal_openarm"]
    assert body["receivers"] == ["openral_hal_makermods_metal", "openral_safety_kernel"]
    assert "Not on ROS_DOMAIN_ID=43: openral_hal_openarm" in body["error"]
    assert len(body["error"]) <= 200, "the console cuts an error at 200 characters"
    assert safety["estopped"] is False


@pytest.mark.asyncio
async def test_an_estop_the_named_robot_received_is_confirmed() -> None:
    node = _FakeStopNode(["openral_hal_openarm"], first=["openral_safety_kernel"], appears_after=3)
    resp, safety = await _press_estop(node, TelemetryStore(), "openral_hal_openarm")
    assert resp.status_code == 200, resp.text
    assert node.heard >= 1
    assert safety["estopped"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "args"),
    [
        ("estop_reset", {}),
        ("prompt", {"text": "go"}),
        ("jog_start", {}),
        ("jog", {"joint": "shoulder_pan", "delta": 0.01}),
        ("jog_stop", {}),
        (f"skill:{_SKILL}", {}),
    ],
)
@pytest.mark.parametrize("node", ["persistent", "shell-out"])
async def test_every_action_but_estop_waits_for_the_named_robot(
    ros2: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    action: str,
    args: dict[str, Any],
    node: str,
) -> None:
    monkeypatch.setenv("ROS_DOMAIN_ID", "43")
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    log = ros2("reset_ok")
    app = create_app(TelemetryStore())
    app.state.robot_hal = "openral_hal_openarm"
    if node == "persistent":
        app.state.estop = _FakeStopNode(["openral_safety_kernel", "openral_hal_so101_follower"])
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        manifest = _manifest() if action.startswith("skill:") else _jog_manifest()
        await c.post("/v1/logs", content=_manifest_logs(manifest))
        resp = await c.post(f"/api/actions/{action}", json={"args": args})
        await _drain_background()
        assert resp.status_code == 503, resp.text
        error = resp.json()["error"]
        assert "Nothing sent: openral_hal_openarm is not on ROS_DOMAIN_ID=43" in error
        assert "openral_hal_so101_follower" in error
        assert len(error) <= 200, "the console cuts an error at 200 characters"
        asked = _calls(log) if log.exists() else []
        assert all(call[:2] == ["node", "list"] for call in asked), "nothing reached ROS"
        # Asked again at the next action: a robot that came up since is acted on.
        app.state.robot_hal = "openral_hal_so101_follower"
        again = await c.post(f"/api/actions/{action}", json={"args": args})
        await _drain_background()
    assert "Nothing sent" not in again.text


@pytest.mark.asyncio
async def test_a_dashboard_without_ros_offers_and_sends_nothing(
    ros2: Callable[[str], Path],
) -> None:
    """``openral dashboard`` on a DDS configuration it must not join (``ros_off``)."""
    log = ros2("reset_ok")
    app = create_app(TelemetryStore())
    app.state.ros_off = "CYCLONEDDS_URI selects a network interface"
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        served = (await c.get("/api/manifest")).json()["actions"]
        assert {a["kind"] for a in served} <= {"estop"}
        for action in ("estop", "estop_reset", "jog_start", "prompt"):
            resp = await c.post(f"/api/actions/{action}", json={"args": {"text": "go"}})
            assert resp.status_code == 503, resp.text
            assert "CYCLONEDDS_URI selects" in resp.json()["error"]
        await _drain_background()
    assert not log.exists() or not log.read_text()
    assert not app.state.store.snapshot()["topics"]["safety"]["estopped"]


# ── reset, prompt, skills ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unknown_action_is_404() -> None:
    async with _client() as client:
        no_manifest = await client.post("/api/actions/estop_reset", json={"args": {}})
        await _with_manifest(client)
        unknown = await client.post("/api/actions/skill:OpenRAL/rskill-nope", json={"args": {}})
    assert no_manifest.status_code == 404
    assert unknown.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "status", "latched"),
    [
        ("reset_ok", 200, False),
        ("reset_cooldown", 409, True),
        ("reset_orphaned", 409, True),
        ("reset_quoted", 409, True),
        ("reset_unexplained", 409, True),
    ],
)
async def test_estop_reset(
    ros2: Callable[[str], Path], mode: str, status: int, latched: bool
) -> None:
    log = ros2(mode)
    store = TelemetryStore()
    store.set_estopped(True)
    store.set_safety_status(
        latched=True,
        drop_reason=106,
        drop_reason_label="drop_external_estop",
        detail="latched at start: no stop record",
        rskill_id="",
        trace_id="",
        stamp_unix=0.0,
    )
    async with _client(store) as client:
        await _with_manifest(client)
        resp = await client.post("/api/actions/estop_reset", json={"args": {}})
    assert resp.status_code == status, resp.text
    assert resp.json()["stopped_by"] == "drop_external_estop: latched at start: no stop record"
    # The kernel's own reason, never a guess: waiting helps for a cooldown only.
    why = _REFUSALS.get(mode)
    refused = "the kernel refused the reset" + (f": {why}" if why else "")
    assert resp.json().get("error") == (None if status == 200 else refused)
    assert store.snapshot()["topics"]["safety"]["estopped"] is latched
    assert [a["action"] for a in _announced(log)] == ["estop_reset"]


@pytest.mark.asyncio
async def test_a_second_reset_that_found_nothing_stopped_names_no_stop(
    ros2: Callable[[str], Path],
) -> None:
    """The dashboard has not heard of the first reset yet and still knows the earlier stop."""
    ros2("reset_nothing")
    store = TelemetryStore()
    store.set_safety_status(
        latched=True, drop_reason=106, drop_reason_label="drop_external_estop", detail="E-STOP",
        rskill_id="", trace_id="", stamp_unix=0.0,
    )  # fmt: skip
    async with _client(store) as client:
        await _with_manifest(client)
        resp = await client.post("/api/actions/estop_reset", json={"args": {}})
    assert resp.status_code == 200, resp.text
    assert resp.json()["stopped_by"] == ""


@pytest.mark.asyncio
async def test_a_reset_names_a_collision_in_the_kernels_words(
    ros2: Callable[[str], Path],
) -> None:
    ros2("reset_ok")
    store = TelemetryStore()
    store.record_safety_failure(
        kind_label="kind_collision",
        severity_label="severity_fail",
        evidence_json=(
            '{"kind": "collision", "collision_kind": "world", "link_a": "link7", '
            '"link_b_or_object": "voxel_17", "horizon_step": 0, "min_distance_m": -0.0145}'
        ),
        rskill_id="",
        trace_id="",
        stamp_unix=0.0,
    )
    store.set_safety_status(
        latched=True,
        drop_reason=2,
        drop_reason_label="kind_collision",
        detail="link7 would hit voxel_17",
        rskill_id="",
        trace_id="",
        stamp_unix=0.0,
    )
    assert store.snapshot()["topics"]["safety_status"]["latch_detail"] is not None
    async with _client(store) as client:
        await _with_manifest(client)
        resp = await client.post("/api/actions/estop_reset", json={"args": {}})
    assert resp.json()["stopped_by"] == "kind_collision: link7 would hit voxel_17"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reports", "status", "says"),
    [
        ([(0.0, True, 101), (0.1, False, 101)], 200, "the kernel reports the release"),
        ([(0.0, True, 101), (0.1, True, 101), (0.9, True, 101)], 504, "still stopped"),
        # Held up: the status that was due is from before the reset, which it handles next.
        ([(0.0, True, 101), (0.1, True, 101), (0.2, False, 101)], 200, "reports the release"),
        ([(0.0, True, 101), (0.1, True, 101)], 504, "free to move"),  # and it hangs again
        # Restarted: the reset never reached this kernel, which starts unstopped.
        ([(0.0, True, 101), (0.1, False, 101 + 2_000_000)], 504, "free to move"),
        ([(0.0, True, 101), (0.1, None, 101)], 504, "free to move"),  # somebody else jogs
        ([(0.0, False, 101)], 504, "free to move"),  # the last word of a dead kernel
        ([], 504, "free to move"),
    ],
    ids=[
        "released",
        "still-stopped",
        "held-up",
        "held-up-again",
        "restarted",
        "jogged",
        "silent-since",
        "never-heard",
    ],
)
async def test_an_unanswered_reset_goes_by_the_kernels_next_statuses(
    ros2: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    reports: list[tuple[float, bool | None, int]],
    status: int,
    says: str,
) -> None:
    """The kernel can release the stop and its answer be lost: silence is no "still stopped".

    ``reports``: seconds after the time for the answer ran out, latched (``None``: not, but a jog
    session is open), stop count. The first one comes before the reset.
    """
    from openral_observability.dashboard import app

    monkeypatch.setattr(app, "_RESET_ANSWER_S", 0.5)
    log = ros2("slow_ok")  # the answer comes after 1 s
    store = TelemetryStore()

    def report(latched: bool | None, stop_epoch: int) -> None:
        store.set_safety_status(
            latched=bool(latched),
            drop_reason={True: 106, False: 255, None: 112}[latched],
            drop_reason_label={True: "external_estop", False: "none", None: "jog_active"}[latched],
            detail="",
            rskill_id="",
            trace_id="",
            stamp_unix=time.time(),
            stop_epoch=stop_epoch,
        )

    if reports:
        report(*reports[0][1:])
    waits = asyncio.Event()
    real_wait = app._released_without_an_answer

    async def noted(*args: Any) -> bool | None:
        waits.set()
        return await real_wait(*args)

    monkeypatch.setattr(app, "_released_without_an_answer", noted)
    async with _client(store) as client:
        await _with_manifest(client)
        call = asyncio.create_task(client.post("/api/actions/estop_reset", json={"args": {}}))
        await asyncio.wait_for(waits.wait(), 10.0)
        since = time.monotonic()
        for at_s, latched, stop_epoch in reports[1:]:
            await asyncio.sleep(since + at_s - time.monotonic())
            report(latched, stop_epoch)
        resp = await call
    assert any("/openral/estop_reset" in c for c in _calls(log))
    assert resp.status_code == status, resp.text
    assert says in resp.text
    if status != 200:
        assert len(resp.json()["error"]) <= 200, "the console cuts an error at 200 characters"


@pytest.mark.asyncio
async def test_prompt_validates_args_then_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv_log = tmp_path / "openral_argv.json"
    shim = tmp_path / "openral"
    shim.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        f"open({str(argv_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    async with _client() as client:
        await _with_manifest(client)
        bodies: list[dict[str, object]] = [
            {"args": {}},
            {"args": {"text": 42}},
            {"args": {"text": ""}},
            {"args": []},
        ]
        bad = [await client.post("/api/actions/prompt", json=body) for body in bodies]
        resp = await client.post("/api/actions/prompt", json={"args": {"text": "pick the eraser"}})
        made = resp.json()["correlation_id"]  # the dashboard names a prompt sent without one
        assert json.loads(argv_log.read_text()) == [
            "prompt",
            "--topic",
            "/openral/prompt_in/dashboard",
            f"--correlation-id={made}",
            "--",
            "pick the eraser",
        ]
        # Text that looks like an option stays text: it can never set --new-goal or --topic.
        dashed = await client.post("/api/actions/prompt", json={"args": {"text": "--new-goal"}})
    assert [r.status_code for r in bad] == [400, 400, 400, 400]
    assert resp.status_code == 200, resp.text
    assert dashed.status_code == 200, dashed.text
    assert json.loads(argv_log.read_text())[-2:] == ["--", "--new-goal"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "status"), [("accepted", 202), ("rejected", 409)])
async def test_skill_dispatches_execute_rskill(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, mode: str, status: int
) -> None:
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    log = ros2(mode)
    async with _client() as client:
        await _with_manifest(client)
        resp = await client.post(f"/api/actions/skill:{_SKILL}", json={"args": {}})
        await _drain_background()
    assert resp.status_code == status, resp.text
    if status == 202:
        assert resp.json() == {
            "ok": True,
            "goal_id": "test-123",
            "detail": "skill dispatched; track progress via dashboard telemetry",
        }
    (goal_call,) = [c for c in _calls(log) if c[:2] == ["action", "send_goal"]]
    assert json.loads(goal_call[-1])["rskill_id"] == _SKILL
    assert [(a["action"], a["detail"]) for a in _announced(log)] == [("skill_execute", _SKILL)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "success", "reason"),
    [
        ("accepted", True, None),
        ("failed", False, "gripper missed the eraser, expected success: True"),
    ],
)
async def test_a_skill_actions_outcome_is_kept_by_its_goal_id(
    ros2: Callable[[str], Path],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    success: bool,
    reason: str | None,
) -> None:
    """#662: the caller that got ``goal_id`` back reads how that goal ended."""
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    ros2(mode)
    store = TelemetryStore()
    async with _client(store) as client:
        await _with_manifest(client)
        resp = await client.post(f"/api/actions/skill:{_SKILL}", json={"args": {}})
        await _drain_background()
        mission = (await client.get("/api/mission")).json()
    assert resp.json()["goal_id"] == "test-123"
    result = store.snapshot()["topics"]["skill_result"]
    assert {
        k: result[k] for k in ("goal_id", "skill_id", "state", "success", "failure_reason")
    } == {
        "goal_id": "test-123",
        "skill_id": _SKILL,
        "state": "finished",
        "success": success,
        "failure_reason": reason,
    }
    assert mission["skill_result"]["goal_id"] == "test-123"


@pytest.mark.asyncio
async def test_skill_accept_timeout_is_504(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    monkeypatch.setenv("OPENRAL_DASHBOARD_SKILL_ACCEPT_TIMEOUT_S", "1")
    ros2("slow")
    async with _client() as client:
        await _with_manifest(client)
        resp = await client.post(f"/api/actions/skill:{_SKILL}", json={"args": {}})
    assert resp.status_code == 504, resp.text
    assert "accept" in resp.json()["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["", "true", "True", "yes", "on", "1 ", " 1", "2"])
async def test_skills_need_write_controls_exactly_1(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    # Only "1" enables write controls: a looser truthiness test must never unlock them.
    log = ros2("accepted")
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", value)
    async with _client() as client:
        await _with_manifest(client)
        resp = await client.post(f"/api/actions/skill:{_SKILL}", json={"args": {}})
    assert resp.status_code == 403, resp.text
    assert _calls(log) == []


# ── CSRF on the local listener ────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/actions/estop", "/api/actions/prompt", "/v1/logs"])
async def test_cross_origin_post_is_refused(ros2: Callable[[str], Path], path: str) -> None:
    # A page on another site POSTing through the operator's browser is refused
    # before anything shells out.
    log = ros2("accepted")
    async with _client() as client:
        resp = await client.post(
            path,
            content=b'{"args": {"text": "go"}}',
            headers={"origin": "http://evil.example", "content-type": "text/plain"},
        )
        assert resp.status_code == 403, resp.text
        assert _calls(log) == []
        same = await client.post("/api/actions/estop", headers={"origin": "http://127.0.0.1:4318"})
        await _drain_background()
    assert same.status_code == 200


def test_an_emitted_manifest_reaches_the_dashboard() -> None:
    # producer.emit_robot_manifest → real OTel SDK → the OTLP/HTTP wire encoding → store.
    from openral_observability.producer import emit_robot_manifest
    from opentelemetry.exporter.otlp.proto.common._log_encoder import encode_logs
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor

    exporter = InMemoryLogRecordExporter()  # type: ignore[no-untyped-call]  # reason: the SDK's __init__ is unannotated
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    manifest = _manifest()
    emit_robot_manifest(manifest, logger_provider=provider)
    (record,) = exporter.get_finished_logs()
    assert record.log_record.event_name == semconv.EVENT_ROBOT_MANIFEST
    store = TelemetryStore()
    store.ingest_logs(list(encode_logs([record]).resource_logs))
    assert store.manifest() == manifest


@pytest.mark.asyncio
async def test_a_launch_manifest_is_served_until_the_runtime_sends_a_fresher_one() -> None:
    # A deploy without the reasoner: the launch's `--manifest` file is all there is.
    launch = _manifest().model_copy(update={"actions": _manifest().actions[:1]})
    store = TelemetryStore()
    store.set_manifest(launch)
    async with _client(store) as client:
        served = (await client.get("/api/manifest")).json()
        rev = store.snapshot()["manifest_rev"]
        await _with_manifest(client)  # the reasoner's record arrives
        fresher = (await client.get("/api/manifest")).json()
    assert [a["id"] for a in served["actions"]] == ["estop"]
    assert rev == 1 and store.snapshot()["manifest_rev"] == 2
    assert len(fresher["actions"]) > 1


@pytest.mark.asyncio
async def test_a_lan_host_cannot_rewrite_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    # The manifest decides which actions exist; opted-in LAN OTLP ingest records telemetry
    # (ADR-0017) but its manifest records are dropped. Loopback's are applied.
    monkeypatch.setenv("OPENRAL_DASHBOARD_LAN_INGEST", "1")
    store = TelemetryStore()
    async with _client(store, client=("192.168.1.50", 50000)) as lan:
        resp = await lan.post("/v1/logs", content=_manifest_logs(_manifest()))
    assert resp.status_code == 200
    assert store.manifest() is None
    async with _client(store) as local:
        await _with_manifest(local)
    assert store.manifest() == _manifest()


@pytest.mark.asyncio
async def test_lan_otlp_ingest_is_off_unless_opted_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """A LAN host cannot fill the event log or fake telemetry by default; loopback always can."""
    from openral_observability.dashboard.app import LAN_INGEST_ENV

    monkeypatch.delenv(LAN_INGEST_ENV, raising=False)
    body = ExportLogsServiceRequest().SerializeToString()
    async with _client(client=("192.168.1.50", 50000)) as lan:
        refused = [
            (await lan.post(f"/v1/{k}", content=body)).status_code for k in ("logs", "traces")
        ]
        monkeypatch.setenv(LAN_INGEST_ENV, "1")
        opted_in = await lan.post("/v1/logs", content=body)
    monkeypatch.delenv(LAN_INGEST_ENV)
    async with _client() as local:
        loopback = await local.post("/v1/logs", content=body)
    assert refused == [403, 403]
    assert (opted_in.status_code, loopback.status_code) == (200, 200)


def test_a_manifest_cannot_lower_an_action_under_operator(monkeypatch: pytest.MonkeyPatch) -> None:
    """``min_role`` comes from runtime data: it may raise the bar, never let a viewer drive."""
    from openral_core import ManifestAction
    from openral_observability.dashboard.app import _action_refusal
    from openral_observability.dashboard.remote_auth import Principal

    monkeypatch.setenv("OPENRAL_DASHBOARD_REMOTE_CONTROL", "1")
    monkeypatch.setenv("OPENRAL_DASHBOARD_WRITE_CONTROLS", "1")
    viewer = Principal(mode="remote", role="viewer", sub="u", jti="j", exp=0.0)
    operator = Principal(mode="remote", role="operator", sub="u", jti="j", exp=0.0)
    for kind, action_id in (
        ("estop_reset", "estop_reset"),
        ("prompt", "prompt"),
        ("skill", f"skill:{_SKILL}"),
    ):
        lowered = ManifestAction(id=action_id, kind=kind, label="x", min_role="viewer", remote=True)
        refusal = _action_refusal(lowered, viewer)
        assert refusal is not None and "needs operator" in refusal
        assert _action_refusal(lowered, operator) is None
    stop = ManifestAction(id="estop", kind="estop", label="E-STOP", min_role="viewer", remote=True)
    assert _action_refusal(stop, viewer) is None


class _FakePromptNode:
    """The dashboard's persistent publisher, as the prompt path uses it (openral#679)."""

    def __init__(self, matched: int | None) -> None:
        self.prompts = matched is not None
        self.matched = matched
        self.sent: list[tuple[str, dict[str, object]]] = []

    def prompt(self, text: str, metadata_json: str) -> int | None:
        if self.matched:
            self.sent.append((text, json.loads(metadata_json)))
        return self.matched


@pytest.mark.asyncio
async def test_prompts_go_through_the_persistent_publisher(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """openral#679: no shell-out when the dashboard's node carries prompts."""
    log = ros2("accepted")

    async def send(node: _FakePromptNode, args: dict[str, object]) -> httpx.Response:
        app = create_app(TelemetryStore())
        app.state.estop = node  # the persistent node server.py creates at launch
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
            await _with_manifest(c)
            return await c.post("/api/actions/prompt", json={"args": args})

    node = _FakePromptNode(matched=2)
    resp = await send(node, {"text": "pick", "correlation_id": "f:1", "new_goal": True})
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "correlation_id": "f:1", "matched": 2}
    assert node.sent == [
        ("pick", {"source_dashboard": True, "correlation_id": "f:1", "new_goal": True})
    ]
    # No prompt router on the graph: an error, never "sent".
    none = await send(_FakePromptNode(matched=0), {"text": "pick"})
    assert none.status_code == 503
    assert "prompt router" in none.json()["error"]
    assert not [c for c in _calls(log) if c[:1] == ["prompt"]]  # the CLI never ran


# ── #847 operator jog ─────────────────────────────────────────────────────────


async def _kernel_verdict(store: TelemetryStore, log: Path, verdict: str, steps: int = 1) -> None:
    """The safety kernel's verdict on the ``steps``-th jog step, echoing its ``step_id``.

    ``verdict`` is ``"admitted: ..."`` or ``"refused: ..."``. The status subscriber is the
    process boundary: this feeds the store as it would, once that step is out.
    """
    await _until(lambda: sum("/openral/jog_step" in c for c in _calls(log)) >= steps)
    pubs = [c for c in _calls(log) if "/openral/jog_step" in c]
    step_id = json.loads(pubs[steps - 1][-1])["step_id"] if steps else "0" * 32
    admitted = verdict.startswith("admitted: ")
    store.set_safety_status(
        latched=False,
        drop_reason=112 if admitted else 113,
        drop_reason_label="DROP_JOG_ACTIVE" if admitted else "DROP_JOG_REFUSED",
        detail=f"jog step {steps} id={step_id} {verdict}",
        rskill_id="",
        trace_id="",
        stamp_unix=time.time(),
    )


def _jog_manifest() -> RobotManifest:
    robot = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml"))
    return build_robot_manifest(
        robot,
        DeployRuntime(enable_reasoner=True, operator_jog_enabled=True),
        [],
        bridge_on=False,
        write_controls=False,
        remote_control=False,
    )


@pytest.mark.asyncio
async def test_jog_start_step_and_stop_reach_the_kernel(ros2: Callable[[str], Path]) -> None:
    log = ros2("reset_ok")
    store = TelemetryStore()
    store.set_estopped(True)
    joint = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml")).joints[0]
    async with _client(store) as client:
        resp = await client.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        assert resp.status_code == 200, resp.text
        start = await client.post("/api/actions/jog_start", json={"args": {}})
        bad = [
            await client.post("/api/actions/jog", json={"args": args})
            for args in (
                {"joint": joint.name, "delta": 0.5},  # over the step the manifest offers
                {"joint": joint.name, "delta": 0},
                {"joint": "no_such_joint", "delta": 0.01},
                {"joint": joint.name},
            )
        ]
        step_args = {"joint": joint.name, "delta": -0.01}
        step, _ = await asyncio.gather(
            client.post("/api/actions/jog", json={"args": step_args}),
            _kernel_verdict(store, log, f"admitted: {joint.name} -0.010000 rad"),
        )
        refused, _ = await asyncio.gather(
            client.post("/api/actions/jog", json={"args": step_args}),
            _kernel_verdict(store, log, "refused: dof 0 ... (no latch)", steps=2),
        )
        stop = await client.post("/api/actions/jog_stop", json={"args": {}})
    assert start.status_code == 200, start.text
    assert store.snapshot()["topics"]["safety"]["estopped"] is False
    assert [r.status_code for r in bad] == [400, 400, 400, 400]
    # Each step answers with the kernel's own verdict, never a bare "delivered".
    assert step.status_code == 200, step.text
    assert step.json()["detail"] == f"{joint.name} -0.010000 rad"
    assert refused.status_code == 409, refused.text
    assert refused.json()["error"] == "jog step refused: dof 0 ... (no latch)"
    assert stop.status_code == 200, stop.text
    calls = _calls(log)
    sid = "ab" * 16  # the id the kernel returned, kept server-side and sent back with each call
    start_call = ["service", "call", "/openral/jog_start", "openral_msgs/srv/JogSession"]
    assert [*start_call, json.dumps({"session_id": ""})] in calls
    stop_call = ["service", "call", "/openral/jog_stop", "openral_msgs/srv/JogSession"]
    assert [*stop_call, json.dumps({"session_id": sid})] in calls
    assert sid not in start.text, "the session id never reaches the browser"
    pub = next(c for c in calls if "/openral/jog_step" in c)
    assert pub[-2] == "openral_msgs/msg/JogStep"
    sent = json.loads(pub[-1])
    assert len(sent.pop("step_id")) == 32, "each step carries its own id"
    assert sent == {"session_id": sid, "joint": joint.name, "delta": -0.01}
    # Opening clears the latch (filed as a reset); each step and the stop are announced.
    assert [(a["action"], a["detail"]) for a in _announced(log)] == [
        ("estop_reset", "jog_start"),
        ("jog", f"{joint.name} -0.01"),
        ("jog", f"{joint.name} -0.01"),
        ("jog", "stop"),
    ]


@pytest.mark.asyncio
async def test_a_jog_step_without_a_kernel_verdict_is_not_reported_done(
    ros2: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step the kernel never answers is a 504, never "done": another step's verdict
    (an earlier one, or one from before a kernel restart) is never taken for its own."""
    import openral_observability.dashboard.app as dashboard_app

    monkeypatch.setattr(dashboard_app, "_JOG_VERDICT_WAIT_S", 0.3)
    log = ros2("reset_ok")
    store = TelemetryStore()
    app = create_app(store)
    joint = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml")).joints[0]
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        app.state.jog_session = ("a" * 32, "127.0.0.1")
        await _kernel_verdict(store, log, "admitted: another step", steps=0)
        resp = await c.post("/api/actions/jog", json={"args": {"joint": joint.name, "delta": 0.01}})
    assert resp.status_code == 504, resp.text
    assert [c for c in _calls(log) if "/openral/jog_step" in c], "the step was sent"


@pytest.mark.asyncio
async def test_a_refused_jog_start_leaves_the_robot_latched(ros2: Callable[[str], Path]) -> None:
    ros2("reset_cooldown")
    store = TelemetryStore()
    store.set_estopped(True)
    async with _client(store) as client:
        await client.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        resp = await client.post("/api/actions/jog_start", json={"args": {}})
    assert resp.status_code == 409, resp.text
    assert store.snapshot()["topics"]["safety"]["estopped"] is True


@pytest.mark.asyncio
async def test_only_the_operator_who_started_a_jog_steps_it_or_presses_done(
    ros2: Callable[[str], Path],
) -> None:
    """#847 review: a second operator can neither step nor end another's session."""
    log = ros2("reset_ok")
    store = TelemetryStore()
    store.set_estopped(True)
    app = create_app(store)
    joint = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml")).joints[0]

    def client(host: str) -> httpx.AsyncClient:
        transport = httpx.ASGITransport(app=app, client=(host, 50000))
        return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318")

    async with client("127.0.0.1") as owner, client("127.0.0.2") as other:
        await owner.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        before = await other.post(
            "/api/actions/jog", json={"args": {"joint": joint.name, "delta": 0.01}}
        )
        assert (await owner.post("/api/actions/jog_start", json={"args": {}})).status_code == 200
        foreign = [
            await other.post(
                "/api/actions/jog", json={"args": {"joint": joint.name, "delta": 0.01}}
            ),
            await other.post("/api/actions/jog_stop", json={"args": {}}),
        ]
        mine = await owner.post("/api/actions/jog_stop", json={"args": {}})
    assert before.status_code == 409, "no session: nothing to step"
    assert [r.status_code for r in foreign] == [409, 409]
    assert "not yours" in foreign[0].json()["error"]
    assert mine.status_code == 200, mine.text
    calls = _calls(log)
    assert not [c for c in calls if "/openral/jog_step" in c], "no foreign step reached ROS"
    assert sum("/openral/jog_stop" in c for c in calls) == 1


@pytest.mark.asyncio
async def test_a_jog_start_that_loses_the_race_to_a_stop_stops_the_robot_again(
    ros2: Callable[[str], Path],
) -> None:
    """#847 review: an E-STOP pressed while a jog start is in flight may reach the kernel
    first, so the start cleared it there: the dashboard refuses the start (409), keeps no
    session, and publishes /openral/estop again. The release is the kernel's (ADR-0140):
    the dashboard never publishes one."""
    log = ros2("slow_ok")
    store = TelemetryStore()
    store.set_estopped(True)
    app = create_app(store)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))

        async def stop_meanwhile() -> None:
            # Once the kernel call is pending (the double logs it before it answers).
            await _until(lambda: any("/openral/jog_start" in c for c in _calls(log)))
            store.set_estopped(True)

        resp, _ = await asyncio.gather(
            c.post("/api/actions/jog_start", json={"args": {}}), stop_meanwhile()
        )
    assert resp.status_code == 409, resp.text
    assert app.state.jog_session is None
    assert store.snapshot()["topics"]["safety"]["estopped"] is True
    calls = _calls(log)
    assert any("/openral/estop" in c for c in calls), "the kernel is told to stop again"
    assert not any("/openral/estop_cleared" in c for c in calls)


@pytest.mark.asyncio
async def test_a_late_done_never_clears_a_newer_sessions_holder(
    ros2: Callable[[str], Path],
) -> None:
    """#877 review: a Done for session A answered after session B opened leaves B's holder."""
    log = ros2("slow_ok")
    store = TelemetryStore()
    app = create_app(store)
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        app.state.jog_session = ("a" * 32, "127.0.0.1")
        newer = ("b" * 32, "127.0.0.1")

        async def next_session_meanwhile() -> None:
            await _until(lambda: any("/openral/jog_stop" in c for c in _calls(log)))
            app.state.jog_session = newer

        resp, _ = await asyncio.gather(
            c.post("/api/actions/jog_stop", json={"args": {}}), next_session_meanwhile()
        )
    assert resp.status_code == 200, resp.text
    assert app.state.jog_session == newer


@pytest.mark.asyncio
async def test_a_jog_delta_too_big_for_a_float_is_a_bad_request(
    ros2: Callable[[str], Path],
) -> None:
    """#877 review: an int past float range is a 400, never an unhandled OverflowError."""
    log = ros2("reset_ok")
    store = TelemetryStore()
    app = create_app(store)
    joint = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml")).joints[0]
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        app.state.jog_session = ("a" * 32, "127.0.0.1")
        resp = await c.post(
            "/api/actions/jog", json={"args": {"joint": joint.name, "delta": 10**400}}
        )
    assert resp.status_code == 400, resp.text
    assert not [c for c in _calls(log) if "/openral/jog_step" in c]


@pytest.mark.asyncio
async def test_two_steps_in_flight_each_get_their_own_verdict(
    ros2: Callable[[str], Path],
) -> None:
    """#877 review: the kernel admits one step and refuses the other (still playing); both
    verdicts land before either request reads, and each request still reports its own."""
    log = ros2("reset_ok")
    store = TelemetryStore()
    app = create_app(store)
    joint = RobotDescription.from_yaml(str(_REPO / "robots/so101_follower/robot.yaml")).joints[0]
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    args = {"args": {"joint": joint.name, "delta": 0.01}}
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:4318") as c:
        await c.post("/v1/logs", content=_manifest_logs(_jog_manifest()))
        app.state.jog_session = ("a" * 32, "127.0.0.1")

        async def kernel() -> None:
            await _until(lambda: sum("/openral/jog_step" in c for c in _calls(log)) >= 2)
            await _kernel_verdict(store, log, "admitted: first", steps=1)
            await _kernel_verdict(store, log, "refused: the previous step is still playing", 2)

        first, second, _ = await asyncio.gather(
            c.post("/api/actions/jog", json=args), c.post("/api/actions/jog", json=args), kernel()
        )
    pubs = [json.loads(c[-1])["step_id"] for c in _calls(log) if "/openral/jog_step" in c]
    assert len(set(pubs)) == 2
    codes = sorted([first.status_code, second.status_code])
    assert codes == [200, 409], (first.text, second.text)

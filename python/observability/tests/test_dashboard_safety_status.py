"""The dashboard's Safety · current state card (ADR-0096).

The card reads the LATCHED ``/openral/safety_status`` topic — the graph's
authoritative answer to "what is safety doing right now" — rather than
inferring a latch from ``safety.check`` spans. That inference only moves while
command chunks flow, and a latched kernel is precisely the state in which
chunks stop flowing, so the span path cannot report the thing an operator most
needs to see.

Split the way ``test_dashboard_estop_counter.py`` splits: the rclpy half
(``SafetyStatusSubscriber``) needs a ROS workspace CI's cheap env does not
have, so it is import-gated; the store + snapshot contract the frontend reads
is covered unconditionally. The UI contract is pinned by asserting the exact
snapshot keys the robot UI's safety-status panel reads, which is how the
rest of this suite pins card behaviour (no test parses the JS).

No mocks (CLAUDE.md §1.11): the store is the production class, and the
subscriber test drives the real generated ``openral_msgs/SafetyStatus``.
"""

from __future__ import annotations

import time

import pytest
from openral_observability.dashboard import TelemetryStore
from openral_observability.dashboard.safety_status_subscriber import drop_reason_label

# The keys the robot UI's safety-status panel reads off
# ``snapshot()["topics"]["safety_status"]``. Renaming one without touching the
# JS silently blanks the card, which is a safety surface going quiet.
_UI_KEYS = {
    "latched",
    "drop_reason",
    "drop_reason_label",
    "detail",
    "rskill_id",
    "trace_id",
    "stamp_unix",
    "stop_epoch",
    "ts_unix",
    # When this latch began and the kernel stop that caused it (openral-pro#99).
    "latched_since_unix",
    "latch_detail",
}


def _set(store: TelemetryStore, **overrides: object) -> None:
    """Write one status into the store with realistic defaults."""
    payload: dict[str, object] = {
        "latched": False,
        "drop_reason": 255,
        "drop_reason_label": "drop_none",
        "detail": "kernel activated",
        "rskill_id": "",
        "trace_id": "",
        "stamp_unix": time.time(),
    }
    payload.update(overrides)
    store.set_safety_status(**payload)  # type: ignore[arg-type]  # reason: kwargs built dynamically


def test_safety_status_starts_empty_not_clear() -> None:
    """With no safety node seen, the topic is EMPTY — never a fabricated clear.

    "We cannot see the safety layer" and "the safety layer says all good" are
    different facts; the card renders "waiting" for the first and must never be
    handed the second by default (CLAUDE.md §1.2).
    """
    store = TelemetryStore()
    assert store.snapshot()["topics"]["safety_status"] == {}


def test_latched_status_reaches_the_snapshot_with_every_ui_key() -> None:
    """A latched status surfaces with the full field set the card renders."""
    store = TelemetryStore()
    _set(
        store,
        latched=True,
        drop_reason=10,
        drop_reason_label="kind_collision",
        detail="world",
        rskill_id="rskills/rskill-smolvla-so100",
        trace_id="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    )
    status = store.snapshot()["topics"]["safety_status"]
    assert set(status) == _UI_KEYS
    assert status["latched"] is True
    assert status["drop_reason"] == 10
    assert status["drop_reason_label"] == "kind_collision"
    assert status["detail"] == "world"
    assert status["rskill_id"] == "rskills/rskill-smolvla-so100"
    # The receipt stamp is on the dashboard's own clock so the card's age is
    # meaningful even when the publisher runs on sim time.
    assert status["ts_unix"] > 0


def test_non_latching_drop_is_distinguishable_from_a_latch() -> None:
    """A fail-closed drop reports its DROP_* reason with ``latched=False``.

    The card says "dropping · <reason>" for this, which is a different
    operator situation from a latch: motion resumes on its own once the
    upstream input comes back, no ``/openral/estop_reset`` needed.
    """
    store = TelemetryStore()
    _set(
        store,
        latched=False,
        drop_reason=103,
        drop_reason_label="drop_state_unavailable",
        detail="state_unavailable",
    )
    status = store.snapshot()["topics"]["safety_status"]
    assert status["latched"] is False
    assert status["drop_reason_label"] == "drop_state_unavailable"


def test_recovery_overwrites_the_latched_value() -> None:
    """The card follows recovery — a cleared kernel must not read as latched."""
    store = TelemetryStore()
    _set(store, latched=True, drop_reason=106, drop_reason_label="drop_external_estop")
    assert store.snapshot()["topics"]["safety_status"]["latched"] is True
    _set(store, latched=False, drop_reason=255, drop_reason_label="drop_none")
    status = store.snapshot()["topics"]["safety_status"]
    assert status["latched"] is False
    assert status["drop_reason_label"] == "drop_none"


def test_status_update_reaches_sse_subscribers() -> None:
    """Every status is pushed, not just polled — the card updates on transition."""
    import asyncio

    async def _run() -> dict[str, object]:
        store = TelemetryStore()
        queue = store.subscribe()
        try:
            _set(store, latched=True, drop_reason=2, drop_reason_label="kind_workspace")
            payload = await asyncio.wait_for(queue.get(), timeout=2.0)
        finally:
            store.unsubscribe(queue)
        return dict(payload)

    payload = asyncio.run(_run())
    assert payload["topics"]["safety_status"]["latched"] is True  # type: ignore[index]  # reason: snapshot is a plain nested dict


def test_drop_reason_label_reads_the_idl_constants() -> None:
    """Labels come from the generated message class, with no second table.

    Needs the colcon ``openral_msgs`` overlay; skips without it rather than
    asserting against a stand-in (CLAUDE.md §1.11).
    """
    pytest.importorskip("openral_msgs")
    from openral_msgs.msg import SafetyStatus

    assert drop_reason_label(SafetyStatus.KIND_COLLISION, SafetyStatus) == "kind_collision"
    assert (
        drop_reason_label(SafetyStatus.DROP_ENVELOPE_UNCONFIGURED, SafetyStatus)
        == "drop_envelope_unconfigured"
    )
    assert drop_reason_label(SafetyStatus.DROP_NONE, SafetyStatus) == "drop_none"
    # A publisher newer than this dashboard degrades to a readable placeholder
    # instead of silently borrowing some other constant's name.
    assert (
        drop_reason_label(254, SafetyStatus) == "drop_reason_254"
    )  # 200 became HOLD_WORKSPACE (#792)


def test_subscriber_writes_a_real_message_into_the_store() -> None:
    """The rclpy half: a real ``SafetyStatus`` lands as the card's payload.

    Drives ``SafetyStatusSubscriber._on_status`` with a real generated message
    (no ROS graph needed for the store-write path, which is the half that can
    break silently). Skips without the ``openral_msgs`` overlay.
    """
    pytest.importorskip("openral_msgs")
    from openral_msgs.msg import SafetyStatus
    from openral_observability.dashboard.safety_status_subscriber import SafetyStatusSubscriber

    store = TelemetryStore()
    subscriber = SafetyStatusSubscriber.__new__(SafetyStatusSubscriber)
    subscriber._store = store  # reason: exercising the callback without a ROS graph

    msg = SafetyStatus()
    msg.latched = True
    msg.drop_reason = SafetyStatus.KIND_WORKSPACE
    msg.detail = "joint_position"
    msg.rskill_id = "rskills/rskill-smolvla-so100"
    msg.header.stamp.sec = 1234
    msg.header.stamp.nanosec = 500_000_000
    subscriber._on_status(msg)  # reason: the subscription callback is the unit under test

    status = store.snapshot()["topics"]["safety_status"]
    assert status["latched"] is True
    assert status["drop_reason_label"] == "kind_workspace"
    assert status["detail"] == "joint_position"
    assert status["stamp_unix"] == pytest.approx(1234.5)


def test_kernel_status_clears_a_released_estop_flag() -> None:
    """A release made anywhere clears the UI's "E-STOP latched" flag.

    The flag (``topics.safety.estopped``) is set by an operator E-STOP; only the
    dashboard's own reset cleared it. Released another way (``ros2 service call
    /openral/estop_reset``, another screen) the kernel reports ``latched: false`` but
    the flag stayed set, so the UI kept saying "E-STOP latched" on a released robot.
    The kernel's status is the authority: it sets the flag both ways.
    """
    store = TelemetryStore()
    store.set_estopped(True)  # the operator pressed E-STOP
    _set(store, latched=True, detail="external estop")
    assert store.snapshot()["topics"]["safety"]["estopped"] is True
    _set(store, latched=False, detail="estop_reset")  # released elsewhere
    assert store.snapshot()["topics"]["safety"]["estopped"] is False
    # A latch the kernel reports (e.g. self-tripped) shows too, with no operator action.
    _set(store, latched=True, detail="collision")
    assert store.snapshot()["topics"]["safety"]["estopped"] is True


def test_a_status_that_never_latched_does_not_clear_an_operator_estop() -> None:
    """Only a latched -> released transition clears the flag (finding: a publisher that
    does not latch on /openral/estop must not undo an operator E-STOP)."""
    store = TelemetryStore()
    _set(store, latched=False)
    store.set_estopped(True)  # operator E-STOP, the publisher does not follow it
    _set(store, latched=False)
    assert store.snapshot()["topics"]["safety"]["estopped"] is True


def test_the_hal_heartbeat_latch_is_recorded_per_hal() -> None:
    """The HAL's own latch (its /diagnostics heartbeat) is kept beside the kernel's."""
    store = TelemetryStore()
    store.set_hal_estop("openral_hal_so101_follower", True)
    entry = store.snapshot()["topics"]["hal_estop"]["openral_hal_so101_follower"]
    assert entry["estopped"] is True and isinstance(entry["ts_unix"], float)
    store.set_hal_estop("openral_hal_so101_follower", False)
    assert (
        store.snapshot()["topics"]["hal_estop"]["openral_hal_so101_follower"]["estopped"] is False
    )


def test_a_release_awaited_across_a_newer_estop_keeps_the_stop_shown() -> None:
    """#847 review: a reset / jog start reads the generation, awaits the kernel, then clears."""
    store = TelemetryStore()
    store.set_estopped(True)
    before = store.estop_generation
    store.set_estopped(True)  # E-STOP pressed while the release was awaited
    assert store.clear_estopped_if(before) is False
    assert store.snapshot()["topics"]["safety"]["estopped"] is True
    now = store.estop_generation
    assert store.clear_estopped_if(now) is True
    assert store.snapshot()["topics"]["safety"]["estopped"] is False


def test_a_kernel_latch_edge_is_a_newer_stop_but_its_republish_is_not() -> None:
    """#847 review: a kernel latch is a stop a pending release must not clear; the kernel's
    1 Hz republish of the same latch is not a new one (or no release could ever land)."""
    from openral_observability.dashboard.app import _released_since

    store = TelemetryStore()
    _set(store, latched=True, drop_reason=4, drop_reason_label="estop_latched")
    before = store.estop_generation
    _set(store, latched=True, drop_reason=4, drop_reason_label="estop_latched")  # republish
    assert _released_since(store, before) is True
    _set(store, latched=False, drop_reason=112, drop_reason_label="jog_active")  # jog started
    _set(store, latched=True, drop_reason=4, drop_reason_label="estop_latched")  # a new stop
    assert _released_since(store, before) is False
    assert store.clear_estopped_if(before) is False
    assert store.snapshot()["topics"]["safety"]["estopped"] is True


def test_a_stop_whose_status_edge_was_missed_still_refuses_a_pending_release() -> None:
    """#877 review: the kernel's depth-1 status can lose the unlatched sample of a quick
    released -> latched pair; the stop itself, seen on /openral/estop, still counts."""
    from openral_observability.dashboard.app import _released_since

    store = TelemetryStore()
    _set(store, latched=True, drop_reason=4, drop_reason_label="estop_latched")
    before = store.estop_generation
    # The jog start's released sample never arrived; the new stop did, on both topics.
    store.note_stop()
    _set(store, latched=True, drop_reason=4, drop_reason_label="estop_latched")
    assert _released_since(store, before) is False
    assert store.clear_estopped_if(before) is False


def test_the_subscriber_counts_every_estop_publication() -> None:
    """A real /openral/estop publication reaches the store's stop generation over DDS."""
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("openral_msgs")
    import time

    from openral_observability.dashboard.safety_status_subscriber import (
        ESTOP_TOPIC,
        SafetyStatusSubscriber,
    )
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Empty

    store = TelemetryStore()
    subscriber = SafetyStatusSubscriber(store)
    if not subscriber.available:
        subscriber.close()
        pytest.skip("no ROS graph for the safety status subscriber")
    stopper = rclpy.create_node("test_estop_stopper")
    try:
        pub = stopper.create_publisher(
            Empty, ESTOP_TOPIC, QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)
        )
        deadline = time.monotonic() + 5.0
        while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        before = store.estop_generation
        pub.publish(Empty())
        while store.estop_generation == before and time.monotonic() < deadline:
            time.sleep(0.05)
        assert store.estop_generation == before + 1
    finally:
        stopper.destroy_node()
        subscriber.close()

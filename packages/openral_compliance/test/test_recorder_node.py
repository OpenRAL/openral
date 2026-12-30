"""Real-rclpy test for the compliance recorder (issue #467).

Runs the lifecycle node against real ``FailureTrigger`` / ``SafetyStatus``
publishers and reads its records back from the OTel SDK's in-memory log
exporter (the process boundary; CLAUDE.md §1.11).
"""

from __future__ import annotations

import time
from typing import Any

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("openral_msgs")

from openral_compliance.recorder_node import STOP_EXPLAIN_WINDOW_S, ComplianceRecorderNode
from openral_core import (
    CollisionEvidence,
    ComplianceRecord,
    FailureRecord,
    SafetyStopRecord,
    SessionRecord,
    SoftwareInventoryRecord,
)
from openral_msgs.msg import FailureTrigger, SafetyStatus
from opentelemetry._logs import set_logger_provider
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from pydantic import TypeAdapter
from rclpy.executors import SingleThreadedExecutor
from rclpy.lifecycle import TransitionCallbackReturn
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy

_EXPORTER = InMemoryLogRecordExporter()  # type: ignore[no-untyped-call]  # reason: OTel SDK leaves __init__ unannotated
_provider = LoggerProvider()
_provider.add_log_record_processor(SimpleLogRecordProcessor(_EXPORTER))
set_logger_provider(_provider)
_ADAPTER: TypeAdapter[ComplianceRecord] = TypeAdapter(ComplianceRecord)


@pytest.fixture
def ros_context() -> Any:
    """Spin rclpy up / down per test."""
    rclpy.init()
    try:
        yield
    finally:
        rclpy.shutdown()


def _records() -> list[Any]:
    return [
        _ADAPTER.validate_json(str(log.log_record.body)) for log in _EXPORTER.get_finished_logs()
    ]


def _spin_until(executor: Any, predicate: Any, *, timeout_s: float = 3.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        executor.spin_once(timeout_sec=0.02)
        if predicate():
            return True
    return False


def test_collision_stop_is_recorded_and_linked_to_its_failure(ros_context: None) -> None:
    """Kernel collision trigger + latch → FailureRecord, then SafetyStopRecord pointing at it."""
    _EXPORTER.clear()
    node = ComplianceRecorderNode(node_name="compliance_recorder_test")
    helper = rclpy.create_node("compliance_recorder_test_helper")
    bus = helper.create_publisher(FailureTrigger, "/openral/failure/safety", 50)
    status = helper.create_publisher(
        SafetyStatus,
        "/openral/safety_status",
        QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        ),
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        assert isinstance(_records()[0], SessionRecord)
        executor.spin_once(timeout_sec=0.2)

        evidence = CollisionEvidence(
            collision_kind="world",
            link_a="panda_hand",
            link_b_or_object="shelf",
            horizon_step=2,
            min_distance_m=-0.003,
            joint_positions_rad=[0.0] * 7,
        )
        trigger = FailureTrigger()
        trigger.kind = FailureTrigger.KIND_COLLISION
        trigger.severity = FailureTrigger.SEVERITY_ABORT
        trigger.evidence_json = evidence.model_dump_json()
        trigger.rskill_id = "smolvla-libero"
        trigger.trace_id = f"00-{'a' * 32}-{'b' * 16}-01"
        bus.publish(trigger)
        assert _spin_until(executor, lambda: any(isinstance(r, FailureRecord) for r in _records()))

        clear = SafetyStatus()  # the kernel's activation sample: unlatched
        status.publish(clear)
        executor.spin_once(timeout_sec=0.2)
        latch = SafetyStatus()
        latch.latched = True
        latch.drop_reason = SafetyStatus.KIND_COLLISION
        latch.detail = "world collision panda_hand/shelf"
        latch.trace_id = trigger.trace_id
        status.publish(latch)
        assert _spin_until(
            executor, lambda: any(isinstance(r, SafetyStopRecord) for r in _records())
        )
        status.publish(latch)  # a 1 Hz refresh of the same latch is not a second stop
        executor.spin_once(timeout_sec=0.2)

        failure = next(r for r in _records() if isinstance(r, FailureRecord))
        stops = [r for r in _records() if isinstance(r, SafetyStopRecord)]
        assert len(stops) == 1
        (stop,) = stops
        assert failure.source == "safety" and failure.evidence == evidence
        assert failure.trace_id == "a" * 32 and failure.span_id == "b" * 16
        assert stop.trigger_source == "kernel"
        assert stop.parent_record_id == failure.record_id
        assert stop.evidence == evidence
        assert stop.seq > failure.seq
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


def test_undecodable_evidence_and_bad_trace_still_record_the_failure(
    ros_context: None,
) -> None:
    """A producer bug costs the evidence and the trace link, never the record."""
    _EXPORTER.clear()
    node = ComplianceRecorderNode(node_name="compliance_recorder_bad_payload")
    helper = rclpy.create_node("compliance_recorder_bad_payload_helper")
    bus = helper.create_publisher(FailureTrigger, "/openral/failure/hal", 50)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(helper)
    try:
        assert node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        executor.spin_once(timeout_sec=0.2)
        trigger = FailureTrigger()
        trigger.kind = FailureTrigger.KIND_CONTROLLER
        trigger.severity = FailureTrigger.SEVERITY_FAIL
        trigger.evidence_json = '{"kind": "controller"}'  # required fields missing
        trigger.trace_id = "not-a-trace"
        bus.publish(trigger)
        assert _spin_until(executor, lambda: any(isinstance(r, FailureRecord) for r in _records()))
        failure = next(r for r in _records() if isinstance(r, FailureRecord))
        assert (failure.source, failure.evidence, failure.trace_id) == ("hal", None, None)
    finally:
        executor.remove_node(node)
        executor.remove_node(helper)
        node.destroy_node()
        helper.destroy_node()


class _Graph:
    """A recorder plus a helper publishing on the failure bus and the latched status topic."""

    def __init__(self, name: str) -> None:
        self.node = ComplianceRecorderNode(node_name=name)
        self.helper = rclpy.create_node(f"{name}_helper")
        self.bus = self.helper.create_publisher(FailureTrigger, "/openral/failure/safety", 50)
        self.status = self.helper.create_publisher(
            SafetyStatus,
            "/openral/safety_status",
            QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=1,
            ),
        )
        #: How many the recorder has worked through: a busy machine needs more turns for one.
        self.statuses = 0
        on_status = self.node._on_safety_status

        def counted(msg: SafetyStatus) -> None:
            on_status(msg)
            self.statuses += 1

        # Subscribed when it is configured.
        self.node._on_safety_status = counted  # type: ignore[method-assign]  # reason: a counter
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.executor.add_node(self.helper)

    def bring_up(self) -> None:
        assert self.node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        assert self.node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        self.executor.spin_once(timeout_sec=0.2)

    def publish_status(
        self,
        *,
        latched: bool,
        drop_reason: int = SafetyStatus.DROP_NONE,
        stop_epoch: int = 0,
        detail: str = "",
    ) -> None:
        msg = SafetyStatus(stop_epoch=stop_epoch, detail=detail)
        msg.latched = latched
        msg.drop_reason = drop_reason
        before = self.statuses
        self.status.publish(msg)
        assert _spin_until(self.executor, lambda: self.statuses > before)

    def start_kernel(self, estops: list[Any]) -> None:
        """From now on report every stop heard, as the kernel does: latched, with its count."""

        def report() -> None:
            self.status.publish(
                SafetyStatus(
                    latched=len(estops) > before,
                    drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP,
                    stop_epoch=100 + len(estops),
                )
            )

        before = len(estops)
        report()
        self.reports = self.helper.create_timer(0.1, report)

    def publish_failure(self, kind: int, evidence_json: str = "") -> None:
        msg = FailureTrigger()
        msg.kind = kind
        msg.severity = FailureTrigger.SEVERITY_ABORT
        msg.evidence_json = evidence_json
        self.bus.publish(msg)

    def close(self) -> None:
        self.executor.remove_node(self.node)
        self.executor.remove_node(self.helper)
        self.node.destroy_node()
        self.helper.destroy_node()


def _stops() -> list[SafetyStopRecord]:
    return [r for r in _records() if isinstance(r, SafetyStopRecord)]


def test_estop_latch_before_its_trigger_still_names_the_human(ros_context: None) -> None:
    """The forwarder publishes /openral/estop before its FailureTrigger: wait for the cause."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_estop_order")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _stops() == []  # waiting for the cause, not guessing "kernel"
        g.publish_failure(
            FailureTrigger.KIND_HUMAN, '{"kind": "human", "actor": "pendant", "reason": "x"}'
        )
        assert _spin_until(g.executor, lambda: len(_stops()) == 1)
        (stop,) = _stops()
        human = next(r for r in _records() if isinstance(r, FailureRecord))
        assert stop.trigger_source == "human"
        assert stop.parent_record_id == human.record_id
        assert stop.ts_ns < human.ts_ns  # stamped when the latch arrived
    finally:
        g.close()


_HUMAN = '{"kind": "human", "actor": "pendant", "reason": "x"}'


def test_a_trigger_that_arrives_seconds_late_still_names_the_person(ros_context: None) -> None:
    """The finisher of an ending source sends it up to about 5 s after the stop.

    The stop itself is in the record after 2 s: the power may be cut before the person is known."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_seconds_late")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _spin_until(g.executor, lambda: bool(_stops()), timeout_s=2.5)
        _spin_until(g.executor, lambda: False, timeout_s=1.5)
        g.publish_failure(FailureTrigger.KIND_HUMAN, _HUMAN)
        assert _spin_until(g.executor, lambda: len(_stops()) == 2)
        first, second = _stops()
        assert (first.trigger_source, first.parent_record_id) == ("kernel", None)
        person = next(r for r in _records() if isinstance(r, FailureRecord))
        assert (second.trigger_source, second.parent_record_id) == ("human", person.record_id)
        assert (second.ts_ns, second.drop_reason) == (first.ts_ns, first.drop_reason)
    finally:
        g.close()


def test_a_trigger_after_the_reset_no_longer_names_a_stop_written_long_ago(
    ros_context: None,
) -> None:
    """It can be the next stop's, whose status is read after it."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_after_reset")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _spin_until(g.executor, lambda: bool(_stops()), timeout_s=2.5)
        g.publish_status(latched=False)
        g.publish_failure(FailureTrigger.KIND_HUMAN, _HUMAN)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _spin_until(g.executor, lambda: len(_stops()) == 2)
        assert [s.trigger_source for s in _stops()] == ["kernel", "human"]
    finally:
        g.close()


@pytest.mark.parametrize("evidence_json", ['{"actor": ["x"]}', '{"actor": "\\ud800"}'])
def test_unreadable_evidence_costs_only_the_evidence(ros_context: None, evidence_json: str) -> None:
    """The stop still names a person, and the recorder goes on."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_odd_actor")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        g.publish_failure(FailureTrigger.KIND_HUMAN, evidence_json)
        assert _spin_until(g.executor, lambda: bool(_stops()))
        assert (_stops()[0].trigger_source, _stops()[0].evidence) == ("human", None)
    finally:
        g.close()


def test_what_waited_during_a_hold_up_is_recorded_without_a_cause_or_a_person(
    ros_context: None, capfd: pytest.CaptureFixture[str]
) -> None:
    """Two stops and two resets came while the recorder waited for the disk. All are in the record;
    who did which cannot be known from the order they are read in. The next stop has its person."""
    from openral_compliance.recorder_node import OPERATOR_ACTION_TOPIC
    from openral_msgs.msg import OperatorAction

    _EXPORTER.clear()
    g = _Graph("compliance_recorder_held_up")
    actions = g.helper.create_publisher(OperatorAction, OPERATOR_ACTION_TOPIC, 10)

    def send(**status: Any) -> None:
        if not status["latched"]:
            actions.publish(OperatorAction(action="estop_reset", channel_label="cli"))
        g.status.publish(SafetyStatus(**status))
        time.sleep(0.3)  # the recorder takes nothing meanwhile

    external = {"latched": True, "drop_reason": SafetyStatus.DROP_EXTERNAL_ESTOP}
    try:
        g.bring_up()
        g.publish_status(latched=False)
        assert _spin_until(g.executor, lambda: actions.get_subscription_count() == 1)
        g.publish_failure(FailureTrigger.KIND_HUMAN, _HUMAN)
        send(**external)
        send(latched=False)
        g.publish_failure(FailureTrigger.KIND_TIMEOUT)
        send(**external)
        send(latched=False)
        assert _spin_until(g.executor, lambda: len(_interventions()) == 2), _records()
        assert [(s.trigger_source, s.parent_record_id) for s in _stops()] == [("kernel", None)] * 2
        assert [i.channel for i in _interventions()] == ["unknown"] * 2
        failures = [r for r in _records() if isinstance(r, FailureRecord)]
        assert [f.failure_kind for f in failures] == [
            FailureTrigger.KIND_HUMAN,
            FailureTrigger.KIND_TIMEOUT,
        ]
        _spin_until(g.executor, lambda: False, timeout_s=0.8)
        g.publish_failure(FailureTrigger.KIND_HUMAN, _HUMAN)
        g.publish_status(**external)
        assert _spin_until(g.executor, lambda: len(_stops()) == 3)
        assert _stops()[2].trigger_source == "human"
    finally:
        g.close()
    assert capfd.readouterr().err.count("compliance.held_up") == 1


def test_a_stop_read_before_a_hold_up_is_not_named_after_it(ros_context: None) -> None:
    """The first stop is read in time. Its cause, or the next stop's, is read after the hold-up."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_slow_write")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        time.sleep(1.2)
        g.status.publish(SafetyStatus(latched=False))
        g.publish_failure(FailureTrigger.KIND_HUMAN, _HUMAN)
        time.sleep(0.1)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _spin_until(g.executor, lambda: len(_stops()) == 2)
        assert [s.trigger_source for s in _stops()] == ["kernel", "kernel"]
        assert len(_interventions()) == 1
    finally:
        g.close()


def test_a_stop_and_a_reset_are_recorded_while_the_clock_stands_still(ros_context: None) -> None:
    """A paused simulation, or a wall clock that was set back: the wait must still end."""
    from rclpy.parameter import Parameter

    _EXPORTER.clear()
    g = _Graph("compliance_recorder_clock_stands")
    try:
        g.node.set_parameters([Parameter("use_sim_time", value=True)])  # and nobody has a /clock
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        g.publish_status(latched=False)
        assert _spin_until(g.executor, lambda: _stops() and _interventions(), timeout_s=8.0)
        assert _stops()[0].trigger_source == "kernel"
    finally:
        g.close()


def test_an_unrelated_recent_failure_is_not_the_cause(ros_context: None) -> None:
    """A workspace warning just before a collision latch is not its cause."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_unrelated")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_failure(FailureTrigger.KIND_WORKSPACE)
        assert _spin_until(
            g.executor, lambda: any(isinstance(r, FailureRecord) for r in _records())
        )
        g.publish_status(latched=True, drop_reason=SafetyStatus.KIND_COLLISION)
        assert _spin_until(
            g.executor, lambda: len(_stops()) == 1, timeout_s=STOP_EXPLAIN_WINDOW_S + 2.0
        )
        (stop,) = _stops()
        assert (stop.parent_record_id, stop.evidence, stop.trigger_source) == (None, None, "kernel")
    finally:
        g.close()


def test_replayed_latch_and_inactive_node_record_nothing(ros_context: None) -> None:
    """A latch replayed at configure is not a new stop; nothing records before activate."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_replay")
    try:
        g.status.publish(SafetyStatus(latched=True, drop_reason=SafetyStatus.KIND_COLLISION))
        assert g.node.trigger_configure() == TransitionCallbackReturn.SUCCESS
        g.executor.spin_once(timeout_sec=0.3)
        g.publish_failure(FailureTrigger.KIND_COLLISION)
        # One spin runs one callback, and the replayed status has two readers here.
        _spin_until(g.executor, lambda: False, timeout_s=0.5)
        assert _records() == []  # INACTIVE: no session, no records
        assert g.node.trigger_activate() == TransitionCallbackReturn.SUCCESS
        g.executor.spin_once(timeout_sec=0.3)
        assert [type(r) for r in _records()] == [SessionRecord, SoftwareInventoryRecord]
        g.node.close_session()  # what main() does on SIGINT
        session_end = _records()[-1]
        assert isinstance(session_end, SessionRecord) and session_end.end_ts_ns is not None
        g.node.close_session()  # idempotent
        assert len(_records()) == 3
    finally:
        g.close()


def test_an_out_of_range_severity_is_logged_not_fatal(ros_context: None) -> None:
    """A producer bug on one trigger must not end the recorder; the next one records."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_bad_severity")
    try:
        g.bring_up()
        bad = FailureTrigger()
        bad.kind = FailureTrigger.KIND_COLLISION
        bad.severity = 9  # SEVERITY_* stops at 3 (ABORT)
        g.bus.publish(bad)
        g.executor.spin_once(timeout_sec=0.3)
        g.publish_failure(FailureTrigger.KIND_HUMAN)
        assert _spin_until(
            g.executor, lambda: any(isinstance(r, FailureRecord) for r in _records())
        )
        (failure,) = [r for r in _records() if isinstance(r, FailureRecord)]
        assert failure.failure_kind == FailureTrigger.KIND_HUMAN
    finally:
        g.close()


def test_the_recorder_writes_the_on_robot_log(
    ros_context: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With $OPENRAL_COMPLIANCE_DIR set, every record also lands in a verifiable log (#469)."""
    from openral_core import RetentionClass
    from openral_observability.compliance_log import records, verify

    monkeypatch.setenv("OPENRAL_COMPLIANCE_DIR", str(tmp_path))
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_log")
    try:
        g.bring_up()
        g.publish_failure(FailureTrigger.KIND_HUMAN)
        assert _spin_until(
            g.executor, lambda: any(isinstance(r, FailureRecord) for r in _records())
        )
        g.node.close_session()
    finally:
        g.close()
    assert verify(tmp_path) == []
    (inventory,) = records(tmp_path, RetentionClass.MR_TRACE_5Y)
    assert isinstance(inventory, SoftwareInventoryRecord)
    sessions = list(records(tmp_path, RetentionClass.AI_LOG_6M))
    assert sum(isinstance(r, SessionRecord) for r in sessions) == 2  # start and end
    assert sum(isinstance(r, FailureRecord) for r in sessions) == 1


def _interventions() -> list[Any]:
    from openral_core import InterventionRecord

    return [r for r in _records() if isinstance(r, InterventionRecord)]


def _announce(
    g: _Graph, action: str, *, channel: str, actor_id: str = "", detail: str = ""
) -> None:
    from openral_compliance.recorder_node import OPERATOR_ACTION_TOPIC
    from openral_msgs.msg import OperatorAction

    def taken() -> int:  # recorded at once, or kept for the reset it explains
        return len(g.node._actions) + len(_interventions())

    pub = g.helper.create_publisher(OperatorAction, OPERATOR_ACTION_TOPIC, 10)
    assert _spin_until(g.executor, lambda: pub.get_subscription_count() == 1)
    msg = OperatorAction()
    msg.action = action
    msg.channel_label = channel
    msg.actor_id = actor_id
    msg.detail = detail
    before = taken()
    pub.publish(msg)
    assert _spin_until(g.executor, lambda: taken() > before)


def test_an_announced_reset_is_attributed(ros_context: None) -> None:
    """`openral estop reset --operator` announces, then the latch clears: one attributed record."""
    from openral_core import pseudonymous_actor_id

    _EXPORTER.clear()
    g = _Graph("compliance_recorder_reset_announced")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        actor = pseudonymous_actor_id("alice", "deployer-key")
        _announce(g, "estop_reset", channel="cli", actor_id=actor)
        g.publish_status(latched=False)
        assert _spin_until(g.executor, lambda: len(_interventions()) == 1)
        (reset,) = _interventions()
        assert reset.intervention_kind == "estop_reset"
        assert (reset.channel, reset.legitimate, reset.actor.actor_id) == ("cli", True, actor)
    finally:
        g.close()


def test_an_unannounced_reset_is_recorded_unattributed(ros_context: None) -> None:
    """A `ros2 service call` reset nobody announced: recorded, legitimacy unknown."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_reset_unannounced")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.KIND_COLLISION)
        g.publish_status(latched=False)
        assert _interventions() == []  # waiting for someone to say who
        assert _spin_until(
            g.executor, lambda: len(_interventions()) == 1, timeout_s=STOP_EXPLAIN_WINDOW_S + 2.0
        )
        (reset,) = _interventions()
        assert (reset.channel, reset.legitimate) == ("unknown", None)
        assert reset.actor.channel_label == "unattributed"
    finally:
        g.close()


@pytest.mark.parametrize("announced", ["before", "after", ""])
def test_a_stop_and_reset_between_two_statuses_is_recorded(
    ros_context: None, announced: str
) -> None:
    """The recorder missed both; the kernel's stop count tells it. A person's reset too, if said.

    The announcement may come before or after the status. Without one it records only what it
    knows: the count moved.
    """
    from openral_core import pseudonymous_actor_id

    _EXPORTER.clear()
    g = _Graph(f"compliance_recorder_missed_stop_{announced}")
    try:
        g.bring_up()
        g.publish_status(latched=False, stop_epoch=100)
        g.publish_status(latched=False, stop_epoch=100)  # the 1 Hz republish
        assert _stops() == []
        actor = pseudonymous_actor_id("alice", "deployer-key")
        if announced == "before":
            _announce(g, "estop_reset", channel="cli", actor_id=actor)
        g.node._log_failure_stopped = True  # its own stop may be the one it did not see latch
        g.publish_failure(FailureTrigger.KIND_COLLISION)  # of the missed stop
        assert _spin_until(g.executor, lambda: len(g.node._recent) == 1)
        g.publish_status(latched=False, stop_epoch=103)
        g.publish_status(latched=False, stop_epoch=103)
        (stop,) = _stops()
        assert (stop.latched, stop.drop_reason) == (True, None)
        assert "from 100 to 103" in stop.detail
        if announced == "after":
            _announce(g, "estop_reset", channel="cli", actor_id=actor)
        _spin_until(g.executor, lambda: False, timeout_s=STOP_EXPLAIN_WINDOW_S + 0.5)
        resets = [(r.intervention_kind, r.actor.actor_id) for r in _interventions()]
        assert resets == [("estop_reset", actor)] * bool(announced)
        assert "restarted" not in stop.detail
        assert not g.node._log_failure_stopped, "the next lost record must stop the machine again"
        assert len(_stops()) == 1, "the missed stop is one record"
        g.publish_status(latched=True, drop_reason=SafetyStatus.KIND_COLLISION, stop_epoch=104)
        assert _spin_until(
            g.executor, lambda: len(_stops()) == 2, timeout_s=STOP_EXPLAIN_WINDOW_S + 2.0
        ), "a stop it does see is still one record"
        assert _stops()[1].drop_reason == SafetyStatus.KIND_COLLISION
        assert _stops()[1].parent_record_id is None, "that report belongs to the missed stop"
    finally:
        g.close()


def test_a_restarted_kernel_is_not_recorded_as_a_latched_stop(ros_context: None) -> None:
    """Its count starts at its clock, in microseconds: here 5 s after the other one's."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_kernel_restart")
    try:
        g.bring_up()
        g.publish_status(latched=False, stop_epoch=100)
        g.publish_status(latched=False, stop_epoch=5_000_100)
        (stop,) = _stops()
        assert not stop.latched
        assert "restarted" in stop.detail
    finally:
        g.close()


@pytest.mark.parametrize("same_reason", [False, True])
def test_a_reset_and_a_second_stop_between_two_latched_statuses(
    ros_context: None, same_reason: bool
) -> None:
    """The kernel keeps a stop's reason until its reset, so another one is another stop. A count
    that rose under the same reason may only be a repeated stop."""
    _EXPORTER.clear()
    g = _Graph(f"compliance_recorder_missed_reset_{same_reason}".lower())
    first = SafetyStatus.KIND_COLLISION
    second = first if same_reason else SafetyStatus.KIND_WORKSPACE
    try:
        g.bring_up()
        g.publish_status(latched=False, stop_epoch=100)
        g.publish_status(latched=True, drop_reason=first, stop_epoch=101)
        g.publish_status(latched=True, drop_reason=second, stop_epoch=102)
        _spin_until(g.executor, lambda: False, timeout_s=STOP_EXPLAIN_WINDOW_S + 0.5)
        assert [s.drop_reason for s in _stops()] == ([first] if same_reason else [first, second])
        assert len(_interventions()) == (0 if same_reason else 1)
    finally:
        g.close()


@pytest.mark.parametrize("stopped_already", [False, True])
def test_a_launch_that_dies_during_a_stop_is_no_reset(
    ros_context: None, stopped_already: bool
) -> None:
    """The kernel gives the standing stop a new reason then. One more /openral/estop just before
    raises the count too, and no reset came in between."""
    _EXPORTER.clear()
    g = _Graph(f"compliance_recorder_launch_gone_{stopped_already}".lower())
    first, second = SafetyStatus.KIND_COLLISION, SafetyStatus.DROP_OUTPUT_GONE
    detail = "nobody supervises the robot" + "; stopped before that: contact" * stopped_already
    try:
        g.bring_up()
        g.publish_status(latched=False, stop_epoch=100)
        g.publish_status(latched=True, drop_reason=first, stop_epoch=101)
        g.publish_status(latched=True, drop_reason=second, stop_epoch=102, detail=detail)
        _spin_until(g.executor, lambda: False, timeout_s=STOP_EXPLAIN_WINDOW_S + 0.5)
        assert [s.drop_reason for s in _stops()] == [first, second][: 2 - stopped_already]
        assert len(_interventions()) == (not stopped_already)
    finally:
        g.close()


def test_a_late_announcement_still_attributes_and_param_set_is_recorded(
    ros_context: None,
) -> None:
    """The announcement may arrive after the latch clears; a param change is an intervention."""
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_reset_late")
    try:
        g.bring_up()
        g.publish_status(latched=False)
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        g.publish_status(latched=False)
        _announce(g, "estop_reset", channel="dashboard", actor_id="not-a-hash")
        _announce(g, "param_set", channel="dashboard", detail="/openral_reasoner:temperature")
        assert _spin_until(g.executor, lambda: len(_interventions()) == 2)
        reset, param = sorted(_interventions(), key=lambda r: r.intervention_kind)
        # An anonymous claim (no key, or a malformed id) proves nothing: legitimacy unknown.
        assert (reset.channel, reset.legitimate, reset.actor.actor_id) == ("dashboard", None, None)
        assert param.legitimate is None
        assert (param.intervention_kind, param.diff_ref) == (
            "param_set",
            "/openral_reasoner:temperature",
        )
    finally:
        g.close()


def test_dashboard_actions_are_override_interventions(ros_context: None) -> None:
    """An announced E-STOP, prompt, skill run (ADR-0129) or jog step is an attributed `override`."""
    from openral_core import pseudonymous_actor_id

    _EXPORTER.clear()
    g = _Graph("compliance_recorder_dashboard_actions")
    try:
        g.bring_up()
        actor = pseudonymous_actor_id("user-7f3a", "deployer-key")
        _announce(g, "estop", channel="remote", actor_id=actor, detail="jti=abc")
        _announce(g, "prompt", channel="dashboard")
        _announce(g, "skill_execute", channel="remote", actor_id=actor, detail="OpenRAL/rskill-x")
        _announce(g, "jog", channel="cli", detail="joint4 -0.02")  # #847: a jog step
        assert _spin_until(g.executor, lambda: len(_interventions()) == 4)
        by_ref = {r.diff_ref: r for r in _interventions()}
        assert set(by_ref) == {
            "estop:jti=abc",
            "prompt",
            "skill_execute:OpenRAL/rskill-x",
            "jog:joint4 -0.02",
        }
        assert {r.intervention_kind for r in by_ref.values()} == {"override"}
        estop = by_ref["estop:jti=abc"]
        assert (estop.channel, estop.legitimate, estop.actor.actor_id) == ("remote", True, actor)
        assert by_ref["prompt"].legitimate is None
    finally:
        g.close()


def _quiet(g: _Graph, estops: list[Any]) -> bool:
    """Whether no further stop arrives for well over the repeat period."""
    g.executor.spin_once(timeout_sec=0.05)
    heard = len(estops)
    return not _spin_until(g.executor, lambda: len(estops) > heard, timeout_s=0.8)


def test_a_log_it_cannot_write_stops_the_machine_once(
    ros_context: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hazard-log entry (#468): no evidence, no motion. One stop per failure episode."""
    import os

    from openral_core import ControllerEvidence
    from std_msgs.msg import Empty

    monkeypatch.setenv("OPENRAL_COMPLIANCE_DIR", str(tmp_path))
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_log_fails")
    estops: list[Any] = []
    triggers: list[Any] = []
    g.helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
    g.helper.create_subscription(FailureTrigger, "/openral/failure/safety", triggers.append, 50)
    try:
        g.bring_up()
        if os.geteuid() == 0:
            pytest.skip("running as root: a read-only directory is still writable")
        for path in tmp_path.rglob("*"):  # a full disk, as far as appends are concerned
            os.chmod(path, 0o500 if path.is_dir() else 0o400)
        g.publish_failure(FailureTrigger.KIND_WORKSPACE)
        g.publish_failure(FailureTrigger.KIND_WORKSPACE)
        # Repeated until the kernel has it, which is not running yet.
        assert _spin_until(g.executor, lambda: len(estops) >= 3)
        g.start_kernel(estops)
        assert _spin_until(
            g.executor, lambda: g.node._stop is not None and not g.node._stop.pending
        )
        assert _quiet(g, estops)  # its own trigger also fails to log, and does not re-stop
        ours = [t for t in triggers if t.kind == FailureTrigger.KIND_CONTROLLER]
        assert len(ours) == 1
        evidence = ControllerEvidence.model_validate_json(ours[0].evidence_json)
        assert evidence.state == "log_write_failed"

        # The operator resets while the disk is still full: the reset cannot be recorded, so
        # the machine stops again (no evidence, no motion).
        before = len(estops)
        g.reports.cancel()
        g.publish_status(latched=False)
        assert _spin_until(
            g.executor, lambda: len(estops) > before, timeout_s=STOP_EXPLAIN_WINDOW_S + 2.0
        )
    finally:
        for path in [tmp_path, *tmp_path.rglob("*")]:
            os.chmod(path, 0o700 if path.is_dir() else 0o600)
        g.close()


@pytest.mark.parametrize("stopped_again", [False, True])
def test_a_reset_does_not_delay_the_stop_for_an_unwritable_log(
    ros_context: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch, stopped_again: bool
) -> None:
    """The recorder learns from the record of the stop that the log is gone: 2 s after the stop,
    or at the next stop. A reset nobody announced, 1.5 s after the stop, must not put that off."""
    import shutil

    from std_msgs.msg import Empty

    root = tmp_path / "log"
    monkeypatch.setenv("OPENRAL_COMPLIANCE_DIR", str(root))
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_log_gone_at_stop")
    estops: list[Any] = []
    g.helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
    try:
        g.bring_up()
        g.publish_status(latched=False)
        shutil.rmtree(root)
        root.write_text("not a directory")
        stopped_s = time.monotonic()
        g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        if not stopped_again:
            _spin_until(g.executor, lambda: time.monotonic() - stopped_s > 1.5)
        g.publish_status(latched=False)
        if stopped_again:
            g.publish_status(latched=True, drop_reason=SafetyStatus.DROP_EXTERNAL_ESTOP)
        assert _spin_until(g.executor, lambda: bool(estops))
        assert time.monotonic() - stopped_s < (1.9 if stopped_again else 2.8)
    finally:
        g.close()


def test_deactivating_the_recorder_on_hardware_stops_the_machine(ros_context: None) -> None:
    """With stop_when_inactive (real hardware), a recorder that stops recording stops motion."""
    from openral_core import ControllerEvidence
    from rclpy.parameter import Parameter
    from std_msgs.msg import Empty

    _EXPORTER.clear()
    g = _Graph("compliance_recorder_deactivated")
    estops: list[Any] = []
    triggers: list[Any] = []
    g.helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
    g.helper.create_subscription(FailureTrigger, "/openral/failure/safety", triggers.append, 50)
    try:
        g.node.set_parameters([Parameter("stop_when_inactive", Parameter.Type.BOOL, True)])
        g.bring_up()
        assert g.node.trigger_deactivate() == TransitionCallbackReturn.SUCCESS

        def ours() -> list[Any]:
            return [t for t in triggers if t.kind == FailureTrigger.KIND_CONTROLLER]

        # Inactive, it goes on sending the stop until the kernel, started late, has it.
        assert _spin_until(g.executor, lambda: len(estops) >= 3 and len(ours()) == 1)
        g.start_kernel(estops)
        assert _spin_until(
            g.executor, lambda: g.node._stop is not None and not g.node._stop.pending
        )
        assert _quiet(g, estops)
        assert len(ours()) == 1
        assert ControllerEvidence.model_validate_json(ours()[0].evidence_json).state == "inactive"
    finally:
        g.close()


def test_a_missed_stop_that_cannot_be_logged_stops_the_machine_once(
    ros_context: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorder hears its own report and cannot log that either: no second stop."""
    import shutil

    root = tmp_path / "log"
    monkeypatch.setenv("OPENRAL_COMPLIANCE_DIR", str(root))
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_missed_stop_unlogged")
    triggers: list[Any] = []
    g.helper.create_subscription(FailureTrigger, "/openral/failure/safety", triggers.append, 50)

    def reported() -> int:
        return sum(isinstance(r, FailureRecord) for r in _records())

    try:
        g.bring_up()
        g.publish_status(latched=False, stop_epoch=100)
        assert _spin_until(
            g.executor,
            lambda: (
                g.node._failure_pub is not None
                and g.node._failure_pub.get_subscription_count() >= 2
            ),
            timeout_s=10.0,
        )
        shutil.rmtree(root)
        root.write_text("not a directory")
        g.publish_status(latched=False, stop_epoch=103)
        assert _spin_until(g.executor, lambda: reported() >= 1), "it heard its own report"
        _spin_until(g.executor, lambda: False, timeout_s=0.5)
        ours = [t for t in triggers if t.kind == FailureTrigger.KIND_CONTROLLER]
        assert (len(ours), reported()) == (1, 1)
    finally:
        g.close()


def test_a_vanished_log_filesystem_stops_the_machine(
    ros_context: None, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk check hits a log root that is gone: a stated stop, not a dead recorder."""
    import shutil

    from openral_core import ControllerEvidence
    from std_msgs.msg import Empty

    root = tmp_path / "log"
    monkeypatch.setenv("OPENRAL_COMPLIANCE_DIR", str(root))
    _EXPORTER.clear()
    g = _Graph("compliance_recorder_log_gone")
    estops: list[Any] = []
    triggers: list[Any] = []
    g.helper.create_subscription(Empty, "/openral/estop", estops.append, 10)
    g.helper.create_subscription(FailureTrigger, "/openral/failure/safety", triggers.append, 50)
    try:
        g.bring_up()
        shutil.rmtree(root)
        g.node._check_disk()  # the 30 s timer's callback

        def ours() -> list[Any]:
            return [t for t in triggers if t.kind == FailureTrigger.KIND_CONTROLLER]

        assert _spin_until(g.executor, lambda: len(estops) >= 1 and len(ours()) == 1)
        evidence = ControllerEvidence.model_validate_json(ours()[0].evidence_json)
        assert evidence.state == "log_unavailable"
    finally:
        g.close()

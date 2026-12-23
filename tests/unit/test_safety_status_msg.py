"""``openral_msgs/SafetyStatus`` constant contract (ADR-0096).

``SafetyStatus.drop_reason`` reuses ``FailureTrigger``'s ``KIND_*`` numbers so
one number means the same fault everywhere on the graph. ROS IDL has no
cross-message constant reuse, so the block is *redeclared* in
``SafetyStatus.msg`` — which means nothing but a test stops the two files from
drifting apart. That drift would be silent and wrong in the worst way: a
dashboard or reasoner would render (or switch on) the wrong fault kind for a
real safety stop.

This also pins the second half of the contract: the ``DROP_*`` range must stay
**disjoint** from every ``KIND_*`` value, because ADR-0096's consumers are
allowed to tell "the kernel is fault-latched" from "the kernel is dropping
because an upstream input is unavailable" from ``drop_reason`` alone, without
first reading ``latched``.

Needs the colcon ``openral_msgs`` overlay (``just ros2-build`` + ``source
install/setup.bash``); skips without it (CLAUDE.md §1.11 — never faked).
"""

from __future__ import annotations

import pytest

pytest.importorskip("openral_msgs")

from openral_msgs.msg import FailureTrigger, SafetyStatus

# Every FailureTrigger kind SafetyStatus redeclares. KIND_SUPPRESSED_SUMMARY
# (254) is deliberately absent: it is a rate-limiter roll-up marker on the
# failure *bus*, never a reason actions are being suppressed right now. So is
# KIND_OBJECT_QUERY (11, issue #418): a World State search escalation to the
# reasoner, never a kernel drop cause. Nor is KIND_GRASP_OUTCOME (12, issue
# #353): a HAL grasp miss / recovery, task evidence for the reasoner.
_SHARED_KINDS = (
    "KIND_TIMEOUT",
    "KIND_FORCE",
    "KIND_WORKSPACE",
    "KIND_PERCEPTION",
    "KIND_CRITIC",
    "KIND_SELFVERIFY",
    "KIND_HUMAN",
    "KIND_WAM",
    "KIND_REASONER_TIMEOUT",
    "KIND_CONTROLLER",
    "KIND_COLLISION",
)

_DROP_CONSTANTS = (
    "DROP_ENVELOPE_UNCONFIGURED",
    "DROP_VOXEL_UNAVAILABLE",
    "DROP_STATE_UNAVAILABLE",
    "DROP_VOXEL_OVERFLOW",
    "DROP_EXTERNAL_ESTOP",
    "DROP_ATTACHED_UNAVAILABLE",
    "DROP_ATTACHED_OVERFLOW",
    "DROP_PLACE_ADVISORY",
    "DROP_WORKSPACE_HOLD_EXHAUSTED",
    "DROP_PAYLOAD_WORLD",
    "DROP_JOG_ACTIVE",
    "DROP_JOG_REFUSED",
    "DROP_JOG_IDLE",
    "DROP_NONE",
)


# Values of retired DROP_* constants. Recorded bags still carry them, so a new
# constant must never reuse one: 101/104 were the capsule world phase's
# DROP_WORLD_UNAVAILABLE / DROP_WORLD_OVERFLOW, retired by ADR-0109.
_RESERVED_DROP_VALUES = frozenset({101, 104})


@pytest.mark.parametrize("name", _SHARED_KINDS)
def test_kind_constants_match_failure_trigger(name: str) -> None:
    """Each redeclared ``KIND_*`` carries FailureTrigger's exact number."""
    assert getattr(SafetyStatus, name) == getattr(FailureTrigger, name), (
        f"SafetyStatus.{name} drifted from FailureTrigger.{name}; one number "
        "must mean the same fault on both topics"
    )


def test_drop_constants_are_disjoint_from_kind_constants() -> None:
    """No ``DROP_*`` value may collide with any ``KIND_*`` value."""
    kinds = {getattr(SafetyStatus, name) for name in _SHARED_KINDS}
    kinds.add(FailureTrigger.KIND_SUPPRESSED_SUMMARY)
    kinds.add(FailureTrigger.KIND_OBJECT_QUERY)
    kinds.add(FailureTrigger.KIND_GRASP_OUTCOME)
    drops = {getattr(SafetyStatus, name) for name in _DROP_CONSTANTS}
    assert kinds.isdisjoint(drops), f"DROP_*/KIND_* overlap: {sorted(kinds & drops)}"
    assert len(drops) == len(_DROP_CONSTANTS), "two DROP_* constants share a value"


def test_no_drop_constant_reuses_a_reserved_value() -> None:
    """Retired ``DROP_*`` values stay retired, so old bags cannot be misread."""
    drops = {n: getattr(SafetyStatus, n) for n in dir(SafetyStatus) if n.startswith("DROP_")}
    assert set(_DROP_CONSTANTS) == set(drops), "update _DROP_CONSTANTS with the IDL"
    reused = {n: v for n, v in drops.items() if v in _RESERVED_DROP_VALUES}
    assert not reused, f"reserved DROP_* value reused: {reused}"


def test_drop_none_is_not_the_default_wire_value() -> None:
    """``DROP_NONE`` must be an explicit value, never the zero default.

    A default-initialised ``SafetyStatus`` decodes ``drop_reason == 0``, which
    is ``KIND_TIMEOUT``. Publishers therefore have to *set* ``DROP_NONE`` on
    every clear/recovery transition; a consumer must never read "all clear"
    out of an unset field.
    """
    assert SafetyStatus.DROP_NONE != 0
    assert SafetyStatus().drop_reason == 0
    assert SafetyStatus().latched is False


def test_a_publisher_that_does_not_set_never_stopped_says_maybe() -> None:
    """The default must read as "it may have been stopped": the robot then asks."""
    assert SafetyStatus().never_stopped is False


def test_never_stopped_is_the_last_field() -> None:
    """DDS carries no names: behind it, a build without it had ``station_epoch`` 1 read as True."""
    assert list(SafetyStatus.get_fields_and_field_types())[-1] == "never_stopped"


def test_message_carries_the_adr_field_set() -> None:
    """Fields exist with the ADR-0096 names and types, header included."""
    msg = SafetyStatus()
    msg.latched = True
    msg.drop_reason = SafetyStatus.DROP_STATE_UNAVAILABLE
    msg.detail = "measured joint-state seed stale"
    msg.rskill_id = "rskills/rskill-smolvla-so100"
    msg.trace_id = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    msg.header.stamp.sec = 12
    assert msg.latched is True
    assert msg.drop_reason == SafetyStatus.DROP_STATE_UNAVAILABLE
    assert msg.header.stamp.sec == 12

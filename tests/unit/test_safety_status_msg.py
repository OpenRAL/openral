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

The constant checks read the two ``.msg`` files, so they run without ROS and on the
PR that edits the IDL. The message-class checks need the colcon ``openral_msgs``
overlay (``just ros2-build`` + ``source install/setup.bash``) and skip without it
(CLAUDE.md §1.11 — never faked).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_MSG_DIR = Path(__file__).resolve().parents[2] / "packages" / "msgs" / "msg"
_CONSTANT_RE = re.compile(r"^uint8\s+([A-Z][A-Z0-9_]*)\s*=\s*(\d+)", re.MULTILINE)


def _constants(message: str) -> dict[str, int]:
    """Every ``uint8`` constant ``<message>.msg`` declares, by name."""
    text = (_MSG_DIR / f"{message}.msg").read_text(encoding="utf-8")
    return {name: int(value) for name, value in _CONSTANT_RE.findall(text)}


_STATUS = _constants("SafetyStatus")
_TRIGGER_KINDS = {n: v for n, v in _constants("FailureTrigger").items() if n.startswith("KIND_")}
_STATUS_KINDS = {n: v for n, v in _STATUS.items() if n.startswith("KIND_")}
# Everything else is a SafetyStatus-only `drop_reason`: DROP_* and HOLD_WORKSPACE.
_STATUS_ONLY = {n: v for n, v in _STATUS.items() if not n.startswith("KIND_")}

# FailureTrigger kinds SafetyStatus deliberately does not redeclare.
# KIND_SUPPRESSED_SUMMARY is a rate-limiter roll-up marker on the failure *bus*,
# never a reason actions are being suppressed right now. KIND_OBJECT_QUERY (issue
# #418) is a World State search escalation to the reasoner, never a kernel drop
# cause. KIND_GRASP_OUTCOME (issue #353) is a HAL grasp miss / recovery, task
# evidence for the reasoner.
_BUS_ONLY_KINDS = {"KIND_SUPPRESSED_SUMMARY", "KIND_OBJECT_QUERY", "KIND_GRASP_OUTCOME"}

# Values of retired DROP_* constants. Recorded bags still carry them, so a new
# constant must never reuse one: 101/104 were the capsule world phase's
# DROP_WORLD_UNAVAILABLE / DROP_WORLD_OVERFLOW, retired by ADR-0109.
_RESERVED_DROP_VALUES = frozenset({101, 104})


def test_the_scrape_found_the_constants_this_contract_is_about() -> None:
    """Guard the guard: an empty scrape would make every assertion below vacuous."""
    assert len(_STATUS_KINDS) >= 11 and len(_STATUS_ONLY) >= 15, sorted(_STATUS)
    assert {"DROP_JOG_IDLE", "DROP_NONE", "HOLD_WORKSPACE"} <= _STATUS_ONLY.keys()


def test_kind_constants_match_failure_trigger() -> None:
    """Each redeclared ``KIND_*`` carries FailureTrigger's exact number, and none is missing."""
    expected = {n: v for n, v in _TRIGGER_KINDS.items() if n not in _BUS_ONLY_KINDS}
    assert expected == _STATUS_KINDS, "one number must mean the same fault on both topics"


def test_drop_constants_are_disjoint_from_kind_constants() -> None:
    """No SafetyStatus-only value may collide with a ``KIND_*`` value or another one."""
    overlap = set(_STATUS_ONLY.values()) & set(_TRIGGER_KINDS.values())
    assert not overlap, f"DROP_*/KIND_* overlap: {sorted(overlap)}"
    assert len(set(_STATUS_ONLY.values())) == len(_STATUS_ONLY), "two constants share a value"


def test_no_drop_constant_reuses_a_reserved_value() -> None:
    """Retired ``DROP_*`` values stay retired, so old bags cannot be misread."""
    reused = {n: v for n, v in _STATUS_ONLY.items() if v in _RESERVED_DROP_VALUES}
    assert not reused, f"reserved DROP_* value reused: {reused}"


def test_the_built_message_carries_the_same_constants() -> None:
    """The colcon-built class matches the source ``.msg`` (a stale overlay does not)."""
    safety_status = pytest.importorskip("openral_msgs.msg").SafetyStatus
    assert {name: getattr(safety_status, name, None) for name in _STATUS} == _STATUS


def test_drop_none_is_not_the_default_wire_value() -> None:
    """``DROP_NONE`` must be an explicit value, never the zero default.

    A default-initialised ``SafetyStatus`` decodes ``drop_reason == 0``, which
    is ``KIND_TIMEOUT``. Publishers therefore have to *set* ``DROP_NONE`` on
    every clear/recovery transition; a consumer must never read "all clear"
    out of an unset field.
    """
    SafetyStatus = pytest.importorskip("openral_msgs.msg").SafetyStatus  # noqa: N806
    assert SafetyStatus.DROP_NONE != 0
    assert SafetyStatus().drop_reason == 0
    assert SafetyStatus().latched is False


def test_a_publisher_that_does_not_set_never_stopped_says_maybe() -> None:
    """The default must read as "it may have been stopped": the robot then asks."""
    SafetyStatus = pytest.importorskip("openral_msgs.msg").SafetyStatus  # noqa: N806
    assert SafetyStatus().never_stopped is False


def test_never_stopped_is_the_last_field() -> None:
    """DDS carries no names: behind it, a build without it had ``station_epoch`` 1 read as True."""
    SafetyStatus = pytest.importorskip("openral_msgs.msg").SafetyStatus  # noqa: N806
    assert list(SafetyStatus.get_fields_and_field_types())[-1] == "never_stopped"


def test_message_carries_the_adr_field_set() -> None:
    """Fields exist with the ADR-0096 names and types, header included."""
    SafetyStatus = pytest.importorskip("openral_msgs.msg").SafetyStatus  # noqa: N806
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

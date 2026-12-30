"""Generic ROS 2 managed lifecycle node wrapper for any HAL adapter.

Wraps any ``openral_hal.protocol.HAL`` Protocol implementation as a
``rclpy.lifecycle.LifecycleNode`` so every robot (``UR5e``,
``FrankaPanda``, ``SO100Follower``, ``OpenArm``, …) shares the same
publisher / subscriber / heartbeat / OTel-span wiring. The one ROS package
that ships the node is ``openral_hal_node``; the robot comes from the
``robot_yaml`` parameter and the launch names the node ``openral_hal_<robot_id>``.

Three ways to use this module, in decreasing preference:

1. **Manifest-driven** (preferred, issue #191):
   ``make_lifecycle_main_from_manifest`` spins up
   ``ManifestHALLifecycleNode``, which reads ``robot_yaml`` + ``hal_mode``
   ROS parameters and builds its HAL via ``openral_hal.build_hal`` —
   construction kwargs (serial ``port``, ``robot_ip``) live in the
   manifest's ``hal.parameters.defaults`` block, so adding a robot needs
   only a ``robot.yaml`` + a HAL class, no new node class.
2. **Zero-parameter HALs** (legacy): ``make_lifecycle_main`` with a
   callable returning a fresh HAL; for constructors with no ROS
   parameters.
3. **Bespoke parameterised HALs** (OpenArm cameras/viewer/MJCF scene;
   panda_mobile mobile base): subclass ``HALLifecycleNodeBase``,
   implement ``_create_hal`` plus the optional hooks
   (``_heartbeat_extra_fields``, ``on_configure_post_hal``,
   ``on_activate_post_subs``, ``on_deactivate_pre_teardown``,
   ``on_cleanup_pre_disconnect``). Tracked for collapse into (1) under
   issue #191 (Phases 2-3).

The base class owns: standard publishers (``/joint_states`` +
``~/joint_states``); standard subscribers (``/openral/safe_action``,
``/openral/estop``); the 1 Hz ``DiagnosticsHeartbeat``; the per-tick
OTel ``hal.read_state``/``hal.send_action`` spans the dashboard's Robot
State / Commands / Identity cards consume; and the estop latch
(CLAUDE.md §1.1 defense in depth).

ROS 2 imports are deferred so this module imports cleanly without a
live ROS 2 install (pure-Python CI / linting).

Lifecycle transitions:
``configure`` → e-stop subs → ``_create_hal`` + ``connect()`` → ``on_configure_post_hal``.
``activate`` → start joint-state timer + safe_action sub → ``on_activate_post_subs``.
``deactivate`` → ``on_deactivate_pre_teardown`` → stop timers / destroy subs+pubs
(the e-stop subs stay: the robot is still connected).
``cleanup`` → ``on_cleanup_pre_disconnect`` → ``disconnect()`` → destroy the e-stop subs.
``shutdown`` → force-disconnect.

Example (manifest-driven, the preferred path)::

    # packages/openral_hal_node/openral_hal_node/lifecycle_node.py:
    from openral_hal.lifecycle import make_lifecycle_main_from_manifest

    main = make_lifecycle_main_from_manifest(node_name="openral_hal_node")
    # `openral deploy sim` injects `robot_yaml` + `hal_mode=sim`; real-HAL
    # construction kwargs live in the manifest's `hal.parameters` block.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import math
import signal
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from openral_core import check_urdf_curve, curve_slope, curve_value

from openral_hal.mobile_base_bridge import describes_mobile_base, platform_owns_navigation

if TYPE_CHECKING:
    from openral_core import JointState, RobotDescription

    from openral_hal.proprio_snapshot import ProprioFrame
    from openral_hal.protocol import HAL

__all__ = [
    "URDF_JOINT_UNITS_UNSET",
    "HALLifecycleNodeBase",
    "ManifestHALLifecycleNode",
    "decode_action_chunk",
    "grasp_trigger_state",
    "joint_state_republish_stamp_ns",
    "make_lifecycle_main",
    "make_lifecycle_main_from_manifest",
    "sim_attachment_heartbeat",
    "spin_until_shutdown",
    "twin_jaw_evidence_timeout_s",
    "urdf_joint_units",
    "urdf_named_joint_state",
]


# A HAL sample older than this on the wall clock is not a sample from this run's
# clock domain (a sim HAL stamping sim-elapsed time, a HAL with a hardware epoch);
# its age cannot be carried over, so the republish keeps the node's own now.
_MAX_CARRIED_SAMPLE_AGE_NS = 5_000_000_000
# How long a signal-ended HAL process may take to disconnect before it is killed. Real: longer
# than the slowest bus that still works (SO-100: 12 torque writes, 6 tries of 50 ms each, 3.6 s).
# Sim: a simulator may close slowly, but within the 12 s ``openral deploy`` waits before SIGKILL.
_REAL_DISCONNECT_LIMIT_S = 5.0
_SIM_DISCONNECT_LIMIT_S = 10.0
# The same while an arm is lowered first. Not needed for the arm, which another process lowers,
# but for hearing an e-stop meanwhile. Below the 10 s after which ``ros2 launch`` kills.
# The HAL cuts torque itself after 6 s when the torque watcher hangs, which may take 3.6 s.
_LOWERING_EXIT_LIMIT_S = 9.8
_LOWERING_POLL_S = 0.05
_SELF_FILTER_PERIOD_HANDOFF_TIMEOUT_ATTEMPTS = 50  # 10 s at the 0.2 s retry interval


class _ParameterSetResult(Protocol):
    successful: bool
    reason: str


class _AtomicParameterUpdateResponse(Protocol):
    result: _ParameterSetResult


class _AtomicParameterUpdateFuture(Protocol):
    def result(self) -> _AtomicParameterUpdateResponse: ...

    def add_done_callback(
        self, callback: Callable[[_AtomicParameterUpdateFuture], None]
    ) -> None: ...


#: Each grade of the graded goal: ``std_msgs/String`` JSON
#: ``{"prompt", "grade", "score", "require_released"}``.
PLACEMENT_GRADE_TOPIC = "/openral/sim/placement_grade"

#: The rSkill runner's switch of a twin's arm gravity feed-forward: ``std_msgs/Bool``,
#: ``False`` while a skill trained without it runs (manifest ``gravity_compensation``).
GRAVITY_COMPENSATION_TOPIC = "/openral/sim/gravity_compensation"


def joint_state_republish_stamp_ns(
    node_now_ns: int,
    sample_stamp_ns: int,
    *,
    wall_now_ns: int | None = None,
    sim_time_ns: int | None = None,
) -> int:
    """Stamp for the HAL's ``~/joint_states`` republish: the time the sample shows.

    A sample on the node's own sim clock (``sim_time_ns``: the post-step frame's sim
    time, when this node publishes ``/clock`` from those same frames) is stamped with
    that sim time, exactly. Its wall-clock age must not be used there: a sim slower than
    real time republishes one frame several times, and subtracting each republish's
    growing WALL age from the SIM clock labelled one pose with stamps reaching back
    seconds (issue #418 run sf_dr2, Isaac at ~0.13x real time: 0.07-2.0 s early, 689 of
    1639 samples out of order). The robot self-filter, which poses the arm at a cloud's
    stamp from these samples, then posed it at another instant and kept its returns.

    Otherwise a HAL's ``JointState.stamp_ns`` is wall-clock (``time.time_ns``) while the
    node's clock may differ, so the absolute stamp cannot be copied; the sample's AGE
    can: consumers that pair joint states with other sensors by stamp (the robot
    self-filter's ``max_joint_state_skew_s``) then see a stale sample as stale, instead
    of as fresh at every republish. An age that is negative or implausibly large
    (another clock domain) falls back to ``node_now_ns``, the previous behaviour.

    Args:
        node_now_ns: The node clock's now, in nanoseconds.
        sample_stamp_ns: The HAL's ``JointState.stamp_ns``.
        wall_now_ns: Wall-clock now; ``time.time_ns()`` when omitted.
        sim_time_ns: The sample's sim time when the node's clock IS that sim clock,
            else ``None``.

    Returns:
        The stamp to publish, in the node's clock domain.

    Example:
        >>> joint_state_republish_stamp_ns(10_000_000_000, 900, wall_now_ns=1_000)
        9999999900
        >>> joint_state_republish_stamp_ns(10_000_000_000, 0, wall_now_ns=1_000)
        10000000000
        >>> joint_state_republish_stamp_ns(10_000_000_000, 900, sim_time_ns=9_800_000_000)
        9800000000
    """
    import time

    if sim_time_ns is not None and sim_time_ns > 0:
        return int(sim_time_ns)
    wall = time.time_ns() if wall_now_ns is None else wall_now_ns
    age = wall - int(sample_stamp_ns)
    if sample_stamp_ns <= 0 or age < 0 or age > min(_MAX_CARRIED_SAMPLE_AGE_NS, node_now_ns):
        return node_now_ns
    return node_now_ns - age


def grasp_trigger_state(state: JointState, sim_time_ns: int | None) -> JointState:
    """The joint state the grasp trigger folds in: re-stamped on the sim clock when there is one.

    The trigger's windows (``PositionStallConfig.settle_s`` / ``consecutive_s`` /
    ``max_gap_s``) are seconds of *sample* time. A sim-attached HAL stamps its post-step
    read with wall time, so a sim running slower than real time spreads its 1/60 s
    physics steps over wall gaps longer than ``max_gap_s``: every step restarted the
    trigger's history and the jaw never read as settled (LeIsaac PickOrange deploy sim,
    ~0.13x real time, 2026-10-16). Stamping the snapshot with its step's
    ``ProprioFrame.sim_time_ns`` (cross-reset monotonic) measures the windows in the
    physics' own time; a re-read of the same frame keeps the same stamp and is still
    dropped as a repeat. A real HAL (``sim_time_ns`` ``None``) is returned unchanged,
    and the ``~/joint_states`` republish always uses the HAL's own stamp.

    Args:
        state: The HAL snapshot.
        sim_time_ns: The frame's sim time, or ``None`` off the sim clock.

    Returns:
        ``state`` itself, or a copy whose ``stamp_ns`` is ``sim_time_ns``.

    Example:
        >>> from openral_core import JointState
        >>> s = JointState(name=["gripper"], position=[0.3], stamp_ns=1_700_000_000_000_000_000)
        >>> grasp_trigger_state(s, 8_150_000_000).stamp_ns
        8150000000
        >>> grasp_trigger_state(s, None) is s
        True
    """
    if sim_time_ns is None:
        return state
    return state.model_copy(update={"stamp_ns": int(sim_time_ns)})


def urdf_named_joint_state(
    msg: Any,  # noqa: ANN401  # reason: sensor_msgs/JointState is imported only on the ROS path
    urdf_names: Sequence[str],
    scales: Sequence[float] = (),
    offsets: Sequence[float] = (),
    curves: Sequence[Sequence[Sequence[float]] | None] = (),
) -> Any:  # noqa: ANN401  # reason: as above
    """A copy of a manifest-named ``JointState`` under the URDF's joint names and units.

    ``urdf_names`` is parallel to the manifest joints (``resolver.urdf_joint_map``); a
    joint the URDF does not declare (``""``) is left out, and a message whose names are
    not the manifest's in order is renamed by position only where the lengths agree (the
    HAL always publishes all its joints, in manifest order). ``scales`` / ``offsets``
    (parallel too; empty = identity) put each position in its URDF joint's unit —
    ``scale * q + offset``, the manifest's mimic map for a fraction-unit gripper — and
    each velocity times ``scale``; effort is passed through. ``curves`` (parallel; empty
    or ``None`` = none) is each joint's ``JointSpec.urdf_curve``, applied first:
    ``scale * curve(q) + offset``, velocity ``scale * curve'(q) * qd`` (issue #533).
    ``msg`` is not modified: ``/joint_states`` keeps the manifest units every other
    consumer reads.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> m = NS(header=None, name=["a", "b"], position=[1.0, 0.5], velocity=[], effort=[])
        >>> out = urdf_named_joint_state(m, ["robot_a", "jaw"], [1.0, 2.0], [0.0, 0.1])
        >>> out.name, list(out.position), list(m.position)
        (['robot_a', 'jaw'], [1.0, 1.1], [1.0, 0.5])
    """
    out = copy.copy(msg)
    keep = [i for i, name in enumerate(urdf_names) if name and i < len(msg.name)]
    scale = list(scales) or [1.0] * len(urdf_names)
    offset = list(offsets) or [0.0] * len(urdf_names)
    curve = list(curves) or [None] * len(urdf_names)
    has_q = len(msg.position) == len(msg.name)

    def _u(i: int, q: float) -> float:
        points = curve[i]
        return q if not points else curve_value(points, q)

    def _gain(i: int) -> float:
        points = curve[i]
        if not points:
            return scale[i]
        # A curved jaw's rate needs its position; none published = no rate.
        return scale[i] * curve_slope(points, msg.position[i]) if has_q else math.nan

    def _pick(values: Sequence[float], *, affine: bool, rate: bool = False) -> list[float]:
        if len(values) != len(msg.name):
            return []
        if affine:
            return [scale[i] * _u(i, values[i]) + offset[i] for i in keep]
        if rate:
            return [_gain(i) * values[i] for i in keep]
        return [values[i] for i in keep]

    out.name = [urdf_names[i] for i in keep]
    out.position = _pick(msg.position, affine=True)
    out.velocity = _pick(msg.velocity, affine=False, rate=True)
    out.effort = _pick(msg.effort, affine=False)
    return out


#: Default of the ``urdf_joint_scales`` / ``urdf_joint_offsets`` parameters: "unset".
#: An empty list has no ROS parameter type, and NaN is never a real scale or offset.
URDF_JOINT_UNITS_UNSET: tuple[float, ...] = (math.nan,)


def urdf_joint_units(
    n_joints: int, scales: Sequence[float], offsets: Sequence[float]
) -> tuple[list[float], list[float]]:
    """The per-joint ``(scales, offsets)`` from the HAL's ``urdf_joint_*`` parameters.

    Each array is ``URDF_JOINT_UNITS_UNSET`` (expanded to ``1.0`` / ``0.0`` per joint)
    or one value per joint, zeros included.

    Raises:
        ROSConfigError: A set array does not have ``n_joints`` entries.

    Example:
        >>> urdf_joint_units(2, [1.0, 1.74533], URDF_JOINT_UNITS_UNSET)
        ([1.0, 1.74533], [0.0, 0.0])
    """

    def _unset(values: Sequence[float]) -> bool:
        return len(values) == 1 and math.isnan(values[0])

    out_scales = [1.0] * n_joints if _unset(scales) else list(scales)
    out_offsets = [0.0] * n_joints if _unset(offsets) else list(offsets)
    if not len(out_scales) == len(out_offsets) == n_joints:
        from openral_core.exceptions import ROSConfigError

        raise ROSConfigError(
            f"urdf_joint_scales / urdf_joint_offsets have {len(out_scales)} / "
            f"{len(out_offsets)} entries; urdf_joint_names has {n_joints}."
        )
    return out_scales, out_offsets


def urdf_joint_curves(
    n_joints: int, flat: Sequence[float]
) -> list[tuple[tuple[float, float], ...] | None]:
    """Each joint's calibration curve from the HAL's ``urdf_joint_curves`` parameter.

    ``flat`` is ``URDF_JOINT_UNITS_UNSET`` / empty (no curves: ``[]``) or
    ``UrdfJointMap.curves_param``'s layout: per joint ``[n, x0, u0, …]``, ``n = 0`` for none.

    Raises:
        ROSConfigError: The layout does not cover exactly ``n_joints`` joints, or a curve
            ``JointSpec.urdf_curve`` would refuse.

    Example:
        >>> urdf_joint_curves(2, [0.0, 2.0, 0.0, 0.8, 1.0, 0.0])
        [None, ((0.0, 0.8), (1.0, 0.0))]
    """
    from openral_core.exceptions import ROSConfigError

    if not flat or (len(flat) == 1 and math.isnan(flat[0])):
        return []
    out: list[tuple[tuple[float, float], ...] | None] = []
    k = 0
    try:
        while k < len(flat):
            n = int(flat[k])
            if n != flat[k] or n < 0 or k + 1 + 2 * n > len(flat):
                raise ValueError(f"bad point count {flat[k]!r} at index {k}")
            pts = tuple((float(flat[k + 1 + 2 * p]), float(flat[k + 2 + 2 * p])) for p in range(n))
            if pts:
                check_urdf_curve(pts, f"urdf_joint_curves[{len(out)}]")
            out.append(pts or None)
            k += 1 + 2 * n
    except ValueError as exc:
        raise ROSConfigError(f"urdf_joint_curves is invalid: {exc}") from exc
    if len(out) != n_joints:
        raise ROSConfigError(
            f"urdf_joint_curves covers {len(out)} joints; urdf_joint_names has {n_joints}."
        )
    return out


def _kernel_link_names(names: Sequence[str]) -> list[str] | None:
    """The ``attachment_kernel_link_names`` parameter: ``["*"]`` (its default) is "not given"."""
    return None if list(names) == ["*"] else list(names)


def sim_attachment_heartbeat(*, hal_mode: str, vision_attachment_enabled: bool) -> bool:
    """Whether ``SimSensorBridge`` may heartbeat "nothing attached, fresh".

    That heartbeat is the exact truth only for a simulated HAL with no attach
    mechanics. On a real arm no evidence backs it: something can be in the jaws
    and the kernel would certify motion against an empty payload set. So it is
    sim-only, and even there it yields to the vision attachment leg, which is
    the attachment authority on the same latched topic when enabled. A real arm
    without the vision leg then publishes no attachment state at all, and the
    kernel's attached-payload check (when on) fails closed instead of trusting
    a claim nobody measured.

    Args:
        hal_mode: The node's ``hal_mode`` parameter (``"sim"`` or ``"real"``).
        vision_attachment_enabled: The node's ``vision_attachment_enabled``.

    Returns:
        ``True`` only for ``hal_mode == "sim"`` with the vision leg off.

    Example:
        >>> sim_attachment_heartbeat(hal_mode="sim", vision_attachment_enabled=False)
        True
        >>> sim_attachment_heartbeat(hal_mode="real", vision_attachment_enabled=False)
        False
    """
    return hal_mode == "sim" and not vision_attachment_enabled


def twin_jaw_evidence_timeout_s(
    *,
    hal_mode: str,
    hal_idle_steps: bool,
    idle_hold_s: object,
    configured_s: float,
    rate_hz: float,
) -> float | None:
    """The vision leg's jaw-evidence timeout on the idle-stepping sim twin; ``None`` elsewhere.

    The MuJoCo twin stamps joint states only when an action or an idle step captures
    them, and the idle stepper holds off for ``idle_hold_s`` while a skill pauses
    between VLA chunks — a shorter timeout withholds the attachment heartbeat on
    every re-inference pause. So on the twin the timeout is raised to span that hold
    (never lowered) and the evidence run spans gaps shorter than it. Anywhere else —
    ``hal_mode`` ``"real"`` (whose node also carries a ``SimSensorBridge``), or a sim
    HAL with no ``idle_step`` — returns ``None``: the configured timeout stands and
    a sample gap resets the run, so a dead jaw channel ages out inside the kernel's
    attached deadline.

    Args:
        hal_mode: The node's ``hal_mode`` parameter.
        hal_idle_steps: Whether the HAL exposes a callable ``idle_step``.
        idle_hold_s: The sensor bridge's ``idle_hold_s`` (anything not a float: no twin).
        configured_s: ``vision_attachment_evidence_timeout_s``.
        rate_hz: The joint-state rate the node reads at.

    Returns:
        The twin's timeout, or ``None`` when the configured one must stand.

    Example:
        >>> twin_jaw_evidence_timeout_s(
        ...     hal_mode="real",
        ...     hal_idle_steps=True,
        ...     idle_hold_s=2.0,
        ...     configured_s=0.5,
        ...     rate_hz=40.0,
        ... ) is None
        True
        >>> twin_jaw_evidence_timeout_s(
        ...     hal_mode="sim",
        ...     hal_idle_steps=True,
        ...     idle_hold_s=2.0,
        ...     configured_s=0.5,
        ...     rate_hz=40.0,
        ... )
        2.1
    """
    if hal_mode != "sim" or not hal_idle_steps or not isinstance(idle_hold_s, float):
        return None
    return max(configured_s, idle_hold_s + 4.0 / rate_hz)


def decode_action_chunk(msg: object) -> object | None:
    """Reverse the action-chunk wire encoding back into a typed ``Action``.

    The publisher (``ros_publishing_hal._flatten_action_payload``) packs
    the typed ``openral_core.schemas.Action`` into ``ActionChunk``'s
    ``flat`` + ``n_dof`` + ``horizon`` + ``control_mode`` fields. This
    is the inverse — used by the HAL lifecycle node's
    ``_on_safe_action`` callback after the C++ safety kernel
    republishes the clamped chunk on ``/openral/safe_action``.

    Returns ``None`` when the chunk is degenerate (empty flat, n_dof
    ≤ 0), malformed (``len(flat) != horizon * n_dof``, a non-finite
    value, an unknown ``control_mode`` byte) or carries a
    ``control_mode`` not on the F1/F5 wire
    (``CARTESIAN_POSE``, ``FOOT_PLACEMENT``, ``DEX_HAND_JOINT``). The
    caller can drop or log; the kernel won't have produced one of
    those modes because the publisher rejects them at the encode side.

    Lives at module scope (not inside the rclpy guard) so the unit
    tests in ``python/hal/tests`` can exercise it without a ROS 2
    install. ``msg`` is duck-typed (``rosidl``-generated classes have
    no ``py.typed`` marker); we only read ``getattr`` fields.
    """
    from openral_core.schemas import UINT8_TO_CONTROL_MODE, Action, ControlMode

    flat = list(getattr(msg, "flat", []) or [])
    n_dof = int(getattr(msg, "n_dof", 0) or 0)
    if n_dof <= 0 or not flat:
        return None
    horizon = max(int(getattr(msg, "horizon", 1) or 1), 1)
    mode_uint = int(getattr(msg, "control_mode", 0) or 0)
    mode = UINT8_TO_CONTROL_MODE.get(mode_uint)
    # Same wire invariants the C++ kernel's validator enforces (exact
    # ``horizon * n_dof`` length, every value finite): check them before
    # building any row, so a malformed chunk cannot size the allocation or
    # carry NaN into a HAL that discards the axis it sits in.
    if mode is None or len(flat) != horizon * n_dof or not all(math.isfinite(v) for v in flat):
        return None

    rows: list[list[float]] = [flat[s * n_dof : (s + 1) * n_dof] for s in range(horizon)]
    kwargs: dict[str, Any] = {"control_mode": mode, "horizon": horizon}
    kwargs["ee_name"] = str(getattr(msg, "ee_name", "") or "") or None
    kwargs["frame_id"] = str(getattr(msg, "frame_id", "") or "") or None
    # Decode the wire value verbatim — no falsy-zero guard: confidence=0.0 is
    # a schema-legal "the policy explicitly disowns this action" and coercing
    # it to 1.0 would record/act on full confidence. A missing attribute
    # (pre-confidence IDL) still defaults to the schema's 1.0; an unset wire
    # field decodes as the IDL default 0.0, which errs in the safe (low-
    # confidence) direction.
    confidence_raw = getattr(msg, "confidence", None)
    kwargs["confidence"] = 1.0 if confidence_raw is None else float(confidence_raw)
    kwargs["tick_index"] = int(getattr(msg, "tick_index", 0) or 0)
    kwargs["tick_group_size"] = max(int(getattr(msg, "tick_group_size", 1) or 1), 1)
    # A pre-session IDL (no field) decodes to 0, the "unknown runner" value.
    kwargs["runner_session_id"] = int(getattr(msg, "runner_session_id", 0) or 0)
    # ADR-0102. Empty (or a pre-0102 IDL with no such field) decodes to None,
    # which is the whole-vector-in-manifest-order meaning the field replaced.
    slot_joint_names = [str(n) for n in (getattr(msg, "joint_names", None) or [])]
    kwargs["joint_names"] = slot_joint_names or None
    if mode in (ControlMode.JOINT_POSITION, ControlMode.JOINT_TRAJECTORY):
        kwargs["joint_targets"] = rows
    elif mode is ControlMode.JOINT_VELOCITY:
        kwargs["joint_velocities"] = rows
    elif mode is ControlMode.JOINT_TORQUE:
        kwargs["joint_torques"] = rows
    elif mode is ControlMode.CARTESIAN_DELTA:
        kwargs["cartesian_delta"] = [tuple(r) for r in rows]
        scale = tuple(float(v) for v in (getattr(msg, "cartesian_delta_scale", []) or []))
        kwargs["cartesian_delta_scale"] = scale or None
    elif mode is ControlMode.CARTESIAN_TWIST:
        kwargs["cartesian_twist"] = [tuple(r) for r in rows]
    elif mode is ControlMode.BODY_TWIST:
        kwargs["body_twist"] = [tuple(r) for r in rows]
    elif mode in (ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION):
        # Gripper wire: flat is a horizon-long 1-D list (n_dof=1). The
        # typed ``Action.gripper`` field is the flat list itself, not
        # nested rows.
        kwargs["gripper"] = [float(v) for v in flat[:horizon]]
    elif mode is ControlMode.COMPOSITE_MODE:
        # Sim-only mux flag. Same wire layout as gripper
        # (n_dof=1, horizon 1-D values).
        kwargs["composite_mode"] = [float(v) for v in flat[:horizon]]
    else:
        return None
    return Action(**kwargs)


log = logging.getLogger(__name__)

try:
    import rclpy
    from openral_observability import log_lifecycle_errors, refuse_unavailable_transitions
    from rclpy.executors import ExternalShutdownException
    from rclpy.lifecycle import (
        LifecycleNode,
        TransitionCallbackReturn,
    )

    from openral_hal.proprio_snapshot import ProprioFrame, ProprioSnapshot

    _ROS2_AVAILABLE = True
except ImportError:
    _ROS2_AVAILABLE = False


HALFactory = Callable[..., "HAL"]


@contextmanager
def _hal_duration_metric(metric_name: str, hal_adapter: str) -> Iterator[None]:
    """Time a HAL call and record it on the matching duration histogram.

    Pairs with the `hal.read_state` / `hal.send_action` spans so trace and
    metric are emitted from one place. Both instruments were previously
    recorded only by a library runner that the ROS
    deploy graph did not instantiate — `rskill_runner_node` runs its own
    tick loop — so a live `openral deploy run` produced the spans and no
    latency histogram whatsoever.

    Never raises: an observability probe must not be able to disturb the
    control loop (CLAUDE.md §1.1).
    """
    started = perf_counter()
    try:
        yield
    finally:
        with contextlib.suppress(Exception):
            from openral_observability import metrics as _metrics
            from openral_observability import semconv

            getter = {
                semconv.METRIC_HAL_READ_STATE_DURATION: _metrics.get_hal_read_state_duration,
                semconv.METRIC_HAL_SEND_ACTION_DURATION: _metrics.get_hal_send_action_duration,
            }[metric_name]
            _metrics.record_histogram_ms(
                getter(),
                (perf_counter() - started) * 1000.0,
                {semconv.LABEL_HAL_ADAPTER: hal_adapter},
            )


def _hal_service_name(node_name: str) -> str:
    """Map a HAL ROS node name to a dotted ``service.name`` resource attribute.

    Mirrors the convention used by the other OpenRAL ROS nodes
    (``openral.reasoner``, ``openral.prompt_router``): ``openral_hal_franka``
    becomes ``openral.hal.franka`` so the dashboard's Identity card and span
    ``service.name`` reads cleanly per robot.
    """
    return "openral.hal." + node_name.removeprefix("openral_hal_")


def _launched_node_name(default: str, argv: list[str]) -> str:
    """Return the node name a ``__node:=`` / ``__name:=`` remap in ``argv`` sets, else ``default``.

    ``launch_ros`` renames a node with ``--ros-args -r __node:=<name>``; every
    robot runs the one ``openral_hal_node`` executable, so the launched name
    (``openral_hal_<robot_id>``) — not the executable's default — is what
    identifies the robot to observability.

    Example:
        >>> _launched_node_name("openral_hal_node", ["x", "-r", "__node:=openral_hal_ur5e"])
        'openral_hal_ur5e'
        >>> _launched_node_name("openral_hal_node", ["x"])
        'openral_hal_node'
    """
    for arg in reversed(argv):
        for prefix in ("__node:=", "__name:="):
            if arg.startswith(prefix):
                return arg.removeprefix(prefix)
    return default


def make_lifecycle_main(
    node_name: str,
    hal_factory: HALFactory,
) -> Callable[[], None]:
    """Build a ``main()`` entry point for a HAL lifecycle node.

    Args:
        node_name: ROS 2 node name (e.g. ``"openral_hal_ur5e"``).
        hal_factory: Zero-argument callable returning a fresh HAL
            instance. For HALs with ROS-parameterised constructors,
            subclass ``HALLifecycleNodeBase`` directly and
            implement ``_create_hal``.

    Returns:
        A zero-argument ``main()`` callable suitable as a console-script
        entry point.
    """

    def main() -> None:
        if not _ROS2_AVAILABLE:
            log.error("rclpy not found — cannot start lifecycle node without ROS 2.")
            raise SystemExit(1)

        # Install the OTLP exporters BEFORE rclpy.init() so the per-tick
        # `hal.read_state` / `hal.send_action` spans (and the SimSensorBridge
        # `sensors.read_latest` spans) reach the live dashboard. Without this
        # the HAL node creates spans against the global no-op TracerProvider and
        # the dashboard's Robot-state / Commands / Identity cards stay blank
        # even though `OTEL_EXPORTER_OTLP_ENDPOINT` is set in the node's env.
        # Idempotent + no-op when the endpoint env var is unset.
        from openral_observability import configure_observability

        configure_observability(service_name=_hal_service_name(node_name))

        _run_hal_node(lambda: _FactoryHALLifecycleNode(node_name, hal_factory))

    return main


def _take_waiting(sub: Any) -> list[Any]:  # noqa: ANN401  # reason: rclpy subscription
    """Every message that waits for this subscription now, oldest first."""
    taken = []
    with sub.handle:
        while (one := sub.handle.take_message(sub.msg_type, sub.raw)) is not None:
            taken.append(one[0])
    return taken


def _run_hal_node(build_node: Callable[[], Any]) -> None:
    """Run a HAL node until a signal ends it, then disconnect its HAL and exit.

    A signal runs no lifecycle transition, so here is the only place ``HAL.disconnect`` (and
    the terminal ``sim.task_success_final`` verdict it emits) is reached on Ctrl-C. A second
    signal often follows: the CLI signals the launch's process group, and the launch signals
    each node again when it has no terminal or got SIGTERM. So the
    disconnect runs to its end whatever SIGINT, SIGTERM or SIGHUP comes next, for at most
    ``_REAL_DISCONNECT_LIMIT_S`` / ``_SIM_DISCONNECT_LIMIT_S``. SIGINT and SIGTERM end the
    HAL also when it was started with them ignored.

    The limit runs from the first signal, or from the disconnect when no signal came. Past it
    the kernel's own timer kills the process (exit by ``SIGALRM``), which also ends one stuck
    inside a driver call. That is what hands a hung servo bus to the out-of-process torque
    watcher (``feetech_torque_watcher``). Only a driver call that hangs *before* the signal
    and never lets go of the interpreter keeps the timer from starting.

    Single-threaded on purpose. MuJoCo's EGL/GL context is thread-affine, so a
    ``MultiThreadedExecutor`` (whose worker pool hops threads between callbacks) crashes
    ``env.step`` with ``EGLError``; the node publishes odom/joint_state from a thread of its
    own that reads the proprio snapshot.
    """
    from openral_core.ros_signals import (
        one_interrupt_per_burst,
        stop_through_signals,
        wake_on_signal,
    )
    from openral_observability.logging import never_block_on_output
    from rclpy.signals import SignalHandlerOptions

    real = disconnected = ended = False

    def note_signal() -> None:
        nonlocal ended
        ended = True

    def limit_exit() -> None:
        if not disconnected and signal.getitimer(signal.ITIMER_REAL)[0] == 0:
            limit_s = _REAL_DISCONNECT_LIMIT_S if real else _SIM_DISCONNECT_LIMIT_S
            signal.setitimer(signal.ITIMER_REAL, limit_s)

    def end_spin() -> None:
        limit_exit()  # first: this thread is all that still runs if a driver call hangs
        rclpy.get_global_executor().wake()

    def disconnect() -> None:
        nonlocal disconnected
        limit_exit()
        # An arm without brakes sinks first, and an e-stop is still heard (``LowerableHAL``).
        if real and node.start_lowering_for_exit():
            signal.setitimer(signal.ITIMER_REAL, _LOWERING_EXIT_LIMIT_S)
            node.spin_while_lowering()
        node.shutdown_hal()
        disconnected = True
        signal.setitimer(signal.ITIMER_REAL, 0)

    # A script's `ros2 launch ... &` starts its processes with SIGINT ignored. rclpy's handlers
    # replace that, and so must a HAL that does without them. Not SIGHUP: that is `nohup`.
    for signum in (signal.SIGINT, signal.SIGTERM):
        if signal.getsignal(signum) is signal.SIG_IGN:
            signal.signal(signum, signal.default_int_handler)

    with one_interrupt_per_burst(note_signal):
        # Not rclpy's own handlers: they close the ROS context at once, and a HAL that stops
        # its robot over ROS (``PlatformBaseHAL``) could not send that stop any more.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        try:
            with wake_on_signal(end_spin):
                node = build_node()
                # Its default is "sim"; a node without the parameter wraps one given HAL.
                real = (
                    not node.has_parameter("hal_mode")
                    or node.get_parameter("hal_mode").value == "real"
                )
                if real:
                    never_block_on_output()
                try:
                    spin_until_shutdown(node, lambda: ended)
                finally:
                    while not disconnected:
                        try:
                            stop_through_signals(disconnect)
                        except KeyboardInterrupt:  # raised just before the signals were held
                            continue
                    node.destroy_node()
        finally:
            rclpy.get_global_executor().shutdown()
            rclpy.try_shutdown()  # idempotent if the context is already down


def spin_until_shutdown(
    node: Any,  # noqa: ANN401  # reason: rclpy Node is untyped
    ended: Callable[[], bool] = lambda: False,
) -> None:
    """``rclpy.spin(node)`` until a signal-driven shutdown, which ends it quietly.

    Normal teardown: rclpy's SIGINT handler shuts the context down and raises
    ``KeyboardInterrupt`` out of ``rclpy.spin()`` on Jazzy; ROS 2 Rolling / a manual
    ``rclpy.shutdown()`` from another thread raises ``ExternalShutdownException``. And a
    timer callback already dequeued when the context went down (a sensor publish)
    publishes on the invalidated context and raises ``RCLError`` out of the spin: also
    teardown, not a fault; treating it as one exits the HAL 1 on every Ctrl-C of a
    graph with a depth camera. A ``RuntimeError`` (``RCLError``, ``InvalidHandle``, a take
    racing the shutdown) while the context is still up is a real error and propagates, unless
    ``ended``: rclpy turns an interrupt that comes in the middle of a take into one.
    The caller's ``finally`` uses ``rclpy.try_shutdown()`` (idempotent), not the bare
    ``rclpy.shutdown()`` that raised ``RCLError: rcl_shutdown already called``.

    Args:
        node: The node to spin on the global executor.
        ended: Also ends the spin once true. For a process without rclpy's signal handlers:
            its context stays up, and a callback may swallow the ``KeyboardInterrupt``.
    """
    try:
        executor = rclpy.get_global_executor()
        try:
            executor.add_node(node)
            while executor.context.ok() and not ended():
                executor.spin_once()
        finally:
            executor.remove_node(node)
    except RuntimeError:  # RCLError / InvalidHandle subclass it; so does a racing take
        if rclpy.ok() and not ended():
            raise
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def make_lifecycle_main_from_manifest(node_name: str) -> Callable[[], None]:
    """Build a ``main()`` for a manifest-driven HAL lifecycle node.

    Unlike ``make_lifecycle_main`` (a single hardcoded HAL class), the
    returned node reads two ROS parameters and constructs its HAL through
    ``openral_hal.build_hal``: ``robot_yaml`` (str, required) — path to
    ``robots/<id>/robot.yaml``; ``hal_mode`` (str, default ``"sim"``) —
    ``"sim"`` (``deploy sim`` / ``sim run``) or ``"real"`` (``deploy run``).
    One node serves both modes for every robot — "add a robot" needs only a
    manifest declaring ``hal.sim``/``hal.real``, no per-package HAL class
    wiring. A robot whose manifest lacks the requested mode raises
    ``ROSCapabilityMismatch`` at configure time.

    Args:
        node_name: default ROS 2 node name (``"openral_hal_node"``); the
            launch's ``__node:=openral_hal_<robot_id>`` remap overrides it.

    Returns:
        A zero-argument ``main()`` console-script entry point.
    """

    def main() -> None:
        if not _ROS2_AVAILABLE:
            log.error("rclpy not found — cannot start lifecycle node without ROS 2.")
            raise SystemExit(1)

        # Install the OTLP exporters BEFORE rclpy.init() so the per-tick
        # `hal.read_state` / `hal.send_action` spans (and the SimSensorBridge
        # `sensors.read_latest` spans) reach the live dashboard. Without this
        # the HAL node creates spans against the global no-op TracerProvider and
        # the dashboard's Robot-state / Commands / Identity cards stay blank
        # even though `OTEL_EXPORTER_OTLP_ENDPOINT` is set in the node's env.
        # Idempotent + no-op when the endpoint env var is unset.
        from openral_observability import configure_observability

        configure_observability(
            service_name=_hal_service_name(_launched_node_name(node_name, sys.argv))
        )

        _run_hal_node(lambda: ManifestHALLifecycleNode(node_name))

    return main


if _ROS2_AVAILABLE:

    class HALLifecycleNodeBase(LifecycleNode):  # type: ignore[misc]  # reason: rclpy is untyped at runtime
        """Generic managed lifecycle node base class wrapping a HAL adapter.

        Subclasses **must** override ``_create_hal``. The other hook
        methods (``_heartbeat_extra_fields``, ``on_configure_post_hal``,
        ``on_activate_post_subs``, ``on_deactivate_pre_teardown``,
        ``on_cleanup_pre_disconnect``) have empty defaults — override
        only what's robot-specific (cameras, viewer, MJCF scene, …).

        See the module docstring for the full lifecycle contract.
        """

        def __init__(  # noqa: PLR0915 — one statement per declared parameter
            self,
            node_name: str,
            *,
            parameter_overrides: list[Any] | None = None,
        ) -> None:
            """Declare the standard ``publish_rate_hz`` parameter; opens no resources.

            Every HAL node parameter is read-only (see ``declare_parameters``): its
            value comes from the launch (``--ros-args`` params file) or, in-process,
            from ``parameter_overrides`` — never from a later ``set_parameters``.
            """
            super().__init__(node_name, parameter_overrides=parameter_overrides)
            # A change_state the current state lacks (a repeated deactivate) is refused,
            # not raised out of the executor (rclpy kills the node on an unknown id).
            refuse_unavailable_transitions(self)
            # The effective name: a launch `__node:=` remap renames the node,
            # and the remapped `openral_hal_<robot_id>` is what diagnostics key on.
            self._node_name = self.get_name()
            self._hal: HAL | None = None
            self._logged_no_slot_groups = False
            self._timer: Any = None
            self._publisher: Any = None
            self._joint_state_pub: Any = None
            #: Live ros2_control bridge for a real-HW `RosControlHAL`; None for
            #: sim HALs and for robots that own their own bus (SO-100/SO-101).
            self._ros_control_transport: Any = None
            self._interbotix_transport: Any = None
            self._policy_state_pub: Any = None
            self._policy_state_qos: Any = None
            # Identity of the last ProprioFrame whose policy_state was
            # published. Frames are immutable and freshly constructed per
            # ``env.step`` capture, so publishing only on a NEW frame makes
            # /openral/policy_state a true "the simulator stepped" signal —
            # republishing the latch every timer tick would keep the
            # aggregator's staleness stamp fresh forever and the downstream
            # ROSPerceptionStale gate could never fire on a wedged sim.
            self._policy_state_last_frame: Any = None
            self._safe_action_sub: Any = None
            self._action_applied_pub: Any = None
            self._last_action_applied_tick: int = 0
            # runner_session_id the ack counter above belongs to (0 = none / session-less).
            self._last_action_applied_session: int = 0
            self._deferred_action_applied_tick: int = 0
            # Serializes the ack's check-and-publish (``_publish_action_applied_tick``).
            self._ack_publish_lock = threading.Lock()
            self._safe_group_tick: int | None = None
            self._safe_group_count: int = 0
            self._warned_no_applied_action = False
            self._estop_sub: Any = None
            self._estop_reset_sub: Any = None
            self._safety_status_sub: Any = None
            # Decouple the cheap, latency-sensitive publishers (odom /
            # joint_state / TF) from the single executor thread, which is
            # head-of-line-blocked by env.step + render + scan raycast. They run
            # on a dedicated publisher thread reading ``_proprio`` (a plain-data
            # snapshot captured after each step), never touching MjData/GL off the
            # executor thread. A MultiThreadedExecutor was rejected: MuJoCo's
            # EGL/GL context is thread-affine, so callbacks hopping worker threads
            # crash env.step with EGLError. ``_proprio`` is set (and the thread
            # runs) only for sim-attached HALs (those exposing ``idle_step``); a
            # real HAL keeps it ``None`` and publishes via the legacy timers.
            self._proprio: ProprioSnapshot | None = None
            self._pub_thread: threading.Thread | None = None
            self._pub_stop: threading.Event | None = None
            # /clock publisher. Created at activate iff the
            # graph runs on sim time (the node's ``use_sim_time`` is True,
            # derived from ClockAuthority.origin=simulation) AND the HAL exposes a sim
            # clock; the publisher thread emits sim_time_ns so Nav2/slam/octomap
            # advance in lockstep with the sim. The HAL is the single /clock
            # authority (deploy-sim steps the sim, so only it knows sim time).
            self._clock_pub: Any = None
            # Uniform 1 Hz /diagnostics heartbeat. Built lazily
            # in on_configure so module import stays import-safe without
            # ``openral_observability`` on the path.
            self._heartbeat: Any = None
            # CLAUDE.md §1.1 — estop latch.
            self._estopped: bool = False
            # Latched, and the HAL's own stop has not run to its end.
            self._hal_stop_owed: bool = False
            # The arm is being lowered (``LowerableHAL``) for the kernel's stop with this count;
            # 0: for the end of this process. Anything newer cuts at once.
            self._lowering_for: int | None = None
            self._lowering_timer: Any = None
            # Set while configured but not active: a release is kept for the next activate,
            # so an inactive robot can be stopped but never re-energised.
            self._holds_releases: bool = False
            self._release_held: bool = False
            # ADR-0140: which /openral/estop_cleared may release this node's latch.
            from openral_core.stop_epoch import StopEpochGate

            self._stop_gate = StopEpochGate()
            # Monotonic tick counters stamped on hal.read_state /
            # hal.send_action spans so the dashboard correlates ticks
            # within a single goal lifecycle.
            self._read_tick_idx: int = 0
            self._send_tick_idx: int = 0
            # 0 = the manifest's action_spec.control_freq_hz — the runner reads
            # state once per tick, so proprio is published once per tick. A
            # sim-only manifest that declares no rate falls back to 30 Hz with a
            # warning; a real manifest cannot load without one (issue #303).
            self.declare_parameter("publish_rate_hz", 0.0)
            # URDF joint names parallel to the manifest joints (``resolver.urdf_joint_names``),
            # set by the deploy launch on a sim twin whose URDF names its joints differently:
            # the state is then also published under those names on ``~/urdf_joint_states``,
            # which ``robot_state_publisher`` reads, so the moving links reach ``/tf``. The
            # one-empty-string default is "off" (an empty list has no ROS parameter type).
            self.declare_parameter("urdf_joint_names", [""])
            # ... and in the URDF joints' units (``resolver.urdf_joint_map``): parallel
            # scale / offset per manifest joint, the manifest's mimic map for a fraction-
            # unit gripper (the SO-101 jaw: 1.74533 f rad). Unset is identity
            # (``URDF_JOINT_UNITS_UNSET``, ``urdf_joint_units``).
            self.declare_parameter("urdf_joint_scales", list(URDF_JOINT_UNITS_UNSET))
            self.declare_parameter("urdf_joint_offsets", list(URDF_JOINT_UNITS_UNSET))
            # Gripper calibration curves (``JointSpec.urdf_curve``, issue #533), applied
            # before the scale / offset: ``UrdfJointMap.curves_param``'s flat layout.
            self.declare_parameter("urdf_joint_curves", list(URDF_JOINT_UNITS_UNSET))
            self._urdf_joint_names: list[str] = []
            self._urdf_joint_scales: list[float] = []
            self._urdf_joint_offsets: list[float] = []
            self._urdf_joint_curves: list[tuple[tuple[float, float], ...] | None] = []
            self._urdf_joint_state_pub: Any = None
            # The rate joint states are read (and fed to the grasp trigger) at,
            # resolved on activate; ``None`` until then.
            self._joint_state_rate_hz: float | None = None
            # Tracking watch (`openral_hal._tracking_watch`): a position-commanded joint
            # whose error to its applied target persists for `tracking_fault_window_s`
            # without closing raises /openral/estop. 0 = off (the default; the deploy
            # launch sets it for a real HAL and refuses 0 there); off on a live HAL is
            # logged as an error at activate, a negative or non-finite value refused.
            # Live `read_state` HALs only.
            self.declare_parameter("tracking_fault_window_s", 0.0)
            self.declare_parameter("tracking_fault_tolerance_rad", 0.05)
            self.declare_parameter("tracking_fault_tolerance_m", 0.01)
            self._tracking: Any = None
            # /openral/estop out of this node: the tracking watch's fault and an e-stop
            # the HAL raised from send_action, so the whole graph stops with it.
            self._estop_pub: Any = None
            self._stop_held_pub: Any = None
            self._stop_held_timer: Any = None
            self._init_self_filter_period_handoff()
            self.get_logger().info(f"{node_name} HAL node initialised.")

        def declare_parameters(
            self,
            namespace: str,
            parameters: list[tuple[Any, ...]],
            ignore_override: bool = False,
        ) -> list[Any]:
            """Declare every HAL node parameter read-only.

            The HAL's parameters select code (``robot_yaml``, ``scene_composition_json``
            name composers and HAL classes), files, hardware addresses (``port``,
            ``robot_ip``, ``fci_ip``), the sim/real mode and safety tuning, and
            ``on_configure`` re-reads them. Writable, any DDS peer on the domain could
            change them through ``~/set_parameters`` and have the next configure
            load its choice. None needs a runtime change, so all are fixed at
            construction (launch params / ``parameter_overrides``) and a later set
            is refused by rclpy. ``declare_parameter`` routes through here.
            """
            from rcl_interfaces.msg import ParameterDescriptor

            locked: list[tuple[Any, ...]] = []
            for name, *rest in parameters:
                value = rest[0] if rest else None
                # A copy, so a caller's shared descriptor is not locked for other nodes; a
                # name-only declaration keeps rclpy's dynamic typing (its 1-tuple path).
                descriptor = (
                    copy.copy(rest[1]) if rest[1:] else ParameterDescriptor(dynamic_typing=not rest)
                )
                descriptor.read_only = True
                locked.append((name, value, descriptor))
            return list(super().declare_parameters(namespace, locked, ignore_override))

        # ── Subclass hooks ────────────────────────────────────────────────

        def _create_hal(self) -> HAL:
            """Construct and return a fresh HAL instance.

            **Must be overridden by every subclass.** Reads any
            ROS-parameter-driven constructor args via
            ``self.get_parameter(...).get_parameter_value().<kind>``.
            The base class calls ``connect()`` on the returned HAL.
            """
            raise NotImplementedError(
                f"{type(self).__name__}._create_hal must be overridden to construct a HAL instance."
            )

        def _heartbeat_extra_fields(self) -> dict[str, str]:
            """Return extra key/value fields to attach to the diagnostics heartbeat.

            Defaults to empty. Subclasses can return things like
            ``{"port": "/dev/ttyUSB0"}`` (SO-100) or
            ``{"mjcf": "/abs/path/openarm.xml"}`` (OpenArm) so the
            ``/diagnostics`` payload surfaces the robot-specific
            connection state alongside the standard ``robot`` / ``estopped``
            fields.
            """
            return {}

        def _heartbeat_status(self, robot_name: str) -> tuple[int, str, dict[str, str]]:
            """Return the generic status plus optional cached HAL health.

            Real hardware adapters may implement ``HALHealthProvider``. Its
            ``health()`` method must use cached state only; the 1 Hz diagnostics
            path must not perform device or network I/O.
            """
            from openral_observability import Level

            from openral_hal.protocol import HALHealthProvider

            extras = self._heartbeat_extra_fields()
            if self._estopped:
                return (
                    Level.ERROR,
                    "estop latched",
                    {
                        "robot": robot_name,
                        "estopped": "true",
                        **extras,
                        **self._downstream_stop_fields(),
                    },
                )
            if self._hal is None:
                return Level.ERROR, "hal disconnected", {"robot": robot_name, **extras}
            if isinstance(self._hal, HALHealthProvider):
                try:
                    report = self._hal.health()
                except Exception as exc:  # reason: diagnostics must surface, not hide, HAL faults
                    return (
                        Level.ERROR,
                        f"HAL health check failed: {exc}",
                        {"robot": robot_name, **extras},
                    )
                return (
                    Level.OK,
                    report.message,
                    {"robot": robot_name, "estopped": "false", **extras, **report.fields},
                )
            return (
                Level.OK,
                "hal ready",
                {"robot": robot_name, "estopped": "false", **extras},
            )

        def on_configure_pre_connect(self) -> None:
            """Subclass extension point between building the HAL and ``connect()``.

            For wiring a HAL refuses to connect without (the manifest node's
            real Interbotix transport). May raise ``ROSConfigError`` /
            ``ROSRuntimeError``, which fail the configure. Default: no-op.
            """

        def on_configure_post_hal(self) -> TransitionCallbackReturn:
            """Subclass extension point after the base wires HAL + heartbeat.

            Used for robot-specific setup that depends on
            ``self._hal`` being connected (e.g. opening an offscreen
            camera renderer on OpenArm). Default: return ``SUCCESS``.
            """
            return TransitionCallbackReturn.SUCCESS

        def _init_self_filter_period_handoff(self) -> None:
            # Isaac self-filter cadence handoff. The filter starts fail-closed
            # and accepts the connected HAL's actual simulation timestep over
            # the standard SetParametersAtomically service.
            self.declare_parameter("self_filter_period_target", "")
            self._self_filter_period_client: Any = None
            self._self_filter_period_timer: Any = None
            self._self_filter_period_future: _AtomicParameterUpdateFuture | None = None
            self._self_filter_period_s: float | None = None
            self._self_filter_period_attempts = 0

        def _begin_self_filter_period_handoff(self) -> None:
            """Send the actual sim tick to the specifically named self-filter.

            The caller opts in only for an Isaac camera path whose filter must
            run. Missing clock metadata, a non-simulation clock, a rejected
            update, or an unavailable service leaves that filter fail-closed.
            """
            target = self.get_parameter("self_filter_period_target").value
            if not target:
                return
            assert self._hal is not None
            authority_fn = getattr(self._hal, "clock_authority", None)
            authority = authority_fn() if callable(authority_fn) else None
            origin = getattr(getattr(authority, "origin", None), "value", None)
            period_s = getattr(authority, "timestep_s", None)
            if (
                origin != "simulation"
                or not isinstance(period_s, int | float)
                or isinstance(period_s, bool)
                or not math.isfinite(period_s)
                or not 0.0 < period_s <= 1.0
            ):
                self.get_logger().error(
                    "self-filter period handoff requires a simulation ClockAuthority with "
                    "a finite timestep in (0, 1] s; filter will continue dropping clouds"
                )
                return
            from rcl_interfaces.srv import SetParametersAtomically

            self._self_filter_period_s = float(period_s)
            self._self_filter_period_client = self.create_client(
                SetParametersAtomically, f"/{target}/set_parameters_atomically"
            )
            self._self_filter_period_attempts = 0
            self._self_filter_period_timer = self.create_timer(
                0.2, self._try_self_filter_period_handoff
            )

        def _try_self_filter_period_handoff(self) -> None:
            if self._self_filter_period_future is not None:
                return
            client = self._self_filter_period_client
            if client is None:
                return
            self._self_filter_period_attempts += 1
            if not client.service_is_ready():
                if (
                    self._self_filter_period_attempts
                    >= _SELF_FILTER_PERIOD_HANDOFF_TIMEOUT_ATTEMPTS
                ):
                    self.get_logger().error(
                        "self-filter period service unavailable after 10 s; filter remains "
                        "fail-closed"
                    )
                    self._stop_self_filter_period_handoff(destroy_client=False)
                return
            from rcl_interfaces.srv import SetParametersAtomically
            from rclpy.parameter import Parameter

            request = SetParametersAtomically.Request()
            assert self._self_filter_period_s is not None
            request.parameters = [
                Parameter(
                    "joint_state_period_s", value=self._self_filter_period_s
                ).to_parameter_msg()
            ]
            self._self_filter_period_future = client.call_async(request)
            self._self_filter_period_future.add_done_callback(
                self._finish_self_filter_period_handoff
            )

        def _finish_self_filter_period_handoff(self, future: _AtomicParameterUpdateFuture) -> None:
            try:
                response = future.result()
                if not response.result.successful:
                    raise RuntimeError(response.result.reason or "parameter update rejected")
            except Exception as exc:  # reason: no invalid cadence may open the filter
                self.get_logger().error(
                    f"self-filter rejected actual simulation period: {exc}; filter remains "
                    "fail-closed"
                )
            else:
                self.get_logger().info(
                    f"self-filter admitted actual simulation period "
                    f"{self._self_filter_period_s:.12g} s"
                )
            self._stop_self_filter_period_handoff(destroy_client=False)

        def _stop_self_filter_period_handoff(self, *, destroy_client: bool) -> None:
            if self._self_filter_period_timer is not None:
                self._self_filter_period_timer.cancel()
                self.destroy_timer(self._self_filter_period_timer)
                self._self_filter_period_timer = None
            self._self_filter_period_future = None
            if destroy_client and self._self_filter_period_client is not None:
                self.destroy_client(self._self_filter_period_client)
                self._self_filter_period_client = None

        def on_activate_post_subs(self) -> TransitionCallbackReturn:
            """Subclass extension point after the base wires the standard subs.

            Used for robot-specific timers / publishers (e.g. the
            OpenArm camera render timer). Default: return ``SUCCESS``.
            """
            return TransitionCallbackReturn.SUCCESS

        def on_deactivate_pre_teardown(self) -> None:
            """Subclass extension point before the base tears down subs.

            Used to stop robot-specific timers / destroy extra
            publishers. Default: no-op.
            """

        def on_cleanup_pre_disconnect(self) -> None:
            """Subclass extension point before the base disconnects the HAL.

            Used to tear down robot-specific resources (viewers,
            renderers). Default: no-op.
            """

        def on_signal_shutdown_pre_disconnect(self) -> None:
            """Subclass extension point before ``shutdown_hal`` disconnects the HAL.

            The signal-driven exit runs no lifecycle transition, so
            ``on_cleanup_pre_disconnect`` never runs on it. Release here what must
            not outlive the interpreter (a viewer window's GL thread). Default: no-op.
            """

        # ── Lifecycle ────────────────────────────────────────────────────

        @log_lifecycle_errors
        def on_configure(self, state: object) -> TransitionCallbackReturn:
            """Construct + connect the HAL, wire the heartbeat, then run post-hook."""
            result = TransitionCallbackReturn.FAILURE
            try:
                # Before connect: a stop that arrives while it runs is queued, not lost.
                self._open_stop_inputs()
                result = self._configure_hal()
                return result
            finally:
                # A failed configure gets no on_cleanup, and log_lifecycle_errors
                # turns an untyped raise into FAILURE too: whichever way it
                # failed, release the Interbotix transport (and the HAL it
                # drives) so a retry does not stack a second one on the graph.
                if result != TransitionCallbackReturn.SUCCESS:
                    self._release_interbotix_transport()
                    if self._hal is None:  # a HAL left connected must still hear a stop
                        self._close_stop_inputs()

        def _open_stop_inputs(self) -> None:
            """Open the e-stop publisher and subscriptions, from configure until cleanup.

            CLAUDE.md §1.1, defence in depth. They outlive activation because the
            hardware does: an inactive HAL is connected, with torque or controllers
            still on, so it must hear ``/openral/estop``. Commands do not:
            ``/openral/safe_action`` is subscribed only while active.
            """
            from openral_core.stop_epoch import STOP_HELD_PERIOD_S, STOP_HELD_TOPIC
            from openral_msgs.msg import EstopCleared, SafetyStatus
            from rclpy.clock import Clock, ClockType
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from std_msgs.msg import Empty, UInt64

            self._close_stop_inputs()
            self._stop_held_cls = UInt64
            self._holds_releases = True
            estop_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )
            self._estop_pub = self.create_publisher(Empty, "/openral/estop", estop_qos)
            self._estop_sub = self.create_subscription(
                Empty,
                "/openral/estop",
                lambda msg, info: self._on_estop(msg, int(info["source_timestamp"])),
                estop_qos,
            )
            # The safety kernel's release (ADR-0140): published on every reset or jog start
            # it accepts, naming the newest stop it covers. Without it this node would stay
            # latched after /openral/estop_reset until a restart.
            self._estop_reset_sub = self.create_subscription(
                EstopCleared, "/openral/estop_cleared", self._on_estop_cleared, estop_qos
            )
            # A stop the kernel missed: tell it until its status shows the count (ADR-0140).
            self._stop_held_pub = self.create_publisher(UInt64, STOP_HELD_TOPIC, estop_qos)
            self._stop_held_timer = self.create_timer(
                STOP_HELD_PERIOD_S,
                self._report_stop_held,
                clock=Clock(clock_type=ClockType.STEADY_TIME),
            )
            # ADR-0140: the kernel's latched status carries the stop count a release must
            # cover, and latches this node for a stop whose /openral/estop never reached it.
            self._safety_status_sub = self.create_subscription(
                SafetyStatus,
                "/openral/safety_status",
                self._on_safety_status,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=16,
                ),
            )

        def _close_stop_inputs(self) -> None:
            """Destroy what ``_open_stop_inputs`` opened; idempotent. The latch is kept."""
            for attr in ("_estop_sub", "_estop_reset_sub", "_safety_status_sub"):
                sub = getattr(self, attr)
                if sub is not None:
                    self.destroy_subscription(sub)
                    setattr(self, attr, None)
            if self._stop_held_timer is not None:
                self.destroy_timer(self._stop_held_timer)
                self._stop_held_timer = None
            for attr in ("_estop_pub", "_stop_held_pub"):
                pub = getattr(self, attr)
                if pub is not None:
                    self.destroy_publisher(pub)
                    setattr(self, attr, None)

        def _release_interbotix_transport(self) -> None:
            """Close the Interbotix transport and disconnect the HAL it was attached to."""
            transport = self._interbotix_transport
            if transport is None:
                return
            self._interbotix_transport = None
            if self._hal is not None:
                self._hal.disconnect()
            transport.close()

        def _configure_hal(self) -> TransitionCallbackReturn:
            """``on_configure``'s body; split out so every failure path releases the transport."""
            from openral_core.exceptions import ROSConfigError, ROSRuntimeError
            from openral_observability import DiagnosticsHeartbeat

            try:
                self._hal = self._create_hal()
                # A HAL that needs this node for its own topics (a ComposedHAL's
                # ROS base part) declares `attach_ros_node`; it must have the node
                # before connect, which is where it checks for it.
                attach_ros_node = getattr(self._hal, "attach_ros_node", None)
                if callable(attach_ros_node):
                    attach_ros_node(self)
                self.on_configure_pre_connect()
                self._hal.connect()
            except (ROSConfigError, ROSRuntimeError) as exc:
                self.get_logger().error(f"HAL connect failed: {exc}")
                return TransitionCallbackReturn.FAILURE

            robot_name = getattr(getattr(self._hal, "description", None), "name", self._node_name)

            def _status() -> tuple[int, str, dict[str, str]]:
                return self._heartbeat_status(str(robot_name))

            self._heartbeat = DiagnosticsHeartbeat(
                self,
                hardware_id=f"{self._node_name}:{robot_name}",
                component_name=self._node_name,
                status_fn=_status,
            )
            self._heartbeat.create_publisher()
            self.get_logger().info("HAL connected.")
            self._begin_self_filter_period_handoff()
            return self.on_configure_post_hal()

        def _open_urdf_joint_state_pub(self, msg_type: Any, qos: Any) -> None:  # noqa: ANN401  # reason: rclpy message/QoS types are untyped
            """Open ``~/urdf_joint_states`` when ``urdf_joint_names`` is set.

            A real ros2_control robot's vendor broadcaster already publishes the
            URDF names, so the renamed stream is never opened beside it, unless the
            HAL says the broadcaster covers only some joints
            (``urdf_joint_states_from_hal``, ``resolver.vendor_publishes_urdf_joint_states``).
            """
            urdf_names = list(
                self.get_parameter("urdf_joint_names").get_parameter_value().string_array_value
            )
            partial = bool(getattr(self._hal, "urdf_joint_states_from_hal", False))
            if (self._ros_control_transport is not None and not partial) or not any(urdf_names):
                return
            assert self._hal is not None
            if len(urdf_names) != len(self._hal.description.joints):
                from openral_core.exceptions import ROSConfigError

                raise ROSConfigError(
                    f"urdf_joint_names has {len(urdf_names)} entries but the manifest "
                    f"declares {len(self._hal.description.joints)} joints."
                )
            self._urdf_joint_names = urdf_names
            gp = self.get_parameter
            self._urdf_joint_scales, self._urdf_joint_offsets = urdf_joint_units(
                len(urdf_names),
                gp("urdf_joint_scales").get_parameter_value().double_array_value,
                gp("urdf_joint_offsets").get_parameter_value().double_array_value,
            )
            self._urdf_joint_curves = urdf_joint_curves(
                len(urdf_names), gp("urdf_joint_curves").get_parameter_value().double_array_value
            )
            self._urdf_joint_state_pub = self.create_publisher(msg_type, "~/urdf_joint_states", qos)

        @log_lifecycle_errors
        def on_activate(self, state: object) -> TransitionCallbackReturn:
            """Open the standard publishers + subscribers + timer."""
            from openral_msgs.msg import ActionChunk
            from rclpy.qos import (
                QoSDurabilityPolicy,
                QoSProfile,
                QoSReliabilityPolicy,
            )
            from sensor_msgs.msg import JointState as RosJointState
            from std_msgs.msg import UInt64

            control_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )
            # HAL publishes /joint_states on the global topic
            # so the world_state aggregator's single subscriber reads it
            # without per-node remapping. The legacy `~/joint_states`
            # publication is kept for back-compat with existing CLI
            # consumers.
            #
            # Except on a real ros2_control robot, where the vendor's
            # `joint_state_broadcaster` owns that topic — see
            # `_attach_ros_control_transport`, which is where this decision is
            # explained. It cannot enforce it by destroying the publisher: it
            # runs in `on_configure` and these are created in `on_activate`, so
            # the destroy landed on `None` and activation then recreated the
            # publisher it had just "dropped" — while still logging that it had.
            # The result on every real deploy was this node publishing its own
            # 16-DoF state at 30 Hz onto the same topic the broadcaster drives
            # at 750 Hz. Deciding it here, where the publisher is created, is
            # the only place the decision can actually hold.
            if self._ros_control_transport is None:
                self._joint_state_pub = self.create_publisher(
                    RosJointState, "/joint_states", control_qos
                )
            self._publisher = self.create_publisher(RosJointState, "~/joint_states", control_qos)
            self._open_urdf_joint_state_pub(RosJointState, control_qos)
            # /openral/policy_state is advertised lazily, on the first frame that carries
            # one (`_publish_policy_state`): the reasoner's palette admits a
            # `use_world_state_policy_state` skill only while a publisher exists, so an
            # always-on publisher on a backend that never fills it would admit a skill
            # whose every dispatch fails (issue #474).
            self._policy_state_qos = control_qos
            self._action_applied_pub = self.create_publisher(
                UInt64,
                "/openral/action_applied",
                control_qos,
            )
            # Sim-attached HALs (those exposing ``idle_step``) read
            # MjData; publish odom/joint_state off a dedicated thread (below)
            # from a plain-data snapshot, so they aren't starved by env.step.
            # A real HAL keeps ``_proprio = None`` and uses the legacy timers.
            self._proprio = (
                ProprioSnapshot() if callable(getattr(self._hal, "idle_step", None)) else None
            )
            # Sim /clock publisher. When the graph is on sim
            # time (``use_sim_time`` true via ClockAuthority.origin=simulation) and this is a
            # sim-attached HAL, the publisher thread emits the captured
            # ``sim_time_ns`` on ``/clock``. RELIABLE so it satisfies any
            # downstream clock-subscription QoS. If the backend has no sim clock
            # (sidecar without sim_time, clock-less env), captured sim_time stays
            # ``None`` and the thread simply never publishes — the graph then
            # has no /clock and use_sim_time should not have been set (the CLI
            # resolves clock_origin against backend capability).
            self._clock_pub = None
            if self._proprio is not None and (
                self.get_parameter("use_sim_time").get_parameter_value().bool_value
            ):
                # Gate on a real sim clock: use_sim_time without a
                # /clock pins every node at t=0 — the exact frozen-clock failure
                # this whole effort fixed. If the backend exposes no sim time
                # (sidecar / clock-less env), refuse to claim the /clock role and
                # warn loudly rather than silently freeze the graph.
                probe = getattr(self._hal, "sim_time_ns", None)
                sim_clock_available = probe is not None and probe() is not None
                if sim_clock_available:
                    from rosgraph_msgs.msg import Clock as _ClockMsg

                    clock_qos = QoSProfile(
                        reliability=QoSReliabilityPolicy.RELIABLE,
                        durability=QoSDurabilityPolicy.VOLATILE,
                        depth=10,
                    )
                    self._clock_pub = self.create_publisher(_ClockMsg, "/clock", clock_qos)
                    self.get_logger().info("publishing /clock from sim time.")
                else:
                    self.get_logger().error(
                        "use_sim_time=true but this backend exposes no sim clock "
                        "(sim_time_ns is None) — NO /clock will be published and the "
                        "graph would freeze at t=0. Use host_wall clock_origin for this backend."
                    )
            # Consume /openral/safe_action. Depth=50
            # mirrors the candidate_action upstream — depth=1 coalesces
            # the multi-slot chunks the safety kernel forwards per
            # policy tick (CARTESIAN_DELTA + GRIPPER_POSITION arrive
            # back-to-back) so only the last one survives, freezing
            # the arm in deploy_sim. See ros_publishing_hal.chunk_qos
            # + cpp/openral_safety_kernel chunk_qos() — all three sides
            # must stay aligned at 50.
            chunk_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=50,
            )
            self._safe_action_sub = self.create_subscription(
                ActionChunk,
                "/openral/safe_action",
                self._on_safe_action,
                chunk_qos,
            )
            self._arm_tracking_watch()
            rate_hz: float = (
                self.get_parameter("publish_rate_hz").get_parameter_value().double_value
            )
            if rate_hz <= 0.0:
                assert self._hal is not None  # invariant: configure built it
                declared = self._hal.description.control_rate_hz
                if declared is None:
                    self.get_logger().warning(
                        f"robot {self._hal.description.name!r} declares no "
                        "action_spec.control_freq_hz and no publish_rate_hz param was "
                        "given; publishing proprio at 30 Hz. Declare the field."
                    )
                rate_hz = 30.0 if declared is None else declared
            self._joint_state_rate_hz = max(rate_hz, 1.0)
            # For sim-attached HALs, joint_state (and odom, in
            # MobileBaseBridge) is published off a dedicated thread reading the
            # snapshot, NOT a timer on the single executor thread (which is busy
            # with env.step / render / raycast). Seed the snapshot first so the
            # thread never reads an empty one; the thread is started after the
            # bridges come up (end of on_activate). A real HAL keeps the timer.
            if self._proprio is not None:
                self._capture_proprio()
            else:
                self._timer = self.create_timer(1.0 / max(rate_hz, 1.0), self._publish_joint_state)
            if self._heartbeat is not None:
                self._heartbeat.start()
            self.get_logger().info(f"HAL activated at {rate_hz:.1f} Hz.")
            result = self.on_activate_post_subs()
            # Start the proprio publisher thread after the bridges are
            # up (it may publish odom via ``self._mobile_base``). Sim HALs only.
            if result == TransitionCallbackReturn.SUCCESS and self._proprio is not None:
                self._start_publisher_thread(max(rate_hz, 1.0))
            if result == TransitionCallbackReturn.SUCCESS:
                self._apply_held_release()
            return result

        def on_deactivate(self, state: object) -> TransitionCallbackReturn:
            """Stop timers + tear down subs/pubs. Calls the pre-teardown hook first.

            The e-stop inputs stay open (``_open_stop_inputs``): the robot is still
            connected and may be energised until cleanup.
            """
            self._holds_releases = True
            # Stop the proprio publisher thread before tearing down the
            # publishers it writes to.
            self._stop_publisher_thread()
            if self._clock_pub is not None:
                self.destroy_publisher(self._clock_pub)
                self._clock_pub = None
            self.on_deactivate_pre_teardown()
            if self._heartbeat is not None:
                self._heartbeat.stop()
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._safe_action_sub is not None:
                self.destroy_subscription(self._safe_action_sub)
                self._safe_action_sub = None
            self._tracking = None
            if self._action_applied_pub is not None:
                self.destroy_publisher(self._action_applied_pub)
                self._action_applied_pub = None
            if self._publisher is not None:
                self.destroy_publisher(self._publisher)
                self._publisher = None
            if self._joint_state_pub is not None:
                self.destroy_publisher(self._joint_state_pub)
                self._joint_state_pub = None
            if self._urdf_joint_state_pub is not None:
                self.destroy_publisher(self._urdf_joint_state_pub)
                self._urdf_joint_state_pub = None
            if self._policy_state_pub is not None:
                self.destroy_publisher(self._policy_state_pub)
                self._policy_state_pub = None
            self._policy_state_qos = None
            self._policy_state_last_frame = None
            return TransitionCallbackReturn.SUCCESS

        def on_cleanup(self, state: object) -> TransitionCallbackReturn:
            """Disconnect the HAL. Calls the pre-disconnect hook first."""
            self.on_cleanup_pre_disconnect()
            self._stop_self_filter_period_handoff(destroy_client=True)
            if self._heartbeat is not None:
                self._heartbeat.destroy()
                self._heartbeat = None
            if self._hal is not None:
                # If it raises, the HAL stays, and with it what an e-stop needs to reach it.
                self._hal.disconnect()
                self._hal = None
            # The stop seams own a helper node each; release them with the HAL
            # so a CLEANUP + CONFIGURE cycle does not leak participants.
            for transport in (self._ros_control_transport, self._interbotix_transport):
                if transport is not None and callable(getattr(transport, "close", None)):
                    transport.close()
            self._ros_control_transport = None
            self._interbotix_transport = None
            self._close_stop_inputs()
            return TransitionCallbackReturn.SUCCESS

        def on_shutdown(self, state: object) -> TransitionCallbackReturn:
            """Force-disconnect on shutdown — mirrors ``on_cleanup``."""
            return self.on_cleanup(state)

        def _start_lowering(self) -> bool:
            from openral_hal.protocol import LowerableHAL

            try:
                return isinstance(self._hal, LowerableHAL) and self._hal.start_lowering()
            except Exception as exc:  # reason: whatever it is, the caller then stops at once
                self.get_logger().error(f"openral_hal.lowering_not_started: {exc}")
                return False

        def start_lowering_for_exit(self) -> bool:
            """This process was told to end: lower a brakeless arm, if it holds one up."""
            if self._lowering_for is not None:
                return True
            if self._estopped or not self._start_lowering():
                return False
            self._estopped = True  # no further command, and any stop from here on cuts
            self._lowering_for = 0
            return True

        def spin_while_lowering(self) -> None:
            """Keep hearing an e-stop until the arm is down."""
            executor = rclpy.get_global_executor()
            executor.add_node(self)
            try:
                while executor.context.ok() and getattr(self._hal, "lowering", False):
                    executor.spin_once(timeout_sec=_LOWERING_POLL_S)
            finally:
                executor.remove_node(self)

        def _poll_lowering(self) -> None:
            """Ask the HAL about its lowering until it is over: that is what ends a hung one."""
            timer = self._lowering_timer
            if timer is not None and not getattr(self._hal, "lowering", False):
                self._lowering_timer = None
                self.destroy_timer(timer)

        def shutdown_hal(self) -> None:
            """Disconnect the HAL on a signal-driven process teardown.

            A signal raises out of the spin without ever requesting the lifecycle
            ``shutdown`` transition, so ``on_shutdown``/``on_cleanup``
            (and ``HAL.disconnect`` with them) never run — this is the only
            place that reaches ``disconnect`` on that path. Every real
            ``openral deploy sim`` session ends this way
            (``_terminate_launch_group`` SIGINTs the process group).

            Called from the ``finally`` of both ``main()`` factories, before
            ``destroy_node``. Exactly-once and idempotent: the HAL handle is
            taken before the call, so a subsequent ``on_cleanup`` finds
            nothing to disconnect, and ``disconnect`` is itself idempotent.
            The ROS context is still up, so a HAL can send its last command. No
            publisher/timer teardown: ``destroy_node`` owns that half; only the
            publisher thread ends.

            An e-stop that the signal cut off, or that a ``FinishEStopHAL`` could not prove,
            runs again first, now with the signals held: ``disconnect`` alone leaves a
            ros2_control robot's controllers active. A ``FinishEStopHAL`` gets half the time
            that is left before the process is killed (``_run_hal_node``), so that a controller
            that is gone too does not keep it from ``disconnect``.

            SIGKILL remains uncatchable: the launch teardown escalates to it
            after its grace window, and a killed process emits no verdict.
            """
            if self._hal_stop_owed:
                self._hal_stop_owed = False
                left_s = signal.getitimer(signal.ITIMER_REAL)[0] or _REAL_DISCONNECT_LIMIT_S
                self._invoke_hal_estop(finish_within_s=left_s / 2)
            hal, self._hal = self._hal, None
            if hal is None:
                return
            try:
                self.on_signal_shutdown_pre_disconnect()
                hal.disconnect()
                release_env = getattr(hal, "release_env", None)
                if callable(release_env):
                    release_env()
            except Exception as exc:  # reason: a teardown fault must not mask process exit
                self.get_logger().error(f"HAL disconnect failed during shutdown: {exc}")
            self._stop_publisher_thread()  # it uses the publishers ``destroy_node`` frees next

        # ── Internal callbacks (do not override) ─────────────────────────

        def _start_publisher_thread(self, rate_hz: float) -> None:
            """Start the dedicated proprio publisher thread (sim HALs).

            Publishes joint_state + odom/TF from the plain-data snapshot at
            ``rate_hz``, off the single executor thread (busy stepping/rendering
            the sim). It touches only the snapshot + rclpy publishers (both
            thread-safe) — never MjData/GL — so MuJoCo's thread-affine context is
            never used off the executor thread.
            """
            stop = threading.Event()
            self._pub_stop = stop
            period = 1.0 / max(rate_hz, 1.0)
            from rosgraph_msgs.msg import Clock as _ClockMsg

            def _publish_clock() -> None:
                # Emit the captured sim time on /clock so the
                # rest of the graph (use_sim_time) advances with the sim. Read
                # from the snapshot (never the simulator) — same thread-safety
                # contract as the other publishers. Published first so the node's
                # own clock updates before its odom/joint_state stamps.
                if self._clock_pub is None or self._proprio is None:
                    return
                frame = self._proprio.latest()
                if frame is None or frame.sim_time_ns is None:
                    return
                t = frame.sim_time_ns
                msg = _ClockMsg()
                msg.clock.sec = int(t // 1_000_000_000)
                msg.clock.nanosec = int(t % 1_000_000_000)
                self._clock_pub.publish(msg)

            def _loop() -> None:
                next_deadline = monotonic() + period
                while not stop.is_set():
                    try:
                        _publish_clock()
                        self._publish_joint_state()
                        mobile = getattr(self, "_mobile_base", None)
                        if mobile is not None:
                            mobile.publish_from_snapshot()
                        bridge = getattr(self, "_bridge", None)
                        frame = self._proprio.latest() if self._proprio is not None else None
                        if bridge is not None and frame is not None:
                            bridge.publish_scan_from_frame(frame)
                    except Exception as exc:  # reason: a publish hiccup must not kill the thread
                        self.get_logger().warn(f"proprio publisher thread: {exc}")
                    remaining = next_deadline - monotonic()
                    if remaining > 0 and stop.wait(timeout=remaining):
                        return
                    next_deadline += period
                    if monotonic() > next_deadline + period:
                        next_deadline = monotonic() + period

            self._pub_thread = threading.Thread(
                target=_loop, name="openral_hal_proprio_pub", daemon=True
            )
            self._pub_thread.start()

        def _stop_publisher_thread(self) -> None:
            """Signal + join the publisher thread (idempotent)."""
            if self._pub_stop is not None:
                self._pub_stop.set()
            if self._pub_thread is not None:
                self._pub_thread.join(timeout=2.0)
            self._pub_thread = None
            self._pub_stop = None

        def _capture_proprio(self) -> None:
            """Snapshot the HAL's proprio into ``self._proprio``.

            MUST run in the default ("sim") callback group — right after an
            ``env.step`` (from ``_send_action_traced`` / the bridge's
            ``idle_step`` hook) or at activate. It reads the simulator-backed
            HAL accessors; the control group only ever reads the resulting
            plain-data frame, so it never touches MjData off this thread.
            No-op for real HALs (``_proprio is None``).
            """
            if self._proprio is None or self._hal is None:
                return
            state = self._hal.read_state()
            bp = getattr(self._hal, "base_pose", (0.0, 0.0, 0.0))
            getter = getattr(self._hal, "base_pose_6dof", None)
            pose_6dof = getter() if getter is not None else None
            twist = getattr(self._hal, "base_twist", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            # Capture sim time here (executor thread, safe
            # MjData read) so the publisher thread can emit /clock without racing
            # env.step. ``None`` for clock-less / sidecar HALs → no /clock.
            sim_time_getter = getattr(self._hal, "sim_time_ns", None)
            sim_time_ns = sim_time_getter() if sim_time_getter is not None else None
            policy_state_getter = getattr(self._hal, "read_policy_state", None)
            policy_state_raw = policy_state_getter() if policy_state_getter is not None else None
            policy_state = (
                tuple(float(value) for value in policy_state_raw)
                if policy_state_raw is not None
                else None
            )
            # A backend that returns its lidar fan with the observation (Isaac) is read
            # here, so /scan can leave the executor thread with the rest of proprio.
            read_scan = getattr(self._hal, "read_scan", None)
            scan_raw = read_scan() if callable(read_scan) else None
            self._proprio.set(
                ProprioFrame(
                    state=state,
                    base_pose=(float(bp[0]), float(bp[1]), float(bp[2])),
                    base_pose_6dof=pose_6dof,
                    base_twist=tuple(float(v) for v in twist),
                    sim_time_ns=sim_time_ns,
                    policy_state=policy_state,
                    # One vectorised copy; the publisher thread converts it.
                    scan=np.array(scan_raw, dtype=np.float32) if scan_raw is not None else None,
                )
            )

        def _read_live_state(self, observer: Any, span: Any) -> Any:  # noqa: ANN401  # reason: EStopObservableHAL | None, OTel span, JointState | None live on the ROS path only
            """One live read: ``read_state``, or ``read_state_estopped`` while latched.

            ``None`` when the read failed (recorded on ``span``): a failed normal read
            also feeds the tracking watch; a failed e-stopped read is skipped quietly
            (the stop may have closed the read path).
            """
            if observer is not None:
                try:
                    return observer.read_state_estopped()
                except Exception as exc:  # reason: no read path this stop; skip quietly
                    span.record_exception(exc)
                    self.get_logger().debug(f"read_state_estopped failed: {exc}")
                    return None
            assert self._hal is not None  # checked by the caller
            try:
                return self._hal.read_state()
            except Exception as exc:  # reason: HAL surfaces typed errors; log + skip
                span.record_exception(exc)
                self.get_logger().warn(f"read_state failed: {exc}")
                self._judge_tracking_read_failure()
                return None

        def _publish_joint_state(self) -> None:
            """Timer callback: publish joint state.

            From the proprio snapshot for sim-attached HALs, else a live
            ``hal.read_state``. While the e-stop latch is set, snapshot-backed
            HALs keep publishing the last post-step frame so operators retain
            joint visibility through the latch, and so do real HALs that leave a
            read-only path open (``EStopObservableHAL.read_state_estopped``), so
            the 3D view follows a robot moved by hand. Other real HALs are
            skipped — their transport may already be torn down
            (``RESTART_REQUIRED`` stops the whole vendor stack) and polling
            would only spam errors.
            """
            from openral_hal.protocol import EStopObservableHAL

            if self._hal is None or self._publisher is None:
                return
            # A real HAL while latched: read through its read-only path, or not at all.
            observer = None
            if self._estopped and self._proprio is None:
                if not isinstance(self._hal, EStopObservableHAL):
                    return
                observer = self._hal

            from openral_observability import producer as ral_producer
            from openral_observability import semconv
            from opentelemetry import trace
            from sensor_msgs.msg import JointState as RosJointState

            tick_idx = self._read_tick_idx
            self._read_tick_idx += 1
            tracer = trace.get_tracer("openral_hal.lifecycle")
            hal_adapter_label = type(self._hal).__name__.lower()
            robot_model = getattr(self._hal.description, "name", self._node_name)
            # Record the duration histogram alongside the span. These two
            # instruments used to live only in a library runner
            # the ROS deploy graph never instantiated — so a real
            # `deploy run` emitted HAL spans and no HAL latency metric at all.
            # Emitting both from the one site is what keeps them consistent.
            with (
                _hal_duration_metric(semconv.METRIC_HAL_READ_STATE_DURATION, hal_adapter_label),
                tracer.start_as_current_span(
                    semconv.SPAN_HAL_READ_STATE,
                    attributes={
                        semconv.HAL_ADAPTER: hal_adapter_label,
                        semconv.HAL_ROBOT_MODEL: str(robot_model),
                        semconv.TICK_IDX: tick_idx,
                    },
                ) as hal_read_span,
            ):
                frame: ProprioFrame | None = None
                if self._proprio is not None:
                    # Read the post-step snapshot (plain data), never
                    # the simulator: this callback runs on the control thread
                    # concurrent with env.step.
                    frame = self._proprio.latest()
                    if frame is None:
                        return
                    state = frame.state
                else:
                    live = self._read_live_state(observer, hal_read_span)
                    if live is None:
                        return
                    state = live
                joint_specs = list(self._hal.description.joints)
                ral_producer.record_joint_state(
                    hal_read_span,
                    names=list(state.name),
                    positions=list(state.position),
                    velocities=list(state.velocity) if state.velocity else None,
                    efforts=list(state.effort) if state.effort else None,
                    position_limits=[j.position_limits for j in joint_specs] or None,
                    velocity_limits=[j.velocity_limit for j in joint_specs] or None,
                    effort_limits=[j.effort_limit for j in joint_specs] or None,
                    stamp_ns=state.stamp_ns,
                )

            msg = RosJointState()
            now = self.get_clock().now()
            # This node's /clock is published from these same frames: on it, the
            # frame's sim time is the stamp, never the republish's wall age.
            own_sim_time = (
                frame.sim_time_ns if frame is not None and self._clock_pub is not None else None
            )
            msg.header.stamp = type(now)(
                nanoseconds=joint_state_republish_stamp_ns(
                    now.nanoseconds, state.stamp_ns, sim_time_ns=own_sim_time
                ),
                clock_type=now.clock_type,
            ).to_msg()
            msg.name = list(state.name)
            msg.position = list(state.position)
            msg.velocity = list(state.velocity) if state.velocity else []
            msg.effort = list(state.effort) if state.effort else []
            self._publisher.publish(msg)
            if observer is None:  # a de-energized robot follows no command
                self._judge_tracking(state)
            # The grasp trigger reads the same typed snapshot the HAL just read —
            # no second source of truth, no extra subscription. Only wired when
            # the vision attachment leg is enabled.
            vision = getattr(self, "_vision_attachment", None)
            # Not during an e-stop: a jaw closed by hand on the limp arm is not a grasp.
            if vision is not None and observer is None:
                # On the sim clock when the frame carries one (`grasp_trigger_state`).
                vision.observe_joint_state(
                    grasp_trigger_state(state, frame.sim_time_ns if frame is not None else None)
                )
            if self._joint_state_pub is not None:
                self._joint_state_pub.publish(msg)
            if self._urdf_joint_state_pub is not None:
                self._publish_urdf_joint_states(msg)
            self._publish_policy_state()

        def _publish_urdf_joint_states(self, msg: Any) -> None:  # noqa: ANN401  # reason: sensor_msgs/JointState is untyped
            """``msg`` under the URDF's joint names, then the URDF joints the manifest lacks.

            The second message carries the HAL's ``urdf_extra_joint_positions`` (a
            wheel-driven base's drive wheels): ``robot_state_publisher`` keeps each joint's
            latest state, so the wheel links reach ``/tf`` without joining the manifest.
            """
            assert self._urdf_joint_state_pub is not None
            self._urdf_joint_state_pub.publish(
                urdf_named_joint_state(
                    msg,
                    self._urdf_joint_names,
                    self._urdf_joint_scales,
                    self._urdf_joint_offsets,
                    self._urdf_joint_curves,
                )
            )
            extra = getattr(self._hal, "urdf_extra_joint_positions", None) or {}
            if extra:
                wheels = type(msg)()
                wheels.header = msg.header
                wheels.name = list(extra)
                wheels.position = [float(v) for v in extra.values()]
                self._urdf_joint_state_pub.publish(wheels)

        def _publish_policy_state(self) -> None:
            """Publish the latest frame's policy state, once per new frame.

            Creates the ``/openral/policy_state`` publisher on the first frame that carries
            a policy state, so the topic is on the graph only when the backend produces one.
            """
            if self._policy_state_qos is None:
                return
            frame = self._proprio.latest() if self._proprio is not None else None
            # Publish only when the frame is NEW (one publish per env.step
            # capture) — see ``_policy_state_last_frame``. Latched
            # republishing would defeat the downstream staleness gate.
            if (
                frame is not None
                and frame.policy_state is not None
                and frame is not self._policy_state_last_frame
            ):
                from std_msgs.msg import Float32MultiArray

                if self._policy_state_pub is None:
                    self._policy_state_pub = self.create_publisher(
                        Float32MultiArray,
                        "/openral/policy_state",
                        self._policy_state_qos,
                    )
                policy_msg = Float32MultiArray()
                policy_msg.data = list(frame.policy_state)
                self._policy_state_pub.publish(policy_msg)
                self._policy_state_last_frame = frame

        def _arm_tracking_watch(self) -> None:
            """Build the `TrackingWatch` when the window is > 0 (it raises on ``_estop_pub``).

            Raises:
                ROSConfigError: The window is negative, non-finite or not a number, or a
                    tolerance is not a positive finite number.
            """
            import math

            from openral_core.exceptions import ROSConfigError

            window_s = self.get_parameter("tracking_fault_window_s").value
            if not isinstance(window_s, int | float) or not math.isfinite(window_s) or window_s < 0:
                raise ROSConfigError(
                    f"tracking_fault_window_s={window_s!r}: must be a finite number >= 0 "
                    "(0 turns the tracking watch off)."
                )
            if window_s == 0:
                if self._proprio is None:
                    self.get_logger().error(
                        "hal.tracking_watch OFF (tracking_fault_window_s=0) on a live HAL: a "
                        "commanded joint that does not follow will not raise the e-stop"
                    )
                return
            from openral_hal._tracking_watch import TrackingWatch

            assert self._hal is not None  # invariant: configure built it
            tolerance = self.get_parameter("tracking_fault_tolerance_rad").value
            tolerance_m = self.get_parameter("tracking_fault_tolerance_m").value
            try:
                self._tracking = TrackingWatch(
                    self._hal.description,
                    tolerance_rad=float(tolerance),
                    tolerance_m=float(tolerance_m),
                    window_s=float(window_s),
                )
            except (TypeError, ValueError) as exc:
                raise ROSConfigError(f"tracking watch parameters refused: {exc}") from exc
            self.get_logger().info(
                f"hal.tracking_watch armed window_s={float(window_s)} tolerance_rad={tolerance} "
                f"tolerance_m={tolerance_m} joints={sorted(self._tracking.watched)}"
            )
            if not hasattr(self._hal, "last_applied_action"):
                self.get_logger().error(
                    f"hal.tracking_watch: {type(self._hal).__name__} exposes no "
                    "last_applied_action, so an ADR-0102 slot group's command is unknown and "
                    "clears the watch's targets: slot-grouped policies run unwatched"
                )

        def _judge_tracking(self, state: Any) -> None:  # noqa: ANN401  # reason: typed JointState lives in openral_core; duck-typed on the ROS path
            """Raise /openral/estop when a commanded joint does not follow (`TrackingWatch`).

            Live ``read_state`` HALs only: a snapshot-backed (sim-attached) HAL is skipped.
            """
            if self._tracking is None or self._proprio is not None:
                return
            import time

            self._raise_tracking_fault(
                self._tracking.observe_state(state.name, state.position, time.monotonic())
            )

        def _judge_tracking_read_failure(self) -> None:
            """A failed ``read_state`` with a target held for a whole window is a fault too."""
            if self._tracking is None:
                return
            import time

            self._raise_tracking_fault(self._tracking.observe_read_failure(time.monotonic()))

        def _raise_tracking_fault(self, fault: Any) -> None:  # noqa: ANN401  # reason: TrackingFault lives in openral_hal._tracking_watch, imported on the ROS path only
            """Latch the HAL's own e-stop and publish /openral/estop for ``fault`` (if any)."""
            if fault is None or self._estopped:
                return
            unheard: list[str] = []
            if self._ros_control_transport is not None:
                unheard = self._ros_control_transport.unheard_topics()
            cause = f"no controller listens on {', '.join(unheard)}; or " if unheard else ""
            from std_msgs.msg import Empty

            self._tracking.clear()
            unsent: Exception | None = None
            try:
                try:  # first: the vendor's stop below can take seconds
                    if self._estop_pub is not None:  # created by configure, before the watch arms
                        self._estop_pub.publish(Empty())
                except Exception as exc:  # reason: it must not cost this HAL its own stop
                    unsent = exc
                # Latch here too: never depend on this node receiving its own publication.
                self._on_estop(None)
            finally:  # after the stop: a log line can wait for a reader
                if unsent is not None:
                    self.get_logger().error(f"/openral/estop publish failed: {unsent}")
                self.get_logger().error(
                    f"hal.tracking_fault joint={fault.joint} target={fault.target:.4f} "
                    f"measured={fault.measured:.4f} error={fault.error:.4f} "
                    f"progress={fault.progress:.4f} window_s={fault.window_s:.2f}: the joint does "
                    f"not follow its command ({cause}drives not producing torque, or blocked); "
                    "raising e-stop"
                )

        def _on_safe_action(self, msg: object) -> None:
            """``/openral/safe_action`` callback.

            Decodes the action-chunk wire shape back into the typed
            ``Action`` via ``decode_action_chunk``. Hardcoding
            ``ControlMode.JOINT_POSITION`` here (the prior behaviour)
            silently misrouted per-mode chunks: a 6-D CARTESIAN_DELTA
            arrived looking like a 6-joint JOINT_POSITION row and the
            HAL's per-mode packer rejected it with a row-width error
            that only surfaced as a single WARN — symptom: the arm
            never moves in ``deploy sim`` even though policy_step
            keeps publishing big deltas.
            """
            if self._hal is None or self._estopped:
                return
            try:
                action = decode_action_chunk(msg)
            except ValueError as exc:  # pydantic ValidationError: the typed Action refused it
                action = None
                reason = f": {exc}"
            else:
                reason = ""
            if action is None:
                # Drop, never actuate: an exception here would escape the
                # executor and take the HAL node down mid-run.
                self.get_logger().error(
                    "hal.safe_action_malformed: dropped an undecodable chunk "
                    f"(control_mode={getattr(msg, 'control_mode', None)} "
                    f"n_dof={getattr(msg, 'n_dof', None)} horizon={getattr(msg, 'horizon', None)} "
                    f"flat_len={len(getattr(msg, 'flat', []) or [])}){reason}"
                )
                return
            if not self._send_action_traced(action, source="safe_action"):
                return
            # The position-stall grasp trigger needs the jaw's commanded target:
            # the command the HAL actually applied, never a re-staged copy of it.
            vision = getattr(self, "_vision_attachment", None)
            if vision is not None:
                self._fold_applied_command(vision, action)
            if self._tracking is not None:
                self._fold_applied_command(self._tracking, action)
            self._publish_action_applied_if_complete(action)

        def _fold_applied_command(self, vision: Any, action: Any) -> None:  # noqa: ANN401  # reason: typed Action is imported only on the ROS path
            """Tell the grasp trigger what the HAL applied for ``action`` (just sent OK).

            An ungrouped action is applied as sent, or as the HAL's ``applied_command``
            states when it has one (``AlohaHAL`` sends only row 0). An ADR-0102 slot is
            applied only as part of its composed group, once the HAL committed that very
            ``(runner_session_id, tick_index)`` — then the HAL's ``last_applied_action``
            (the composed full-dof command) is it; a slot that only staged applied nothing
            yet and changes nothing. A committed group whose command the HAL cannot state
            (no ``last_applied_action``, or ``None``) CLEARS the trigger's command: the
            jaw was just told something unknown, and the previous command — say, closed
            by the start-pose ramp while the policy has since opened the jaws — would
            read an open, stationary jaw as a stall (a phantom ATTACH). The no-accessor
            case is also logged once.
            """
            if int(action.tick_group_size) <= 1:
                # A HAL that sends only part of the chunk (AlohaHAL: row 0) states
                # what it applied; the watchers must judge that, not the last row.
                applied = getattr(self._hal, "applied_command", None)
                vision.observe_command(applied(action) if callable(applied) else action)
                return
            if not hasattr(self._hal, "last_applied_action"):
                if not self._warned_no_applied_action:
                    self._warned_no_applied_action = True
                    self.get_logger().error(
                        f"grasp trigger: {type(self._hal).__name__} exposes no "
                        "last_applied_action, so a slot group's jaw command is unknown and "
                        "the position-stall trigger's command is cleared (logged once)"
                    )
                vision.clear_command()
                return
            committed = (
                getattr(self._hal, "last_committed_tick", None),
                getattr(self._hal, "last_committed_session", None),
            )
            if committed != (int(action.tick_index), int(action.runner_session_id)):
                return
            applied = getattr(self._hal, "last_applied_action", None)
            if applied is None:
                vision.clear_command()
            else:
                vision.observe_command(applied)

        def _publish_action_applied_if_complete(self, action: Any) -> None:  # noqa: ANN401  # reason: typed Action is imported only on the ROS path
            """Acknowledge a tick only after its HAL application completes."""
            if self._action_applied_pub is None:
                return
            group_size = int(action.tick_group_size)
            tick = int(action.tick_index)
            session = int(action.runner_session_id)
            # A different, non-zero runner session is a restarted runner whose
            # ticks start over; the HAL adopts it only when its first group
            # commits (``TickWatermark``), so the ack renumbers only on completion
            # below. A monotonic ack would leave the new runner waiting on tick 1.
            new_session = session not in (0, self._last_action_applied_session)
            if session == 0 and tick == 1 and self._last_action_applied_tick > 1:
                # Session-less (no session id): Entry 036's heuristic — tick 1 is a
                # restarted runner (``refuse_stale_tick``).
                self._last_action_applied_tick = 0
                self._deferred_action_applied_tick = 0
            if tick <= 0 or (not new_session and tick <= self._last_action_applied_tick):
                return
            if group_size <= 1:
                complete = True
            else:
                committed_tick = getattr(self._hal, "last_committed_tick", None)
                if committed_tick is not None:
                    committed_session = getattr(self._hal, "last_committed_session", session)
                    complete = int(committed_tick) == tick and int(committed_session) == session
                else:
                    if self._safe_group_tick is None:
                        self._safe_group_tick = tick
                    elif self._safe_group_tick != tick:
                        self._safe_group_tick = tick
                        self._safe_group_count = 0
                    self._safe_group_count += 1
                    complete = self._safe_group_count == group_size
            if not complete:
                return
            if new_session:
                self._last_action_applied_tick = 0
                self._deferred_action_applied_tick = 0
            self._last_action_applied_session = session
            if not self._attachment_perception_ready():
                self._deferred_action_applied_tick = tick
                self.get_logger().info(
                    f"deferring action_applied tick={tick} for attachment perception"
                )
                # A holder that settled on another thread (the vision bridge on the
                # proprio thread) between that check and the store above notified a
                # tick of 0 — a lost wakeup that would strand this one. Re-check now
                # that it is stored; a notify after the store finds it either way.
                self._on_attachment_perception_ready()
                return
            self._publish_action_applied_tick(tick)

        def _attachment_barrier_holders(self) -> list[Any]:
            """Every component that can hold the attached-payload ack barrier.

            Two exist: the simulator sensor bridge (waits for the transparent
            depth frames that clear the payload out of the occupancy map) and
            the vision attachment bridge (waits for a bounded ``SegmentInView``
            round trip on real hardware) — alternatives in practice, but the
            tick must clear whichever are present, not only the first wired
            (CLAUDE.md §1.4).

            Invariant this imposes on a holder: ``_on_attachment_perception_ready``
            re-checks all of them, so one holder's notify can be swallowed
            while another is still busy — safe only because every holder
            re-issues its own notify whenever it settles (the sim bridge from
            its depth/voxel counters AND its "this revision masks no new
            geometry" path per ``(object_id, evidence_ref)``, which stops an
            ADR-0097 attestation-only re-publish deadlocking a successful
            place; the vision bridge from every terminal path including its
            own teardown). A holder that clears its hold silently would
            strand a deferred tick here.
            """
            candidates = (getattr(self, "_bridge", None), getattr(self, "_vision_attachment", None))
            return [holder for holder in candidates if holder is not None]

        def _attachment_perception_ready(self) -> bool:
            """Whether every attachment barrier holder has settled."""
            for holder in self._attachment_barrier_holders():
                ack_ready = getattr(holder, "attachment_action_ack_ready", None)
                if callable(ack_ready) and not ack_ready():
                    return False
            return True

        def _publish_action_applied_tick(self, tick: int) -> None:
            """Publish one completed tick and reset grouped-action bookkeeping."""
            from std_msgs.msg import UInt64

            # The deferral re-check and a holder's notify can both reach here for one
            # tick from two threads: check-and-publish once. Nothing under this lock
            # calls a barrier holder, so it nests under any holder's lock.
            with self._ack_publish_lock:
                if self._action_applied_pub is None or tick <= self._last_action_applied_tick:
                    return
                msg = UInt64()
                msg.data = tick
                self._action_applied_pub.publish(msg)
                self._last_action_applied_tick = tick
                self._safe_group_tick = None
                self._safe_group_count = 0
                self._deferred_action_applied_tick = 0

        def _on_attachment_perception_ready(self) -> None:
            """Release the grouped tick held while attached perception settles.

            Called by whichever barrier holder finished. It re-checks *all* of
            them before releasing, because with two holders wired one finishing
            does not mean the tick is safe to acknowledge.
            """
            if self._deferred_action_applied_tick > 0 and self._attachment_perception_ready():
                self.get_logger().info(
                    "attachment perception ready; releasing action_applied "
                    f"tick={self._deferred_action_applied_tick}"
                )
                self._publish_action_applied_tick(self._deferred_action_applied_tick)

        def _on_send_failure(self, exc: Exception, source: str) -> None:
            """A refused ``send_action``: skip the tick, or latch an e-stop the HAL raised.

            ``ROSEStopRequested`` from ``send_action`` means the HAL stopped itself
            mid-send (a ``GroupedRosControlHAL`` or ``ComposedHAL`` fan-out that reached
            some controllers but not all): an e-stop, never a skipped tick. It runs the
            node's full e-stop (``_on_estop``): the whole HAL's ``estop`` too, so a
            composed robot's other parts stop with the one that failed (an already-stopped
            ros2_control part keeps its acknowledged report, ``RosControlHAL.estop`` being
            idempotent). ``/openral/estop`` then carries it to the rest of the graph, best
            effort. Any other typed error skips the tick with a warning.
            """
            from openral_core.exceptions import ROSEStopRequested

            if not isinstance(exc, ROSEStopRequested):
                self.get_logger().warn(f"send_action ({source}) failed: {exc}")
                return
            fields = self._downstream_stop_fields()
            try:
                # Latch first; the graph-wide publish is best effort and must not undo it.
                self._on_estop(None)
                if self._estop_pub is not None:
                    from std_msgs.msg import Empty

                    try:
                        self._estop_pub.publish(Empty())
                    except Exception as pub_exc:  # reason: the local latch already holds
                        self.get_logger().error(f"/openral/estop publish failed: {pub_exc}")
            finally:  # after the stop: a log line can wait for a reader
                self.get_logger().fatal(f"send_action ({source}) e-stopped the HAL: {exc} {fields}")

        def _send_action_traced(self, action: Any, *, source: str) -> bool:  # noqa: ANN401  # reason: action shape is HAL-adapter-specific (numpy ndarray / dict / typed namedtuple)
            """Forward ``action`` to ``self._hal.send_action`` inside a ``hal.send_action`` span.

            Centralises OTel wiring for the
            ``/openral/safe_action`` path; the ``source`` argument is
            stamped on the span so the dashboard's Commands card can
            disambiguate the originating subscription.
            """
            from openral_observability import producer as ral_producer
            from openral_observability import semconv
            from opentelemetry import trace

            if self._hal is None:
                return False
            tick_idx = self._send_tick_idx
            self._send_tick_idx += 1
            tracer = trace.get_tracer("openral_hal.lifecycle")
            hal_adapter_label = type(self._hal).__name__.lower()
            applied = True
            with (
                _hal_duration_metric(semconv.METRIC_HAL_SEND_ACTION_DURATION, hal_adapter_label),
                tracer.start_as_current_span(
                    semconv.SPAN_HAL_SEND_ACTION,
                    attributes={
                        semconv.HAL_ADAPTER: hal_adapter_label,
                        semconv.HAL_CONTROL_MODE: action.control_mode.value,
                        semconv.TICK_IDX: tick_idx,
                        "openral.hal.action.source": source,
                    },
                ) as hal_send_span,
            ):
                try:
                    self._hal.send_action(action)
                except Exception as exc:  # reason: HAL surfaces typed errors; see _on_send_failure
                    hal_send_span.record_exception(exc)
                    applied = False
                    self._on_send_failure(exc, source)
                # Refresh the proprio snapshot after the step (this
                # runs in the default/"sim" group, so the MjData read is safe).
                if applied:
                    self._capture_proprio()
                # Per-mode payload field carries the first row for the
                # dashboard's Commands card. Cover every actuation mode an
                # rSkill can emit — including ``joint_velocities`` /
                # ``joint_torques`` / ``cartesian_pose``, which the robocasa
                # composite/velocity skills use; omitting them left the card's
                # "next" row blank for those skills. Empty → None so the
                # producer records "no row" instead of crashing on ``[0]``.
                next_row: list[float] | None
                if action.joint_targets:
                    next_row = list(action.joint_targets[0])
                elif action.joint_velocities:
                    next_row = list(action.joint_velocities[0])
                elif action.joint_torques:
                    next_row = list(action.joint_torques[0])
                elif action.cartesian_pose:
                    pose0 = action.cartesian_pose[0]
                    next_row = [*pose0.xyz, *pose0.quat_xyzw]
                elif action.cartesian_delta:
                    next_row = list(action.cartesian_delta[0])
                elif action.cartesian_twist:
                    next_row = list(action.cartesian_twist[0])
                elif action.body_twist:
                    next_row = list(action.body_twist[0])
                elif action.gripper:
                    next_row = [float(action.gripper[0])]
                else:
                    next_row = None
                ral_producer.record_action(
                    hal_send_span,
                    next_row=next_row,
                    dim=len(next_row) if next_row else None,
                    horizon=action.horizon,
                    applied=applied,
                )
            return applied

        def _on_estop(self, _msg: object, sent_ns: int = 0) -> None:
            """Latch and invoke downstream stop for HALs that explicitly opt in."""
            self._read_reason_for_stop()
            # Every copy counts, latched already or not (ADR-0140), except the kernel's own one
            # of the stop for which this node is latched, and may be lowering its arm.
            if self._stop_gate.note_stop(sent_ns=sent_ns) or not self._estopped:
                self._latch_for_stop()

        def _read_reason_for_stop(self) -> None:
            """Handle a kernel status that waits behind the e-stop it explains.

            The kernel says why it stops just before it does. When both wait, the executor hands
            over the e-stop first, and an arm that may sink would fall. Never fails: the stop
            comes next.
            """
            from openral_hal.protocol import LowerableHAL

            sub = self._safety_status_sub
            if sub is None or self._estopped or not isinstance(self._hal, LowerableHAL):
                return
            try:
                for status in _take_waiting(sub):
                    self._on_safety_status(status)
            except Exception as exc:  # reason: whatever it is, the stop must follow
                self.get_logger().error(f"openral_hal.stop_reason_unread: {exc}")

        def _report_stop_held(self) -> None:
            """Tell the kernel of a stop this node holds that the kernel has not counted."""
            floor = self._stop_gate.unheard_floor(latched=self._estopped)
            if floor is not None:
                self._stop_held_pub.publish(self._stop_held_cls(data=floor))

        def _on_safety_status(self, msg: object) -> None:
            """Latch for a kernel stop newer than the last release honoured (ADR-0140)."""
            from openral_core.stop_epoch import launch_gone_at_ns

            stop_epoch = int(getattr(msg, "stop_epoch", 0))
            launch_gone_at = launch_gone_at_ns(msg)
            if not self._stop_gate.note_status(
                latched=bool(getattr(msg, "latched", False)),
                stop_epoch=stop_epoch,
                launch_gone_at_ns=launch_gone_at,
            ):
                return
            if self._lowering_for is not None and stop_epoch <= self._lowering_for:
                return  # its 1 Hz repeat
            # Whoever started the deploy is gone. That is nobody's e-stop: no hurry, so an arm
            # without brakes may sink.
            self._latch_for_stop(lower_for=None if launch_gone_at is None else stop_epoch)

        def _latch_for_stop(self, *, lower_for: int | None = None) -> None:
            """Latch and stop; idempotent while latched, except that it ends a lowering.

            ``lower_for``: the count of a stop for which a ``LowerableHAL`` may let its arm sink.
            """
            from openral_hal.protocol import FinishEStopHAL

            self._release_held = False  # granted before this stop
            if self._estopped:
                if self._lowering_for is not None:
                    self._lowering_for = None
                    self._hal_stop_owed = True
                    self._invoke_hal_estop()
                    self._hal_stop_owed = False
                    self.get_logger().error("openral_hal.estop_received; lowering cut short.")
                return
            self._hal_stop_owed = True
            self._estopped = True
            if self._tracking is not None:
                self._tracking.clear()
            self.get_logger().error(
                "openral_hal.estop_received; ignoring further commands until reset."
            )
            # Ordering is deliberate: latch, then STOP, then report. The latch
            # above is what makes `_on_safe_action` drop commands, and the
            # physical stop below must not queue behind telemetry. Reporting
            # runs in a `finally` so an e-stop is counted even when the vendor
            # stop path raises, and even for HALs that opt out of it entirely
            # (the early return in `_invoke_hal_estop`) — an uncounted e-stop
            # is exactly the blind spot this exists to close.
            try:
                if lower_for is not None and self._start_lowering():
                    self._lowering_for = lower_for
                    from rclpy.clock import Clock, ClockType

                    self._lowering_timer = self.create_timer(
                        _LOWERING_POLL_S,
                        self._poll_lowering,
                        clock=Clock(clock_type=ClockType.STEADY_TIME),
                    )
                    self._hal_stop_owed = False  # the torque watcher finishes it
                else:
                    self._invoke_hal_estop()
                    # An interrupt can come back as an error of rclpy, which the HAL reports as a
                    # stop that is not acknowledged.
                    self._hal_stop_owed = (
                        isinstance(self._hal, FinishEStopHAL)
                        and self._downstream_stop_fields()["downstream_stop"] == "unacknowledged"
                    )
                self._stop_stale_motion("estop")
            finally:
                self._discard_staged_slots("estop")
                self._emit_estop_telemetry()

        def _discard_staged_slots(self, boundary: str) -> None:
            """Drop the HAL's half-staged ADR-0102 slot group at a stop boundary.

            Done here, for every HAL that stages groups (``discard_staged_slots``),
            not only in the opted-in ``estop()``: a latch-only HAL (the MuJoCo
            twin) never receives ``estop()``, so a tick cut short by a kernel
            stop survived ``openral estop reset`` and the next goal's first slot
            reported it as an incomplete group (Thor twin pass, 2026-10-03).
            Slots are dropped while latched, so anything staged at either edge
            is from before the stop.
            """
            discard = getattr(self._hal, "discard_staged_slots", None)
            if discard is None:
                if not self._logged_no_slot_groups:
                    self._logged_no_slot_groups = True
                    self.get_logger().info(
                        f"openral_hal.slot_group_discard_skipped boundary={boundary}: "
                        f"{type(self._hal).__name__} stages no slot groups"
                    )
                return
            dropped = int(discard())
            if dropped:
                self.get_logger().info(
                    f"openral_hal.slot_group_discarded boundary={boundary} slots={dropped}"
                )

        def _stop_stale_motion(self, boundary: str) -> None:
            """A sim HAL drops the setpoints in flight at the latch and its clear (#700 item 1).

            Real HALs stop through ``estop()`` / ``reset_estop()``; a sim HAL that does not
            opt into those (``SimAttachedHAL``) otherwise kept a held base twist and its
            arm targets across the latch and moved toward them after the clear.
            """
            stop = getattr(self._hal, "stop_stale_motion", None)
            if not callable(stop):
                return
            try:
                stop()
            except Exception as exc:  # reason: a stop path must never take the node down
                self.get_logger().error(f"hal.stop_stale_motion failed at {boundary}: {exc}")

        def _invoke_hal_estop(self, finish_within_s: float | None = None) -> None:
            """Call the vendor stop path for HALs that opt into it.

            With ``finish_within_s`` the process is ending: a ``FinishEStopHAL`` finishes its
            stop within that time.
            """
            from openral_hal.protocol import FinishEStopHAL, LifecycleEStopHAL

            if self._hal is None or not isinstance(self._hal, LifecycleEStopHAL):
                return
            from openral_core.exceptions import ROSEStopRequested

            try:
                if finish_within_s is not None and isinstance(self._hal, FinishEStopHAL):
                    self._hal.finish_estop(timeout_s=finish_within_s)
                else:
                    self._hal.estop()
            except ROSEStopRequested as exc:
                # The Protocol promises this exception from every estop(); whether
                # the downstream controller actually acknowledged the stop is in
                # the HAL's report, and an unacknowledged stop is a FATAL — the
                # local latch drops commands, but the physical robot is unproven.
                fields = self._downstream_stop_fields()
                if fields.get("downstream_stop") == "acknowledged":
                    self.get_logger().error(f"hardware estop completed: {exc}")
                else:
                    self.get_logger().fatal(
                        f"hardware estop NOT acknowledged downstream — only the local latch "
                        f"holds: {exc} {fields}"
                    )
            except Exception as exc:  # reason: latch must survive a vendor stop-path failure
                self.get_logger().fatal(f"hardware estop failed: {exc}")
            except KeyboardInterrupt:  # the process is ending: ``shutdown_hal`` stops again
                self.get_logger().fatal(
                    "hardware estop NOT acknowledged downstream: a signal ended the HAL meanwhile"
                )
                raise

        def _downstream_stop_fields(self) -> dict[str, str]:
            """Flatten the HAL's last ``DownstreamStopReport`` for logs and ``/diagnostics``.

            ``downstream_stop`` reads ``acknowledged`` only when the HAL proved
            its controller / vendor stop, ``unacknowledged`` when it tried and
            was refused, and ``unproven`` for a HAL that cannot report (a
            latch-only legacy adapter, or one that has not e-stopped yet).
            """
            from openral_hal.ros_control import DownstreamStopReporting

            hal = self._hal
            if isinstance(hal, DownstreamStopReporting):
                report = hal.last_stop_report
                if report is not None:
                    return report.fields()
            return {"downstream_stop": "unproven"}

        def _emit_estop_telemetry(self) -> None:
            """Report the e-stop on the OTLP path: span event + counter.

            The dashboard ingests OTLP, not ROS topics, so ``/openral/estop``
            is invisible to it. Its Command-band ``e-stops`` counter reads
            ``openral.event.estop_requested``, which nothing emitted — the
            widget therefore read **0 no matter how many e-stops fired**, and a
            safety indicator that cannot leave zero reads as "no e-stops have
            occurred". Same for the ``openral.hal.estop.count`` instrument.

            This node is the right and only chokepoint: it is the shared
            lifecycle base every robot HAL runs on, and it sits on the
            actuation side — if it fires, commands are already being dropped.
            Counting at the six ``/openral/estop`` publishers would need six
            call sites (one of them the C++ kernel) and counting at every
            subscriber would multiply a single e-stop into several.

            Never raises: an exception escaping here would propagate out of the
            e-stop callback, and telemetry must not be able to disturb the
            stop path (CLAUDE.md §1.1).
            """
            try:
                from openral_observability import metrics as ral_metrics
                from openral_observability import semconv
                from opentelemetry import trace

                adapter = type(self._hal).__name__ if self._hal is not None else "none"
                attrs = {semconv.HAL_ADAPTER: adapter}
                span = trace.get_current_span()
                if span.is_recording():
                    span.add_event(semconv.EVENT_ESTOP_REQUESTED, attributes=attrs)
                else:
                    # No active span in a bare ROS callback — open a transient
                    # one so the event still reaches the collector (mirrors
                    # `reasoner_node._emit_skill_failure_event`).
                    tracer = trace.get_tracer("openral.hal")
                    with tracer.start_as_current_span("hal.estop") as estop_span:
                        estop_span.add_event(semconv.EVENT_ESTOP_REQUESTED, attributes=attrs)
                ral_metrics.get_hal_estop_count().add(1, {semconv.LABEL_HAL_ADAPTER: adapter})
            except Exception as exc:  # reason: telemetry must never disturb the stop path
                self.get_logger().warning(f"estop telemetry failed: {exc!s}")

        def _on_estop_cleared(self, msg: object) -> None:
            """Clear the estop latch when the reset authority broadcasts /openral/estop_cleared.

            Recovery is per-HAL policy. HALs without the hardware-estop opt-in
            just clear the local latch — without that the node dropped every
            command (``_on_safe_action`` returns early on ``_estopped``) and
            never resumed until a node restart. Opted-in HALs declare
            ``estop_recovery``: ``RESETTABLE`` HALs get ``reset_estop()`` and
            then resume, while ``RESTART_REQUIRED`` HALs (e.g. Galaxea A1,
            whose estop stops the entire ROS 1 sidecar) deliberately keep the
            latch — a full lifecycle restart with fresh alignment is the only
            way back. The safety kernel publishes this itself when it accepts a
            reset, so its cooldown gate has already passed.

            A half-staged slot group is dropped first, latched or not: a stop
            whose ``/openral/estop`` this node missed must not leave one behind
            either.

            The release must cover every stop this node holds (ADR-0140): one the kernel
            granted before a newer stop reached this node is refused, however late it
            arrives, and this node stays latched.
            """
            self._discard_staged_slots("estop_cleared")
            stop_epoch = int(getattr(msg, "stop_epoch", 0))
            if not self._stop_gate.accept_release(stop_epoch):
                self.get_logger().warning(
                    f"openral_hal.estop_clear_refused stop_epoch={stop_epoch} "
                    f"needs>={self._stop_gate.floor}: granted before a stop this node holds; "
                    "staying latched. If the kernel missed that stop it is told now and stops "
                    "too; reset again after that."
                )
                return
            if not self._estopped:
                return
            if self._holds_releases:
                self._release_held = True
                self.get_logger().warning(
                    "openral_hal.estop_clear_held: this node is not active, so the robot stays "
                    "stopped; the release is applied when it is activated."
                )
                return
            self._release_latch()

        def _apply_held_release(self) -> None:
            """On activate: apply a release accepted while inactive, unless a stop followed it."""
            self._holds_releases = False
            if self._release_held:
                self._release_held = False
                self._release_latch()

        def _release_latch(self) -> None:
            """Re-arm the HAL as its recovery policy allows, then drop the latch."""
            self._stop_stale_motion("estop_cleared")

            from openral_hal.protocol import (
                EStopRecovery,
                LifecycleEStopHAL,
                ResettableLifecycleEStopHAL,
            )

            if isinstance(self._hal, LifecycleEStopHAL):
                recovery = self._hal.estop_recovery
                if recovery == EStopRecovery.RESTART_REQUIRED:
                    self.get_logger().error(
                        "openral_hal.estop_clear_rejected; this real HAL requires a full "
                        "lifecycle restart and fresh alignment after hardware estop."
                    )
                    return
                if recovery != EStopRecovery.RESETTABLE:
                    self.get_logger().fatal(
                        f"openral_hal.estop_clear_rejected; unsupported recovery policy "
                        f"{recovery!r}."
                    )
                    return
                if not isinstance(self._hal, ResettableLifecycleEStopHAL):
                    self.get_logger().fatal(
                        "openral_hal.estop_clear_rejected; resettable HAL does not implement "
                        "reset_estop()."
                    )
                    return
                try:
                    self._hal.reset_estop()
                except Exception as exc:  # reason: never clear local latch after reset failure
                    self.get_logger().fatal(f"hardware estop reset failed: {exc}")
                    return
            self._estopped = self._hal_stop_owed = False
            if self._tracking is not None:
                self._tracking.clear()
            self.get_logger().info("openral_hal.estop_cleared; resuming command execution.")

    class _FactoryHALLifecycleNode(HALLifecycleNodeBase):
        """Thin subclass that takes a zero-arg HAL factory.

        Used by ``make_lifecycle_main`` for HAL adapters whose
        constructor has no ROS parameters worth exposing (UR5e / UR10e
        / Franka). The factory is stored at construction time and
        invoked by ``_create_hal``.
        """

        def __init__(
            self,
            node_name: str,
            hal_factory: HALFactory,
            *,
            parameter_overrides: list[Any] | None = None,
        ) -> None:
            super().__init__(node_name, parameter_overrides=parameter_overrides)
            self._hal_factory = hal_factory

        def _create_hal(self) -> HAL:
            return self._hal_factory()

    class ManifestHALLifecycleNode(HALLifecycleNodeBase):
        """Manifest-driven node: builds its HAL via ``build_hal(mode=...)``.

        Used by ``make_lifecycle_main_from_manifest``. Reads
        ``robot_yaml`` + ``hal_mode`` params and routes through the single
        resolver seam, so one node class serves sim and real for every robot.

        The HAL's construction kwargs (serial ``port``, ``robot_ip``, …) come
        from the manifest's ``hal.parameters.defaults`` block,
        threaded by ``openral_hal.build_hal`` — so a parameterised robot
        needs no bespoke ``_create_hal`` subclass, only a manifest entry. This
        is the generic node that the per-robot lifecycle packages collapse
        into (issue #191).
        """

        #: ``/openral/viz/sim_scene``'s latched publisher while active (sims only).
        _sim_scene_pub: Any = None
        #: The payload last latched on it (a reset re-latches only a changed scene).
        _sim_scene_payload: dict[str, object] | None = None
        # The scene grade publisher (`_subscribe_active_task`) and whether this node's
        # listener is on the HAL (it outlives a cleanup, so it is added once).
        _placement_grade_pub: Any = None
        _placement_grade_listening: bool = False
        _gravity_compensation_sub: Any = None  # `_subscribe_gravity_compensation`

        def __init__(
            self,
            node_name: str,
            *,
            parameter_overrides: list[Any] | None = None,
        ) -> None:
            """Declare the manifest-driven params (``robot_yaml`` + ``hal_mode`` + sensor knobs).

            All read-only (``HALLifecycleNodeBase.declare_parameters``): set them at
            launch or via ``parameter_overrides``.
            """
            super().__init__(node_name, parameter_overrides=parameter_overrides)
            self.declare_parameter("robot_yaml", "")
            self.declare_parameter("hal_mode", "sim")
            self.declare_parameter("sim_env_yaml", "")
            # Real-HW transport overrides: `openral deploy run`
            # forwards the robot manifest's hal transport overrides (serial `port` /
            # `robot_ip` / `fci_ip`) + hal.params (calibration `id`) via the
            # HAL params file. They MUST be declared here or rclpy silently
            # drops them and build_hal falls back to the manifest's defaults —
            # observed as the SO-101 node connecting to /dev/ttyUSB0 while the
            # arm sat on /dev/ttyACM0, then reading with no calibration.
            # Empty string = unset (manifest default applies).
            self.declare_parameter("port", "")
            self.declare_parameter("robot_ip", "")
            self.declare_parameter("fci_ip", "")
            self.declare_parameter("id", "")
            # Calibration directory override. `deploy run` forwards
            # the deploy's `calibration_dir` HAL override so a deploy can
            # load a calibration committed next to its config instead of the
            # ambient HF cache (which may hold several stale `<id>.json` for one
            # arm). Empty string = unset (lerobot's default HF cache dir).
            self.declare_parameter("calibration_dir", "")
            # Generic HAL constructor kwargs as a JSON object. `openral deploy
            # sim|run` fills it from the merged `DeployScene.hal.defaults` +
            # `--hal` overrides, so a new robot's transport kwarg (galaxea
            # `host`, openarm `left_can_interface`, …) reaches build_hal without
            # a new declared param here. The named params above win per-key;
            # build_hal drops keys the constructor does not accept. "" = none.
            self.declare_parameter("hal_transport_json", "")
            # Scene-level MJCF composition (a `SceneComposition` as
            # JSON). `openral deploy sim` forwards the DeployScene's `composition`
            # here so the SCENE (not the robot manifest) owns its arena. Takes
            # precedence over `scene_defaults.composition`; "" = none.
            self.declare_parameter("scene_composition_json", "")
            self.declare_parameter("viewer_enabled", True)
            self.declare_parameter("walking_enabled", False)
            self.declare_parameter("camera_publish_rate_hz", 10.0)
            self.declare_parameter("viewer_sync_rate_hz", 30.0)
            # scan_* envelope params deploy_sim injects for lidar robots; declare
            # so rclpy accepts the override (Phase 2 consumes them). Defaults are
            # placeholders overridden from the manifest's lidar_2d sensor.
            self.declare_parameter("scan_publish_rate_hz", 10.0)
            self.declare_parameter("scan_n_beams", 360)
            self.declare_parameter("scan_max_range_m", 12.0)
            self.declare_parameter("scan_min_range_m", 0.05)
            # depth_* params for PointCloud2 streams (Phase 2).
            # Gated by bridge on live MuJoCo handles + manifest depth sensor.
            self.declare_parameter("depth_publish_rate_hz", 10.0)
            self.declare_parameter("depth_max_range_m", 5.0)
            # 0 = sized from each depth sensor's declared resolution (depth_cast_stride).
            self.declare_parameter("depth_pixel_stride", 0)
            # Mobile-base params (issue #191 Phase 3): consumed by MobileBaseBridge
            # only when the manifest declares `base_joints` (panda_mobile today).
            # Harmless for fixed-base arms — declared so deploy_sim's
            # `odom_publish_rate_hz` default + a `cmd_vel_topic` override are
            # accepted by rclpy.
            self.declare_parameter("odom_publish_rate_hz", 20.0)
            self.declare_parameter("cmd_vel_topic", "/cmd_vel")
            # Vision attachment-evidence leg (real hardware). OFF by default and
            # opt-in: it publishes /openral/attachment_state, which the sim
            # sensor bridge also drives from MuJoCo ground truth, and two
            # authorities on one attachment topic is not a thing to arrive at by
            # accident. Needs an active `openral_perception_ros/segmenter_node`
            # serving SegmentInView; without one every grasp degrades (visibly)
            # to the conservative GRIPPER_CLOSURE box. The grasp trigger is the
            # jaw position stalling short of its command (manifest
            # closure_calibration); no effort channel is read.
            from openral_core import VisionAttachmentRuntime
            from openral_core.depth_extrinsic import MAX_PLANAR_ERR_M

            from openral_hal.vision_attachment_bridge import DEFAULT_SEGMENT_SERVICE

            # ``attachment_kernel_*``: set by the deploy launch from the safety kernel's own
            # configuration: whether it checks attached payloads, and its collision-model
            # link names (["*"]: not given, unchecked; other launches keep the old behaviour).
            self.declare_parameters(
                "",
                [
                    ("vision_attachment_enabled", False),
                    ("attachment_kernel_checked", True),
                    ("attachment_kernel_link_names", ["*"]),
                ],
            )
            self.declare_parameter("vision_attachment_camera", "")
            self.declare_parameter("vision_attachment_depth_topic", "")
            # Empty → the camera's conventional depth/camera_info topic. The
            # driver's live K is the only one ever projected through.
            self.declare_parameter("vision_attachment_camera_info_topic", "")
            self.declare_parameter("vision_attachment_service", DEFAULT_SEGMENT_SERVICE)
            # The robot self-filter's output for the attach camera, set by the deploy
            # launch when that filter runs: the grasp target fit drops the robot's points.
            self.declare_parameter("vision_attachment_self_filtered_cloud_topic", "")
            # Seconds. A warmed SAM 2.1 call is ~53 ms on the reference GPU; the
            # default leaves ~4x margin while staying the same order as the
            # ~100 ms barrier it rides inside. A CPU-only host must raise it.
            self.declare_parameter("vision_attachment_deadline_s", 0.25)
            # evidence_timeout_s: seconds; the attachment heartbeat stops once the
            # newest sample with a finite jaw position for every gripper is older
            # than this, so a dead position channel becomes a kernel drop, not a
            # stale "nothing attached".
            # mask_depth_max_skew_s: seconds, the largest |mask capture stamp -
            # depth stamp| a SegmentInView mask is back-projected across (same-grab
            # pairs are 0; 0.1 admits one frame of cache lag at >= 10 Hz).
            # grid_max_age_s: oldest world-voxel grid the grasp-target / place
            # legs use — the deploy passes the kernel's world_voxel_deadline_s.
            # release_clear_m: the deploy passes the kernel's world-voxel margin +
            # one voxel resolution. Both are 0.0 = unset, and REQUIRED with the leg
            # on: they belong to the kernel this deploy runs, so no cell's values are
            # a safe fallback (refused at activate). release_clear_m above
            # vision_attachment_bridge.MAX_RELEASE_CLEAR_M (0.1 m) is refused by the
            # bridge at activate too. release_timeout_s bounds the release window. See
            # VisionAttachmentConfig.
            self.declare_parameters(
                "",
                [
                    ("vision_attachment_evidence_timeout_s", 0.5),
                    ("vision_attachment_mask_depth_max_skew_s", 0.1),
                    ("vision_attachment_grid_max_age_s", 0.0),
                    ("vision_attachment_release_clear_m", 0.0),
                    ("vision_attachment_release_timeout_s", 3.0),
                ],
            )
            # Seconds; 0 = derive the grasp trigger's max sample gap from the joint-state
            # rate (PositionStallConfig.for_rate). An operator calibration override.
            self.declare_parameter("vision_attachment_trigger_max_gap_s", 0.0)
            self.declare_parameter("vision_attachment_tcp_frame", "")
            self.declare_parameter("vision_attachment_jaw_tip_frames", [""])
            # "manifest_link=tf_frame" entries for links the published TF tree
            # names differently (same body only — see VisionAttachmentConfig).
            self.declare_parameter("vision_attachment_tf_frames", [""])
            # Pre-grasp target producer leg (real pick-and-place design §2.2),
            # owned by the vision attachment bridge. OFF by default: it measures
            # the region a grasp-target exemption would be armed with.
            self.declare_parameter("vision_attachment_grasp_target_enabled", False)
            # freeze_s: seconds the last accepted region survives a lost view; 0 =
            # derive it as 2x vision_attachment_grid_max_age_s (the kernel voxel
            # deadline). The support search depth, support ring reach and own-hand
            # occluder reach are calibration points (VisionAttachmentConfig).
            self.declare_parameters(
                "",
                [
                    ("vision_attachment_grasp_target_rate_hz", 3.0),
                    ("vision_attachment_grasp_target_freeze_s", 0.0),
                    ("vision_attachment_grasp_target_min_cells", 8),
                    ("vision_attachment_grasp_target_min_cover", 0.5),
                    ("vision_attachment_grasp_target_support_search_below_m", 0.15),
                    ("vision_attachment_grasp_target_support_probe_margin_m", 0.05),
                    ("vision_attachment_grasp_target_occluder_margin_m", 0.05),
                    # Approach-armed target distance, metres; 0 = off (the default).
                    ("vision_attachment_grasp_target_approach_m", 0.0),
                    # Camera-first instance pre-measurement, map-confirmed (prototype, issue #349).
                    ("vision_attachment_grasp_target_premeasure", False),
                    # Grasp-target bloat, metres (0 = unbloated; a real value, not "unset"):
                    # the deploy scene's VisionAttachmentRuntime default.
                    (
                        "vision_attachment_grasp_target_margin_m",
                        VisionAttachmentRuntime.DEFAULT_GRASP_TARGET_MARGIN_M,
                    ),
                ],
            )
            # Real place producer leg (real pick-and-place design §2.3). OFF by
            # default: drafted, unapproved ADR-0097 / ADR-0092 D6 amendments. It
            # measures the surface directly under the carried payload from the voxel
            # map; nothing about the cell is surveyed or named. freeze_s 0 = derive it
            # as 2x vision_attachment_grid_max_age_s (also its ceiling); the extrinsic
            # bound defaults to openral_core.depth_extrinsic.MAX_PLANAR_ERR_M; the
            # search depth is how far under the payload it looks. Calibration points.
            self.declare_parameter("vision_attachment_place_target_enabled", False)
            self.declare_parameters(
                "",
                [
                    ("vision_attachment_place_target_rate_hz", 2.0),
                    ("vision_attachment_place_target_freeze_s", 0.0),
                    ("vision_attachment_place_target_search_depth_m", 0.20),
                    ("vision_attachment_place_target_extrinsic_error_m", MAX_PLANAR_ERR_M),
                    # False when the #418 object tracker owns /openral/attachment_state
                    # (DeployRuntime.object_tracking tracking | on): the bridge publishes nothing.
                    ("vision_attachment_publish_attachment_state", True),
                ],
            )
            self._bridge: Any = None
            self._mobile_base: Any = None
            self._vision_attachment: Any = None
            # Reflective ``ResetToPose`` service (issue #191 Phase 2):
            # opened in on_configure_post_hal only when the built
            # HAL exposes ``reset_to_pose`` (every MujocoArmHAL sim arm does;
            # PandaMobileHAL / SimAttachedHAL do not), so a robot needs no
            # bespoke service wiring.
            self._reset_to_pose_srv: Any = None
            self._reset_episode_srv: Any = None
            self._active_task_sub: Any = None

        def _create_hal(self) -> HAL:
            from openral_core import RobotDescription
            from openral_core.exceptions import ROSConfigError

            from openral_hal import build_hal
            from openral_hal.resolver import twin_scene_composition

            robot_yaml = self.get_parameter("robot_yaml").get_parameter_value().string_value
            if not robot_yaml:
                raise ROSConfigError(
                    f"{self._node_name}: the 'robot_yaml' parameter is required "
                    "(path to robots/<id>/robot.yaml); `openral deploy sim`/`deploy run` inject it."
                )
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value or "sim"
            sim_env_yaml = (
                self.get_parameter("sim_env_yaml").get_parameter_value().string_value or None
            )
            description = RobotDescription.from_yaml(robot_yaml)
            self.get_logger().info(
                f"{hal_mode} mode: building HAL for robot={description.name} from {robot_yaml}"
                + (f" scene={sim_env_yaml}" if sim_env_yaml else "")
            )
            # Declarative MJCF scene composition (issue #191 Phase 3b).
            # When building a bare sim HAL (no scene-attach), call the named
            # composer and thread the resulting MJCF in as the HAL's `mjcf_path`.
            # Which composition is the one rule `twin_scene_composition` (the
            # scene's, forwarded as `scene_composition_json`, else the manifest's
            # `scene_defaults.composition`), shared with `deploy sim`.
            import json

            from openral_core.schemas import SceneComposition

            transport_json = (
                self.get_parameter("hal_transport_json").get_parameter_value().string_value
            )
            transport: dict[str, object] = json.loads(transport_json) if transport_json else {}
            if not isinstance(transport, dict):
                raise ROSConfigError(
                    f"{self._node_name}: 'hal_transport_json' must be a JSON object, "
                    f"got {type(transport).__name__}."
                )
            scene_comp_json = (
                self.get_parameter("scene_composition_json").get_parameter_value().string_value
            )
            composition = twin_scene_composition(
                description,
                SceneComposition.model_validate_json(scene_comp_json) if scene_comp_json else None,
            )
            if hal_mode == "sim" and sim_env_yaml is None and composition is not None:
                transport["mjcf_path"] = self._compose_scene_mjcf(description, composition)
            # Real-HW transport overrides (`deploy run` → HAL params file →
            # the params declared in __init__). Only non-empty values are
            # threaded so build_hal's manifest-defaults fallback still applies
            # per-key. mode is validated by build_hal (sim|real).
            for _transport_key in ("port", "robot_ip", "fci_ip", "id", "calibration_dir"):
                _value = self.get_parameter(_transport_key).get_parameter_value().string_value
                if _value:
                    transport[_transport_key] = _value
            if self.get_parameter("walking_enabled").get_parameter_value().bool_value:
                transport["walking_enabled"] = True
            return build_hal(
                description,
                mode=hal_mode,  # type: ignore[arg-type]  # reason: hal_mode is a ROS param string validated as sim|real by build_hal
                transport=transport,
                sim_env_yaml=sim_env_yaml,
            )

        def _compose_scene_mjcf(self, description: RobotDescription, composition: object) -> str:
            """Run a manifest `scene_composition` composer, write the MJCF, return its path.

            The composer (a ``"module:fn"`` string) returns ``(xml, meshdir)``; the
            XML is written next to ``meshdir`` so relative mesh paths resolve, and
            the path is threaded into the HAL as ``mjcf_path``. Issue #191 Phase 3b
            replaces openarm's bespoke ``_create_hal`` scene splicing.
            """
            from openral_core.code_refs import import_code_ref

            # Re-checked although SceneComposition validated it: openral_* only.
            composer = import_code_ref(
                composition.composer,  # type: ignore[attr-defined]  # reason: composition is untyped (manifest or scene JSON model)
                setting="composition.composer",
            )
            xml, meshdir = composer(**composition.params)  # type: ignore[attr-defined,operator]  # reason: import_code_ref returns object; the composer contract is (xml, meshdir)
            scene_path = meshdir.parent / f"{description.name}_composed_scene.xml"
            scene_path.write_text(xml)
            self.get_logger().info(
                f"composed scene MJCF for {description.name} at {scene_path} "
                f"via {composition.composer}"  # type: ignore[attr-defined]
            )
            return str(scene_path)

        def _heartbeat_extra_fields(self) -> dict[str, str]:
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value or "sim"
            robot_yaml = self.get_parameter("robot_yaml").get_parameter_value().string_value
            return {"mode": hal_mode, "robot_yaml": robot_yaml}

        def on_configure_pre_connect(self) -> None:
            """Wire a real Interbotix HAL's ``xs_sdk`` transport (its ``connect()`` needs it)."""
            self._attach_interbotix_transport()

        def on_configure_post_hal(self) -> TransitionCallbackReturn:
            """Open ``/openral/<robot>/reset_to_pose`` for a sim HAL that supports it.

            A maintenance/test snap of the simulator; the skill runner never calls
            it. Wired by reflection: a sim HAL without ``reset_to_pose``
            (panda_mobile, scene-attached backends) gets no service.

            Never opened with ``hal_mode:=real``, whatever the HAL offers: such a
            move would bypass the safety kernel, and it would block this node's one
            executor thread, so ``/openral/estop`` would wait for it.
            """
            assert self._hal is not None
            self._attach_ros_control_transport()
            self._open_reset_episode_service()
            self._subscribe_active_task()
            self._subscribe_gravity_compensation()
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value
            if hal_mode == "real" or not callable(getattr(self._hal, "reset_to_pose", None)):
                return TransitionCallbackReturn.SUCCESS
            from pathlib import Path

            from openral_msgs.srv import (
                ResetToPose,
            )

            # Topic uses the robot_id (manifest directory name) to match what
            # `openral deploy sim` wires (`/openral/<robot_id>/reset_to_pose`),
            # which can differ from `description.name` (openarm dir "openarm" vs
            # name "openarm_v2"). Fall back to the HAL's name when robot_yaml is
            # absent (a directly-injected HAL in unit tests).
            robot_yaml = self.get_parameter("robot_yaml").get_parameter_value().string_value
            robot = (
                Path(robot_yaml).parent.name
                if robot_yaml
                else getattr(self._hal.description, "name", self._node_name)
            )
            topic = f"/openral/{robot}/reset_to_pose"
            self._reset_to_pose_srv = self.create_service(
                ResetToPose, topic, self._handle_reset_to_pose
            )
            self.get_logger().info(f"ResetToPose service ready at {topic}")
            return TransitionCallbackReturn.SUCCESS

        def _robot_id(self) -> str:
            """The ``/openral/<robot>/...`` service segment: the manifest directory name."""
            from pathlib import Path

            assert self._hal is not None
            robot_yaml = self.get_parameter("robot_yaml").get_parameter_value().string_value
            return (
                Path(robot_yaml).parent.name
                if robot_yaml
                else getattr(self._hal.description, "name", self._node_name)
            )

        def _open_reset_episode_service(self) -> None:
            """Open ``/openral/<robot>/reset_episode`` iff the HAL can start a fresh episode.

            Reflection, like ``reset_to_pose``: only a sim-attached HAL exposes
            ``reset_episode``, so a real robot never gets the service; a HAL that
            refuses every reset (``episode_reset_supported = False``, a shared-world
            arm) is not advertised either.
            """
            if not callable(getattr(self._hal, "reset_episode", None)):
                return
            if not getattr(self._hal, "episode_reset_supported", True):
                return
            from std_srvs.srv import Trigger

            robot = self._robot_id()
            topic = f"/openral/{robot}/reset_episode"
            self._reset_episode_srv = self.create_service(
                Trigger, topic, self._handle_reset_episode
            )
            self.get_logger().info(f"reset_episode service ready at {topic}")

        def _subscribe_gravity_compensation(self) -> None:
            """Feed ``/openral/sim/gravity_compensation`` to the HAL iff it can switch it.

            Reflection, like ``_subscribe_active_task``: a sim-attached HAL exposes
            ``set_gravity_compensation`` (an Isaac twin's arm gravity feed-forward). The
            rSkill runner publishes ``False`` for a goal whose skill was trained without
            it and ``True`` at that goal's end. RELIABLE / TRANSIENT_LOCAL / KEEP_LAST 1
            on both ends: a HAL that (re)activates late still reads the current switch.
            """
            switch = getattr(self._hal, "set_gravity_compensation", None)
            if not callable(switch):
                return
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from std_msgs.msg import Bool

            self._gravity_compensation_sub = self.create_subscription(
                Bool,
                GRAVITY_COMPENSATION_TOPIC,
                lambda msg: switch(bool(msg.data)),
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )

        def _subscribe_active_task(self) -> None:
            """Feed ``/openral/reward/active_task`` to the HAL iff it grades goals.

            Reflection, like ``reset_episode``: a sim-attached HAL exposes
            ``set_active_task`` (deploy sim's per-goal placement grading). The rSkill
            runner publishes each goal's prompt there on accept and ``""`` at its
            end (the reasoner the same, in a mission). The callback runs on the
            executor thread that steps the env, so the sidecar socket is never
            shared. RELIABLE / VOLATILE / KEEP_LAST 1 matches both publishers.
            """
            set_active_task = getattr(self._hal, "set_active_task", None)
            if not callable(set_active_task):
                return
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from std_msgs.msg import String

            self._active_task_sub = self.create_subscription(
                String,
                "/openral/reward/active_task",
                lambda msg: set_active_task(str(msg.data)),
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    depth=1,
                ),
            )
            # The graded goal's grade (the scene's success condition for its prompt), for
            # the rSkill runner to report as the goal's task outcome. RELIABLE /
            # TRANSIENT_LOCAL / KEEP_LAST 1: a late runner still reads the current grade.
            add_listener = getattr(self._hal, "add_placement_grade_listener", None)
            if callable(add_listener):
                self._placement_grade_pub = self.create_publisher(
                    String,
                    PLACEMENT_GRADE_TOPIC,
                    QoSProfile(
                        reliability=QoSReliabilityPolicy.RELIABLE,
                        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                        depth=1,
                    ),
                )
                if not self._placement_grade_listening:  # once per HAL, across reconfigures
                    add_listener(self._publish_placement_grade)
                    self._placement_grade_listening = True

        def _publish_placement_grade(self, grade: dict[str, object]) -> None:
            """Publish one grade of the graded goal (``None`` publisher: cleaned up, dropped)."""
            import json

            from std_msgs.msg import String

            pub = self._placement_grade_pub
            if pub is not None:
                pub.publish(String(data=json.dumps(grade)))

        def _handle_reset_episode(self, request: object, response: object) -> object:
            """Start a fresh sim episode on the live env; reply with the seed it used.

            Runs on the executor thread that owns the env (single-threaded node), so
            it never interleaves with a step. Refreshes the proprio snapshot and
            publishes it at once, as the ``reset_to_pose`` handler does, so the
            next goal's first tick reads the post-reset pose.
            """
            from openral_core.exceptions import ROSError, ROSSafetyViolation

            if self._hal is None:
                response.success = False  # type: ignore[attr-defined]  # reason: rosidl srv response is untyped
                response.message = "HAL not connected"  # type: ignore[attr-defined]
                return response
            try:
                seed = self._hal.reset_episode()  # type: ignore[attr-defined]  # reason: presence guaranteed by _open_reset_episode_service reflection
            except ROSError as exc:
                self.get_logger().error(f"reset_episode: {exc!s}")
                response.success = False  # type: ignore[attr-defined]
                response.message = f"{type(exc).__name__}: {exc!s}"  # type: ignore[attr-defined]
                return response
            if self._proprio is not None:
                self._capture_proprio()
                self._publish_joint_state()
            # The reset teleported the hands open and re-placed every object, so
            # whatever the attachment bridge believed held belongs to the previous
            # episode: rebuild it, empty, rather than let the kernel check a payload
            # that no longer exists against the new pose.
            if self._vision_attachment is not None:
                self._vision_attachment.teardown()
                self._vision_attachment = None
                self._setup_vision_attachment()
            if self._bridge is not None:
                self._bridge.reset_attachments()
            # A reset may have composed a new static scene. Only while active: the
            # publisher is gone after deactivate, and on_activate_post_subs latches the
            # current scene. A failed refresh never fails the reset that already ran.
            if self._bridge is not None:
                try:
                    self._publish_sim_scene()
                except ROSSafetyViolation:
                    raise
                except Exception as exc:  # reason: viz only (platform#133)
                    self.get_logger().warning(f"reset_episode: sim scene not refreshed: {exc!r}")
            self.get_logger().info(f"reset_episode: new episode, env seed {seed}")
            response.success = True  # type: ignore[attr-defined]
            response.message = f"seed={seed}"  # type: ignore[attr-defined]
            return response

        def _attach_ros_control_transport(self) -> None:
            """Give a real ros2_control HAL the live transport it cannot build itself.

            ``build_hal`` runs before any ROS node exists, so a real
            ``RosControlHAL`` is constructed with no ``publish_fn``/``state_fn``
            and would otherwise publish into ``_default_publish``, a no-op
            logger — commands dropped, state read back as zeros. Reflecting on
            the HAL here (the same idiom ``on_configure_post_hal`` uses for
            ``reset_to_pose``) wires every robot in that family at once:
            OpenArm, UR5e, UR10e, Franka, Sawyer, and any future one, with no
            per-robot code. The serial arms (SO-100/SO-101) own their bus and
            are correctly skipped by the isinstance check.
            """
            from openral_hal.ros_control_transport import RosControlDrivable

            # Structural, not by ancestry: any HAL exposing the members of
            # `RosControlDrivable` gets wired. Gating on `isinstance(...,
            # RosControlHAL)` would skip a ros2_control robot that reimplements
            # the same fan-out on `HALBase` instead of inheriting, leaving it
            # with no transport and no error.
            hal = self._hal
            if not isinstance(hal, RosControlDrivable):
                return
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value or "sim"
            if hal_mode != "real":
                return

            from openral_core.exceptions import ROSConfigError

            from openral_hal.ros_control import ControllerStoppable
            from openral_hal.ros_control_transport import RosControlTransport

            # A ros2_control robot that can be driven but not stopped from
            # /openral/estop must not come up (issue #295). `RosControlHAL`
            # answers the stop surface, so this only trips on a HAL that
            # reimplements the fan-out without it.
            if not isinstance(hal, ControllerStoppable):
                raise ROSConfigError(
                    f"{type(hal).__name__} is RosControlDrivable but not ControllerStoppable "
                    "(controller_names / vendor_stop_services / vendor_stop_topics / "
                    "attach_controller_stop): /openral/estop could not stop its controllers, "
                    "so the real HAL is refused."
                )

            bindings = hal.command_bindings()
            controllers = hal.controller_names()
            transport = RosControlTransport(
                self,
                command_topics=list(bindings),
                joint_names=hal.ros2_control_joint_names(),
                joint_state_topic=hal.joint_state_topic,
                command_kinds=bindings,
                controller_names=controllers,
                trigger_services=hal.vendor_stop_services(),
                empty_topics=hal.vendor_stop_topics(),
            )
            hal.attach_transport(transport.publish, transport.state, transport.last_arrival)
            hal.attach_controller_stop(transport)
            self._ros_control_transport = transport
            # Informational only: the manager may still be spawning controllers
            # at configure time, so absence here is a warning, not a refusal —
            # the stop path itself verifies at e-stop time.
            listed = transport.controller_states(timeout_s=1.0)
            missing = [c for c in controllers if listed.get(c) != "active"]
            if missing:
                self.get_logger().warning(
                    f"controller_manager does not (yet) list {missing} as active "
                    f"(seen: {listed or 'no answer'}); /openral/estop will deactivate "
                    f"{controllers} and report whether the manager acknowledged."
                )

            # The vendor's `joint_state_broadcaster` owns the global
            # `/joint_states` on real hardware, and the transport now reads it.
            # Echoing the HAL's own view back onto the same topic would both
            # feed this node its own output and let a zero-filled state
            # overwrite the real robot's for every other subscriber (the
            # world_state aggregator reads exactly this topic). Drop the global
            # publisher and keep the namespaced `~/joint_states`, which
            # collides with nothing.
            #
            # `on_activate` is what honours this, by not creating the global
            # publisher at all when a transport is attached. Destroying it here
            # cannot work: this runs during `on_configure`, before the
            # publishers exist. The destroy below is kept only for the
            # re-configure path (CONFIGURE after a CLEANUP+CONFIGURE cycle that
            # left one behind); on a first bring-up it is a no-op by design,
            # not by accident.
            if self._joint_state_pub is not None:
                self.destroy_publisher(self._joint_state_pub)
                self._joint_state_pub = None
            kinds = ", ".join(sorted({k.value for k in bindings.values()}))
            self.get_logger().info(
                f"ros2_control transport attached: {len(bindings)} command topic(s) "
                f"[{kinds}], reading {hal.joint_state_topic}; global /joint_states left to "
                f"the controller's joint_state_broadcaster; /openral/estop deactivates "
                f"{controllers} (recovery: {getattr(hal, 'estop_recovery', 'undeclared')})."
            )

        def _attach_interbotix_transport(self) -> None:
            """Wire a real Interbotix-XS HAL (ALOHA) to its ``xs_sdk`` transport.

            The ALOHA's real HAL is not ros2_control (issue #250), so the
            ros2_control transport never touches it. ``InterbotixXSTransport``
            carries the whole ``xs_sdk`` contract: command payloads, the merged
            per-namespace joint states, and the per-arm ``torque_enable``
            stop. Wired under ``hal_mode:=real`` for any HAL that is
            structurally ``InterbotixStoppable``, before ``connect()``, which
            refuses without it.
            """
            from openral_hal.aloha import InterbotixStoppable

            hal = self._hal
            if not isinstance(hal, InterbotixStoppable):
                return
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value or "sim"
            if hal_mode != "real":
                return

            from openral_hal.interbotix_transport import InterbotixXSTransport

            arms = hal.arm_namespaces()
            transport = InterbotixXSTransport(
                self,
                arm_namespaces=arms,
                joint_names=hal.joint_names(),
                gripper_name=hal.gripper_name,
                gripper_position_range=hal.gripper_position_range,
            )
            # Stored first, so a failed attach still leaves it for the release path.
            self._interbotix_transport = transport
            hal.attach_transport(transport.publish, transport.state, transport.last_arrival)
            hal.attach_torque_stop(transport)
            self.get_logger().info(
                f"Interbotix xs_sdk transport attached: commands on "
                f"/<ns>/commands/joint_group|joint_single, state from /<ns>/joint_states, "
                f"/openral/estop cuts torque — for {arms} "
                f"(recovery: {getattr(hal, 'estop_recovery', 'undeclared')})."
            )

        def _handle_reset_to_pose(self, request: object, response: object) -> object:
            """Forward ``request.pose`` to ``self._hal.reset_to_pose``.

            A failure surfaces as ``success=False`` + a typed ``failure_reason``
            rather than an exception across the IPC boundary (mirrors the
            original per-robot openarm handler the reflection replaces).
            """
            from openral_core.exceptions import ROSConfigError, ROSError

            pose = [float(v) for v in request.pose]  # type: ignore[attr-defined]  # reason: rosidl srv request is untyped
            self.get_logger().info(f"ResetToPose service: {len(pose)}-D pose received.")
            if self._hal is None:
                response.success = False  # type: ignore[attr-defined]  # reason: rosidl srv response is untyped
                response.failure_reason = "HAL not connected"  # type: ignore[attr-defined]
                return response
            if self._estopped:
                # The node's latch, not only the HAL's own: a sim HAL is latch-only here,
                # and a teleport is motion (#700 item 9).
                response.success = False  # type: ignore[attr-defined]  # reason: rosidl srv response is untyped
                response.failure_reason = "ROSEStopRequested: e-stop latched; reset it first"  # type: ignore[attr-defined]
                return response
            try:
                self._hal.reset_to_pose(pose)  # type: ignore[attr-defined]  # reason: presence guaranteed by on_configure_post_hal reflection
            except ROSConfigError as exc:
                self.get_logger().error(f"ResetToPose: {exc!s}")
                response.success = False  # type: ignore[attr-defined]
                response.failure_reason = f"ROSConfigError: {exc!s}"  # type: ignore[attr-defined]
                return response
            except ROSError as exc:
                self.get_logger().error(f"ResetToPose runtime: {exc!s}")
                response.success = False  # type: ignore[attr-defined]
                response.failure_reason = f"{type(exc).__name__}: {exc!s}"  # type: ignore[attr-defined]
                return response
            # reset_to_pose mutates MjData directly but is neither an
            # idle_step nor a send_action, so the proprio snapshot the
            # /joint_states publisher serves would otherwise stay at the
            # PRE-reset pose. The policy's first inference fires ~20 ms after the
            # reset (inside the idle-hold window, before any post-reset
            # idle_step) and would read that stale state → out-of-distribution
            # first action → self-collision wedge. Refresh the snapshot now; this
            # handler runs on the MjData-owning callback group (same thread
            # _capture_proprio requires), so it is safe + synchronous before the
            # runner unblocks on the service response and ticks step 1.
            if self._proprio is not None:
                self._capture_proprio()
                # Push the fresh pose onto /joint_states immediately (don't wait
                # for the next publisher-thread tick) so the runner's post-reset
                # freshness gate passes ASAP. Safe: reads the just-set snapshot +
                # thread-safe publish; touches no MjData.
                self._publish_joint_state()
            response.success = True  # type: ignore[attr-defined]
            response.failure_reason = ""  # type: ignore[attr-defined]
            return response

        def on_activate_post_subs(self) -> TransitionCallbackReturn:
            """Attach the ``SimSensorBridge`` (cameras / depth / scan / viewer)."""
            from openral_hal.sim_sensor_bridge import SimSensorBridge

            assert self._hal is not None
            self._bridge = SimSensorBridge(
                self,
                self._hal,
                self._hal.description,
                viewer_enabled=self.get_parameter("viewer_enabled")
                .get_parameter_value()
                .bool_value,
                attachment_heartbeat=sim_attachment_heartbeat(
                    hal_mode=self.get_parameter("hal_mode").get_parameter_value().string_value
                    or "sim",
                    vision_attachment_enabled=self.get_parameter("vision_attachment_enabled")
                    .get_parameter_value()
                    .bool_value,
                ),
                attachment_kernel_checked=self.get_parameter("attachment_kernel_checked")
                .get_parameter_value()
                .bool_value,
                attachment_kernel_link_names=_kernel_link_names(
                    list(
                        self.get_parameter("attachment_kernel_link_names")
                        .get_parameter_value()
                        .string_array_value
                    )
                ),
                camera_rate_hz=self.get_parameter("camera_publish_rate_hz")
                .get_parameter_value()
                .double_value,
                viewer_sync_rate_hz=self.get_parameter("viewer_sync_rate_hz")
                .get_parameter_value()
                .double_value,
                scan_rate_hz=self.get_parameter("scan_publish_rate_hz")
                .get_parameter_value()
                .double_value,
                scan_n_beams=self.get_parameter("scan_n_beams").get_parameter_value().integer_value,
                scan_max_range_m=self.get_parameter("scan_max_range_m")
                .get_parameter_value()
                .double_value,
                scan_min_range_m=self.get_parameter("scan_min_range_m")
                .get_parameter_value()
                .double_value,
                depth_rate_hz=self.get_parameter("depth_publish_rate_hz")
                .get_parameter_value()
                .double_value,
                depth_max_range_m=self.get_parameter("depth_max_range_m")
                .get_parameter_value()
                .double_value,
                depth_pixel_stride=self.get_parameter("depth_pixel_stride")
                .get_parameter_value()
                .integer_value,
                # Refresh the proprio snapshot after each idle step,
                # so odom/joint_state stay fresh while the scene idles.
                on_step=self._capture_proprio,
                on_attachment_perception_ready=self._on_attachment_perception_ready,
            )
            self._bridge.setup()

            self._attach_mobile_base_bridge()
            self._publish_sim_scene()

            self._setup_vision_attachment()
            return TransitionCallbackReturn.SUCCESS

        def _publish_sim_scene(self) -> None:
            """Latch ``/openral/viz/sim_scene`` when the HAL exports a static scene (platform#133).

            ``std_msgs/String`` JSON: ``{"uri", "bytes", "triangles", "frame_id"}`` or
            ``{"note"}``. The frame is the odometry frame (a fixed arm's: its base frame),
            which starts at the spawned base, where the export is baked. Only sim HALs
            (``export_sim_scene``: the Isaac sidecar, a MuJoCo env) export one: real robots
            never advertise it. Called at configure and after ``reset_episode``; an
            unchanged payload is not re-latched.
            """
            assert self._hal is not None
            export = getattr(self._hal, "export_sim_scene", None)
            scene = export() if callable(export) else None
            if scene is None:
                return
            import json

            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from std_msgs.msg import String

            desc = self._hal.description
            frame = desc.odom_frame if describes_mobile_base(desc) else desc.base_frame
            qos = QoSProfile(
                depth=1,
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            )
            if self._sim_scene_pub is None:  # torn down on deactivate / cleanup
                self._sim_scene_pub = self.create_publisher(String, "/openral/viz/sim_scene", qos)
            payload = {**scene, "frame_id": frame} if "uri" in scene else dict(scene)
            if payload == self._sim_scene_payload:
                return
            self._sim_scene_pub.publish(String(data=json.dumps(payload)))
            self._sim_scene_payload = payload  # only once published: a failure retries
            self.get_logger().info(f"sim scene layer: {payload}")

        def _attach_mobile_base_bridge(self) -> None:
            """Attach ``MobileBaseBridge`` when OpenRAL owns this deploy's base navigation.

            Mobile-base streams (issue #191 Phase 3): ``/odom`` + ``odom -> base`` TF +
            ``/cmd_vel`` -> ``BODY_TWIST``, attached when the manifest declares a planar base
            (``base_joints``) and OpenRAL owns navigation (``deploy sim``). On ``deploy run``
            the platform owns them (ADR-0127 Decision 1): no bridge. Fixed-base arms skip it.
            """
            assert self._hal is not None  # invariant: called after the HAL is built
            hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value or "sim"
            if platform_owns_navigation(self._hal.description, hal_mode=hal_mode):
                # ADR-0127 Decision 1: on `deploy run` the platform's own stack publishes
                # /odom and odom -> base and owns the final /cmd_vel; a bridge here would
                # give the base a second TF parent and a command input that bypasses the
                # platform's arbitration. The base part still reads the platform odometry.
                self.get_logger().info(
                    "navigation=platform_owned: no MobileBaseBridge (/odom, odom TF and "
                    "/cmd_vel are the platform's)"
                )
            elif describes_mobile_base(self._hal.description):
                from openral_hal.mobile_base_bridge import MobileBaseBridge

                self._mobile_base = MobileBaseBridge(
                    self,
                    self._hal,
                    self._hal.description,
                    odom_rate_hz=self.get_parameter("odom_publish_rate_hz")
                    .get_parameter_value()
                    .double_value,
                    cmd_vel_topic=self.get_parameter("cmd_vel_topic")
                    .get_parameter_value()
                    .string_value,
                    # Odom published from the node's dedicated thread
                    # reading this snapshot, so it isn't starved by env.step.
                    proprio=self._proprio,
                )
                self._mobile_base.setup()

        def _setup_vision_attachment(self) -> None:
            """Attach the vision attachment bridge when the operator enabled it.

            Opt-in (``vision_attachment_enabled``) because it becomes a second
            authority on ``/openral/attachment_state``. A manifest that cannot
            support it (no gripper joints, an uncalibrated gripper, no camera
            intrinsics) is a loud configuration error at activate, not a
            silently-disabled safety input.
            """
            gp = self.get_parameter
            if not gp("vision_attachment_enabled").get_parameter_value().bool_value:
                return
            from openral_core.exceptions import ROSConfigError

            from openral_hal.vision_attachment_bridge import (
                VisionAttachmentBridge,
                VisionAttachmentConfig,
            )

            assert self._hal is not None
            for name, source in (
                ("vision_attachment_grid_max_age_s", "the kernel's world_voxel_deadline_s"),
                (
                    "vision_attachment_release_clear_m",
                    "the kernel's world_voxel_margin_m + one octomap resolution",
                ),
            ):
                if gp(name).get_parameter_value().double_value <= 0.0:
                    raise ROSConfigError(
                        f"{name} is unset but the vision attachment leg is enabled: the "
                        f"deploy must pass {source} (deploy_e2e.launch.py derives it)."
                    )
            tf_frames: dict[str, str] = {}
            for entry in gp("vision_attachment_tf_frames").get_parameter_value().string_array_value:
                if not entry:
                    continue
                link, sep, frame = entry.partition("=")
                if not (sep and link and frame):
                    raise ROSConfigError(
                        f"vision_attachment_tf_frames entry {entry!r} is not 'link=frame'."
                    )
                tf_frames[link] = frame
            from openral_hal._grasp_trigger import PositionStallConfig

            # The trigger samples at the joint-state rate this node reads at, so its
            # windows derive from that rate, not from a 30 Hz-tuned constant.
            max_gap_s = gp("vision_attachment_trigger_max_gap_s").get_parameter_value().double_value
            rate_hz = self._joint_state_rate_hz or self._hal.description.control_rate_hz or 30.0
            trigger_config = PositionStallConfig.for_rate(
                rate_hz, max_gap_s=max_gap_s if max_gap_s > 0.0 else None
            )
            self.get_logger().info(
                f"grasp trigger windows for {rate_hz:.1f} Hz joint states: "
                f"max_gap_s={trigger_config.max_gap_s:.3f}"
            )
            hal_mode = gp("hal_mode").get_parameter_value().string_value or "sim"
            configured_timeout_s = (
                gp("vision_attachment_evidence_timeout_s").get_parameter_value().double_value
            )
            twin_timeout_s = twin_jaw_evidence_timeout_s(
                hal_mode=hal_mode,
                hal_idle_steps=callable(getattr(self._hal, "idle_step", None)),
                idle_hold_s=getattr(self._bridge, "idle_hold_s", None),
                configured_s=configured_timeout_s,
                rate_hz=rate_hz,
            )
            twin_idle_stepping = twin_timeout_s is not None
            evidence_timeout_s = configured_timeout_s if twin_timeout_s is None else twin_timeout_s
            if evidence_timeout_s != configured_timeout_s:
                self.get_logger().info(
                    f"vision attachment (sim twin): jaw evidence timeout raised "
                    f"{configured_timeout_s:.2f} -> {evidence_timeout_s:.2f} s to span the "
                    "idle stepper's hold; evidence runs span gaps shorter than it"
                )
            self._vision_attachment = VisionAttachmentBridge(
                self,
                self._hal.description,
                on_perception_ready=self._on_attachment_perception_ready,
                trigger_config=trigger_config,
                hal_mode=hal_mode,
                config=VisionAttachmentConfig(
                    camera=gp("vision_attachment_camera").get_parameter_value().string_value,
                    depth_topic=gp("vision_attachment_depth_topic")
                    .get_parameter_value()
                    .string_value,
                    camera_info_topic=gp("vision_attachment_camera_info_topic")
                    .get_parameter_value()
                    .string_value
                    or None,
                    service_name=gp("vision_attachment_service").get_parameter_value().string_value,
                    self_filtered_cloud_topic=gp("vision_attachment_self_filtered_cloud_topic")
                    .get_parameter_value()
                    .string_value,
                    deadline_s=gp("vision_attachment_deadline_s")
                    .get_parameter_value()
                    .double_value,
                    tcp_frame=gp("vision_attachment_tcp_frame").get_parameter_value().string_value,
                    jaw_tip_frames=tuple(
                        frame
                        for frame in gp("vision_attachment_jaw_tip_frames")
                        .get_parameter_value()
                        .string_array_value
                        if frame
                    ),
                    tf_frames=tf_frames,
                    evidence_timeout_s=evidence_timeout_s,
                    evidence_run_spans_gaps=twin_idle_stepping,
                    mask_depth_max_skew_s=gp("vision_attachment_mask_depth_max_skew_s")
                    .get_parameter_value()
                    .double_value,
                    grid_max_age_s=gp("vision_attachment_grid_max_age_s")
                    .get_parameter_value()
                    .double_value,
                    release_clear_m=gp("vision_attachment_release_clear_m")
                    .get_parameter_value()
                    .double_value,
                    release_timeout_s=gp("vision_attachment_release_timeout_s")
                    .get_parameter_value()
                    .double_value,
                    grasp_target_enabled=gp("vision_attachment_grasp_target_enabled")
                    .get_parameter_value()
                    .bool_value,
                    grasp_target_rate_hz=gp("vision_attachment_grasp_target_rate_hz")
                    .get_parameter_value()
                    .double_value,
                    grasp_target_freeze_s=gp("vision_attachment_grasp_target_freeze_s")
                    .get_parameter_value()
                    .double_value
                    or None,
                    grasp_target_min_cells=gp("vision_attachment_grasp_target_min_cells")
                    .get_parameter_value()
                    .integer_value,
                    grasp_target_min_cover=gp("vision_attachment_grasp_target_min_cover")
                    .get_parameter_value()
                    .double_value,
                    grasp_target_support_search_below_m=gp(
                        "vision_attachment_grasp_target_support_search_below_m"
                    )
                    .get_parameter_value()
                    .double_value,
                    grasp_target_support_probe_margin_m=gp(
                        "vision_attachment_grasp_target_support_probe_margin_m"
                    )
                    .get_parameter_value()
                    .double_value,
                    grasp_target_occluder_margin_m=gp(
                        "vision_attachment_grasp_target_occluder_margin_m"
                    )
                    .get_parameter_value()
                    .double_value,
                    grasp_target_approach_m=gp("vision_attachment_grasp_target_approach_m")
                    .get_parameter_value()
                    .double_value
                    or None,
                    grasp_target_margin_m=gp("vision_attachment_grasp_target_margin_m")
                    .get_parameter_value()
                    .double_value,
                    grasp_target_premeasure=gp("vision_attachment_grasp_target_premeasure")
                    .get_parameter_value()
                    .bool_value,
                    place_target_enabled=gp("vision_attachment_place_target_enabled")
                    .get_parameter_value()
                    .bool_value,
                    place_target_rate_hz=gp("vision_attachment_place_target_rate_hz")
                    .get_parameter_value()
                    .double_value,
                    place_target_freeze_s=(
                        gp("vision_attachment_place_target_freeze_s")
                        .get_parameter_value()
                        .double_value
                        or None
                    ),
                    place_target_search_depth_m=gp("vision_attachment_place_target_search_depth_m")
                    .get_parameter_value()
                    .double_value,
                    place_target_extrinsic_error_m=gp(
                        "vision_attachment_place_target_extrinsic_error_m"
                    )
                    .get_parameter_value()
                    .double_value,
                    publish_attachment_state=gp("vision_attachment_publish_attachment_state")
                    .get_parameter_value()
                    .bool_value,
                ),
            )
            self._vision_attachment.setup()

        def on_deactivate_pre_teardown(self) -> None:
            """Tear down the sensor + mobile-base bridges' publishers / timers / viewer."""
            if self._bridge is not None:
                self._bridge.teardown()
                self._bridge = None
            if self._mobile_base is not None:
                self._mobile_base.teardown()
                self._mobile_base = None
            if self._vision_attachment is not None:
                self._vision_attachment.teardown()
                self._vision_attachment = None
            if self._sim_scene_pub is not None:
                self.destroy_publisher(self._sim_scene_pub)
                self._sim_scene_pub = None
                self._sim_scene_payload = None

        def on_signal_shutdown_pre_disconnect(self) -> None:
            """Close the sensor bridge's viewer before the HAL's model goes (signal exit)."""
            if self._bridge is not None:
                self._bridge.close_viewer()

        def on_cleanup_pre_disconnect(self) -> None:
            """Idempotent teardown of the sensor + mobile-base bridges + ResetToPose."""
            # Idempotent safety net: a direct active->shutdown->cleanup path
            # (no deactivate) must still tear down the bridges' pubs/timers/viewer.
            if self._bridge is not None:
                self._bridge.teardown()
                self._bridge = None
            if self._mobile_base is not None:
                self._mobile_base.teardown()
                self._mobile_base = None
            if self._vision_attachment is not None:
                self._vision_attachment.teardown()
                self._vision_attachment = None
            if self._sim_scene_pub is not None:
                self.destroy_publisher(self._sim_scene_pub)
                self._sim_scene_pub = None
                self._sim_scene_payload = None
            if self._reset_to_pose_srv is not None:
                self.destroy_service(self._reset_to_pose_srv)
                self._reset_to_pose_srv = None
            if self._reset_episode_srv is not None:
                self.destroy_service(self._reset_episode_srv)
                self._reset_episode_srv = None
            if self._active_task_sub is not None:
                self.destroy_subscription(self._active_task_sub)
                self._active_task_sub = None
            if self._gravity_compensation_sub is not None:
                self.destroy_subscription(self._gravity_compensation_sub)
                self._gravity_compensation_sub = None
            if self._placement_grade_pub is not None:
                self.destroy_publisher(self._placement_grade_pub)
                self._placement_grade_pub = None

    # Back-compat alias for the manifest node's prior private name (issue
    # #191 promoted it to public API). Existing imports keep working.
    _ManifestHALLifecycleNode = ManifestHALLifecycleNode

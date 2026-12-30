"""ROS-wrapping rSkill — wraps any ROS 2 action / service as an ``rSkillBase``.

Bridges between OpenRAL's ``RSkillManifest`` /
``rSkillBase.step`` lifecycle and an arbitrary upstream ROS 2 action
server (MoveIt's ``moveit_msgs.action.MoveGroup``, Nav2's
``nav2_msgs.action.NavigateToPose``, …). One adapter, two operating
modes selected by ``RosIntegration.result_trajectory_field``:

* **Trajectory mode** (``result_trajectory_field`` set, e.g. MoveIt):
  on the first ``step`` call the adapter sends the goal,
  blocks on the result, extracts a
  ``trajectory_msgs.msg.JointTrajectory`` from the result, reorders
  its joints into the host ``RobotDescription``'s joint order, and
  emits on each subsequent ``step()`` the waypoint whose planned
  ``time_from_start`` is due on the host node's clock as an ``Action``
  chunk. Raises ``ROSRskillGoalSatisfied`` once the measured joints
  have reached the last waypoint (not once it has been sent), or
  ``ROSDeadlineMissed`` if they do not reach the next waypoint within
  its step plus ``_REPLAY_SETTLE_TIMEOUT_S``.
* **Result-only mode** (``result_trajectory_field is None``, e.g. Nav2):
  the wrapped action server drives actuators itself (Nav2 publishes
  ``/cmd_vel`` via its behaviour tree). The adapter just awaits the
  result and raises ``ROSRskillGoalSatisfied`` on success on the first
  ``step()`` call.

ROS imports (``rclpy``, the IDL package named in
``RosIntegration.package``) are deferred to lifecycle hooks so that
schema-level tests and tooling can import this module without an
``ament``-built workspace on ``$PYTHONPATH``.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from typing import TYPE_CHECKING, Any, NamedTuple

import structlog
from openral_core.code_refs import check_ros_interface_package
from openral_core.exceptions import (
    ROSConfigError,
    ROSDeadlineMissed,
    ROSError,
    ROSEStopRequested,
    ROSPerceptionStale,
    ROSReasonerInvalidPlan,
    ROSRskillGoalSatisfied,
    ROSRuntimeError,
)
from openral_core.schemas import (
    Action,
    ComputeSpec,
    ControlMode,
    JointType,
    RobotDescription,
    RosIntegration,
    RSkillManifest,
    WorldState,
)

from openral_rskill.base import rSkillBase
from openral_rskill.execution_budget import BudgetMiss, ExecutionBudget, node_execution_budget

if TYPE_CHECKING:
    # `rclpy` and the wrapped IDL package are not importable on every host
    # (schema-only tests, CI without an ament workspace). Type-check time
    # uses `Any` to avoid the hard import.
    pass

#: Action clients out of every wait set, destroyed at the next shutdown (``_shutdown_impl``).
_RETIRED_ACTION_CLIENTS: list[Any] = []
#: (node, client, result future) of clients whose wrapped goal was never confirmed ended: kept
#: in their node's wait set until the future completes, then retired like the rest.
_UNTERMINATED_ACTION_CLIENTS: list[tuple[Any, Any, Any]] = []


class _AbandonedPlan(NamedTuple):
    """A MoveIt plan that was given up on (``_give_up_on``)."""

    node: Any
    client: Any
    result_future: Any
    until_s: float
    """The ``time.monotonic()`` by which MoveIt has ended it, or never answers."""

    def may_run(self) -> bool:
        return time.monotonic() < self.until_s and not self.result_future.done()


#: The node's next plan waits for these. Their clients stay in the node's wait set meanwhile.
_ABANDONED_PLANS: list[_AbandonedPlan] = []

__all__ = [
    "CUMOTION_PIPELINE_ID",
    "ROSActionRskill",
    "build_joint_permutation_from_names",
    "maybe_inject_cumotion_pipeline",
]

log = structlog.get_logger(__name__)


# Oversize factor on the manifest's per-chunk latency budget when waiting
# for the wrapped action's result. The budget describes the per-chunk
# inference cost; the *first* call additionally pays planning latency,
# which for MoveIt can be 5-10x the budget on a complex scene. A small
# multiplier keeps the wait bounded without painting the operator into
# a corner.
_RESULT_DEADLINE_MULTIPLIER = 5.0

# Minimum wall-clock floor when no latency budget is declared on the
# manifest (the schema requires one, but a defensive floor protects
# against `per_chunk_ms == 0`).
_MIN_RESULT_DEADLINE_S = 2.0

# What MoveIt needs past the goal's own ``allowed_planning_time`` to answer: shortening and
# timing the path it found, and the checks before and after. A 5 s plan took up to 10.2 s on
# a loaded host, and gave up its wait at 10 s just as the plan came in.
_PLANNING_OVERHEAD_S = 10.0

# The longest search a MoveGroup goal may ask for. A plan that is given up on is not
# cancelled, so it keeps move_group busy for all of it, and the runner's next move waits for that
# within the 55 s after which the deadman brakes. 30 s found no more paths than 5 s.
_MAX_PLANNING_TIME_S = 15.0

# Cadence at which we poll rclpy futures while the wrapped server runs.
# Matches the runner's bounded polling cadence.
_FUTURE_POLL_INTERVAL_S = 0.02

# Wall-clock bound on each leg of confirming a cancelled wrapped goal ended (the
# cancel response, then the terminal result). Past it the enclosing goal fails with
# ROSRuntimeError naming the possibly still-running wrapped goal, never silently.
_CANCEL_CONFIRM_TIMEOUT_S = 5.0

# So long after it asked for the cancel, without the end confirmed, the robot is stopped: the
# wrapped server may still drive it. The waits above go on, for a late confirmation.
_CANCEL_UNCONFIRMED_S = 2.0
# A server also refuses the cancel of a goal that has just ended: its result may be on its way.
_REFUSED_CANCEL_ENDS_S = 0.5

# action_msgs/srv/CancelGoal.Response return codes.
_CANCEL_ERROR_NONE = 0
_CANCEL_ERROR_REJECTED = 1

# Trajectory replay. The runner ticks ``step()`` at its control rate and sends each
# returned waypoint as one JOINT_POSITION chunk. The replay used to advance one
# waypoint per call and report success one call after the last waypoint was *sent*,
# so a multi-second MoveIt plan streamed out in a fraction of its planned time and
# the goal was reported satisfied with the arm still far from it (the tool 0.6 m off
# in DsslRobot/openral 1d5b739a7). It now emits the waypoint whose ``time_from_start``
# is due (on the host node's clock: sim time under ``use_sim_time``) and holds the
# last one until the measured joints reach it.
#
# Worst per-joint error (rad, or m for a prismatic joint) between the measured planned
# joints and the final waypoint that counts as "reached". 0.05 rad (~2.9 deg) sits far
# above the steady-state error of a stiff position-controlled arm (ros2_control and
# vendor servo loops settle around 1e-3 rad) yet far below a plan still in motion. It is
# an engine default, not tuned for any one arm: a compliant / low-stiffness drive can
# settle outside it (the fork above needed 0.15 rad on a simulated RM-75 with
# 600 N.m/rad joints), which then surfaces as the typed ROSDeadlineMissed below rather
# than a false success.
_FINAL_WAYPOINT_TOL_RAD = 0.05
#: The widest arrival tolerance a goal may ask for (``arrival_tolerance_rad``): an Isaac
#: twin's gravity sag (0.083 rad at the AMR's home pose) with margin, far below a plan still
#: in motion. The runner sends it for its own moves; it is not a reasoner-facing setting.
MAX_ARRIVAL_TOLERANCE_RAD = 0.15
# How long past the step to the next waypoint (same clock) the drives get to come within
# ``_FINAL_WAYPOINT_TOL_RAD`` of it. Generous against MoveIt's own execution monitor
# (planned duration x 1.2 + 0.5 s) so a slow-settling arm is not cut off, bounded so an
# arm that never arrives fails the goal instead of hanging it.
_REPLAY_SETTLE_TIMEOUT_S = 10.0

# Time we wait for the wrapped server to come up at configure time
# and to accept the goal. MoveIt's cold-start path includes a planning-
# scene-monitor + FK/IK initialisation that takes several seconds on a
# fresh boot; the safety_kernel + Nav2 are similar. Set conservatively
# at 15 s so a slow first-boot doesn't false-fail; subsequent goals
# accept in <1 s once the server is warm.
_WAIT_FOR_SERVER_TIMEOUT_S = 15.0

# ``MoveItErrorCodes.FAILURE``: what MoveIt 2.12 returns when a planning request adapter
# (``CheckStartStateCollision``) refuses the request, with no message.
_MOVEIT_FAILURE = 99999

# A joint measured this close to a limit is pinned to it in the MoveGroup start state:
# move_group's own monitored state may read a hair past it by plan time (a lift at rest
# read 0.0 here and -2.4e-8 there) and ``CheckStartStateBounds`` refuses that.
_LIMIT_PIN_EPS = 1e-4
#: Per-call wait of the lifecycle-state probe that explains a rejected goal.
_REJECTION_PROBE_TIMEOUT_S = 1.0

# Mirror of ``action_msgs.msg.GoalStatus.STATUS_*`` for human-readable
# failure messages. Constants are integers per the IDL; we don't import
# the IDL at module top because rclpy is optional in some test paths.
# Numbers come from
# ``action_msgs/msg/GoalStatus.msg`` in the ROS 2 source.
_GOAL_STATUS_LABELS: dict[int, str] = {
    0: "STATUS_UNKNOWN",
    1: "STATUS_ACCEPTED",
    2: "STATUS_EXECUTING",
    3: "STATUS_CANCELING",
    4: "STATUS_SUCCEEDED",
    5: "STATUS_CANCELED",
    6: "STATUS_ABORTED",
}

# Bound on the one-line outcome summary a wrapped action's terminal result is
# reduced to (``_summarize_wrapped_outcome``): it rides the goal result into the
# reasoner's ``## EXECUTION`` line every tick, so it must stay short.
_OUTCOME_SUMMARY_MAX_CHARS = 400


def _scalar_items(obj: Any, prefix: str = "") -> list[tuple[str, Any]]:  # noqa: ANN401  # reason: walks arbitrary IDL slots / dicts
    """Flatten ``obj``'s scalar leaves to ``(dotted.key, value)`` pairs (empty strings dropped).

    Walks dicts and rosidl messages (``get_fields_and_field_types``) or plain objects
    (``__dict__``); a ``.val`` wrapper (MoveIt's ``MoveItErrorCodes``) reads as its value.
    Sequences are skipped: a path or a costmap is not a summary.
    """
    if isinstance(obj, dict):
        names = [str(k) for k in obj]
        values = [obj[k] for k in obj]
    else:
        getter = getattr(obj, "get_fields_and_field_types", None)
        names = list(getter()) if callable(getter) else list(getattr(obj, "__dict__", {}))
        values = [getattr(obj, name, None) for name in names]
    out: list[tuple[str, Any]] = []
    for name, raw in zip(names, values, strict=True):
        value = getattr(raw, "val", raw)
        key = f"{prefix}{name}"
        if isinstance(value, bool | int | float | str):
            if value != "":
                out.append((key, value))
        elif isinstance(value, dict) or hasattr(value, "get_fields_and_field_types"):
            out.extend(_scalar_items(value, f"{key}."))
    return out


def _summarize_wrapped_outcome(status: str, result: Any, goal: dict[str, Any]) -> str:  # noqa: ANN401  # reason: arbitrary IDL result
    """One bounded line naming a wrapped action's terminal status, result scalars and goal.

    Example:
        >>> _summarize_wrapped_outcome(
        ...     "STATUS_SUCCEEDED",
        ...     {"error_code": 0, "error_msg": ""},
        ...     {"frame_id": "map", "position": {"x": 4.0}},
        ... )
        'status=STATUS_SUCCEEDED result{error_code=0} goal{frame_id=map position.x=4}'
    """

    def fmt(items: list[tuple[str, Any]]) -> str:
        return " ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in items)

    # The error code / message first and no header stamps / frame ids: a MoveIt
    # result is mostly zero-filled headers, which would spend the budget first.
    items = [kv for kv in _scalar_items(result) if "header." not in kv[0]]
    items.sort(key=lambda kv: not any(p.startswith("error") for p in kv[0].split(".")))
    res, gol = fmt(items), fmt(_scalar_items(goal))
    # One line: a server's multi-line ``error_msg`` must not break the EXECUTION line.
    line = " ".join(f"status={status} result{{{res}}} goal{{{gol}}}".split())
    if len(line) > _OUTCOME_SUMMARY_MAX_CHARS:
        line = line[: _OUTCOME_SUMMARY_MAX_CHARS - 1] + "…"
    return line


def _merge_nested(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``overrides`` onto ``base``; return a new dict.

    Used by ``ROSActionRskill._configure_impl`` to merge
    the LLM's ``goal_params_json`` over the manifest's
    ``ros_integration.default_goal_json``. Semantics:

    * Both values at a key are dicts → recurse.
    * Otherwise → ``overrides[key]`` replaces ``base[key]`` verbatim.
    * Keys only in ``base`` are preserved.
    * Keys only in ``overrides`` are added.

    Arrays are NOT element-wise merged — the LLM specifies either the
    full array or none of it. Element-wise merge would surprise a
    palette designer expecting position-by-index semantics.
    """
    out: dict[str, Any] = dict(base)  # shallow copy; recursive copies happen below
    for key, override_val in overrides.items():
        base_val = out.get(key)
        if isinstance(base_val, dict) and isinstance(override_val, dict):
            out[key] = _merge_nested(base_val, override_val)
        else:
            out[key] = override_val
    return out


def take_arrival_tolerance(goal: dict[str, Any]) -> float:
    """Pop the goal's ``arrival_tolerance_rad`` (a replay parameter, never a goal field).

    Returns it, or ``_FINAL_WAYPOINT_TOL_RAD`` when the goal has none. It widens the check on
    revolute joints only: a prismatic joint keeps ``_FINAL_WAYPOINT_TOL_RAD`` (metres).

    Raises:
        ROSConfigError: Not a number in (0, ``MAX_ARRIVAL_TOLERANCE_RAD``].

    Example:
        >>> goal = {"arrival_tolerance_rad": 0.1, "request": {}}
        >>> take_arrival_tolerance(goal), goal
        (0.1, {'request': {}})
        >>> take_arrival_tolerance({})
        0.05
    """
    tol = goal.pop("arrival_tolerance_rad", None)
    if tol is None:
        return _FINAL_WAYPOINT_TOL_RAD
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not 0.0 < tol <= MAX_ARRIVAL_TOLERANCE_RAD
    ):
        raise ROSConfigError(
            f"arrival_tolerance_rad must be a number in (0, {MAX_ARRIVAL_TOLERANCE_RAD}], "
            f"got {tol!r}"
        )
    return float(tol)


def clamped_start_state(
    desc: RobotDescription, measured: Mapping[str, float]
) -> dict[str, Any] | None:
    """A MoveGroup ``request.start_state`` pinning joints measured at or past their limits.

    A joint resting on its limit reads a hair past it (sim contact, encoder noise:
    ``-1e-6`` m on a lift), and MoveIt's ``CheckStartStateBounds`` refuses any start
    outside the model's bounds — ``fix_start_state`` only wraps continuous joints. The
    generated model bounds non-gripper joints by the manifest ``position_limits``
    (``openral_core.moveit_config``), so those are clamped to them, as a diff over
    move_group's monitored state. A joint within ``_LIMIT_PIN_EPS`` of a limit is
    pinned too: it may read in bounds here and past them in move_group's state by plan
    time. ``None`` when every measured joint is clear of its limits.

    Example:
        >>> from types import SimpleNamespace as NS
        >>> desc = NS(joints=[NS(name="lift", role="arm", position_limits=(0.0, 0.5))])
        >>> clamped_start_state(desc, {"lift": -1e-6})
        {'is_diff': True, 'joint_state': {'name': ['lift'], 'position': [0.0]}}
        >>> clamped_start_state(desc, {"lift": 0.0})["joint_state"]["position"]
        [0.0]
        >>> clamped_start_state(desc, {"lift": 0.2}) is None
        True
    """
    clamped: dict[str, float] = {}
    for joint in desc.joints:
        value = measured.get(joint.name)
        if value is None or joint.position_limits is None or joint.role == "gripper":
            continue
        lower, upper = joint.position_limits
        if not lower + _LIMIT_PIN_EPS < value < upper - _LIMIT_PIN_EPS:
            clamped[joint.name] = min(max(float(value), lower), upper)
    if not clamped:
        return None
    return {
        "is_diff": True,
        "joint_state": {"name": list(clamped), "position": list(clamped.values())},
    }


# The cuMotion MoveIt planning-pipeline id. Selecting it is a per-request
# ``MotionPlanRequest.pipeline_id`` — OpenRAL does not bring up ``move_group``; the
# user's moveit_config must load this pipeline (a `ros_dependency` + config snippet).
CUMOTION_PIPELINE_ID = "isaac_ros_cumotion"


def maybe_inject_cumotion_pipeline(
    goal_dict: dict[str, Any],
    *,
    interface_type: str,
    compute: ComputeSpec | None,
) -> dict[str, Any]:
    """Return ``goal_dict`` with ``request.pipeline_id`` set to cuMotion when gated on.

    cuMotion is a MoveIt planning-pipeline plugin selected per request via
    ``moveit_msgs/MotionPlanRequest.pipeline_id``. When the host
    clears the cuMotion GPU floor (``ComputeSpec.supports_cumotion``)
    and the wrapped action is ``MoveGroup``, this injects the cuMotion pipeline id
    into the goal's ``request`` block; otherwise the goal is returned unchanged so
    MoveIt uses its default pipeline (OMPL).

    Never overwrites an explicit ``pipeline_id`` (a manifest / LLM choice wins),
    never mutates the input, and is a no-op when there is no ``request`` block.
    """
    if interface_type != "MoveGroup":
        return goal_dict
    if compute is None or not compute.supports_cumotion():
        return goal_dict
    request = goal_dict.get("request")
    if not isinstance(request, dict) or request.get("pipeline_id"):
        return goal_dict
    return {**goal_dict, "request": {**request, "pipeline_id": CUMOTION_PIPELINE_ID}}


def build_joint_permutation_from_names(
    *,
    source_names: Sequence[str],
    target_names: Sequence[str],
) -> tuple[list[int], list[int]]:
    """Build the permutation that maps a wrapped server's joints onto the host robot.

    The wrapped action (MoveIt) returns a
    ``trajectory_msgs.msg.JointTrajectory`` whose ``joint_names`` list
    orders the per-point ``positions`` array. The ``RobotDescription``'s
    ``joints`` list orders the safety supervisor's envelope check and
    the HAL's wire ``ActionChunk``. The two are not guaranteed to
    match — MoveIt uses its configuration-driven ``JointModelGroup``
    ordering, and the robot description typically carries additional
    joints the planner doesn't move (gripper, head pan, …). Without a
    reorder the supervisor checks the wrong joint against the wrong
    envelope limit
    (``packages/openral_safety/openral_safety/supervisor_node.py``);
    silently mis-applied joint targets would be a safety-critical bug.

    The wrapped server's joint list MUST be a (non-strict) subset of
    the host's joint list. Slots in ``target_names`` absent from
    ``source_names`` are returned in the second tuple element so the
    caller (typically ``ROSActionRskill._dispatch_and_cache_result``)
    knows which slots to backfill from the host's current
    ``WorldState.joint_state`` rather than leaving them undefined.

    Args:
        source_names: Joint names in the wrapped server's order.
        target_names: Joint names in the host's
            ``RobotDescription``'s order.

    Returns:
        A pair ``(perm, unmoved_indices)``:

        * ``perm`` — length ``len(target_names)``. ``perm[i]`` is the
          index into ``source_names`` corresponding to
          ``target_names[i]``, or ``-1`` if ``target_names[i]`` is not
          in ``source_names``.
        * ``unmoved_indices`` — sorted list of every ``i`` for which
          ``perm[i] == -1``. The host robot's joints at those indices
          stay at their current value (read from the live
          ``WorldState.joint_state``) — the wrapped planner did not
          schedule motion for them.

    Raises:
        ROSConfigError: If any joint in ``source_names`` is missing
            from ``target_names`` (set-extra on the source side).
            Surfaced loudly so an operator catches a planner that's
            commanding a joint the host robot doesn't know about
            instead of silently swapping bytes.
    """
    source_set = set(source_names)
    target_set = set(target_names)
    extra_in_source = source_set - target_set
    if extra_in_source:
        raise ROSConfigError(
            "Wrapped server commands joints the host robot does not have. "
            f"source={list(source_names)!r} target={list(target_names)!r} "
            f"extra_in_source={sorted(extra_in_source)!r}"
        )
    source_index = {n: i for i, n in enumerate(source_names)}
    perm: list[int] = [source_index.get(n, -1) for n in target_names]
    unmoved_indices: list[int] = [i for i, j in enumerate(perm) if j == -1]
    return perm, unmoved_indices


def _resolve_dotted(obj: Any, dotted: str) -> Any:  # noqa: ANN401  # reason: walks arbitrary IDL slots
    """Walk ``obj.a.b.c`` from a dotted accessor string.

    Used to extract the per-action ``JointTrajectory`` slot from a
    wrapped server's result message (e.g.
    ``planned_trajectory.joint_trajectory`` for MoveIt's
    ``MoveGroup``).
    """
    cur = obj
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def _import_action_or_service(integration: RosIntegration) -> tuple[type, str]:
    """Lazy-import the IDL named in ``RosIntegration.package``.

    Returns the type plus the import kind (``"action"`` or ``"service"``).
    Raises ``ROSConfigError`` quoting ``ros_dependencies`` when the
    import fails.
    """
    check_ros_interface_package(integration.package, setting="ros_integration.package")
    for sub in ("action", "srv"):
        module_name = f"{integration.package}.{sub}"
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        type_obj = getattr(module, integration.interface_type, None)
        if type_obj is not None:
            return type_obj, "action" if sub == "action" else "service"
    deps = ", ".join(integration.ros_dependencies) or "<none declared>"
    raise ROSConfigError(
        f"Cannot import {integration.package!r}.action.{integration.interface_type} "
        f"or {integration.package!r}.srv.{integration.interface_type}. "
        f"Install the required ROS package(s): {deps}."
    )


def _set_message_fields(msg: Any, data: dict[str, Any]) -> None:  # noqa: ANN401  # reason: walks arbitrary IDL slots
    """Apply a JSON dict to a ROS 2 message instance, recursively.

    Prefers ``rosidl_runtime_py.set_message_fields`` (the canonical
    ROS 2 utility) when available; falls back to a recursive
    setattr walk so this module can be unit-tested against synthetic
    message classes that don't sit under the ``rosidl_runtime_py``
    introspection surface.
    """
    try:
        from rosidl_runtime_py import set_message_fields  # noqa: PLC0415
    except ImportError:
        for key, value in data.items():
            current = getattr(msg, key, None)
            if isinstance(value, dict) and current is not None and hasattr(current, "__slots__"):
                _set_message_fields(current, value)
            else:
                setattr(msg, key, value)
        return
    set_message_fields(msg, data)


class ROSActionRskill(rSkillBase):
    """rSkill adapter that wraps a ROS 2 action or service server.

    Constructed by the local skill resolver (``rskill_runner_node.
    make_default_skill_resolver``) when ``manifest.kind in
    {"ros_action", "ros_service"}``. The adapter is owned by the
    ``RskillRunnerNode``'s ``execute_cb`` worker thread; ``ros_node`` is
    the same lifecycle node that hosts the ``ExecuteRskill`` action
    server, so the wrapped action client lives in the same rclpy
    executor and its futures are serviced by the node's existing spin.

    Args:
        manifest: The validated rSkill manifest. ``manifest.kind`` must
            be ``"ros_action"`` or ``"ros_service"``;
            ``manifest.ros_integration`` must be set.
        ros_node: The host ``rclpy.lifecycle.LifecycleNode`` (or plain
            ``rclpy.node.Node`` in tests). Used to create the wrapped
            ``ActionClient`` / service client so its futures share the
            node's executor.
        robot_description: The host robot's ``RobotDescription``.
            Optional in test paths that skip joint reordering; in
            production this is the description the
            ``RskillRunnerNode`` was constructed with. Used to align
            the wrapped server's joint order with the supervisor's
            envelope index.
        prompt: The ``ExecuteRskill`` goal's free-form prompt. Logged
            with the request but not consumed by v1 — the goal payload
            comes from ``ros_integration.default_goal_json``.
        prompt_metadata_json: The ``ExecuteRskill`` goal's structured
            payload. Reserved for the follow-up structured-prompt path;
            currently logged but not consumed.
    """

    def __init__(
        self,
        *,
        manifest: RSkillManifest,
        ros_node: Any,  # noqa: ANN401  # reason: rclpy.node.Node not importable on hosts without a sourced ROS 2 workspace; the only consumer is `_configure_impl` which lazy-imports rclpy
        robot_description: RobotDescription | None,
        prompt: str,
        prompt_metadata_json: str,
        goal_params_json: str = "",
    ) -> None:
        """Initialise; defers all ROS-side work to ``_configure_impl``."""
        if manifest.ros_integration is None:
            raise ROSConfigError(
                f"ROSActionRskill requires manifest.ros_integration (kind={manifest.kind!r}); "
                "this manifest declares no integration block."
            )
        super().__init__(
            name=manifest.name,
            version=manifest.version,
            role=manifest.role,
            embodiment_tags=list(manifest.embodiment_tags),
            latency_budget_ms=(
                manifest.latency_budget.per_chunk_ms
                if manifest.latency_budget is not None
                else None
            ),
        )
        self.manifest = manifest
        self._integration: RosIntegration = manifest.ros_integration
        self._node = ros_node
        self._description = robot_description
        self._prompt = prompt
        self._prompt_metadata_json = prompt_metadata_json
        # Per-dispatch JSON object merged over
        # ``ros_integration.default_goal_json`` at configure-time. Empty
        # = today's behaviour (the manifest default is sent verbatim).
        self._goal_params_json = goal_params_json

        # Filled in by `_configure_impl` / first `_step_impl`.
        self._interface_kind: str = ""  # "action" | "service"
        self._interface_type: type | None = None
        self._client: Any = None
        # Whether a thread waits for its action goal, and a shutdown came meanwhile.
        self._client_lock = threading.Lock()
        self._client_waits = self._shutdown_after_wait = False
        self._goal_dict: dict[str, Any] = {}
        # Worst per-joint error that counts as arrived (goal key ``arrival_tolerance_rad``).
        self._arrival_tol: float = _FINAL_WAYPOINT_TOL_RAD
        # Prismatic joints keep ``_FINAL_WAYPOINT_TOL_RAD`` (metres): the allowance is radians.
        self._prismatic: frozenset[str] = frozenset(
            j.name
            for j in (robot_description.joints if robot_description is not None else ())
            if j.joint_type is JointType.PRISMATIC
        )
        # Cached trajectory in robot-order. Filled on the first step in
        # trajectory mode; empty in result-only mode.
        self._waypoints: list[list[float]] = []
        self._waypoint_index: int = 0
        # Planned ``time_from_start`` (s) per waypoint; empty when the plan carries
        # no timing, in which case the replay advances one waypoint per call.
        self._waypoint_times: list[float] = []
        # (robot-order index, joint name) of every joint the wrapped planner moves:
        # the joints whose measured position decides "final waypoint reached".
        self._planned_joints: list[tuple[int, str]] = []
        # Started on the first replay tick: times the plan + settle on the node's clock,
        # restarted from the reached waypoint's time whenever the arm reaches a new one.
        self._replay_budget: ExecutionBudget | None = None
        # The furthest waypoint the measured joints have reached: the replay commands at
        # most the one after it (``_track_reached``).
        self._reached_index: int = 0
        # Set once the wrapped action's result has been awaited.
        self._result_consumed: bool = False
        # Result-only mode: ``_summarize_wrapped_outcome`` of the awaited result.
        self._outcome_summary: str = ""
        # Per-slot values used to populate joints the wrapped planner
        # doesn't move (e.g. a gripper slot when MoveIt plans for an
        # arm-only `JointModelGroup`). Captured from the live
        # WorldState on the first step before the goal is sent; all
        # zeroes if no description / no live snapshot is available
        # (test-only path).
        n_target = len(robot_description.joints) if robot_description is not None else 0
        self._unmoved_joint_padding: list[float] = [0.0] * n_target
        # Robot-order slots the live snapshot did not measure; holding one of
        # them as an unmoved joint is refused rather than commanded to 0.0.
        self._unmeasured_slots: set[int] = set()
        # Set by the runner: returns why the enclosing ExecuteRskill goal ended
        # (cancel, its execution budget) or ``None``. A wrapped wait blocks inside
        # one ``step()``, where the runner cannot interrupt it, so ``_poll_future``
        # polls this and gives up (cancelling the wrapped goal) when it fires. It may
        # instead raise ``ROSEStopRequested`` for a safety stop, which reaches the runner
        # typed (after the same cancel), not as a deadline message.
        self.stop_check: Callable[[], str | None] | None = None
        # Set by the runner: do not wait for a plan past the manifest's result deadline.
        self.keep_result_deadline = False
        # Set by the runner: called on every poll of a wrapped wait, also one that cannot be
        # stopped (the goal's acceptance, its cancel). It shows that this goal is waited for.
        self.while_waiting: Callable[[], None] | None = None
        # Set by the runner for a wrapped goal that drives the robot: called with ``True`` when
        # its server refused the cancel or has not confirmed the end for a while, and then with
        # ``False`` once the server has reported the end, however late (from the node's executor).
        self.report_unconfirmed_cancel: Callable[[bool], None] | None = None
        # The result future of a wrapped goal whose cancel the server rejected or never
        # confirmed: it may still be driving the robot. The runner refuses new goals until
        # it is done.
        self.unterminated_result_future: Any = None
        # Result-only deadline budget (s) — sourced from latency budget.
        budget_ms = (
            manifest.latency_budget.per_chunk_ms if manifest.latency_budget is not None else None
        )
        if budget_ms is None or budget_ms <= 0.0:
            self._result_deadline_s = _MIN_RESULT_DEADLINE_S
        else:
            self._result_deadline_s = max(
                _MIN_RESULT_DEADLINE_S,
                (budget_ms / 1000.0) * _RESULT_DEADLINE_MULTIPLIER,
            )

    # ── Lifecycle hooks ──────────────────────────────────────────────────────

    def _configure_impl(self) -> None:
        """Build the wrapped ActionClient / service client; parse the goal JSON.

        ROS imports happen here so the schema-only test surface can
        construct ``ROSActionRskill`` without ``rclpy`` on the path.
        """
        try:
            self._goal_dict = json.loads(self._integration.default_goal_json)
        except json.JSONDecodeError as exc:
            # The schema validator catches this at manifest-load time; this
            # branch is defence in depth for callers who synthesise a manifest
            # outside the Pydantic validator (test fixtures, mostly).
            raise ROSConfigError(
                f"ROSActionRskill({self.name!r}): default_goal_json is not valid JSON: {exc}"
            ) from exc

        # Deep-merge per-dispatch goal_params_json over the
        # manifest's default_goal_json. Overrides win at leaves; nested
        # dicts recurse; arrays + scalars replace verbatim (no
        # element-wise merge — too surprising). Empty string = no merge.
        if self._goal_params_json:
            try:
                overrides = json.loads(self._goal_params_json)
            except json.JSONDecodeError as exc:
                raise ROSConfigError(
                    f"ROSActionRskill({self.name!r}): goal_params_json from the "
                    f"reasoner / action goal is not valid JSON: {exc}"
                ) from exc
            if not isinstance(overrides, dict):
                raise ROSConfigError(
                    f"ROSActionRskill({self.name!r}): goal_params_json must "
                    f"decode to a JSON object; got {type(overrides).__name__}."
                )
            self._goal_dict = _merge_nested(self._goal_dict, overrides)
        if self._integration.result_trajectory_field is not None:
            # A replay parameter; a result-only goal has no replay, so the key stays and
            # fails as an unknown goal field.
            self._arrival_tol = take_arrival_tolerance(self._goal_dict)

        # On a host that clears the cuMotion GPU floor, select the
        # cuMotion MoveIt pipeline for MoveGroup goals (per-request `pipeline_id`).
        # No-op for non-MoveGroup actions and on CPU/low-VRAM hosts (MoveIt then
        # uses its default OMPL pipeline). An explicit pipeline_id still wins.
        self._goal_dict = maybe_inject_cumotion_pipeline(
            self._goal_dict,
            interface_type=self._integration.interface_type,
            compute=(self._description.compute_edge or self._description.compute_local)
            if self._description is not None
            else None,
        )
        self._require_plan_only_for_replay()
        self._require_short_plan()

        type_obj, kind = _import_action_or_service(self._integration)
        self._interface_type = type_obj
        self._interface_kind = kind

        if kind == "action":
            try:
                from rclpy.action import ActionClient  # noqa: PLC0415
            except ImportError as exc:
                raise ROSConfigError(
                    f"ROSActionRskill({self.name!r}): rclpy.action is unavailable. "
                    "Build/source a ROS 2 workspace before resolving wrapped skills."
                ) from exc
            client = ActionClient(self._node, type_obj, self._integration.interface_name)
            if not client.wait_for_server(timeout_sec=_WAIT_FOR_SERVER_TIMEOUT_S):
                client.destroy()
                deps = ", ".join(self._integration.ros_dependencies) or "<none declared>"
                raise ROSConfigError(
                    f"ROSActionRskill({self.name!r}): action server "
                    f"{self._integration.interface_name!r} did not come up within "
                    f"{_WAIT_FOR_SERVER_TIMEOUT_S}s. Required ROS packages: {deps}."
                )
            self._client = client
        else:  # service
            client = self._node.create_client(type_obj, self._integration.interface_name)
            if not client.wait_for_service(timeout_sec=_WAIT_FOR_SERVER_TIMEOUT_S):
                self._node.destroy_client(client)
                deps = ", ".join(self._integration.ros_dependencies) or "<none declared>"
                raise ROSConfigError(
                    f"ROSActionRskill({self.name!r}): service "
                    f"{self._integration.interface_name!r} did not come up within "
                    f"{_WAIT_FOR_SERVER_TIMEOUT_S}s. Required ROS packages: {deps}."
                )
            self._client = client

        log.info(
            "ros_action_rskill.configured",
            name=self.name,
            interface_kind=kind,
            interface_name=self._integration.interface_name,
            interface_type=self._integration.interface_type,
            trajectory_field=self._integration.result_trajectory_field,
        )

    def _require_plan_only_for_replay(self) -> None:
        """Refuse a MoveGroup goal whose merged goal lets MoveIt execute.

        In trajectory mode OpenRAL replays the planned waypoints through its own
        safety-checked actuation path; ``planning_options.plan_only: false`` would
        have ``move_group`` drive the controllers directly, before OpenRAL sees the
        plan. A per-dispatch ``goal_params_json`` must not be able to flip that.

        Raises:
            ROSConfigError: The merged goal's ``planning_options.plan_only`` is not ``true``.
        """
        if self._integration.interface_type != "MoveGroup":
            return
        options = self._goal_dict.get("planning_options")
        if not isinstance(options, dict) or options.get("plan_only") is not True:
            raise ROSConfigError(
                f"ROSActionRskill({self.name!r}): a MoveGroup goal must keep "
                "planning_options.plan_only = true (OpenRAL executes the plan, not "
                f"move_group); got planning_options={options!r}."
            )

    def _require_short_plan(self) -> None:
        """Refuse a MoveGroup goal that lets MoveIt search for longer than a stop can wait out.

        Raises:
            ROSReasonerInvalidPlan: ``request.allowed_planning_time`` is not a number of seconds
                up to ``_MAX_PLANNING_TIME_S``. Not a ``ROSConfigError``: that would take the
                skill off the reasoner's palette for one bad goal.
        """
        if self._integration.interface_type != "MoveGroup":
            return
        request = self._goal_dict.get("request", {})
        allowed: Any = None
        if isinstance(request, dict):
            allowed = request.get("allowed_planning_time", 0.0)
        if type(allowed) not in (int, float) or not allowed <= _MAX_PLANNING_TIME_S:
            raise ROSReasonerInvalidPlan(
                f"ROSActionRskill({self.name!r}): request.allowed_planning_time must be a number "
                f"of seconds up to {_MAX_PLANNING_TIME_S:g}; got request={request!r}."
            )

    def _activate_impl(self) -> None:
        """No-op — the wrapped action is dispatched on the first ``step``."""

    def _deactivate_impl(self) -> None:
        """Pause execution. The client stays connected for the next ``activate``."""

    def _shutdown_impl(self) -> None:
        """Release the wrapped ActionClient / service client.

        An action client is taken out of the node's wait set now and destroyed one shutdown
        later: destroyed here (the goal thread), a MultiThreadedExecutor still holding it in
        its current wait set took its pending feedback from a freed handle and the runner
        process died before the goal's result went out (aisle m26: the drive succeeded, the
        reasoner waited 25 min on it).

        While a goal runs, the thread that waits for it does this when it is done: without the
        client nobody hears that the goal was accepted, was cancelled or has ended.
        """
        with self._client_lock:
            if self._client_waits:
                self._shutdown_after_wait = True
                return
        if self._client is None:
            return
        try:
            pending = self.unterminated_result_future
            if pending is not None and not pending.done():
                # The runner refuses goals until this future completes (the wrapped goal was
                # never confirmed ended): the client stays in the wait set so it can, and is
                # retired at the first shutdown after it completed.
                _UNTERMINATED_ACTION_CLIENTS.append((self._node, self._client, pending))
                return
            if any(p.client is self._client and p.may_run() for p in _ABANDONED_PLANS):
                return  # retired by the first shutdown after the plan has ended
            if self._interface_kind == "action":
                self._node.remove_waitable(self._client)
                while _RETIRED_ACTION_CLIENTS:
                    retired = _RETIRED_ACTION_CLIENTS.pop()
                    # rclpy's destroy() frees the handle, then removes the waitable again,
                    # which we already did: that second removal raises ValueError.
                    with contextlib.suppress(ValueError):
                        retired.destroy()
                _RETIRED_ACTION_CLIENTS.append(self._client)
                for entry in [e for e in _UNTERMINATED_ACTION_CLIENTS if e[2].done()]:
                    _UNTERMINATED_ACTION_CLIENTS.remove(entry)
                    with contextlib.suppress(ValueError):
                        entry[0].remove_waitable(entry[1])
                    _RETIRED_ACTION_CLIENTS.append(entry[1])
                for plan in [p for p in _ABANDONED_PLANS if not p.may_run()]:
                    _ABANDONED_PLANS.remove(plan)
                    if plan.client is not self._client:
                        with contextlib.suppress(ValueError):
                            plan.node.remove_waitable(plan.client)
                        _RETIRED_ACTION_CLIENTS.append(plan.client)
            else:
                self._node.destroy_client(self._client)
        finally:
            self._client = None

    # ── Hot path ─────────────────────────────────────────────────────────────

    def _step_impl(self, world_state: WorldState) -> Action:
        """Return one ``Action`` chunk per call until ``ROSRskillGoalSatisfied``.

        Trajectory mode emits the cached waypoint that is due by the plan's
        ``time_from_start`` (one per call for an untimed plan) and raises
        ``ROSRskillGoalSatisfied`` only once the measured joints in
        ``world_state`` are within the arrival tolerance of the last
        waypoint; ``ROSDeadlineMissed`` when the arm does not reach the next
        waypoint within its step plus ``_REPLAY_SETTLE_TIMEOUT_S``. Result-only
        mode raises ``ROSRskillGoalSatisfied`` on the first call (after
        awaiting the wrapped action's result), since no joint targets
        flow through OpenRAL's actuation path in that case.

        Joints in the host ``RobotDescription`` that the wrapped
        planner does NOT move (e.g. the panda_gripper slot when MoveIt
        plans for the ``panda_arm`` group) are backfilled with their
        current positions from ``world_state.joint_state`` on the
        first call, then held constant across every emitted waypoint.
        """
        is_trajectory_mode = self._integration.result_trajectory_field is not None

        if not self._result_consumed:
            # Capture the live joint positions for the slots the wrapped
            # planner won't move. This MUST happen before we send the
            # goal so an in-flight motion doesn't change the gripper
            # value mid-cache.
            self._capture_unmoved_joint_padding(world_state)
            self._dispatch_and_cache_result()
            self._result_consumed = True
            if not is_trajectory_mode:
                # Result-only mode: nothing to actuate via OpenRAL.
                raise ROSRskillGoalSatisfied(
                    f"wrapped result-only action completed: {self._outcome_summary}"
                )

        last = len(self._waypoints) - 1
        command: list[float] | None = None
        if self._replay_budget is None:
            # First replay tick: waypoint 0 goes out and the plan's clock starts.
            self._restart_replay_budget()
        else:
            if self._track_reached(world_state):
                self._restart_replay_budget()
            error = self._final_waypoint_error(world_state)
            if self._waypoint_index == last and self._final_reached(world_state):
                raise ROSRskillGoalSatisfied(
                    f"{self.name}: reached the final of {len(self._waypoints)} waypoints "
                    f"(worst joint error {error:.3f}, tolerance {self._arrival_tol} rad)."
                )
            miss = self._replay_budget.check()
            if miss is not None:
                measured = "unmeasured" if error is None else f"{error:.3f} rad"
                raise ROSDeadlineMissed(
                    f"{self.name}: final waypoint not reached (worst joint error "
                    f"{measured}, tolerance {self._arrival_tol} rad, settle bound "
                    f"{_REPLAY_SETTLE_TIMEOUT_S:.1f}s past the next waypoint; {miss.kind}: "
                    f"{miss.detail})."
                )
            # Never more than one waypoint past the last one the arm reached: a replay
            # running ahead of an arm the kernel holds (its workspace brake holds the hand
            # at its last accepted command once the command leads it by `max_lead_m`)
            # only leads further, and every later chunk is held too (q5090 aisle h17).
            ahead = min(self._reached_index + 1, last)
            if self._waypoint_times:
                now_s = self._waypoint_times[self._reached_index] + self._replay_budget.elapsed_s()
                due = bisect_right(self._waypoint_times, now_s)
                self._waypoint_index = max(self._waypoint_index, min(due - 1, ahead))
                command = self._command_between_waypoints(now_s)
            else:  # untimed plan: one waypoint per call
                self._waypoint_index = min(self._waypoint_index + 1, ahead)

        # The joints the plan moves own the action (ADR-0102): the rows stay full-dof, but a
        # joint the planner never scheduled (a jaw held at the value cached when planning
        # began) is left at the HAL's held target rather than commanded to that stale value.
        owned = [name for _, name in self._planned_joints]
        n_dof = len(self._waypoints[self._waypoint_index])
        return Action(
            control_mode=ControlMode.JOINT_POSITION,
            horizon=1,
            joint_targets=[command or self._waypoints[self._waypoint_index]],
            joint_names=owned if owned and len(owned) < n_dof else None,
        )

    def _command_between_waypoints(self, now_s: float) -> list[float] | None:
        """The plan at ``now_s``, between the issued waypoint and the next; ``None`` at one.

        A waypoint a whole planner step ahead is a jump the kernel reads as a command
        leading the hand (aisle v20B: 10.1 cm on a 10 cm bound, the brake held the arm and
        the replay resent the same waypoint until it timed out). The command instead moves
        along the segment at the control rate, never past the waypoint after the one the
        arm reached.
        """
        i = self._waypoint_index
        times = self._waypoint_times
        if i + 1 >= len(self._waypoints) or i > self._reached_index:
            return None  # the last waypoint, or already one ahead of the arm
        span = times[i + 1] - times[i]
        frac = min(max((now_s - times[i]) / span, 0.0), 1.0) if span > 0.0 else 1.0
        a, b = self._waypoints[i], self._waypoints[i + 1]
        return [x + frac * (y - x) for x, y in zip(a, b, strict=True)]

    def _restart_replay_budget(self) -> None:
        """Time the step to the next waypoint from the reached one, plus the settle bound.

        Never the rest of the plan: the replay commands at most one waypoint past the reached
        one, so an arm that does not reach it in that step plus the bound is blocked, and
        waiting out a long plan only holds the goal (aisle v14B: 45 s on a hooked finger).
        """
        times = self._waypoint_times
        step_s = 0.0
        if times:
            nxt = min(self._reached_index + 1, len(times) - 1)
            step_s = times[nxt] - times[self._reached_index]
        self._replay_budget = node_execution_budget(self._node, step_s + _REPLAY_SETTLE_TIMEOUT_S)

    def _track_reached(self, world_state: Any) -> bool:  # noqa: ANN401  # reason: WorldState or None on test paths
        """Advance ``_reached_index`` to the furthest issued waypoint the arm now measures at.

        Reached means every planned joint within the arrival tolerance of it. Only a
        waypoint already commanded counts: a later one the start happens to lie near (a path
        that detours and comes back) would skip the detour. Returns
        whether it advanced (the arm is following, so the settle bound restarts).
        """
        joint_state = getattr(world_state, "joint_state", None)
        if joint_state is None or not self._planned_joints:
            return False
        measured = dict(zip(joint_state.name, joint_state.position, strict=False))
        if any(name not in measured for _, name in self._planned_joints):
            return False
        before = self._reached_index
        for k in range(self._waypoint_index, self._reached_index, -1):
            wp = self._waypoints[k]
            if all(
                abs(float(measured[name]) - wp[i]) <= self._joint_tol(name)
                for i, name in self._planned_joints
            ):
                self._reached_index = k
                break
        return self._reached_index > before

    def _joint_tol(self, name: str) -> float:
        """The arrival tolerance for one planned joint: the goal's on a revolute joint."""
        return _FINAL_WAYPOINT_TOL_RAD if name in self._prismatic else self._arrival_tol

    def _final_reached(self, world_state: Any) -> bool:  # noqa: ANN401  # reason: WorldState or None on test paths
        """Every planned joint within its arrival tolerance of the final waypoint."""
        joint_state = getattr(world_state, "joint_state", None)
        if joint_state is None or not self._planned_joints:
            return False
        measured = dict(zip(joint_state.name, joint_state.position, strict=False))
        final = self._waypoints[-1]
        return all(
            name in measured and abs(float(measured[name]) - final[i]) <= self._joint_tol(name)
            for i, name in self._planned_joints
        )

    def _final_waypoint_error(self, world_state: Any) -> float | None:  # noqa: ANN401  # reason: WorldState or None on test paths
        """Worst ``|measured - final|`` over the planned joints; ``None`` when unmeasurable.

        Reads ``world_state.joint_state`` by joint name. A missing snapshot or a
        planned joint absent from it is unmeasurable, which never counts as reached.
        """
        joint_state = getattr(world_state, "joint_state", None)
        if joint_state is None or not self._planned_joints:
            return None
        measured = dict(zip(joint_state.name, joint_state.position, strict=False))
        final = self._waypoints[-1]
        if any(name not in measured for _, name in self._planned_joints):
            return None
        return max(abs(float(measured[name]) - final[i]) for i, name in self._planned_joints)

    # ── Internals ────────────────────────────────────────────────────────────

    def _capture_unmoved_joint_padding(self, world_state: Any) -> None:  # noqa: ANN401
        """Snapshot current joint positions for slots the wrapped planner won't move.

        Reads ``world_state.joint_state`` **by joint name** — ``/joint_states``
        arrives in the publisher's order, not ``RobotDescription.joints`` order —
        into robot order. Description joints absent from the snapshot are
        recorded in ``_unmeasured_slots``; ``_dispatch_and_cache_result`` refuses
        to hold one of them. Keeps the all-zero padding when ``world_state`` is
        ``None`` (test path only — production always supplies a live snapshot).

        Raises:
            ROSPerceptionStale: ``diagnostics["joint_state"]`` is ``"stale"`` /
                ``"error"``, or the snapshot's ``name`` / ``position`` lengths
                differ or a joint name repeats, so no name→position map exists.
        """
        if self._description is None or world_state is None:
            return  # init-time zeros already in place
        joint_state = getattr(world_state, "joint_state", None)
        if joint_state is None:
            return
        # The aggregator fills a missing/aged joint_state with zero positions and
        # flags it here; holding unmoved joints at those zeros would be a made-up target.
        status = (getattr(world_state, "diagnostics", None) or {}).get("joint_state")
        if status in ("stale", "error"):
            raise ROSPerceptionStale(
                f"ROSActionRskill({self.name!r}): joint_state diagnostics is {status!r}; "
                "refusing to hold unmoved joints at an unmeasured position."
            )
        names = list(joint_state.name)
        positions = list(joint_state.position)
        if len(names) != len(positions) or len(set(names)) != len(names):
            raise ROSPerceptionStale(
                f"ROSActionRskill({self.name!r}): joint_state has {len(names)} names "
                f"({len(set(names))} distinct) for {len(positions)} positions; cannot map "
                "measured positions to robot joints."
            )
        measured = dict(zip(names, positions, strict=True))
        target_names = [j.name for j in self._description.joints]
        self._unmoved_joint_padding = [float(measured.get(n, 0.0)) for n in target_names]
        self._unmeasured_slots = {i for i, n in enumerate(target_names) if n not in measured}
        if self._integration.interface_type == "MoveGroup":
            start = clamped_start_state(self._description, measured)
            if start is not None:
                self._goal_dict.setdefault("request", {})["start_state"] = start
                log.info("ros_action_rskill.start_state_clamped", name=self.name, start=start)

    def _dispatch_and_cache_result(self) -> None:  # noqa: PLR0912  # reason: linear validate → reorder → pace sequence over one wrapped result
        """Send the wrapped goal and block on the result.

        Trajectory mode caches the reordered waypoint list in
        ``self._waypoints``. Result-only mode just confirms success and
        returns. Any failure surfaces as ``ROSRuntimeError``.
        """
        if self._interface_kind == "action":
            result = self._send_action_goal_and_await_result()
        else:
            result = self._call_service_and_await_response()

        if self._integration.result_trajectory_field is None:
            # Result-only: nothing to extract, but say what happened (the goal sent and
            # the server's result scalars) so the reasoner sees more than "ok".
            status = "STATUS_SUCCEEDED" if self._interface_kind == "action" else "RESPONDED"
            summary = _summarize_wrapped_outcome(status, result, self._goal_dict)
            # A service that answers ``success: false`` (std_srvs/Trigger, SetBool) did not
            # do it: a failure, never a completed (or task-completing) goal.
            if self._interface_kind != "action" and getattr(result, "success", None) is False:
                raise ROSRuntimeError(
                    f"ROSActionRskill({self.name!r}): wrapped service reported failure: {summary}"
                )
            self._outcome_summary = summary
            return

        try:
            jtraj = _resolve_dotted(result, self._integration.result_trajectory_field)
        except AttributeError as exc:
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): cannot resolve "
                f"result.{self._integration.result_trajectory_field} on the wrapped "
                f"result ({type(result).__name__}): {exc}"
            ) from exc

        # `trajectory_msgs/JointTrajectory` carries `joint_names: list[str]`
        # and `points: list[JointTrajectoryPoint]`, each with a
        # `positions: list[float]`. Reorder positions into the host
        # robot's joint order so the safety supervisor's per-index
        # envelope check looks at the right joint.
        source_names: list[str] = list(getattr(jtraj, "joint_names", []) or [])
        points = list(getattr(jtraj, "points", []) or [])
        if not source_names or not points:
            # Surface every diagnostic the wrapped server provided — for
            # MoveIt this includes ``result.error_code.val`` (MoveItErrorCodes
            # enum) which is the difference between "planner failed" and
            # "no motion needed". Without it the operator sees only "empty
            # trajectory" and can't tell which.
            ec = getattr(result, "error_code", None)
            ec_val = getattr(ec, "val", None) if ec is not None else None
            planning_time = getattr(result, "planning_time", None)
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): wrapped trajectory is empty "
                f"(joint_names={source_names!r}, n_points={len(points)}, "
                f"error_code={ec_val!r}, planning_time={planning_time!r}). "
                f"Inspect the full result with `ros2 action send_goal "
                f"{self._integration.interface_name} {self._integration.package}/"
                f"action/{self._integration.interface_type}` against the same goal "
                "for the operator-facing error string."
            )

        if self._description is not None:
            target_names = [j.name for j in self._description.joints]
            perm, unmoved_indices = build_joint_permutation_from_names(
                source_names=source_names,
                target_names=target_names,
            )
            # Build each waypoint by:
            #   1. starting from the cached padding (current positions
            #      for unmoved slots; 0.0 by default for moved slots);
            #   2. overwriting the moved slots from the trajectory.
            # Unmoved slots stay at their captured value across every
            # emitted waypoint — the wrapped planner did not schedule
            # motion for them, so we MUST NOT command motion either,
            # or the safety supervisor's per-row check sees a spurious
            # delta on those joints.
            blind = [target_names[i] for i in unmoved_indices if i in self._unmeasured_slots]
            if blind:
                raise ROSPerceptionStale(
                    f"ROSActionRskill({self.name!r}): the plan holds {blind} at their "
                    "current position, but the live joint_state does not measure them."
                )
            self._waypoints = []
            for p in points:
                wp = list(self._unmoved_joint_padding)
                for i, j in enumerate(perm):
                    if j >= 0:
                        wp[i] = float(p.positions[j])
                self._waypoints.append(wp)
            self._planned_joints = [(i, target_names[i]) for i, j in enumerate(perm) if j >= 0]
            if unmoved_indices:
                log.info(
                    "ros_action_rskill.unmoved_joints",
                    name=self.name,
                    unmoved_count=len(unmoved_indices),
                    unmoved_names=[target_names[i] for i in unmoved_indices],
                )
        else:
            # No RobotDescription to align against — pass positions through
            # unchanged. Downstream consumers MUST verify the joint order
            # matches their HAL's expectation. Production use always
            # supplies a description; this branch exists only for unit
            # tests that exercise the adapter without a host description.
            self._waypoints = [[float(v) for v in p.positions] for p in points]
            self._planned_joints = list(enumerate(source_names))

        # ``JointTrajectoryPoint.time_from_start`` (builtin_interfaces/Duration) paces the
        # replay; a plan without it (all zero) falls back to one waypoint per call.
        times = []
        for p in points:
            tfs = getattr(p, "time_from_start", None)
            times.append(float(getattr(tfs, "sec", 0)) + float(getattr(tfs, "nanosec", 0)) * 1e-9)
        self._waypoint_times = times if any(t > 0.0 for t in times) else []

        log.info(
            "ros_action_rskill.trajectory_cached",
            name=self.name,
            n_waypoints=len(self._waypoints),
            n_joints=len(self._waypoints[0]) if self._waypoints else 0,
            planned_duration_s=self._waypoint_times[-1] if self._waypoint_times else None,
        )

    def _send_action_goal_and_await_result(self) -> Any:  # noqa: ANN401  # reason: arbitrary IDL result type
        """Send the cached goal and wait for its end; a shutdown meanwhile follows it."""
        with self._client_lock:
            self._client_waits = True
        try:
            return self._run_action_goal()
        finally:
            with self._client_lock:
                self._client_waits, shut_down = False, self._shutdown_after_wait
                self._shutdown_after_wait = False
            if shut_down:
                self._shutdown_impl()

    def _run_action_goal(self) -> Any:  # noqa: ANN401  # reason: arbitrary IDL result type
        """Send the cached goal, poll the goal handle + result futures."""
        assert self._interface_type is not None
        goal_msg = self._interface_type.Goal()  # type: ignore[attr-defined]  # reason: dynamically imported action IDL class — every rosidl action type carries a Goal nested class
        try:
            _set_message_fields(goal_msg, self._goal_dict)
        except Exception as exc:  # reason: IDL setattr can raise various TypeError shapes
            # Almost always a goal_params_json that doesn't match the IDL nesting
            # (e.g. an LLM flattening NavigateToPose's pose.pose.{position,
            # orientation} up to the PoseStamped). Echo the merged goal keys so
            # the propagated failure_reason lets the reasoner correct on replan.
            raise ROSConfigError(
                f"ROSActionRskill({self.name!r}): failed to apply goal params "
                f"to {self._interface_type.__name__}.Goal — {exc}. The merged goal "
                f"must match the IDL field nesting; got top-level keys "
                f"{sorted(self._goal_dict)}. Check goal_params_json against the "
                f"manifest's goal_params_schema (each level must nest, not flatten)."
            ) from exc

        # Before the send: a server starts as it accepts, which this side notices a poll later.
        sent_s = time.monotonic()
        goal_future = self._client.send_goal_async(goal_msg)
        # Goal acceptance is IPC, not robot motion: wall clock even under sim time.
        self._poll_future(
            goal_future,
            deadline_s=_WAIT_FOR_SERVER_TIMEOUT_S,
            what="goal-accept",
            graph_clock=False,
            # Not stoppable: abandoning the accept wait would leave a goal that is
            # accepted later running with no handle to cancel it. The result wait
            # below stops (and cancels) instead.
            stoppable=False,
        )
        goal_handle = goal_future.result()
        if goal_handle is None or not getattr(goal_handle, "accepted", False):
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): wrapped server rejected the goal."
                + self._rejection_reason()
            )

        result_future = goal_handle.get_result_async()
        try:
            # Result-only mode (Nav2 shape): the server is moving the robot, on the
            # graph clock — a 0.09x sim lost a 300 s Nav2 budget after 28 s of sim
            # time when this was wall-clock (adapted from DsslRobot/openral).
            # Trajectory mode (MoveIt plan / plan_only) is CPU planning: wall clock.
            self._poll_future(
                result_future,
                deadline_s=self._result_wait_s(),
                what="result",
                graph_clock=self._integration.result_trajectory_field is None,
            )
        except ROSError as exc:
            self._give_up_on(goal_handle, result_future, exc)
            raise
        wrapper = result_future.result()
        if wrapper is None:
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): wrapped server returned a null result."
            )
        # ``wrapper`` is a ``GetResult_Response`` with both ``.result``
        # (the IDL action result) AND ``.status`` (an ``action_msgs.msg.
        # GoalStatus`` enum). Without this check, a Nav2 goal that
        # aborts (planner can't reach the target, costmap rejects the
        # pose, controller times out, …) is indistinguishable from
        # success: the wrapper still completes, just with
        # ``status=STATUS_ABORTED=6``. Result-only mode would then
        # raise ``ROSRskillGoalSatisfied`` and the reasoner would log
        # ``execute_rskill succeeded`` on a failed navigation.
        # ``action_msgs`` is a runtime-only IDL; load lazily and fall
        # back to integer literals when rclpy isn't sourced (the
        # production path always has it, this branch only protects
        # unit tests where ``action_msgs`` may be missing).
        try:
            from action_msgs.msg import GoalStatus  # noqa: PLC0415

            status_succeeded = GoalStatus.STATUS_SUCCEEDED
            status_unknown = GoalStatus.STATUS_UNKNOWN
        except ImportError:
            status_succeeded = 4
            status_unknown = 0
        status = getattr(wrapper, "status", status_unknown)
        if status != status_succeeded:
            label = _GOAL_STATUS_LABELS.get(status, f"unknown({status!r})")
            # The Nav2 result IDL carries an ``error_code`` + ``error_msg``;
            # MoveIt's ``MoveGroup.Result`` carries ``error_code.val``. Both
            # land in the summary's ``result{…}`` (with the goal that was sent).
            err_msg = getattr(wrapper.result, "error_msg", "") or ""
            err_code = getattr(wrapper.result, "error_code", None)
            err_code_val: Any = None if err_code is None else getattr(err_code, "val", err_code)
            # A generic abort with no error_code/message (Nav2 BT abort, the
            # common case) is almost always operational, not a bug: the goal is
            # unreachable (in furniture / outside the known free space), the
            # costmap is not yet populated, or the controller could not make
            # progress. Spell that out so the log is actionable instead of an
            # opaque "status=STATUS_ABORTED error_code=0".
            hint = ""
            if not err_msg and err_code_val in (None, 0):
                hint = (
                    " (no error_code/message from the server — typically an unreachable goal, "
                    "an unpopulated/too-small costmap, or the controller failing to make progress)"
                )
            if self._integration.interface_type == "MoveGroup" and err_code_val == _MOVEIT_FAILURE:
                planned_s = time.monotonic() - sent_s
                hint += self._start_state_collision_hint() or self._planning_timeout_hint(planned_s)
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): wrapped server returned "
                f"{_summarize_wrapped_outcome(label, wrapper.result, self._goal_dict)}{hint}"
            )
        return wrapper.result

    def _abandoned_plans(self) -> list[_AbandonedPlan]:
        """This node's abandoned MoveIt plans that may still run, if this skill plans too."""
        if self._integration.interface_type != "MoveGroup":
            return []
        return [p for p in _ABANDONED_PLANS if p.node is self._node and p.may_run()]

    def let_abandoned_plans_end(self) -> bool:
        """Wait until MoveIt has ended the plans that this node gave up on.

        Two searches at once share the CPU, so the second one can run out of its time, and
        move_group's goal threads share one goal without a lock. The runner calls this before
        ``step()``, which plans from the state it is given: after a wait, that state is old.

        Returns:
            Whether it waited.

        Raises:
            ROSDeadlineMissed: ``stop_check`` reported that the enclosing goal ended.
            ROSEStopRequested: Raised by ``stop_check`` itself.
        """
        waited = False
        while self._abandoned_plans():
            waited = True
            stopped = self.stop_check() if self.stop_check is not None else None
            if stopped is not None:
                raise ROSDeadlineMissed(
                    f"ROSActionRskill({self.name!r}): stopped waiting for MoveIt to end an "
                    f"abandoned plan: the enclosing goal ended ({stopped})."
                )
            time.sleep(_FUTURE_POLL_INTERVAL_S)
        return waited

    def _planning_time_s(self) -> float:
        """The planning time the MoveGroup goal allows; ``0.0`` when it names none."""
        if self._integration.interface_type != "MoveGroup":
            return 0.0
        allowed = self._goal_dict.get("request", {}).get("allowed_planning_time", 0.0)
        return float(allowed) if math.isfinite(float(allowed)) else 0.0

    def _result_wait_s(self) -> float:
        """The result deadline, or longer for the goal's plan unless ``keep_result_deadline``."""
        planning_s = self._planning_time_s()
        if self.keep_result_deadline or not planning_s > 0.0:
            return self._result_deadline_s
        return max(self._result_deadline_s, planning_s + _PLANNING_OVERHEAD_S)

    def _planning_timeout_hint(self, planned_s: float) -> str:
        """`` (no plan within the … s allowed …)`` when MoveIt failed only after that long.

        MoveIt answers a search that ran out of time with the same bare ``FAILURE`` as any
        other failed plan, and leaves ``planning_time`` at 0. A path that was found and then
        refused, or an early refusal on a very slow host, reads the same: so the text says no
        more than that.
        """
        allowed_s = self._planning_time_s()
        if not 0.0 < allowed_s <= planned_s:
            return ""
        return (
            f" (no plan within the {allowed_s:g} s allowed. The robot did not move. "
            "The goal may be out of reach or blocked)"
        )

    def _start_state_collision_hint(self) -> str:
        """`` (start state in collision: error_code=-10 …)`` when MoveIt calls the start invalid.

        MoveIt 2.12 answers a request its ``CheckStartStateCollision`` adapter refuses with
        the generic ``FAILURE`` (99999) and no message, so the caller cannot tell a start in
        collision from any other failure. ``move_group``'s own ``check_state_validity``
        (next to the action) judges the goal's start state; an invalid one is reported as
        ``START_STATE_IN_COLLISION`` with the contacts. ``""`` when the start is valid or
        the check is unavailable.
        """
        try:
            from moveit_msgs.srv import GetStateValidity  # noqa: PLC0415
        except ImportError:
            return ""
        request = self._goal_dict.get("request", {})
        namespace = self._integration.interface_name.rpartition("/")[0]
        client = self._node.create_client(GetStateValidity, f"{namespace}/check_state_validity")
        try:
            if not client.wait_for_service(timeout_sec=_CANCEL_CONFIRM_TIMEOUT_S):
                return ""
            req = GetStateValidity.Request()
            req.group_name = str(request.get("group_name", ""))
            _set_message_fields(req.robot_state, request.get("start_state", {}))
            req.robot_state.is_diff = True
            future = client.call_async(req)
            self._poll_future(
                future,
                deadline_s=_CANCEL_CONFIRM_TIMEOUT_S,
                what="start-state check",
                graph_clock=False,
                stoppable=False,
            )
            response = future.result()
        except ROSError:
            return ""
        finally:
            self._node.destroy_client(client)
        if response is None or response.valid:
            return ""
        contacts = ", ".join(f"{c.contact_body_1} - {c.contact_body_2}" for c in response.contacts)
        return f" (start state in collision: error_code=-10; contacts: {contacts or 'none listed'})"

    def _give_up_on(
        self,
        goal_handle: Any,  # noqa: ANN401  # reason: rclpy ClientGoalHandle is untyped
        result_future: Any,  # noqa: ANN401  # reason: rclpy.task.Future is untyped
        exc: ROSError,
    ) -> None:
        """End the wrapped goal whose result wait ``exc`` ended: cancel it, or let a plan run out.

        Raises:
            ROSEStopRequested: ``exc`` is a safety stop and the cancel was not confirmed.
            ROSRuntimeError: The cancel was not confirmed.
        """
        if self._integration.interface_type == "MoveGroup" and not self.result_only:
            # Never cancel a plan-only goal (`_require_plan_only_for_replay`): it moves
            # nothing and ends with its planning time, and MoveIt 2.12's move_group, started
            # without trajectory execution as ours is, crashes on any cancel (its handler
            # stops a plan execution that does not exist).
            log.warning("ros_action_rskill.plan_abandoned", name=self.name)
            until_s = time.monotonic() + self._result_wait_s()
            plan = _AbandonedPlan(self._node, self._client, result_future, until_s)
            _ABANDONED_PLANS.append(plan)
            return
        # Giving up on the wait must not leave the wrapped server driving the
        # robot toward a goal nobody is tracking any more.
        log.warning("ros_action_rskill.cancelling_wrapped_goal", name=self.name)
        try:
            self._cancel_and_confirm_terminated(goal_handle, result_future)
        except ROSRuntimeError as cancel_exc:
            if isinstance(exc, ROSEStopRequested):
                # A safety stop stays a safety stop when its cancel fails.
                raise ROSEStopRequested(f"{exc}; {cancel_exc}") from cancel_exc
            raise

    def _cancel_and_confirm_terminated(
        self,
        goal_handle: Any,  # noqa: ANN401  # reason: rclpy ClientGoalHandle is untyped
        result_future: Any,  # noqa: ANN401  # reason: rclpy.task.Future is untyped
    ) -> None:
        """Cancel the wrapped goal and wait (bounded) until it reports a terminal result.

        The enclosing goal keeps ownership until the wrapped server confirms the
        goal ended, so the runner cannot accept a new goal while the old one still
        drives the robot. Both waits are wall clock, not stoppable, and bounded by
        ``_CANCEL_CONFIRM_TIMEOUT_S``. A refused cancel with no end within
        ``_REFUSED_CANCEL_ENDS_S``, or no end within ``_CANCEL_UNCONFIRMED_S`` of asking, goes
        to ``report_unconfirmed_cancel``.

        Raises:
            ROSRuntimeError: The server rejected the cancel, or no terminal result
                arrived within the bound — the wrapped goal may still be running.
        """
        report = self.report_unconfirmed_cancel
        asked_at, reported = time.monotonic(), False

        def unconfirmed() -> None:
            nonlocal reported
            if report is None or reported or result_future.done():
                return
            reported = True
            report(True)
            result_future.add_done_callback(lambda _: report(False))

        def watch_the_time() -> None:
            if time.monotonic() - asked_at >= _CANCEL_UNCONFIRMED_S:
                unconfirmed()

        try:
            cancel_future = goal_handle.cancel_goal_async()
            self._poll_future(
                cancel_future,
                deadline_s=_CANCEL_CONFIRM_TIMEOUT_S,
                what="cancel-response",
                graph_clock=False,
                stoppable=False,
                on_poll=watch_the_time,
            )
            response = cancel_future.result()
            code = getattr(response, "return_code", None)
            # rclpy reports a cancel_callback REJECT as ERROR_NONE with the goal
            # missing from goals_canceling, not as ERROR_REJECTED.
            dropped = code == _CANCEL_ERROR_NONE and not getattr(response, "goals_canceling", [])
            if code == _CANCEL_ERROR_REJECTED or dropped:
                try:
                    self._poll_future(
                        result_future,
                        deadline_s=_REFUSED_CANCEL_ENDS_S,
                        what="refused-cancel result",
                        graph_clock=False,
                        stoppable=False,
                        on_poll=watch_the_time,
                    )
                except ROSDeadlineMissed as exc:
                    self.unterminated_result_future = result_future
                    unconfirmed()
                    raise ROSRuntimeError(
                        f"ROSActionRskill({self.name!r}): wrapped server rejected the cancel; "
                        "the wrapped goal may still be running."
                    ) from exc
                return
            self._poll_future(
                result_future,
                deadline_s=_CANCEL_CONFIRM_TIMEOUT_S,
                what="cancelled-goal result",
                graph_clock=False,
                stoppable=False,
                on_poll=watch_the_time,
            )
        except ROSDeadlineMissed as exc:
            self.unterminated_result_future = result_future
            unconfirmed()
            raise ROSRuntimeError(
                f"ROSActionRskill({self.name!r}): wrapped goal not confirmed terminated "
                f"after cancel ({exc}); it may still be running."
            ) from exc

    @property
    def dispatch_wall_bound_s(self) -> float:
        """The bound the runner announces to the deadman for its own planning step.

        The wrapped server's accept wait plus the manifest's result deadline: a MoveIt plan
        publishes nothing until it returns. The planning overhead (``_result_wait_s``) and a wait
        for an abandoned plan are left out, so the deadman never brakes later for them; its 30 s
        grace covers both (15 s accept wait + 25 s abandoned plan + 15 s plan at most).
        Trajectory (replay) mode, whose result wait runs on the wall clock; a result-only
        skill's wait runs on the graph clock and is announced by its own execution budget
        instead.
        """
        return _WAIT_FOR_SERVER_TIMEOUT_S + self._result_deadline_s

    @property
    def result_only(self) -> bool:
        """``True`` when the wrapped server moves the robot itself and no chunks are published.

        A ``ros_action`` or ``ros_service`` skill with no ``result_trajectory_field``
        (Nav2): the whole goal runs inside one ``step()``. The
        runner announces such goals to the deadman watchdog (``ResultOnlyGoal``).
        """
        return self._integration.result_trajectory_field is None

    def _call_service_and_await_response(self) -> Any:  # noqa: ANN401  # reason: arbitrary IDL response
        """Send the cached service request, poll the response future."""
        assert self._interface_type is not None
        request = self._interface_type.Request()  # type: ignore[attr-defined]  # reason: dynamically imported service IDL class — every rosidl srv type carries a Request nested class
        try:
            _set_message_fields(request, self._goal_dict)
        except Exception as exc:  # reason: IDL setattr can raise various TypeError shapes
            raise ROSConfigError(
                f"ROSActionRskill({self.name!r}): failed to apply default_goal_json "
                f"to {self._interface_type.__name__}.Request — check field names / types: "
                f"{exc}"
            ) from exc
        future = self._client.call_async(request)
        # A service response is compute / IPC, not robot motion: wall clock.
        try:
            self._poll_future(
                future,
                deadline_s=self._result_deadline_s,
                what="service-response",
                graph_clock=False,
            )
        except ROSEStopRequested as exc:
            raise ROSEStopRequested(
                f"{exc}; a wrapped service call cannot be cancelled and may still be running"
            ) from exc
        response = future.result()
        if response is None:
            raise ROSRuntimeError(f"ROSActionRskill({self.name!r}): wrapped service returned null.")
        return response

    def _rejection_reason(self) -> str:
        """Why the wrapped server refused the goal, as far as the ROS graph tells.

        An action server hosted by a lifecycle node that is not ``active`` rejects every
        goal (Nav2's ``bt_navigator`` after an aborted bring-up), which the bare rejection
        does not say. Finds the node serving the action (its name resolved like the
        ``ActionClient``'s: node namespace and remaps) and reads its lifecycle state, each
        wait bounded by ``_REJECTION_PROBE_TIMEOUT_S``. A node the graph lists no
        ``get_state`` service for is reported as not a lifecycle node; one that lists it
        but does not answer in time, as of unknown state. ``""`` when no node on the
        graph serves the action.
        """
        try:
            from rclpy.action import (  # noqa: PLC0415
                get_action_server_names_and_types_by_node,
            )
        except ImportError:
            return ""
        action = self._node.resolve_topic_name(self._integration.interface_name)
        for node_name, namespace in self._node.get_node_names_and_namespaces():
            try:
                served = get_action_server_names_and_types_by_node(self._node, node_name, namespace)
            except Exception as exc:  # reason: the node left the graph mid-scan
                log.debug("ros_action_rskill.rejection_probe_skip", node=node_name, error=str(exc))
                continue
            if not any(name == action for name, _ in served):
                continue
            path = f"{namespace.rstrip('/')}/{node_name}"
            service = f"{path}/get_state"
            label = self._lifecycle_label(path)
            if label is None:
                if not self._serves(node_name, namespace, service):
                    return f" Its server node {path} is not a lifecycle node (no {service})."
                return (
                    f" Its server node {path} did not report its lifecycle state within "
                    f"{_REJECTION_PROBE_TIMEOUT_S:.0f} s, so whether it is active is unknown."
                )
            # Probed after the rejection: the state seen now, not proof of its cause.
            if label != "active":
                return (
                    f" Its server node {path} reported lifecycle state {label!r} (not "
                    "'active') after the rejection; a lifecycle server that is not active "
                    "rejects goals, so the stack serving this skill may not be up yet."
                )
            return (
                f" Its server node {path} reported 'active' after the rejection; the server "
                "gave no reason, so check the goal parameters."
            )
        return ""

    def _lifecycle_label(self, path: str) -> str | None:
        """The lifecycle label node ``path`` reports; ``None`` if none came in time."""
        from lifecycle_msgs.srv import GetState  # noqa: PLC0415  # reason: ships with rclpy

        client = self._node.create_client(GetState, f"{path}/get_state")
        try:
            if not client.wait_for_service(timeout_sec=_REJECTION_PROBE_TIMEOUT_S):
                return None
            future = client.call_async(GetState.Request())
            try:
                self._poll_future(
                    future,
                    deadline_s=_REJECTION_PROBE_TIMEOUT_S,
                    what="get_state call",
                    graph_clock=False,
                    stoppable=False,
                )
            except ROSDeadlineMissed:
                return None
            response = future.result()
            return None if response is None else str(response.current_state.label)
        finally:
            self._node.destroy_client(client)

    def _serves(self, node_name: str, namespace: str, service: str) -> bool:
        """Whether the graph lists ``service`` on the node; ``False`` if it left the graph."""
        try:
            services = self._node.get_service_names_and_types_by_node(node_name, namespace)
        except Exception as exc:  # reason: the node left the graph mid-probe
            log.debug("ros_action_rskill.rejection_probe_skip", node=node_name, error=str(exc))
            return False
        return any(name == service for name, _ in services)

    def _poll_future(
        self,
        future: Any,  # noqa: ANN401  # reason: rclpy.task.Future is untyped
        *,
        deadline_s: float,
        what: str,
        graph_clock: bool = True,
        stoppable: bool = True,
        on_poll: Callable[[], None] | None = None,
    ) -> None:
        """Block (without spinning) until ``future.done()`` or deadline.

        The host node's main rclpy spin services callbacks; we just poll
        ``done()`` here. Avoids re-entering ``rclpy.spin_until_future_complete``
        from a worker thread, which is unsafe with the default
        single-threaded executor.

        ``deadline_s`` is measured on the graph clock when the host node runs on
        sim time and ``graph_clock`` is true (``ExecutionBudget`` keeps the wall
        backstops: a stalled ``/clock`` still raises); otherwise on
        ``time.monotonic()`` as before. The backstops come from the host node's
        ``execution_wall_cap_factor`` / ``graph_clock_stall_s`` parameters.

        Raises:
            ROSDeadlineMissed: ``stop_check`` reported that the enclosing goal
                ended (cancel or its budget), or the wait lapsed (``deadline_exceeded`` or
                ``clock_stalled`` in the message) — ``FAILURE_DEADLINE_MISSED`` on the
                goal, like the runner's own budget. A non-positive ``deadline_s``
                lapses at once (fail closed) unless the future is already done.
            ROSEStopRequested: raised by ``stop_check`` itself for a safety stop, and
                propagated unchanged.
        """
        budget = node_execution_budget(self._node, deadline_s, graph_clock=graph_clock)
        while not future.done():
            if self.while_waiting is not None:
                self.while_waiting()
            if on_poll is not None:
                on_poll()
            stopped = self.stop_check() if stoppable and self.stop_check is not None else None
            if stopped is not None:
                raise ROSDeadlineMissed(
                    f"ROSActionRskill({self.name!r}): stopped waiting for the wrapped "
                    f"{what}: the enclosing goal ended ({stopped})."
                )
            miss = budget.check()
            if not deadline_s > 0.0:
                miss = BudgetMiss(
                    kind="deadline_exceeded",
                    elapsed_s=0.0,
                    detail=f"non-positive deadline_s={deadline_s!r}",
                )
            if miss is not None:
                raise ROSDeadlineMissed(
                    f"ROSActionRskill({self.name!r}): wrapped {what} did not "
                    f"complete within {deadline_s:.1f}s ({miss.kind}: {miss.detail})."
                )
            time.sleep(_FUTURE_POLL_INTERVAL_S)

#!/usr/bin/env python3
"""F1 — `rskill_runner_node` lifecycle node.

Owns the ``openral_msgs/action/ExecuteRskill`` action server and steps the skill.
One node per robot.

Action-goal lifecycle (CLAUDE.md §3 rSkill packaging + the F1 design):

1. **goal_accept_cb** — resolve the rskill via a callable resolver (default
   ``openral_rskill.rSkill.from_pretrained``); license + capability gate; envelope gate
   against the configured ``RobotDescription``. Rejects (``ROSCapabilityMismatch`` /
   ``ROSConfigError``, CLAUDE.md §5) stamp both the prose ``failure_reason`` and the
   uint8 ``failure_kind`` for the reasoner's replanning ladder
   (``_failure_kind_for_exception`` maps the §5 hierarchy).
2. **execute_cb** — step the skill against the
   ``openral_runner.ROSPublishingHAL`` sink and the shared
   ``openral_world_state.WorldStateAggregator``; run until completion or ``deadline_s``.
3. **cancel_cb** — drain the in-flight chunk (≤100 ms), then idle-hold the last commanded
   joint state. Runner stays ``active``, ready for the next goal.
4. **/openral/estop + /openral/safety_status subscriptions** — defense in depth alongside
   ``safety_node`` (CLAUDE.md §1.1); aborts with ``failure_reason="safety_estop"`` /
   ``failure_kind=FAILURE_SAFETY_ESTOP`` and transitions to ``inactive``. OR-ed into one seam,
   ``RskillRunnerNode._safety_abort_reason``, read by the ``ROSPublishingHAL`` apply-wait
   and (via ``RskillRunnerNode._raise_if_safety_aborted``) every other blocking wait on the
   dispatch path, so a latched safety layer is never reported as a generic timeout. A wrapped
   result-only goal (Nav2) blocked inside one step reads it through its ``stop_check``: the
   stop cancels the wrapped server's goal and waits for the server to confirm, and a goal
   that completes while a stop is latched is never reported as a success.

The action-goal path is the only way an external client triggers a rskill; the legacy CLI /
single-process invocation is a thin wrapper that sends a goal to this server.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import itertools
import json
import math
import os
import re
import secrets
import sys
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    NoReturn,
    Protocol,
    cast,
    runtime_checkable,
)

import structlog
from openral_core import (
    POLICY_KINDS,
    SuccessCondition,
    TaskOutcome,
    TaskVerdict,
    required_vla_camera_slots,
    sensor_name_to_slot,
    success_condition_for_prompt,
)
from openral_core.exceptions import ROSConfigError, ROSError, ROSSafetyViolation
from openral_core.kinematics import hand_half_width_m
from openral_core.licensing import commercial_deployment_from_env
from openral_core.schemas import BASE_MOTION_NOT_STATED, ControlMode, JointType
from openral_core.stop_epoch import ENDED_GOAL_LISTED_S
from openral_core.success import SuccessJudge
from openral_observability.failure_bus import drop_reason_label
from openral_rskill.execution_budget import (
    DEFAULT_CLOCK_STALL_S,
    DEFAULT_WALL_CAP_FACTOR,
    PARAM_CLOCK_STALL_S,
    PARAM_WALL_CAP_FACTOR,
    BudgetMiss,
    ExecutionBudget,
    node_execution_budget,
)
from openral_rskill.loader import missing_resource_error

if TYPE_CHECKING:
    from openral_core.schemas import (
        Action,
        ActionSlot,
        GraspDeclaration,
        PlaceRegion,
        PlaceZone,
        RobotDescription,
        RSkillManifest,
    )
    from openral_rskill._policy_io import PolicyIOCodec
    from openral_rskill.base import rSkillBase
    from openral_rskill.ros_action_rskill import ROSActionRskill
    from openral_world_state import WorldStateAggregator

__all__ = [
    "RskillRunnerNode",
    "hand_half_width_m",
    "main",
    "merge_grasp_declarations",
    "place_zones_for_prompt",
    "station_perception_wanted",
    "workspace_with_place_zone",
]

log = structlog.get_logger(__name__)


def station_perception_wanted(manifest: RSkillManifest) -> bool | None:
    """Whether a skill needs the station's perception (object tracker + segmenter) active.

    Station mode on a mobile manipulator: tracks are in the base frame, valid only while the base
    stands still, so the perception runs only around skills that actuate an arm, a gripper or a
    hand, and is off around skills that only drive the base. Decided from the manifest's
    ``actuators_required`` (the same field ``check_manifest_gates`` matches against the robot),
    never by the reasoner.

    Args:
        manifest: The gated manifest of the skill about to run.

    Returns:
        ``True`` when any actuator is not a base mode (arm / gripper / hand / Cartesian),
        ``False`` when every actuator is a base mode (``body_twist`` / ``foot_placement``: Nav2,
        a VLN policy), ``None`` when it actuates nothing (perception left as it is).

    Example:
        >>> from openral_rskill.loader import parse_rskill_manifest
        >>> station_perception_wanted(
        ...     parse_rskill_manifest(Path("rskills/rskill-nav2-navigate-to-pose/rskill.yaml"))
        ... )
        False
        >>> station_perception_wanted(
        ...     parse_rskill_manifest(Path("rskills/pi05-metal-pick-place/rskill.yaml"))
        ... )
        True
    """
    return manifest.actuates_manipulator


#: Observations a settle window needs at least: one is compared with nothing.
_MIN_SETTLE_SAMPLES = 2
#: Longest gap between joint-state observations a settle window accepts, and the newest
#: one's age when the window is judged.
_SETTLE_MAX_GAP_S = 0.2


def base_settled(
    samples: Sequence[tuple[float, float, float, float]],
    *,
    window_s: float,
    tolerance_m: float,
    tolerance_rad: float,
    max_gap_s: float = _SETTLE_MAX_GAP_S,
) -> bool:
    """Whether a base held still over the last ``window_s`` of ``(t_s, x, y, yaw)`` samples.

    Still means every sample in the window lies within ``tolerance_m`` (planar) and
    ``tolerance_rad`` (yaw, wrapped) of the newest one, and the samples cover the window
    (one at or before its start, none more than ``max_gap_s`` after the previous one).
    A diff-drive Isaac base keeps creeping in yaw for ~3 s after Nav2's in-place turn
    stops (0.03 rad measured, q5090 2026-11-28): a station anchored mid-creep is left
    (kernel ``station_motion_rotation_rad`` 0.01) and the restock aborts.

    Example:
        >>> still = [(t / 10, 1.0, 2.0, 0.5 + t * 1e-4) for t in range(7)]  # 0.0 .. 0.6 s
        >>> base_settled(still, window_s=0.5, tolerance_m=0.002, tolerance_rad=0.002)
        True
        >>> creep = [(t / 10, 1.0, 2.0, 0.5 + t * 1e-3) for t in range(7)]
        >>> base_settled(creep, window_s=0.5, tolerance_m=0.002, tolerance_rad=0.002)
        False
        >>> base_settled(still[3:], window_s=0.5, tolerance_m=0.002, tolerance_rad=0.002)
        False
        >>> gap = [(0.0, 0.0, 0.0, 0.0), (0.6, 0.1, 0.0, 0.0)]  # read failures in between
        >>> base_settled(gap, window_s=0.5, tolerance_m=0.002, tolerance_rad=0.002)
        False
    """
    if not samples:
        return False
    t_end, x_end, y_end, yaw_end = samples[-1]
    # The window must be observed throughout: the samples reaching back to its start (one
    # at or before it) with no gap longer than ``max_gap_s`` between them. A read-failure
    # gap would otherwise let the newest sample pass by comparing it with itself.
    covering = [smp for smp in samples if smp[0] >= t_end - window_s - max_gap_s]
    if len(covering) < _MIN_SETTLE_SAMPLES or covering[0][0] > t_end - window_s:
        return False
    if any(b[0] - a[0] > max_gap_s for a, b in itertools.pairwise(covering)):
        return False
    for _t, x, y, yaw in covering:
        if math.hypot(x - x_end, y - y_end) > tolerance_m:
            return False
        if abs(math.remainder(yaw - yaw_end, 2.0 * math.pi)) > tolerance_rad:
            return False
    return True


def _grasps(manifest: RSkillManifest | None) -> bool:
    """Whether a skill may grasp: a learned policy, or ``actuators_required`` naming a gripper.

    Only such a goal must name the object it grasps under object tracking: a wrapped motion
    (MoveIt look-at, joints, end-effector pose) actuates the arm and grasps nothing. A ``vla``
    counts whatever it declares: a joint-position policy drives its gripper as a joint (ACT
    on ALOHA). A manifest that cannot be read here (an opaque resolver) is taken to grasp:
    refused rather than run untracked.

    Example:
        >>> from openral_rskill.loader import parse_rskill_manifest
        >>> _grasps(parse_rskill_manifest(Path("rskills/pi05-metal-pick-place/rskill.yaml")))
        True
        >>> _grasps(parse_rskill_manifest(Path("rskills/rskill-moveit/rskill.yaml")))
        False
    """
    if manifest is None:
        return True
    return manifest.kind == "vla" or any(
        a.kind in _GRASP_MODES for a in manifest.actuators_required
    )


_GRASP_MODES = frozenset(
    {ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION, ControlMode.DEX_HAND_JOINT}
)


def _cuda_allocated_mb() -> float | None:
    """Currently-allocated CUDA memory in MiB, or ``None`` off-GPU.

    Thin wrapper over the shared ``openral_rskill._diagnostics.gpu_allocated_mb``
    probe (memory_allocated, never memory_reserved — "did the weights
    actually go away"), in ``no_import`` mode: this path must never import
    torch just to answer, and a host without it simply gets ``None``. One
    probe means eviction logs and phase-timer heartbeats can never disagree
    about how much VRAM a swap freed.
    """
    from openral_rskill._diagnostics import gpu_allocated_mb

    return gpu_allocated_mb(no_import=True)


def _release_after_load_oom(exc: BaseException) -> None:
    """Give back the VRAM a policy that OOMed mid-load had already taken.

    Nothing holds the half-built policy but the traceback's frames, and the
    caching allocator keeps the blocks reserved even once they are free, so
    other processes on the card (the detector, the simulator) cannot use
    them. Drop the frames, collect, flush. Best-effort; never imports torch.
    """
    exc.__traceback__ = None
    for chained in (exc.__cause__, exc.__context__):
        if chained is not None:
            chained.__traceback__ = None
    torch = sys.modules.get("torch")
    with contextlib.suppress(Exception):
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


# Type for an opaque injected skill resolver. Takes the goal's rskill_id /
# revision / prompt / prompt_metadata_json and returns a *configured +
# activated* rSkill ready to receive `step` calls; the runner can only gate
# what it built. Production uses a `ManifestSkillResolver`
# (`TwoPhaseSkillResolver`), gated before anything loads; test harnesses
# pass plain callables.
SkillResolver = Callable[..., "rSkillBase"]

# 100 ms cancel drain (F1 design).
_CANCEL_DRAIN_S = 0.1

# Bound on ExecuteRskill.Result.outcome_summary (a skill's ROSRskillGoalSatisfied
# text, e.g. a wrapped result-only action's status + result + goal line).
_OUTCOME_SUMMARY_MAX_CHARS = 480

# Runaway guard for the MoveIt approach replay; real MoveGroup
# trajectories are far smaller (hundreds of points).
_MAX_APPROACH_WAYPOINTS = 100_000

# CLAUDE.md §3 — global fallback for a single execute_rskill goal's execution
# budget (graph-clock seconds under ``use_sim_time``, else wall seconds; see
# ``ExecutionBudget``) when the dispatch leaves ``deadline_s=0`` (the LLM's "use the manifest
# default" sentinel) AND the skill manifest declares no ``latency_budget.
# max_execution_s``. A VLA policy never self-terminates, so without a bound the
# goal runs forever and the reasoner can never re-evaluate the attempt.
_DEFAULT_EXECUTION_DEADLINE_S = 45.0


def _resolved_deadline_s(deadline_s: float, *manifests: object) -> tuple[float, bool]:
    """A goal's execution budget and whether a manifest supplied it.

    The first of ``manifests`` with a ``latency_budget.max_execution_s`` is the skill author's
    ceiling: ``deadline_s > 0`` (the goal's own) is capped to it, and ``<= 0`` (the "use the
    manifest default" sentinel) resolves to it, else to ``_DEFAULT_EXECUTION_DEADLINE_S``. A
    goal may ask for less time than the manifest allows, never more.

    Example:
        >>> _resolved_deadline_s(12.0), _resolved_deadline_s(0.0, None)
        ((12.0, False), (45.0, False))
    """
    budget = next(
        (
            float(b)
            for m in manifests
            if (b := getattr(getattr(m, "latency_budget", None), "max_execution_s", None))
        ),
        None,
    )
    if deadline_s > 0.0:
        if budget is not None and deadline_s > budget:
            return budget, True
        return deadline_s, False
    if budget is not None:
        return budget, True
    return _DEFAULT_EXECUTION_DEADLINE_S, False


def merge_grasp_declarations(
    goal: GraspDeclaration,
    scene: GraspDeclaration | None,
    *,
    budget_s: float,
) -> tuple[GraspDeclaration, dict[str, str]]:
    """The grasp declaration a goal arms: the goal's, completed from the scene's.

    The reasoner names the object (``target_id``, ``object_id``, ``target_queries``, and a
    ``search_box`` only when it seeded one from a live detection or memory); the deploy scene
    declares where the work happens (``search_box``, ``workspace_box``) and with which hand
    (``contact_links``). Scene fields fill only what the goal leaves unset, and only when the
    goal names the scene's hand: a goal naming another hand keeps its own links and takes
    nothing from the scene (the exemption never widens to a hand the goal did not name). A
    scene that names its own object (TARGET ``target_queries``) lends its boxes only to a goal
    naming that label: a box declared for another object would widen the workspace contact
    for this one and scope its search to where it is not. The goal's ``target_id`` is kept:
    the armed declaration is the one source of the ``"<target_id>@<stamp_ns>"`` key the
    tracker's queries, its tracks and the kernel share. (A goal always names a hand:
    ``GraspDeclaration`` refuses an active one without ``contact_links``.)

    ``timeout_s`` is the largest of the goal's, the scene's (when merged) and ``budget_s`` +
    ``GraspDeclaration.TIMEOUT_MARGIN_S``, capped at ``GraspDeclaration.MAX_TIMEOUT_S``: a
    goal-built declaration (the reasoner's 10 s minimum at ``patience_s=0``) must not expire
    before the goal's own budget; past the cap the runner still ends the goal before the
    declaration lapses (``declaration_expiry_miss``).

    When the scene's merged ``search_box`` is not sim ground truth (``evidence_ref``
    ``sim:``), it also seeds the TARGET queries that carry no seed (``deploy sim``'s rule
    for standing queries).

    Args:
        goal: The goal's own declaration.
        scene: The deploy scene's (``grasp_declaration_json``), or ``None``.
        budget_s: The goal's resolved execution budget (``_resolved_deadline_s``).

    Returns:
        The declaration and, per field that was decided, ``"goal"`` / ``"scene"`` /
        ``"budget"`` (the source logged by the runner), with ``"hand"`` = ``"same"`` /
        ``"different"`` when a scene was given, and ``"boxes"`` = ``"other_object"`` when
        the scene's boxes were withheld because it names another object.

    Example:
        >>> from openral_core import GraspDeclaration, ObjectQuery
        >>> goal = GraspDeclaration(
        ...     target_id="obj:box",
        ...     contact_links=("left",),
        ...     timeout_s=10.0,
        ...     stamp_ns=0,
        ...     target_queries=(ObjectQuery(label="box", count="one", role="target"),),
        ... )
        >>> scene = GraspDeclaration(
        ...     target_id="cell:stock_object", contact_links=("left",), timeout_s=70.0, stamp_ns=0
        ... )
        >>> d, src = merge_grasp_declarations(goal, scene, budget_s=0.4)
        >>> d.target_id, d.timeout_s, src["timeout_s"], src["hand"]
        ('obj:box', 70.0, 'scene', 'same')
    """
    from openral_core import GraspDeclaration as _Grasp
    from openral_core import ObjectRole

    ceiling = _Grasp.MAX_TIMEOUT_S
    floor = budget_s + _Grasp.TIMEOUT_MARGIN_S
    sources: dict[str, str] = {"target_id": "goal", "target_queries": "goal"}
    timeouts = [("goal", goal.timeout_s), ("budget", floor)]
    update: dict[str, Any] = {}
    if scene is not None:
        same = set(goal.contact_links) == set(scene.contact_links)
        sources["hand"] = "same" if same else "different"
        sources["contact_links"] = "goal"
        if same:
            timeouts.append(("scene", scene.timeout_s))
        scene_labels = _target_labels(scene)
        if scene_labels and not scene_labels & _target_labels(goal):
            sources["boxes"] = "other_object"
        elif same:
            for name in ("search_box", "workspace_box"):
                if getattr(goal, name) is None and getattr(scene, name) is not None:
                    update[name] = getattr(scene, name)
                    sources[name] = "scene"
                elif getattr(goal, name) is not None:
                    sources[name] = "goal"
    source, timeout = max(timeouts, key=lambda t: t[1])
    update["timeout_s"] = min(timeout, ceiling)
    sources["timeout_s"] = source if timeout <= ceiling else f"{source}_capped"
    box = update.get("search_box")
    if box is not None and not (box.evidence_ref or "").startswith("sim:"):
        update["target_queries"] = tuple(
            q.model_copy(update={"seed": box})
            if q.role is ObjectRole.TARGET and q.seed is None
            else q
            for q in goal.target_queries
        )
        sources["target_queries"] = "goal+scene_seed"
    return goal.model_copy(update=update), sources


def _target_labels(declaration: GraspDeclaration) -> set[str]:
    """The case-folded labels of ``declaration``'s TARGET queries."""
    from openral_core import ObjectRole

    return {
        q.label.strip().casefold()
        for q in declaration.target_queries
        if q.role is ObjectRole.TARGET
    }


def place_zones_for_prompt(
    prompt: str, zones: Sequence[PlaceZone], *, base_frame: str
) -> list[PlaceZone]:
    """The declared zones a goal's prompt names: one zone, one slot's stations, or ``[]``.

    The prompt is read as ``place_zone_for_prompt`` reads it (lower-cased, every
    non-alphanumeric run as ``_``, names and aliases matched as whole words). In order:

    * Zone names win over aliases: a prompt naming one zone (``s1_lower_slot_1``) gets that
      zone, though its alias (``lower_slot_1``) also names the slot at every other station;
      naming several zones is ambiguous (``[]``).
    * Else the zones an alias names must be one slot: every match named by the same
      aliases. A prompt naming two slots (``upper slot 2`` and ``lower slot 1``) is
      ambiguous (``[]``), never both.
    * Several zones of that slot are a station candidate set only when every one is in a
      fixed frame (not ``base_frame``, which must be known): a base-frame zone is one place
      already, so several of them are ambiguous (``[]``).

    Example:
        >>> from openral_core import PlaceRegion, PlaceZone, Pose6D
        >>> def zone(name, aliases):
        ...     pose = Pose6D(xyz=(1.0, 0.0, 0.5), quat_xyzw=(0, 0, 0, 1), frame_id="map")
        ...     box = PlaceRegion(frame_id="map", pose=pose, half_extents=(0.1, 0.1, 0.1))
        ...     return PlaceZone(name=name, aliases=aliases, region=box)
        >>> zs = [zone(f"s{k}_{slot}", (slot,)) for k in (1, 2) for slot in ("lower_1", "upper_2")]
        >>> [z.name for z in place_zones_for_prompt("into lower 1", zs, base_frame="base")]
        ['s1_lower_1', 's2_lower_1']
        >>> [z.name for z in place_zones_for_prompt("into s2 lower 1", zs, base_frame="base")]
        ['s2_lower_1']
        >>> place_zones_for_prompt("lower 1 then upper 2", zs, base_frame="base")
        []
    """
    text = "_" + re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_") + "_"
    by_name = [z for z in zones if f"_{z.name}_" in text]
    if by_name:
        return by_name if len(by_name) == 1 else []
    slots = {z.name: frozenset(a for a in z.aliases if f"_{a}_" in text) for z in zones}
    matches = [z for z in zones if slots[z.name]]
    if len({slots[z.name] for z in matches}) != 1:
        return []
    if len(matches) > 1 and (
        not base_frame or any(z.region.frame_id == base_frame for z in matches)
    ):
        return []
    return matches


def workspace_with_place_zone(
    declaration: GraspDeclaration, zone: PlaceRegion, *, pad_m: float
) -> GraspDeclaration:
    """``declaration`` with its ``workspace_box`` grown over the slot the prompt names.

    The scene declares the workspace once; the goal's destination changes with the prompt.
    The box becomes the hull of itself and ``zone`` padded sideways (x, y) by ``pad_m``, the
    hand's half-width: a hand whose jaws are in the slot overlaps the slot's edges by that
    much (openral-pro#109: a 10 cm wrist in a 12 cm slot, refused 1-16 mm outside the box).
    Unchanged when there is no ``workspace_box``, the frames differ or either box is rotated.

    Raises:
        ValueError: The grown box exceeds the workspace caps (``GraspDeclaration``).

    Example:
        >>> from openral_core import GraspDeclaration, PlaceRegion, Pose6D
        >>> def box(y, half):
        ...     pose = Pose6D(xyz=(0.0, y, 0.0), quat_xyzw=(0, 0, 0, 1), frame_id="base")
        ...     return PlaceRegion(frame_id="base", pose=pose, half_extents=(0.1, half, 0.1))
        >>> d = GraspDeclaration(
        ...     target_id="box",
        ...     contact_links=("jaw",),
        ...     timeout_s=10.0,
        ...     stamp_ns=0,
        ...     workspace_box=box(0, 0.1),
        ... )
        >>> grown = workspace_with_place_zone(d, box(0.3, 0.05), pad_m=0.05).workspace_box
        >>> [round(v, 3) for v in (grown.pose.xyz[1], grown.half_extents[1])]
        [0.15, 0.25]
    """
    box = declaration.workspace_box
    identity = (0.0, 0.0, 0.0, 1.0)
    if (
        box is None
        or box.frame_id != zone.frame_id
        or tuple(box.pose.quat_xyzw) != identity
        or tuple(zone.pose.quat_xyzw) != identity
    ):
        return declaration
    pad = (pad_m, pad_m, 0.0)
    lo = [
        min(c - h, zc - zh - p)
        for c, h, zc, zh, p in zip(
            box.pose.xyz, box.half_extents, zone.pose.xyz, zone.half_extents, pad, strict=True
        )
    ]
    hi = [
        max(c + h, zc + zh + p)
        for c, h, zc, zh, p in zip(
            box.pose.xyz, box.half_extents, zone.pose.xyz, zone.half_extents, pad, strict=True
        )
    ]
    grown = box.model_copy(
        update={
            "pose": box.pose.model_copy(
                update={"xyz": tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True))}
            ),
            "half_extents": tuple((b - a) / 2 for a, b in zip(lo, hi, strict=True)),
            "evidence_ref": f"{box.evidence_ref} + {zone.evidence_ref}",
        }
    )
    # Re-validated: model_copy alone would skip the workspace caps.
    return type(declaration).model_validate(
        declaration.model_copy(update={"workspace_box": grown}).model_dump()
    )


# MoveItErrorCodes.START_STATE_IN_COLLISION (-10) in a wrapped MoveGroup failure
# (`ROSActionRskill`: `error_code.val=-10` in an aborted result, `error_code=-10` in an empty
# trajectory): the one planning failure `_plan_arms_home` answers by waiving hand clearance.
# MoveIt 2.12 (Jazzy) never reports it for a plan-only goal: move_group's plan-only path
# rewrites any failed pipeline as FAILURE (99999). For that abort alone (`_PLAN_FAILURE`;
# never a timeout, a missing server or an unconfirmed cancel) `_plan_arms_home` asks
# move_group (`/check_state_validity`) whether the start collides, and only by the hand
# against a scene carrier.
_START_IN_COLLISION = re.compile(r"error_code(?:\.val)?=-10\b")
_PLAN_FAILURE = re.compile(r"STATUS_ABORTED result\{error_code(?:\.val)?=99999\b")

# Bounds the `/check_state_validity` round trip after a refused home plan; no answer = no waiver.
_STATE_VALIDITY_TIMEOUT_S = 2.0

# The tick rate of a robot whose manifest declares no action_spec.control_freq_hz
# (sim-only manifests today). Logged and recorded on the goal span as
# control.rate_source=fallback wherever it is used; a real HAL refuses such a
# manifest. Declaring the field is the fix, not tuning this.
_FALLBACK_CONTROL_RATE_HZ = 30.0

# ADR-0096 — the latched safety-state topic both the C++ kernel and
# SafetyPassthroughNode publish on.
_SAFETY_STATUS_TOPIC = "/openral/safety_status"
_SAFETY_FAILURE_TOPIC = "/openral/failure/safety"
# How long a failed goal's Result waits for the /openral/failure/safety report that
# explains its safety stop. The kernel publishes that report just before the latch, but
# on another topic: the latch (or /openral/estop) can wake the goal first, and a result
# built then lost its CollisionEvidence (1 stop in 15 on an idle host). Only a stop
# whose report has not arrived waits; the robot is already stopped, only the result
# is delayed.
_SAFETY_EVIDENCE_WAIT_S = 1.0

# How old a ``SafetyStatus`` may be before this node stops believing it says
# anything about *now*. Publishers re-stamp at 1 Hz, so three missed
# heartbeats is the window (hazard-log HZ-0096-1 mitigation 2). The rule fails
# toward "assume unsafe": a stale status is reported as an abort reason, never
# silently downgraded to "clear". It can only ever ADD an abort — the
# ``/openral/estop`` latch below is unchanged and still stands on its own — and
# it only arms once a status has actually been seen, so a graph with no
# SafetyStatus publisher at all behaves exactly as it did before ADR-0096.
_SAFETY_STATUS_LIVENESS_S = 3.0
# How much later than the clock's last step the refusals behind a stall may begin: the simulated
# HAL's idle hold moves the clock again 2 s after the last accepted
# slot (``SimSensorBridge.idle_hold_s``).
_REFUSED_STALL_SLACK_S = 2.0
# How long after the first status the second one of a live kernel has come: its 1 s period plus
# half of one.
_SAFETY_STATUS_SECOND_S = 1.5


def _drop_exception_type(
    code: int, status_cls: Any
) -> type[Exception] | None:  # reason: ROS message class is untyped
    """The exception a timed-out apply-wait raises for a kernel drop ``code``.

    A drop because a kernel input was too old or never arrived (``DROP_VOXEL_UNAVAILABLE``,
    ``DROP_ATTACHED_UNAVAILABLE``, ``DROP_STATE_UNAVAILABLE``) is stale perception: the
    same skill can succeed once the input is fresh again. ``DROP_PAYLOAD_WORLD`` is
    ``None``: a carried payload's world contact refuses that tick only, and the goal goes on
    (the policy backs the payload off). Anything else (an overflow, an unconfigured
    envelope) stays a runtime error.

    Example:
        >>> class _S:
        ...     DROP_VOXEL_UNAVAILABLE = 102
        ...     DROP_VOXEL_OVERFLOW = 105
        >>> _drop_exception_type(102, _S).__name__
        'ROSPerceptionStale'
        >>> _drop_exception_type(105, _S).__name__
        'ROSRuntimeError'
        >>> _S.DROP_PAYLOAD_WORLD = 111
        >>> _drop_exception_type(111, _S) is None
        True
    """
    from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError

    stale = {
        int(getattr(status_cls, name, -1))
        for name in (
            "DROP_VOXEL_UNAVAILABLE",
            "DROP_ATTACHED_UNAVAILABLE",
            "DROP_STATE_UNAVAILABLE",
        )
    }
    if code == int(getattr(status_cls, "DROP_PAYLOAD_WORLD", -1)):
        return None
    return ROSPerceptionStale if code in stale else ROSRuntimeError


def _shutdown_skill(skill: Any, logger: Any, *, why: str) -> None:
    """Shut a skill down and log how much GPU memory that freed.

    The one teardown for a skill the runner lets go of: the resident skill on
    eviction (``why="evicted"``) and a built skill a dispatch gate refused
    (``why="refused"``, never made resident, so nothing else would free it).
    Best-effort: a handle with no callable ``shutdown`` is logged and skipped,
    and a teardown that raises is logged, never allowed to block the next goal
    or mask the gate's typed error.

    The freed-memory line is the one signal for an adapter whose ``shutdown()``
    flushes without dropping its model reference: ``torch.cuda.empty_cache()``
    returns only already-free blocks, so it reports success while the card
    stays full, and the next skill OOMs on an 8 GB machine even though each
    fits alone.
    """
    shutdown = getattr(skill, "shutdown", None)
    if not callable(shutdown):
        logger.warning(f"rskill_runner.shutdown_skipped: {type(skill).__name__} has no shutdown()")
        return
    before_mb = _cuda_allocated_mb()
    try:
        shutdown()
    except Exception as exc:  # reason: teardown must never block the next goal
        logger.warning(f"rskill_runner.shutdown_failed ({why}): {exc!s}")
    after_mb = _cuda_allocated_mb()
    if before_mb is not None and after_mb is not None:
        log.info(
            f"rskill_runner.{why}",
            freed_mb=round(before_mb - after_mb, 1),
            resident_mb_before=round(before_mb, 1),
            resident_mb_after=round(after_mb, 1),
        )


def ungrounded_target_queries(queries: Any, tracked: Any, key: str) -> list[str]:
    """Labels of ``queries`` the tracker has not grounded for declaration ``key`` (#418).

    A query is grounded when ``tracked`` (a ``TrackedObjectSet``, or ``None`` before the
    first set) holds at least ``min_instances`` tracks of its label and role, keyed
    ``key`` (the kernel's ``declaration_key``), CONFIRMED / OCCLUDED / BOUND — the
    tracker's own ``RESOLVED`` rule.

    Example:
        >>> from openral_core import ObjectQuery
        >>> ungrounded_target_queries(
        ...     [ObjectQuery(label="orange", count="one", role="target")], None, "obj:orange@1"
        ... )
        ['orange']
    """
    from openral_core import TrackStatus

    counted = {TrackStatus.CONFIRMED, TrackStatus.OCCLUDED, TrackStatus.BOUND}
    objects = tracked.objects if tracked is not None else ()
    return [
        q.label
        for q in queries
        if sum(
            o.label == q.label
            and o.role is q.role
            and o.declaration_key == key
            and o.status in counted
            for o in objects
        )
        < q.min_instances
    ]


_RESULT_ONLY_GOAL_TOPIC = "/openral/result_only_goal"
"""Runner -> deadman watchdog: a goal that publishes no chunks (``ResultOnlyGoal``)."""

_RESULT_ONLY_REPEAT_S = 0.5
"""How often a result-only goal's announcement is repeated while the runner waits for the wrapped
goal. The deadman stops the robot when the repeats end (its ``RESULT_ONLY_SILENCE_S``)."""

_GOAL_WATCHED_TOPIC = "/openral/result_only_goal_watched"
"""Deadman watchdog -> runner: it is active and has that announcement (``GoalInfo``)."""

_DEADMAN_HEARS_S = 2.0
"""How long a result-only goal waits for the deadman to answer its announcement."""

_DEADMAN_ASKED_AGAIN_S = 0.2
"""How often the announcement goes out again meanwhile: either topic may still be connecting."""

_DEADMAN_STOPS_S = 1.0
"""How long the runner waits to see an unconfirmed cancel stop the robot, before it says so."""


def _failure_kind_for_exception(exc: BaseException) -> int:
    """Map a caught exception onto an ``ExecuteRskill.Result.failure_kind``.

    The uint8 constants mirror the CLAUDE.md §5 exception hierarchy one-for-one, so the
    reasoner's replanning ladder classifies on a typed field instead of substring-matching
    ``failure_reason`` prose. Most-specific-first, since the §5 tree is nested
    (``ROSEStopRequested`` is a ``ROSSafetyViolation``, ``ROSGPUMemoryError`` is a
    ``ROSRuntimeError``, ``ROSObjectNotInMemory`` is a ``ROSPerceptionStale``).

    A ``ROSError`` with no dedicated kind degrades to ``FAILURE_RUNTIME_ERROR`` (typed but
    unclassified); a non-``ROSError`` degrades to ``FAILURE_UNKNOWN`` (escaped the OpenRAL
    exception surface entirely) — kept distinct so a consumer can tell the two apart.

    Note:
        ``ROSSafetyViolation`` other than ``ROSEStopRequested`` never reaches a Result —
        ``_execute_locked`` re-raises it to the safety supervisor (CLAUDE.md §1.1) — so it has
        no kind of its own by design.
    """
    from openral_core.exceptions import (
        ROSCapabilityMismatch,
        ROSConfigError,
        ROSDeadlineMissed,
        ROSError,
        ROSEStopRequested,
        ROSPerceptionStale,
        ROSPlanningError,
        ROSRuntimeError,
    )
    from openral_msgs.action import ExecuteRskill

    result_cls = ExecuteRskill.Result
    # Ordered, most-specific-first. ``ROSError`` last: a typed failure with no
    # dedicated kind is still a runtime failure, while a non-``ROSError``
    # falls off the end into FAILURE_UNKNOWN.
    table: tuple[tuple[type[BaseException], int], ...] = (
        (ROSEStopRequested, result_cls.FAILURE_SAFETY_ESTOP),
        (ROSCapabilityMismatch, result_cls.FAILURE_CAPABILITY_MISMATCH),
        (ROSConfigError, result_cls.FAILURE_CONFIG_ERROR),
        (ROSPerceptionStale, result_cls.FAILURE_PERCEPTION_STALE),
        (ROSPlanningError, result_cls.FAILURE_PLANNING_ERROR),
        (ROSDeadlineMissed, result_cls.FAILURE_DEADLINE_MISSED),
        (ROSRuntimeError, result_cls.FAILURE_RUNTIME_ERROR),
        (ROSError, result_cls.FAILURE_RUNTIME_ERROR),
    )
    for exc_type, kind in table:
        if isinstance(exc, exc_type):
            return int(kind)
    return int(result_cls.FAILURE_UNKNOWN)


try:
    import rclpy
    from openral_observability import log_lifecycle_errors
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.action.server import ServerGoalHandle
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.exceptions import InvalidHandle
    from rclpy.executors import ExternalShutdownException
    from rclpy.lifecycle import LifecycleNode, LifecycleState, TransitionCallbackReturn

    _ROS2_AVAILABLE = True
except ImportError:
    _ROS2_AVAILABLE = False


if _ROS2_AVAILABLE:

    class RskillRunnerNode(LifecycleNode):  # type: ignore[misc]  # reason: rclpy untyped
        """F1 — lifecycle node + ExecuteRskill action server.

        Args:
            node_name: ROS 2 node name (default ``"openral_rskill_runner"``).
            robot_description: The ``RobotDescription`` for the robot this runner
                targets. Must already be loaded by the caller — the runner does not consult
                the registry.
            aggregator: The single shared ``WorldStateAggregator`` constructed by
                ``compose_so100_runtime``. The runner calls ``.snapshot()`` against it
                in-process; never subscribes to ``/world_state`` over ROS.
            skill_resolver: Resolves the goal's ``rskill_id`` / ``revision`` into a
                configured + active ``rSkillBase``. Defaults to
                ``make_default_skill_resolver(self)`` (a ``ManifestSkillResolver``,
                gated before anything loads); tests inject a plain callable,
                gated after it has built the skill.
        """

        def __init__(  # noqa: PLR0915  # reason: linear parameter declarations + per-goal state
            self,
            *,
            node_name: str = "openral_skill_runner",
            robot_description: RobotDescription | None = None,
            aggregator: WorldStateAggregator | None = None,
            skill_resolver: SkillResolver | None = None,
        ) -> None:
            """Store references; opens no ROS resources until ``on_configure``."""
            super().__init__(node_name)
            from openral_observability import (
                install_parameter_guard,
                refuse_unavailable_transitions,
            )

            # A change_state the current state lacks (a repeated deactivate) is refused,
            # not raised out of the executor (rclpy kills the node on an unknown id).
            refuse_unavailable_transitions(self)
            # Fixed from the first configure on: each configure reads the gates again
            # (hal_mode, base_motion_refusal), and goals read their limits live.
            self._parameters_fixed = False
            install_parameter_guard(self, lambda: self._parameters_fixed)
            # 0 = the manifest's `action_spec.control_freq_hz` (issue #303: the
            # HAL derives every trajectory deadline from that field, so the
            # runner must tick at the same value), else 30 Hz.
            self.declare_parameter("rate_hz", 0.0)
            self.declare_parameter("action_applied_timeout_s", 5.0)
            # Wall-clock backstops on a graph-clock execution budget (``use_sim_time``):
            # the goal still ends when /clock stops or crawls. Read by
            # ``node_execution_budget`` for this node's goals AND every wrapped skill's
            # result wait; validated (finite, > 0) at on_configure.
            self.declare_parameter(PARAM_WALL_CAP_FACTOR, DEFAULT_WALL_CAP_FACTOR)
            self.declare_parameter(PARAM_CLOCK_STALL_S, DEFAULT_CLOCK_STALL_S)
            # The gripper encoding the simulated scene's environment consumes
            # (SCENES meta, forwarded by `openral deploy sim`); empty = the
            # robot end effectors' own command_convention.
            self.declare_parameter("gripper_convention", "")
            # No default: the launch declares it with its rationale, and configure
            # refuses an unset value rather than guessing a staleness window.
            self.declare_parameter("joint_state_staleness_limit_s", 0.0)
            # "real" (also when a launch leaves it unset) refuses every goal without a live
            # safety kernel (`_require_kernel`); only "sim" runs without one. Read once, at
            # configure, so setting it later cannot lift the refusal.
            self.declare_parameter("hal_mode", "real")
            # Whether this graph has a deadman watchdog: a result-only goal (Nav2) then starts
            # only once it watches the goal (`_require_deadman`). Read likewise.
            self.declare_parameter("needs_deadman", False)
            # The graph has a safety kernel, so a simulation needs a live one too. `deploy_e2e`
            # sets it; a simulation composed by hand (`compose.py`) may have none.
            self.declare_parameter("graph_has_kernel", False)
            # Speed (rad/s) and arrival tolerance (rad) of the kernel-checked move from
            # the live pose to an rSkill's starting_pose, for NON-prismatic joints only.
            # 0 = the manifest's safety.starting_pose_max_joint_speed_rad_s /
            # starting_pose_tolerance_rad. Prismatic joints always use the manifest's
            # _m_s / _m values, and every joint is capped at its velocity_limit
            # (see starting_pose_joint_bounds). The tolerance param widens the arrival check
            # only: the ramp is skipped only within the manifest's tolerance (the launch sets
            # it for an Isaac twin whose position-only gains sag the arm,
            # `_runner_starting_pose_tolerance`).
            self.declare_parameter("starting_pose_max_delta_per_s", 0.0)
            self.declare_parameter("starting_pose_tolerance", 0.0)
            self.declare_parameter("estop_topic", "/openral/estop")
            # ``sensor_msgs/JointState`` topic ``ROSPublishingHAL`` caches for its
            # ``get_joint_state``. ``""`` = ``/joint_states``. On a ros2_control arm
            # that is the broadcaster's full-rate stream (750 Hz on the OpenArm);
            # every message woke this node's Python executor and held half of the
            # process's GIL on an AGX Orin — the in-process inference thread got
            # <2 %. The deploy launch sets it (``openral_hal.hal_joint_states_topic``:
            # scene override, else a real ros2_control HAL's rate-limited
            # ``~/joint_states``), the same topic world_state ingests.
            self.declare_parameter("joint_states_topic", "")
            # The robot's real HAL cannot hold a joint a row leaves unnamed: complete a
            # partial row (a MoveIt plan, the move home, a gripper-only ramp) with the
            # joints' last command before the kernel checks it (``HeldJoints``). The deploy
            # launch sets it (``openral_hal.resolver.hal_needs_whole_joint_rows``).
            self.declare_parameter("hold_unnamed_joints", False)
            # MoveIt approach to the manifest ``starting_pose``. When
            # set, the runner dispatches this rSkill (the unified rskill-moveit
            # MoveGroup skill) retargeted at the next skill's starting_pose,
            # preferred over the checked joint ramp. ``openral deploy sim`` /
            # ``deploy run`` may set it to ``OpenRAL/rskill-moveit-multi-motion`` (a manifest
            # name: the runner resolves ids by name, never as a path).
            self.declare_parameter("approach_skill_id", "")
            # Preload: resolve + load one rSkill right after on_activate, in a
            # worker thread, so the first goal finds it GPU-resident. The
            # deadman watchdog opens its first-chunk window the moment a goal
            # is ACCEPTED, so a multi-minute cold load of a large policy inside
            # a goal is E-stopped, correctly. Loading before any goal exists is
            # the only path that keeps the watchdog as strict as it is. The
            # revision must be exactly what later goals send: the policy is
            # resident per (id, revision). The prompt is only the warm-up
            # prompt; each goal's own prompt is passed per step. Set from
            # ``DeployRuntime.preload_*`` via the deploy launch.
            self.declare_parameter("preload_rskill_id", "")
            # DeployRuntime.release_rskill_after_goal: evict the resident skill when each
            # goal ends, so robots sharing a GPU do not hold idle policies (openral-pro#99).
            self.declare_parameter("release_rskill_after_goal", False)
            self.declare_parameter("preload_rskill_revision", "")
            self.declare_parameter("preload_prompt", "")
            self.declare_parameter("approach_skill_revision", "main")
            # ADR-0097 place-phase declaration for DIRECT dispatch — the
            # deploy scene's own `place_declaration`, serialised, injected by
            # `openral deploy sim` / `deploy run`. A reasoner puts the same
            # declaration on the ExecuteRskill goal instead, and the goal wins;
            # this exists because a direct dispatch has no reasoner in the loop
            # and the scene is the only place the place target is known.
            # Empty = no declaration, i.e. no place witness can ever arm.
            self.declare_parameter("place_declaration_json", "")
            # Grasp-phase declaration for DIRECT dispatch (real pick-and-place
            # design §2.1) — the scene's `grasp_declaration`, serialised, same
            # precedence as the place one (the goal's own wins). Empty = none.
            self.declare_parameter("grasp_declaration_json", "")
            # Issue #635 — the scene's `success_conditions` ({prompt: SuccessCondition}),
            # serialised. A goal is judged by its own condition, else by the one its
            # prompt names here. Empty = none declared.
            self.declare_parameter("success_conditions_json", "")
            # Approach-armed grasp target (real pick-and-place design §2.2): with
            # no declaration from the goal or the scene, arm a goal-scope one —
            # no target, no search box, every gripper hand's contact links — so
            # the HAL's grasp-target leg can measure whatever ONE hand approaches
            # (the policy picks the object). On its own it exempts nothing: the
            # kernel needs a producer-measured region. Default off; the deploy
            # launch turns it on with the HAL's
            # `vision_attachment_grasp_target_approach_m`.
            self.declare_parameter("grasp_approach_enabled", False)
            # The place mirror (real pick-and-place design §2.3): with no place
            # declaration from the goal or the scene, arm a goal-scope one —
            # `target_id="surface"`, no object, no search box — so the HAL's
            # place-target leg may attach the surface it measures under the
            # carried payload. The leg never declares on its own: no goal, no
            # place allowance. Default off; the deploy launch turns it on with
            # the HAL's `vision_attachment_place_target_enabled`.
            self.declare_parameter("place_approach_enabled", False)
            # The station's declared place zones (DeployScene.place_zones, a JSON list of
            # core.PlaceZone). With `place_approach_enabled` and `object_tracking: tracking`, a
            # goal whose prompt names exactly one (`place_zone_for_prompt`) gets
            # `target_id="zone:<name>"` instead of "surface"; the object tracker publishes that
            # zone's box as the place region. `on` names no zone: it uses the tracked
            # destination.
            # A prompt naming none keeps "surface" (no zone armed). Empty = no zones.
            self.declare_parameter("place_zones_json", "")
            # Why this deploy refuses a wrapped server that drives the base itself
            # (openral_hal.mobile_base_bridge.base_motion_refusal); "" = it may run. Read at
            # configure; never set, it refuses on a real robot.
            self.declare_parameter("base_motion_refusal", BASE_MOTION_NOT_STATED)
            # Issue #418: the deploy's DeployRuntime.object_tracking (off | tracking |
            # on). Not "off": the declarations armed per goal also carry the standing
            # `object_queries_json` (a JSON list of core.ObjectQuery — TARGET/CONTEXT ones
            # become GraspDeclaration.target_queries, the DESTINATION one
            # PlaceDeclaration.destination_query) for the Layer-2 object tracker. A goal's
            # own queries win. "off" leaves both declarations exactly as before.
            self.declare_parameter("object_tracking", "off")
            self.declare_parameter("object_queries_json", "")
            # Issue #418 design step 1.4: with tracking on, a goal whose armed grasp
            # declaration carries TARGET queries waits up to `grounding_wait_s` (graph
            # clock: sim time in sim) for each to ground on /openral/tracked_objects;
            # `grounding_required` refuses it (ROSPerceptionStale) when one does not.
            # No default on the tracking path: tracking on with 0 refuses configure.
            self.declare_parameter("grounding_wait_s", 0.0)
            self.declare_parameter("grounding_required", False)
            # ... and at most this much WALL time: a slow sim stretched 15 s of graph time to
            # 115 s of wall, past the deadman's 120 s first-chunk deadline (Spark restock
            # R290, 2026-10-23). Half that deadline by default.
            self.declare_parameter("grounding_wait_wall_s", 60.0)
            # Issue #866: how long a goal's first motion waits for its declared workspace
            # to come back confirmed (`_await_workspace_armed`); wall seconds.
            self.declare_parameter("workspace_armed_wait_s", 2.0)
            # How long a graded, released placement waits for the policy to back its hands
            # out of the placement box before the goal ends anyway (graph clock).
            self.declare_parameter("retreat_wait_s", 15.0)
            # CONTEXT queries (neighbours) hold the wait at most this long (graph clock),
            # capped by `grounding_wait_s`; the tracker keeps searching them all goal long.
            # Spark restock 2026-10-28: a hidden neighbour pinned every episode at the full
            # 20 s (~62 s wall) and the wait grounded one more carton in 1 of 6 episodes.
            self.declare_parameter("grounding_context_wait_s", 2.0)
            # Station mode (mobile base, object tracking on): the lifecycle nodes the runner
            # activates around a skill that actuates an arm / gripper and keeps inactive around
            # a base-only one (`station_perception_wanted`), in activation order (deactivated in
            # reverse). The launch sets them only on a mobile base with tracking on; empty (the
            # default, every fixed-base cell) leaves perception exactly as launched. A required
            # activation that fails refuses the goal (ROSPerceptionStale naming the node).
            self.declare_parameter("station_perception_nodes", [""])
            # ... and the object tracker's station switch (std_srvs/SetBool; "" = none). The
            # tracker stays lifecycle-ACTIVE so its held payloads stay on attachment_state
            # while the base drives; off, it publishes those only (no declaration, no region).
            self.declare_parameter("station_perception_service", "")
            # Bound on one get_state / change_state round trip; the segmenter's first
            # activation loads and warms its model (the launch's autostart allows 120 s).
            self.declare_parameter("station_perception_timeout_s", 120.0)
            # A manipulation skill at a station starts once the base has held still for
            # ``base_settle_window_s`` (graph clock) within these tolerances, waiting at most
            # ``base_settle_timeout_s`` (then the goal is refused). ``0`` timeout = off.
            # *Calibration points* (base_settled).
            self.declare_parameter("base_settle_window_s", 0.5)
            self.declare_parameter("base_settle_tolerance_m", 0.002)
            self.declare_parameter("base_settle_tolerance_rad", 0.002)
            self.declare_parameter("base_settle_timeout_s", 5.0)
            # Move the arms to the manifest's ``arms_down_pose`` (clear of the cameras and the
            # footprint) at the end of every manipulation goal, and check they are there before
            # a base-only skill. A restock policy ends with the arms over the shelf: driving so
            # is a collision risk, and at the next stop they hid the tote from the head camera
            # (aisle t60: every grasp query at stop 2 masked the arms, ``no_mask``). At the
            # goal's end its declarations, and so the kernel's workspace allowances, are still
            # live: a move from inside a tote after they are retracted latches on the first
            # waypoint (q5090 h5). The same kernel-checked ramp as ``starting_pose``, then an
            # arrival check. No-op on a robot with no home pose.
            self.declare_parameter("home_arms", False)
            # How close (m) every hand must be to where the manifest's ``arms_home_pose``
            # puts it for a home prompt to have succeeded, and for the planned move down to
            # ``arms_down_pose`` to start. *Calibration point*: a learned policy does not
            # repeat a joint pose to a planner's tolerance.
            self.declare_parameter("arms_home_radius_m", 0.05)
            # The MoveGroup joint-goal skill the move home is planned with (group
            # ``openral_home`` of the launch's generated MoveIt model).
            self.declare_parameter("home_skill_id", "OpenRAL/rskill-moveit-multi-motion")
            # A sim scene's carriers as robot links (sim_scene_description's
            # fixed_attachments / collision_geometry / allowed_collision_pairs, JSON), so
            # the MoveIt goals this runner lowers name the carrier as MoveIt's model does.
            # Empty = the manifest's robot.
            self.declare_parameter("scene_links_json", "")
            self._arms_down_pose_missing_logged = False
            self._home_after_goal: Any = None  # the manipulation goal's handle, until it ends
            self._station_clients: dict[str, Any] = {}
            self._state_validity_client: Any = None
            self._description: RobotDescription | None = _with_scene_links(
                robot_description, str(self.get_parameter("scene_links_json").value)
            )
            self._aggregator: WorldStateAggregator | None = aggregator
            self._skill_resolver: SkillResolver | None = skill_resolver

            self._hal: Any = None
            self._action_server: Any = None
            self._estop_sub: Any = None
            self._stop_held_pub: Any = None
            self._stop_held_timer: Any = None
            self._estop_reset_sub: Any = None
            # ADR-0096 — newest /openral/safety_status. The typed, durable
            # source behind ``_safety_abort_reason``; ``/openral/estop`` stays
            # wired as belt-and-braces.
            self._safety_status_sub: Any = None
            self._safety_status: Any = None
            self._safety_status_recv_monotonic: float = 0.0
            self._safety_status_sent: Any = None
            # When the kernel last sent one newer than the one before it, None until then.
            self._kernel_alive_monotonic: float | None = None
            # Newest NON-latching kernel drop (DROP_* + detail) and when it arrived.
            # (receipt monotonic, label, exception type, bare label, refused tick) of the
            # newest kernel drop; the tick is (runner session, tick index), None when the
            # status names none.
            self._last_drop: (
                tuple[float, str, type[Exception] | None, str, tuple[int, int] | None] | None
            ) = None
            # (drop_reason, latched, refused tick) of the last status received: the kernel
            # republishes the standing status every second, and only a change is a new drop.
            self._last_status_key: tuple[int, bool, tuple[int, int] | None] | None = None
            # (bare drop label, reason) of the drop the last apply-wait timeout raised on
            # (``_safety_drop_reason``): a non-stale drop's ControllerEvidence.
            self._explained_drop: tuple[str, str] | None = None
            # The same of the last refusal an apply-wait skipped its tick on (``payload_world``).
            self._skipped_drop: tuple[str, str] | None = None
            # Evidence for ExecuteRskill.Result.evidence_json: the newest
            # /openral/failure/safety report per FailureTrigger kind (receipt monotonic,
            # json), signalled on _safety_evidence_cv; and the evidence this goal's own
            # failure path recorded, keyed by the failure_kind it explains
            # (TimeoutEvidence: deadline; ObjectQueryEvidence: not found).
            self._safety_evidence: dict[int, tuple[float, str]] = {}
            self._safety_evidence_cv = threading.Condition()
            self._goal_evidence: tuple[int, str] | None = None
            self._needs_kernel = True  # `hal_mode`, read at configure
            self._needs_deadman = False  # the parameter, likewise
            self._base_motion_refusal = BASE_MOTION_NOT_STATED  # the parameter, likewise
            # ROSRskillGoalSatisfied text of the current goal -> Result.outcome_summary.
            self._goal_outcome_summary = ""
            self._goal_started_monotonic = 0.0
            self._safety_failure_sub: Any = None
            self._episode_pub: Any = None
            # Announces a goal that publishes no chunks (a wrapped result-only skill) to the
            # deadman watchdog, with the runner's own wall bound on it (ADR-0127 D5).
            self._result_only_pub: Any = None
            self._goal_watched_sub: Any = None
            self._goal_watched: tuple[bytes, float] = (b"", 0.0)  # (goal uuid, monotonic)
            # Goals whose cancel was once unconfirmed, by uuid: what was last said of each.
            self._unconfirmed_cancels: dict[bytes, Any] = {}
            self._end_repeated_at = 0.0  # monotonic
            self._episode_counter: int = 0
            # Set once a goal-end publish found the context already shut down.
            self._shutdown_publish_logged: bool = False
            # 1-based inference-tick index stamped onto every
            # ActionChunk via the HAL's tick_index_getter (0 = no goal running).
            self._current_tick_index: int = 0
            self._next_tick_index: int = 1
            self._heartbeat: Any = None
            # State-adapter wiring. Populated by
            # ``_init_tf_lookup`` at on_configure; ``None`` until then.
            self._tf_lookup: Any = None
            self._tf_buffer: Any = None
            self._tf_listener: Any = None

            # Per-goal state. Held across the goal's execute_cb.
            self._goal_lock = threading.RLock()
            self._active_goal: Any = None
            self._active_skill: Any = None
            self._active_skill_id: str = ""
            self._active_skill_revision: str = ""
            # ADR-0097 — the place-phase declaration currently on the wire, or
            # ``None``. Held so the terminal transitions can retract exactly
            # what they armed rather than guessing.
            self._active_place_declaration: Any = None
            # The grasp-phase declaration currently on the wire, or ``None``.
            self._active_grasp_declaration: Any = None
            # Serializes arming, extending and retracting them: an extension that read the
            # declaration before a retraction (an e-stop's) must not republish it active
            # afterwards, nor a retraction meant for one goal reach the next one's.
            self._declaration_lock = threading.RLock()
            # This goal's declaration named another hand than the scene's (appended to the
            # failure reason, so the reasoner can correct the hand on its retry).
            self._grasp_hand_note = ""
            # The goal's manifest as `_goal_manifest` resolved it: `_resolve_and_gate` reuses
            # it, so a dispatch never resolves (a Hub fetch, with hub_fallback) twice.
            self._goal_resolved: ResolvedRskill | None = None
            # Issue #418: the newest /openral/tracked_objects set (TrackedObjectSet), or
            # ``None``; read by the grounding wait.
            self._tracked_set: Any = None
            # What the hands hold, per the newest /openral/attachment_state (object ids): a
            # goal that fails still holding leaves the arms where they are.
            self._held_object_ids: list[str] = []
            # Issue #866: the newest /openral/attachment_state's grasp declaration, as
            # (stamp_ns, workspace_region_valid); (0, False) with none. The kernel arms a goal's
            # workspace from this producer echo, so the goal's first motion waits for it.
            self._declaration_echo: tuple[int, bool] = (0, False)
            self._attachment_sub: Any = None
            # This goal's wait (s) for abandoned MoveIt plans before its starting pose.
            self._abandoned_plan_wait_s = 0.0
            # Actions the newest MoveIt approach replay sent (0: it never moved).
            self._approach_actions_sent = 0
            # Issue #635, per goal: the judge of its declared SuccessCondition (None:
            # none declared) and what else completed the goal ("skill" | "checker").
            self._goal_success_judge: SuccessJudge | None = None
            # A scene's `arms_at_home` condition for this goal: judged from the joints.
            self._goal_home_condition: SuccessCondition | None = None
            self._goal_task_outcome: TaskOutcome | None = None  # the one that ended the loop
            self._goal_completed_by = ""
            # The scene's own grade (``/openral/sim/placement_grade``): the newest one
            # received, and the one of the running goal's prompt (`_on_scene_grade`).
            self._goal_prompt = ""
            # The goal's placement box as the tracker last resolved it (base frame), and the
            # policy's retreat out of it once the placement is graded (`_start_retreat`).
            self._place_box: tuple[Any, Any, Any] | None = None
            self._retreat_by_ns: int | None = None
            self._retreat_started_ns = 0
            self._scene_grade: dict[str, Any] | None = None
            self._goal_scene_grade: dict[str, Any] | None = None
            self._goal_grade_frozen = False  # `_goal_done` decided on the grade (`_on_scene_grade`)
            self._scene_grade_sub: Any = None
            # Why the execution budget last lapsed (true elapsed + kind), so an
            # aborted goal's failure_reason can quote the overrun.
            self._last_deadline_miss: BudgetMiss | None = None
            # Single GPU-resident skill. The runner keeps exactly one
            # resolved skill loaded. A different (rskill_id, revision) evicts
            # (``shutdown()`` → frees VRAM) the resident skill before loading
            # the next; the same one reuses it (no reload, no double-load) and
            # a policy skill takes the new goal's prompt per step. See
            # ``_acquire_skill`` for what else keys a non-policy skill.
            # A wrapped-ROS skill is never reused (see _acquire_skill).
            self._resident_skill: Any = None
            self._resident_key: tuple[str, ...] = ()
            self._chunks_published: int = 0
            self._estop_latched: bool = False
            # Stops this runner latched for, and how many of them the running goal has known
            # since it was accepted (None: no goal). A stop ends that goal for good: its
            # reset lets new goals in, it does not hand the old one the robot back.
            self._stops_latched: int = 0
            self._goal_stops_known: int | None = None
            self._stops_at_accept: dict[bytes, int] = {}  # by goal id, until it starts
            # ADR-0140: which /openral/estop_cleared may release the latch.
            from openral_core.stop_epoch import StopEpochGate

            self._stop_gate = StopEpochGate()
            # (skill name, result future) of a wrapped goal whose cancel was never
            # confirmed: it may still be driving the robot, so no goal is accepted until
            # the future completes. An e-stop reset does not clear it.
            self._unterminated_wrapped: tuple[str, Any] | None = None
            self._cancel_requested: bool = False
            # Issue #418: set when the tracker exhausts a query of this goal's armed
            # declaration (/openral/failure/world_state); the goal then ends along the
            # cancel path with this typed failure (FAILURE_OBJECT_NOT_FOUND).
            self._object_not_found: Any = None
            # Issue #790: the newest ``SafetyStatus.station_epoch`` seen, and the one an arm
            # goal's watch started at (``_watch_base_motion``; ``None``: not watching). A change
            # under a watch ends the goal along the cancel path with ``_base_moved``
            # (FAILURE_RUNTIME_ERROR, ``ControllerEvidence`` state ``base_moved``).
            self._station_epoch_seen: int | None = None
            self._base_watch_epoch: int | None = None
            self._base_moved: Any = None
            # Serializes ``_execute_cb`` bodies now that the action server
            # lives in a reentrant callback group: goals still execute one
            # at a time (single-resident-skill invariant), only the action
            # protocol services run concurrently.
            # ponytail: queued goals each hold an executor thread while
            # waiting; bounded by the reasoner's busy gate (one goal in
            # flight) — switch to reject-when-busy in _goal_cb if external
            # clients ever stack goals.
            self._execute_serial = threading.Lock()
            # Set while the preload worker holds ``_execute_serial``; goals are
            # REJECTED (not accepted-then-queued) while it is set, because an
            # accepted goal arms the watchdog's first-chunk window even though
            # it could only wait on the lock.
            self._preload_in_flight = threading.Event()
            # The rSkill id whose preload failed ("" when none did): the heartbeat reports
            # it, so the reasoner stops assuming that skill is resident.
            self._preload_failed_id = ""
            self._preload_thread: threading.Thread | None = None
            self._lifecycle_active = False

        # ── Lifecycle ────────────────────────────────────────────────────────

        @log_lifecycle_errors
        def on_configure(  # noqa: PLR0915  # reason: linear parameter validation + subscriptions
            self, state: LifecycleState
        ) -> TransitionCallbackReturn:
            """Open the action server, /openral/estop sub, and heartbeat."""
            del state
            self._parameters_fixed = True
            from openral_core.exceptions import ROSConfigError
            from openral_msgs.action import ExecuteRskill
            from openral_msgs.msg import Episode
            from openral_observability import DiagnosticsHeartbeat, Level
            from openral_runner import ROSPublishingHAL
            from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
            from std_msgs.msg import Empty

            commercial_deployment_from_env()  # neither yes nor no: refused now, not per goal
            if self._description is None:
                self.get_logger().error(
                    "robot_description was not supplied; rskill_runner_node "
                    "needs a RobotDescription to construct the HAL "
                    "(use compose_so100_runtime)."
                )
                return TransitionCallbackReturn.FAILURE
            simulated = self.get_parameter("hal_mode").value == "sim"
            self._needs_kernel = not simulated or bool(self.get_parameter("graph_has_kernel").value)
            self._needs_deadman = bool(self.get_parameter("needs_deadman").value)
            self._base_motion_refusal = str(self.get_parameter("base_motion_refusal").value)
            if simulated and self._base_motion_refusal == BASE_MOTION_NOT_STATED:
                self._base_motion_refusal = ""
            tracking = (
                self.get_parameter("object_tracking").get_parameter_value().string_value or "off"
            )
            if tracking != "off" and not (
                self.get_parameter("grounding_wait_s").get_parameter_value().double_value > 0.0
            ):
                self.get_logger().error(
                    f"object_tracking={tracking!r} needs grounding_wait_s > 0 (issue #418; "
                    "no default on the tracking path)."
                )
                return TransitionCallbackReturn.FAILURE
            if self._aggregator is None:
                self.get_logger().error(
                    "aggregator was not supplied; the runner consumes a "
                    "shared WorldStateAggregator via compose_so100_runtime."
                )
                return TransitionCallbackReturn.FAILURE
            # Wire a tf2_ros buffer + lookup callable into
            # the runner so wrapped-task-space rSkills (state_contract.layout
            # ∈ WRAPPED_TASK_SPACE_LAYOUTS) can have their per-checkpoint
            # state vector assembled from live /tf at each step. Cheap to
            # spin up; only consulted by ``_PolicyAdapterSkill._step_impl``
            # when the manifest has a layout+bindings AND that layout's
            # assembler is registered. Joint-space rSkills (today's
            # default) are unaffected.
            self._tf_lookup = self._init_tf_lookup()

            if self._skill_resolver is None:
                # Default production resolver — captures `self` so that
                # wrapped-ROS rSkills (kind: ros_action / ros_service) can
                # build their ActionClient / service client on the same
                # lifecycle node that hosts the ExecuteRskill action
                # server. Empty `search_paths` sends every policy to the
                # HF Hub; deployments that ship in-tree rSkill bundles
                # pass `skill_resolver=make_default_skill_resolver(node,
                # search_paths=[...])` from their compose factory.
                self._skill_resolver = make_default_skill_resolver(
                    self,
                    tf_lookup=self._tf_lookup,
                )

            # Random nonzero id of this runner session, stamped on every
            # ActionChunk: tick numbering restarts with each runner process, so
            # the HAL keys its replay watermark on (session, tick) and refuses a
            # superseded session outright (hazard log Entry 036, Amendment 3).
            self._runner_session_id = secrets.randbits(64) or 1
            self.get_logger().info(f"rskill_runner session id {self._runner_session_id:#018x}")
            # F1 — ROSPublishingHAL replaces the motor-driving HAL.
            self._hal = ROSPublishingHAL(
                node=self,
                description=self._description,
                joint_state_topic=(
                    self.get_parameter("joint_states_topic").get_parameter_value().string_value
                    or "/joint_states"
                ),
                skill_id_getter=lambda: self._active_skill_id,
                skill_revision_getter=lambda: self._active_skill_revision,
                tick_index_getter=lambda: self._current_tick_index,
                runner_session_id=self._runner_session_id,
                # Hand the adapter the estop latch this node already keeps
                # from its own /openral/estop subscription (below), so an
                # atomic-group apply-wait that a latched kernel silenced
                # aborts as a safety stop instead of an apply-timeout. No new
                # subscription and no new layer edge: the fact is already
                # here, it just never reached the blocking wait.
                safety_abort_getter=self._safety_abort_reason,
                drop_reason_getter=self._safety_drop_reason,
                action_applied_timeout_s=float(
                    self.get_parameter("action_applied_timeout_s").value
                ),
                joint_state_staleness_limit_s=_require_positive_param(
                    self, "joint_state_staleness_limit_s"
                ),
                hold_unnamed_joints=bool(self.get_parameter("hold_unnamed_joints").value),
            )
            try:
                self._hal.connect()
            except ROSConfigError as exc:
                self.get_logger().error(f"ROSPublishingHAL.connect failed: {exc}")
                return TransitionCallbackReturn.FAILURE

            # ExecuteRskill action server. Reentrant group so goal accept /
            # cancel / result delivery / the estop subscription stay
            # responsive on the MultiThreadedExecutor while a long
            # ``_execute_cb`` (model load + rollout) is running — with the
            # node-default mutually-exclusive group they queued behind it
            # for up to the whole rollout, which the reasoner observed as
            # 50–100 s goal-accept/result latency under model-load thrash
            # (#21 deploy validation). Actual skill execution stays
            # single-flight via ``_execute_serial`` (single-resident GPU
            # invariant).
            self._action_cb_group = ReentrantCallbackGroup()
            self._action_server = ActionServer(
                self,
                ExecuteRskill,
                "/openral/execute_rskill",
                execute_callback=self._execute_cb,
                goal_callback=self._goal_cb,
                handle_accepted_callback=self._accepted_cb,
                cancel_callback=self._cancel_cb,
                callback_group=self._action_cb_group,
                # Said here, not left to rclpy's default: the deadman counts on it.
                result_timeout=ENDED_GOAL_LISTED_S,
            )
            # move_group's state check (`_hand_in_carrier_clearance`), made now so it is
            # discovered long before a refused move home asks it: created on that first
            # refusal, discovery shared the call's 2 s and a busy graph got no answer (no
            # waiver). No (or a broken) moveit_msgs: the check stays unknown.
            if self._state_validity_client is None and importlib.util.find_spec("moveit_msgs"):
                try:
                    from moveit_msgs.srv import GetStateValidity

                    self._state_validity_client = self.create_client(
                        GetStateValidity,
                        "/check_state_validity",
                        callback_group=self._action_cb_group,
                    )
                except Exception as exc:  # reason: a broken typesupport must not fail configure
                    self.get_logger().warning(f"rskill_runner.start_state_unknown: {exc!r}")
            # Completion check (2026-10-22): a checker holds the commands while a VLM
            # judges the task, then completes the goal or releases the hold. Holding only
            # withholds candidate actions (the HAL keeps its last safe_action, the kernel
            # still checks everything sent); completing only ends the goal. Neither moves.
            from std_srvs.srv import SetBool as _SetBool
            from std_srvs.srv import Trigger as _Trigger

            self._command_hold = False
            self._complete_requested = False
            self._last_sent: list[Any] = []  # the last tick's actions (`hold_action`)
            self._held: list[Any] | None = None  # the hold, frozen when it engages
            # A placement the scene graded while the hand still holds it: the arms frozen
            # at these measured joints, the grip still the policy's, until ``_release_by_ns``.
            self._placed_hold: dict[str, float] | None = None
            self._release_by_ns = 0
            self._hold_srv = self.create_service(
                _SetBool, "/openral/rskill/hold", self._on_hold,
                callback_group=self._action_cb_group,
            )  # fmt: skip
            self._complete_srv = self.create_service(
                _Trigger, "/openral/rskill/complete", self._on_complete,
                callback_group=self._action_cb_group,
            )  # fmt: skip
            # The scene's own success condition for a goal's prompt, where the scene has one
            # (deploy sim's ``placement_success`` rubric, graded by the HAL): it decides the
            # goal's task outcome and ends the goal once met (`_scene_grade_met`).
            from rclpy.qos import QoSDurabilityPolicy as _Durability
            from rclpy.qos import QoSProfile as _QoSProfile
            from rclpy.qos import QoSReliabilityPolicy as _Reliability
            from std_msgs.msg import String as _String

            self._scene_grade_sub = self.create_subscription(
                _String, "/openral/sim/placement_grade", self._on_scene_grade,
                _QoSProfile(
                    reliability=_Reliability.RELIABLE, durability=_Durability.TRANSIENT_LOCAL,
                    depth=1,
                ),
                callback_group=self._action_cb_group,
            )  # fmt: skip

            # /openral/estop defense in depth (CLAUDE.md §1.1). Subscribe
            # so the runner aborts even if safety_node already brakes the
            # HAL.
            estop_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )
            estop_topic: str = self.get_parameter("estop_topic").get_parameter_value().string_value
            self._estop_sub = self.create_subscription(
                Empty, estop_topic, self._on_estop, estop_qos
            )
            # Reset-cleared broadcast — clear the runner latch so a new goal runs
            # after the operator resets (symmetric to /openral/estop; see
            # ManifestHALLifecycleNode._on_estop_cleared).
            from openral_msgs.msg import EstopCleared

            self._estop_reset_sub = self.create_subscription(
                EstopCleared, "/openral/estop_cleared", self._on_estop_cleared, estop_qos
            )
            # A stop the kernel missed: tell it until its status shows the count (ADR-0140).
            from openral_core.stop_epoch import STOP_HELD_PERIOD_S, STOP_HELD_TOPIC
            from rclpy.clock import Clock, ClockType
            from std_msgs.msg import UInt64

            self._stop_held_cls = UInt64
            self._stop_held_pub = self.create_publisher(UInt64, STOP_HELD_TOPIC, estop_qos)
            self._stop_held_timer = self.create_timer(
                STOP_HELD_PERIOD_S,
                self._report_stop_held,
                clock=Clock(clock_type=ClockType.STEADY_TIME),
            )
            # ADR-0096 — the latched safety-state topic. Consumed through the
            # EXISTING ``safety_abort_getter`` seam, so a blocked apply-wait
            # names the actual fault (envelope-unconfigured, voxel-unavailable,
            # collision) instead of collapsing every abort to "/openral/estop".
            # TRANSIENT_LOCAL means a runner that reconnects mid-mission reads
            # the current state immediately instead of waiting for the next
            # transition. Read-only: this node publishes nothing here, and the
            # subscription changes no gating — it only makes an abort the
            # runner was already going to take say why.
            from openral_msgs.msg import SafetyStatus

            # Depth 16, not 1: the kernel publishes transitions only, and on a slot group a
            # refused slot's DROP_* is followed within microseconds by the next slot's
            # DROP_NONE. At depth 1 the second overwrote the first before this callback ran,
            # so the drop was never seen and its apply-wait timed out (aisle r13, m56).
            status_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                depth=16,
            )
            self._safety_status_sub = self.create_subscription(
                SafetyStatus, _SAFETY_STATUS_TOPIC, self._on_status_sent, status_qos
            )
            # The kernel's FailureTrigger evidence (CollisionEvidence on a stop,
            # PerceptionStaleEvidence on a freshness drop), forwarded into the
            # failed goal's Result.evidence_json. Safety-class QoS, read-only.
            from openral_msgs.msg import FailureTrigger as _SafetyFailureMsg

            # Its own callback group: in the node-default group it queued behind the
            # /openral/estop and safety_status callbacks of the very stop it explains.
            from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

            self._safety_failure_sub = self.create_subscription(
                _SafetyFailureMsg,
                _SAFETY_FAILURE_TOPIC,
                self._on_safety_failure,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    depth=10,
                ),
                callback_group=MutuallyExclusiveCallbackGroup(),
            )

            # Episode boundary markers on the bus. A dataset
            # recorder (openral_runner.DatasetRecorderBridge, attached by
            # compose_runtime when --dataset-out is set) and `openral record`
            # both consume these to segment a deploy session into episodes.
            # Sparse events → RELIABLE / VOLATILE / KEEP_LAST=10.
            episode_qos = QoSProfile(
                reliability=QoSReliabilityPolicy.RELIABLE,
                durability=QoSDurabilityPolicy.VOLATILE,
                depth=10,
            )
            self._episode_pub = self.create_publisher(Episode, "/openral/episode", episode_qos)

            # One message per result-only goal, read by the deadman watchdog. Latched
            # (TRANSIENT_LOCAL) so a watchdog that joins mid-goal still sees it.
            from action_msgs.msg import GoalInfo
            from openral_msgs.msg import ResultOnlyGoal

            if self._result_only_pub is None:  # both outlive a cleanup
                self._result_only_pub = self.create_publisher(
                    ResultOnlyGoal,
                    _RESULT_ONLY_GOAL_TOPIC,
                    QoSProfile(
                        reliability=QoSReliabilityPolicy.RELIABLE,
                        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                        depth=1,
                    ),
                )
                self._goal_watched_sub = self.create_subscription(
                    GoalInfo,
                    _GOAL_WATCHED_TOPIC,
                    self._on_goal_watched,
                    QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10),
                    callback_group=MutuallyExclusiveCallbackGroup(),
                )

            # Announce the executing instruction on
            # /openral/reward/active_task so the reward monitor's scoring heartbeat
            # gates on real execution even with no reasoner in the loop (a direct
            # `execute_rskill` dispatch). The reasoner publishes the same topic in a
            # mission-driven deploy; both agree on the active prompt and this is a
            # latched-intent, advisory signal (never actuation). Matches the reward
            # monitor's subscription QoS (RELIABLE / VOLATILE / KEEP_LAST 1).
            from std_msgs.msg import String as _String

            self._active_task_msg_cls: Any = _String
            self._active_task_pub = self.create_publisher(
                _String,
                "/openral/reward/active_task",
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    depth=1,
                ),
            )

            # A twin's arm gravity feed-forward, off for the goal of a skill trained without
            # it (manifest ``gravity_compensation: false``; the HAL node forwards it to an
            # Isaac sidecar). TRANSIENT_LOCAL: a HAL that activates late reads the switch.
            from std_msgs.msg import Bool as _Bool

            self._gravity_msg_cls: Any = _Bool
            self._gravity_pub = self.create_publisher(
                _Bool,
                "/openral/sim/gravity_compensation",
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            # Said, not assumed: a sidecar left off by a runner that died mid-goal is on again.
            self._switch_gravity_compensation(enabled=True)

            # ADR-0097 — the place-phase declaration. This node is the goal
            # lifecycle authority (accept / succeed / abort / cancel / E-stop),
            # so it is the one place that can honestly scope a declaration to a
            # goal. TRANSIENT_LOCAL + depth 1: a producer that comes up after
            # the goal started still sees the declaration in force, and only
            # the newest one ever is.
            from openral_msgs.msg import PlaceDeclaration as _PlaceDeclarationMsg

            self._place_declaration_msg_cls: Any = _PlaceDeclarationMsg
            self._place_declaration_pub = self.create_publisher(
                _PlaceDeclarationMsg,
                "/openral/place_declaration",
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )

            # Grasp-phase declaration (real pick-and-place design §2.1): same
            # goal scoping and the same QoS as the place declaration above.
            from openral_msgs.msg import GraspDeclaration as _GraspDeclarationMsg

            self._grasp_declaration_msg_cls: Any = _GraspDeclarationMsg
            from openral_msgs.msg import ObjectQuery as _ObjectQueryMsg

            self._object_query_msg_cls: Any = _ObjectQueryMsg
            # Issue #418: the tracker's query escalations (an exhausted one ends the goal
            # it belongs to).
            if tracking != "off":
                from openral_msgs.msg import FailureTrigger as _FailureTriggerMsg

                self._object_query_sub = self.create_subscription(
                    _FailureTriggerMsg,
                    "/openral/failure/world_state",
                    self._on_world_state_failure,
                    QoSProfile(
                        reliability=QoSReliabilityPolicy.RELIABLE,
                        durability=QoSDurabilityPolicy.VOLATILE,
                        depth=50,
                    ),
                )
            # The tracker's set: the grounding wait reads the newest, and every
            # publication feeds the running goal's success judge (issue #635), so it is
            # subscribed in every tracking mode (a goal may carry its own condition).
            from openral_msgs.msg import TrackedObjectSet as _TrackedObjectSetMsg

            self._tracked_sub = self.create_subscription(
                _TrackedObjectSetMsg,
                "/openral/tracked_objects",
                self._on_tracked_objects,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.VOLATILE,
                    depth=1,
                ),
            )
            from openral_msgs.msg import AttachmentState as _AttachmentStateMsg

            self._attachment_sub = self.create_subscription(
                _AttachmentStateMsg,
                "/openral/attachment_state",
                self._on_attachment_state,
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )
            self._grasp_declaration_pub = self.create_publisher(
                _GraspDeclarationMsg,
                "/openral/grasp_declaration",
                QoSProfile(
                    reliability=QoSReliabilityPolicy.RELIABLE,
                    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
                    depth=1,
                ),
            )

            # F8 heartbeat.
            robot_name = self._description.name

            def _status() -> tuple[int, str, dict[str, str]]:
                level, message, values = _base_status()
                if self._preload_failed_id:
                    values["preload_failed"] = self._preload_failed_id
                return level, message, values

            def _base_status() -> tuple[int, str, dict[str, str]]:
                if self._estop_latched:
                    return (
                        Level.ERROR,
                        "estop latched",
                        {
                            "robot": robot_name,
                            "chunks_published": str(self._chunks_published),
                        },
                    )
                if self._active_goal is not None:
                    return (
                        Level.OK,
                        "goal active",
                        {
                            "robot": robot_name,
                            "rskill_id": self._active_skill_id,
                            "chunks_published": str(self._chunks_published),
                        },
                    )
                return (
                    Level.OK,
                    "idle",
                    {
                        "robot": robot_name,
                        "chunks_published": str(self._chunks_published),
                    },
                )

            self._heartbeat = DiagnosticsHeartbeat(
                self,
                hardware_id=f"openral_rskill_runner:{robot_name}",
                component_name="openral_rskill_runner",
                status_fn=_status,
            )
            self._heartbeat.create_publisher()
            # Execution budgets follow the clock the robot moves on: the graph
            # clock under use_sim_time (Nav2/MoveIt time themselves on it too),
            # time.monotonic() otherwise. Adapted from DsslRobot/openral. Built
            # once here so invalid backstop params fail configure, not a goal.
            try:
                probe = self._new_execution_budget(1.0)
            except ROSConfigError as exc:
                self.get_logger().error(f"rskill_runner_node: {exc!s}")
                return TransitionCallbackReturn.FAILURE
            self.get_logger().info(
                "rskill_runner.clock: execution budgets on "
                + (
                    f"the graph clock (use_sim_time; "
                    f"wall cap {self.get_parameter(PARAM_WALL_CAP_FACTOR).value}x, "
                    f"stall {self.get_parameter(PARAM_CLOCK_STALL_S).value}s)"
                    if probe.on_graph_clock
                    else "time.monotonic() (use_sim_time=false)"
                )
            )
            self.get_logger().info(f"rskill_runner_node configured (robot={robot_name}).")
            return TransitionCallbackReturn.SUCCESS

        def _init_tf_lookup(self) -> Any:
            """Build the ``TfLookup`` callable from tf2_ros.

            Subscribes to ``/tf`` + ``/tf_static`` once at on_configure
            (no extra subscription per skill), returns a closure that
            converts ``tf2_ros.Buffer.lookup_transform`` results into
            ``openral_state_adapter.TransformView`` instances.
            The buffer + listener stay alive for the node's lifetime;
            ``on_cleanup`` releases them.

            Returns:
                A ``TfLookup``-shaped callable, or ``None`` when
                ``tf2_ros`` isn't importable (non-ROS unit-test paths
                still build the node via ``compose_runtime``).
            """
            try:
                import tf2_ros
            except ImportError:
                return None
            import rclpy.time
            from openral_state_adapter import TransformView

            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

            def _lookup(target_frame: str, source_frame: str) -> TransformView:
                # rclpy.time.Time() = "latest available" — matches
                # ``robot_state_publisher`` + slam_toolbox's emission cadence
                # without picking a specific stamp. Per-call lookup; the
                # buffer handles caching + interpolation.
                tf = self._tf_buffer.lookup_transform(
                    target_frame,
                    source_frame,
                    rclpy.time.Time(),
                )
                t = tf.transform.translation
                r = tf.transform.rotation
                return TransformView(
                    position=(float(t.x), float(t.y), float(t.z)),
                    quaternion_xyzw=(float(r.x), float(r.y), float(r.z), float(r.w)),
                )

            return _lookup

        @log_lifecycle_errors
        def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Start the diagnostics heartbeat and, if configured, the skill preload."""
            del state
            self._lifecycle_active = True
            if self._heartbeat is not None:
                self._heartbeat.start()
            preload_id = str(self.get_parameter("preload_rskill_id").value or "")
            if preload_id and self.get_parameter("release_rskill_after_goal").value:
                # A runner that frees the GPU after each goal does not hold a policy before the
                # first either (several robots on one GPU: each would preload its own copy). The
                # preload stays the pin its goals load at (`_execute_locked`).
                self.get_logger().info(
                    f"rskill_runner.preload_skipped: {preload_id!r} loads with its first goal "
                    "(release_rskill_after_goal)"
                )
                preload_id = ""
            if preload_id and self._preload_thread is not None and self._preload_thread.is_alive():
                # A deactivate/activate cycle mid-load: the running worker
                # keeps the skill (it re-checks ``_lifecycle_active`` when it
                # finishes). A second worker would clear ``_preload_in_flight``
                # while the first still loads and let a goal through.
                self.get_logger().info(
                    "rskill_runner.preload_in_flight: activate while a preload runs; not restarted"
                )
            elif preload_id:
                # Off the lifecycle thread: the orchestrator bounds each
                # transition, and a transition that takes minutes reads as a
                # hung node. The worker takes ``_execute_serial`` itself.
                self._preload_in_flight.set()
                self._preload_thread = threading.Thread(
                    target=self._preload_resident_skill,
                    kwargs={
                        "rskill_id": preload_id,
                        "revision": str(self.get_parameter("preload_rskill_revision").value or ""),
                        "prompt": str(self.get_parameter("preload_prompt").value or ""),
                    },
                    name="rskill_preload",
                    daemon=True,
                )
                self._preload_thread.start()
            return TransitionCallbackReturn.SUCCESS

        def _preload_resident_skill(self, *, rskill_id: str, revision: str, prompt: str) -> None:
            """Worker body: make ``rskill_id`` the GPU-resident skill before any goal.

            Goes through ``_acquire_skill`` so it is the same resolve, the same
            gates and the same cache key a goal would use. A failure is logged
            with its typed kind and the node stays up: the next goal simply
            pays the cold load itself (and meets the watchdog), which is the
            pre-preload behaviour, not a new failure mode.
            """
            import time as _time

            from openral_core.exceptions import ROSError, ROSSafetyViolation

            t0 = _time.monotonic()
            self._preload_failed_id = ""
            self.get_logger().info(
                f"rskill_runner.preload_start: {rskill_id!r} revision={revision!r} "
                f"prompt={prompt!r}; goals are rejected until it is resident"
            )
            try:
                with self._execute_serial:
                    self._acquire_skill(
                        rskill_id=rskill_id,
                        revision=revision,
                        prompt=prompt,
                        prompt_metadata_json="",
                        goal_params_json="",
                    )
                    if not self._lifecycle_active:
                        # Deactivated while loading: on_cleanup's eviction ran
                        # before the skill existed, so evict it here instead of
                        # leaving 9 GB resident on an inactive node.
                        self._evict_resident_skill()
                        return
                self.get_logger().info(
                    f"rskill_runner.preload_done: {rskill_id!r} resident after "
                    f"{_time.monotonic() - t0:.1f} s"
                )
            except ROSSafetyViolation as exc:
                # Never silenced (CLAUDE.md §5). A bare re-raise here would only
                # end this worker thread with a traceback on stderr while the
                # node kept accepting goals; hand it to the executor thread so
                # it escapes spin() exactly as it does from the goal path.
                self.get_logger().error(
                    f"rskill_runner.preload_safety_violation: kind={type(exc).__name__} "
                    f"rskill_id={rskill_id!r} reason={exc!s}"
                )
                self._rethrow_on_executor(exc)
            except ROSError as exc:
                self._preload_failed_id = rskill_id
                self.get_logger().error(
                    f"rskill_runner.preload_failed: kind={type(exc).__name__} "
                    f"rskill_id={rskill_id!r} reason={exc!s}"
                )
            except Exception as exc:  # reason: a preload must never take the node down
                import traceback as _traceback

                self._preload_failed_id = rskill_id
                # Untyped means it escaped the OpenRAL exception surface, so
                # the reason alone rarely says where; carry the frames.
                self.get_logger().error(
                    f"rskill_runner.preload_failed: kind=unexpected "
                    f"({type(exc).__name__}) rskill_id={rskill_id!r} reason={exc!s}\n"
                    f"{_traceback.format_exc()}"
                )
            finally:
                self._preload_in_flight.clear()

        def _rethrow_on_executor(self, exc: BaseException) -> None:
            """Re-raise ``exc`` from the executor thread on its next spin.

            The safety-supervisor boundary is the executor (a violation raised
            from a callback escapes ``spin()`` and takes the node down, which
            the deadman watchdog reads as a stopped runner). A worker thread
            has no such boundary, so it schedules a one-shot timer that raises
            there; ``create_timer`` is safe to call off the executor thread.
            """

            def _raise() -> None:
                timer.cancel()
                raise exc

            timer = self.create_timer(0.001, _raise)

        def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Stop the heartbeat. Cancels any in-flight goal."""
            del state
            self._lifecycle_active = False
            with self._goal_lock:
                self._cancel_requested = True
            if self._heartbeat is not None:
                self._heartbeat.stop()
            return TransitionCallbackReturn.SUCCESS

        def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Release ROS resources."""
            del state
            # Free the GPU-resident skill's VRAM on teardown.
            self._evict_resident_skill()
            if self._heartbeat is not None:
                self._heartbeat.destroy()
                self._heartbeat = None
            if self._estop_sub is not None:
                self.destroy_subscription(self._estop_sub)
                self._estop_sub = None
            self._close_stop_held()
            if self._estop_reset_sub is not None:
                self.destroy_subscription(self._estop_reset_sub)
                self._estop_reset_sub = None
            if self._safety_status_sub is not None:
                self.destroy_subscription(self._safety_status_sub)
                self._safety_status_sub = None
                self._safety_status = None
                self._safety_status_recv_monotonic = 0.0
                self._kernel_alive_monotonic = None
            if self._scene_grade_sub is not None:
                self.destroy_subscription(self._scene_grade_sub)
                self._scene_grade_sub = None
            if self._attachment_sub is not None:
                self.destroy_subscription(self._attachment_sub)
                self._attachment_sub = None
                self._held_object_ids = []
            if self._safety_failure_sub is not None:
                self.destroy_subscription(self._safety_failure_sub)
                self._safety_failure_sub = None
                with self._safety_evidence_cv:
                    self._safety_evidence.clear()
            if self._episode_pub is not None:
                self.destroy_publisher(self._episode_pub)
                self._episode_pub = None
            # Not ``_result_only_pub`` nor ``_goal_watched_sub``: a wrapped goal whose cancel is
            # unconfirmed may end later, and the deadman holds the robot until it is told.
            if self._action_server is not None:
                self._action_server.destroy()
                self._action_server = None
            self._unlatch_announcement()  # now, or when the goal that still runs has ended
            if self._hal is not None:
                self._hal.disconnect()
                self._hal = None
            # Release tf2 buffer + listener so a re-configure rebuilds
            # them cleanly. The TransformListener owns a subscription
            # to /tf + /tf_static; dropping the reference is enough.
            self._tf_lookup = None
            self._tf_buffer = None
            self._tf_listener = None
            return TransitionCallbackReturn.SUCCESS

        def _close_stop_held(self) -> None:
            if self._stop_held_timer is not None:
                self.destroy_timer(self._stop_held_timer)
                self._stop_held_timer = None
            if self._stop_held_pub is not None:
                self.destroy_publisher(self._stop_held_pub)
                self._stop_held_pub = None

        def on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn:
            """Cancel any in-flight goal and force cleanup.

            From ACTIVE no ``on_deactivate`` comes first. After the cleanup the goal would hear
            no stop any more, while its repeats tell the deadman that all is well.
            """
            self.on_deactivate(state)
            return self.on_cleanup(state)

        def _acquire_skill(
            self,
            *,
            rskill_id: str,
            revision: str,
            prompt: str,
            prompt_metadata_json: str,
            goal_params_json: str,
        ) -> rSkillBase:
            """Return the GPU-resident skill for this dispatch.

            The weights are keyed by ``(rskill_id, revision)`` — the only
            dispatch inputs that change what is loaded (dtype, quantization and
            device come from that revision's manifest). A policy skill that
            exposes ``set_goal_prompt`` (the VLA shim) reads its prompt per
            step, so a goal with a new prompt retargets the resident policy
            instead of reloading it: a subtask policy switching between its
            trained prompts would otherwise pay the full cold load (~11 s on
            Thor, minutes on an Orin) per subtask, inside the deadman window.
            Any other skill bakes ``prompt`` / ``prompt_metadata_json`` /
            ``goal_params_json`` in when it is built (a wrapped-ROS skill
            lowers its goal from them), so for it those stay in the key.

            A miss is gated first (``_resolve_and_gate``: the requested skill's
            manifest against this robot, before anything loads), so a refused
            dispatch leaves the resident skill loaded. Only then does a
            differing key evict the resident skill (``shutdown()`` → frees
            VRAM) and build the next; a match reuses it. Resolve failures
            propagate to the caller's abort path unchanged.

            A ``ROSActionRskill`` is never reused. It merges
            ``goal_params_json`` into its goal at ``configure()`` (a reuse
            would send the previous dispatch's target) and it is single-shot:
            once its result is consumed or its waypoints replayed, a reused
            instance reports success without sending a goal, or replays a
            stale plan. It holds no weights, so rebuilding it is cheap.
            """
            from openral_core.schemas import RSkillState
            from openral_rskill.ros_action_rskill import ROSActionRskill

            if not revision and self._resident_key[:1] == (rskill_id,):
                # An unpinned goal accepts any revision, so a preload pinned by
                # the deploy profile satisfies it; the key keeps the pin, which
                # is what the trace records as loaded.
                revision = self._resident_key[1]
            req_key = (rskill_id, revision, prompt, prompt_metadata_json, goal_params_json)
            resident = cast("rSkillBase | None", self._resident_skill)
            set_goal_prompt = getattr(resident, "set_goal_prompt", None)
            if (
                resident is not None
                and callable(set_goal_prompt)
                and not isinstance(resident, ROSActionRskill)
                and self._resident_key[:2] == req_key[:2]
                and resident.info.state is RSkillState.ACTIVE
            ):
                # Same weights; only the per-goal inputs moved. Retarget and
                # start a fresh episode on the loaded policy.
                set_goal_prompt(prompt)
                self._resident_key = req_key
                return resident
            resident = cast("rSkillBase | None", self._resident_skill)
            if (
                resident is not None
                and self._resident_key == req_key
                and not isinstance(resident, ROSActionRskill)
                and resident.info.state is RSkillState.ACTIVE
            ):
                return resident
            # Gate the requested skill BEFORE touching the resident one: a refused
            # dispatch (wrong kind / embodiment / sensors / gripper / license) must
            # not unload a preloaded policy, whose next goal would then cold-load
            # inside the deadman's first-chunk window.
            resolved = self._resolve_and_gate(rskill_id=rskill_id, revision=revision)
            if resident is not None:
                if self._resident_key != req_key:
                    # Loud on purpose: the cost of a mismatch is the full cold
                    # load — inside the goal's watchdog window this time.
                    self.get_logger().warning(
                        f"rskill_runner.resident_key_mismatch: resident={self._resident_key!r} "
                        f"requested={req_key!r} — evicting and reloading"
                    )
                elif not isinstance(resident, ROSActionRskill):
                    # A key-matching resident that is no longer steppable
                    # (finalized by a lifecycle deactivate / estop teardown,
                    # error from a crashed rollout) must never be handed to a
                    # new goal — its next step() would raise "must be 'active'".
                    # Evict and re-resolve fresh. Surfaced by #21's faster
                    # re-dispatch cadence; the pre-async ~76 s reaction gap
                    # masked it.
                    self.get_logger().warning(
                        f"rskill_runner.stale_resident: {rskill_id!r} cached in state "
                        f"'{resident.info.state.value}' — evicting and reloading"
                    )
                self._evict_resident_skill()
            skill = self._build_and_check(
                rskill_id=rskill_id,
                revision=revision,
                resolved=resolved,
                prompt=prompt,
                prompt_metadata_json=prompt_metadata_json,
                goal_params_json=goal_params_json,
            )
            self._resident_skill = skill
            self._resident_key = req_key
            return skill

        def _evict_resident_skill(self) -> None:
            """Shut down the GPU-resident skill, freeing its VRAM (``_shutdown_skill``).

            ``shutdown()`` drives ``on_unload_weights`` per the rSkill lifecycle
            contract. Best-effort: a skill whose teardown raises must not block
            the next dispatch.
            """
            skill = self._resident_skill
            self._resident_skill = None
            self._resident_key = ()
            if skill is not None:
                _shutdown_skill(skill, self.get_logger(), why="evicted")

        # ── Action callbacks ─────────────────────────────────────────────────

        def _goal_cb(self, _goal_request: Any) -> Any:
            """Accept every well-formed goal; rejection happens in execute_cb.

            The action-server contract makes goal_callback a fast yes/no;
            heavy work (skill download, capability check) belongs in the
            executor where we can surface a typed failure_reason on the
            Result message instead of refusing to even start the goal.
            """
            if self._estop_latched:
                # ROS 2 rejections carry no reason: without this line a reset
                # that cleared only the kernel looked like a silent dead runner
                # (2026-10-04 twin pass).
                self.get_logger().warning(
                    "rskill_runner.goal_rejected: e-stop latched (/openral/estop) — clear "
                    "it with `openral estop reset`; if the runner stays latched after a "
                    "reset, it holds a stop the kernel's release did not cover "
                    "(rskill_runner.estop_clear_refused)"
                )
                return GoalResponse.REJECT
            if self._unterminated_wrapped is not None:
                name, future = self._unterminated_wrapped
                if not future.done():
                    self.get_logger().error(
                        f"rskill_runner.goal_rejected: wrapped goal of {name!r} was never "
                        "confirmed ended after its cancel and may still be driving the robot; "
                        "stop it at its own server, or restart the whole deploy, first"
                    )
                    return GoalResponse.REJECT
                self._unterminated_wrapped = None
            if self._preload_in_flight.is_set():
                # Not accept-and-wait: acceptance is what arms the deadman
                # watchdog's first-chunk window, and a goal parked on
                # ``_execute_serial`` behind a multi-minute load would be
                # E-stopped for producing nothing. ROS 2 rejections carry no
                # reason, so the log line is the operator's only explanation.
                self.get_logger().warning(
                    "rskill_runner.goal_rejected: preload in flight — re-send once "
                    "rskill_runner.preload_done is logged"
                )
                return GoalResponse.REJECT
            return GoalResponse.ACCEPT

        def _accepted_cb(self, goal_handle: ServerGoalHandle) -> None:
            """Note the stops known when this goal was accepted, then start it.

            A busy executor starts it later: a stop and its reset in between end it too.
            """
            self._stops_at_accept[bytes(goal_handle.goal_id.uuid)] = self._stops_latched - int(
                self._estop_latched
            )
            goal_handle.execute()

        def _cancel_cb(self, _goal_handle: Any) -> Any:
            """Acknowledge a cancel; the executor drains."""
            with self._goal_lock:
                self._cancel_requested = True
            return CancelResponse.ACCEPT

        def _execute_cb(self, goal_handle: ServerGoalHandle) -> Any:
            """Serialize goal execution; see ``_execute_serial``.

            The reentrant action-server group lets a second goal's execute
            start while the first is still running — the lock makes it wait
            (accept/cancel/result stay live meanwhile), so exactly one goal
            ever touches the resident skill at a time.
            """
            # From its acceptance, so also through the wait for the previous goal.
            stops_known = self._stops_at_accept.pop(bytes(goal_handle.goal_id.uuid))
            with self._execute_serial:
                self._goal_stops_known = stops_known
                try:
                    return self._attach_failure_evidence(
                        self._note_grasp_hand(self._execute_locked(goal_handle))
                    )
                finally:
                    # HZ-0097-3 — the place declaration dies with the goal on
                    # EVERY exit, including one that never reaches
                    # `_reset_active_goal`: an exception escaping the execute
                    # callback (a skill resolver blowing up, say) makes rclpy
                    # abort the goal without unwinding the node's own per-goal
                    # state, and a declaration surviving that would arm an
                    # exemption for whatever runs next. Idempotent, so the
                    # normal path's retraction is not doubled.
                    self._goal_stops_known = None
                    self._retract_place_declaration()
                    self._retract_grasp_declaration()
                    if self.get_parameter("release_rskill_after_goal").value:
                        self._evict_resident_skill()

        def _execute_locked(self, goal_handle: ServerGoalHandle) -> Any:  # noqa: PLR0911, PLR0912, PLR0915  # reason: sequential goal-lifecycle handler — acquire → starting-pose → run, each with a typed failure branch that sets failure_reason + finalizes the goal; splitting the linear flow hurts readability
            """Run a single ExecuteRskill goal end-to-end (synchronously)."""
            from openral_core.exceptions import (
                ROSCapabilityMismatch,
                ROSConfigError,
                ROSError,
                ROSEStopRequested,
                ROSPerceptionStale,
                ROSPlanningError,
                ROSSafetyViolation,
            )
            from openral_msgs.action import ExecuteRskill
            from openral_observability import rskill_span

            req = goal_handle.request
            rskill_id = req.rskill_id
            revision = req.revision
            if not revision and rskill_id == str(self.get_parameter("preload_rskill_id").value):
                # An unpinned goal for the preloaded skill keeps the deploy profile's pin after
                # an eviction (`release_rskill_after_goal`) too, not the Hub head.
                revision = str(self.get_parameter("preload_rskill_revision").value or "")
            deadline_s = float(req.deadline_s)
            with self._goal_lock:
                self._active_goal = goal_handle
                self._active_skill_id = rskill_id
                self._active_skill_revision = revision
                self._chunks_published = 0
                self._cancel_requested = False
                self._object_not_found = None
                self._base_watch_epoch = None
                self._base_moved = None
                self._last_deadline_miss = None
                self._goal_evidence = None
                self._explained_drop = None
                self._goal_outcome_summary = ""
                self._goal_success_judge = None
                self._goal_home_condition = None
                self._goal_task_outcome = None
                self._goal_completed_by = ""
                self._goal_prompt = str(req.prompt)
                self._place_box = None
                self._retreat_by_ns = None
                # The HAL may have graded this prompt before the goal arrived: the reasoner
                # sets the active task first, and the runner's own publish of the same
                # prompt then changes nothing at the HAL.
                self._goal_scene_grade = goal_scene_grade(self._scene_grade, self._goal_prompt)
                self._goal_grade_frozen = False
                self._grasp_hand_note = ""
                self._goal_started_monotonic = time.monotonic()
            # Reward-gate signal: this instruction is now executing.
            self._publish_active_task(req.prompt)

            result = ExecuteRskill.Result()
            with self._task_outcome_stamped(
                rskill_span("rskill.execute", rskill_id=rskill_id), result
            ) as span:
                # Stamp the trace id on the result before any early-return
                # path so the caller can correlate even on failure.
                from openral_observability import propagation

                result.trace_id = propagation.current_traceparent() or ""

                try:
                    self._require_kernel()
                    # A NaN deadline would never lapse (every comparison is
                    # false); refuse it like any other unusable goal.
                    if not math.isfinite(deadline_s):
                        raise ROSConfigError(
                            f"ExecuteRskill.deadline_s must be finite; got {deadline_s!r}."
                        )
                    condition = self._resolve_success_condition(req)
                    if condition is not None and condition.arms_at_home:
                        self._goal_home_condition = condition  # judged from the joints
                    elif condition is not None:
                        self._goal_success_judge = SuccessJudge(condition)
                    # ADR-0097 — arm this goal's place declaration once the trace
                    # exists, so the declaration carries the id an incident review
                    # would look it up by. Every terminal path below runs through
                    # `_reset_active_goal`, which retracts it. A supplied declaration
                    # that does not validate refuses the goal (ROSConfigError, below).
                    invocation_id = bytes(goal_handle.goal_id.uuid).hex()
                    # Object grounding is for manipulation goals only: under object tracking
                    # (and in station mode) the manifest decides. A base-only skill (Nav2)
                    # arms no declaration, so no standing query rides it and nothing is
                    # waited for; a skill that grasps must name what it grasps.
                    tracking = self._object_tracking_mode() != "off"
                    goal_grasp = bool(getattr(req, "grasp_declaration_valid", False))
                    from_home = bool(getattr(req, "start_from_home", False))
                    home_arms = bool(self.get_parameter("home_arms").value)
                    self._goal_resolved = None
                    # Homing needs the manifest too: a base-only skill is classified (and
                    # homed before it drives) and a refused skill never moves the arms.
                    manifest = (
                        self._goal_manifest(rskill_id=rskill_id, revision=revision)
                        if tracking
                        or goal_grasp
                        or home_arms
                        or from_home
                        or self._station_nodes()
                        or self._station_service()
                        else None
                    )
                    wanted = station_perception_wanted(manifest) if manifest is not None else True
                    declare = not (tracking and wanted is False)
                    grasp = None
                    if not declare:
                        self.get_logger().info(
                            f"rskill_runner.declarations_skipped skill={rskill_id} "
                            "why=base_only: no grasp / place declaration, object query or "
                            "grounding wait for a skill that only drives the base"
                        )
                    else:
                        # Every refusal before anything is published or switched on.
                        # A goal judged on the arms being home (``arms_at_home``) grasps
                        # nothing: it need name no object, and a scene's or deploy's standing
                        # TARGET query is dropped from its declaration (the contact allowance
                        # stays). Else the tracker searched for an object the home prompt never
                        # touches and its unresolved query canceled the goal (aisle m53).
                        home_goal = self._goal_home_condition is not None
                        grasp = self._grasp_declaration_for(
                            req,
                            rskill_id=rskill_id,
                            require_queries=tracking and _grasps(manifest) and not home_goal,
                            budget_s=_resolved_deadline_s(deadline_s, manifest)[0],
                        )
                        if home_goal and grasp is not None:
                            from openral_core import ObjectRole

                            grasp = grasp.model_copy(
                                update={
                                    "target_queries": tuple(
                                        q
                                        for q in grasp.target_queries
                                        if q.role is not ObjectRole.TARGET
                                    )
                                }
                            )
                    # Station mode: perception on for an arm / gripper skill, off for a
                    # base-only one (before its goal is sent). Before the declarations: the
                    # tracker opens a declaration's queries, and starts their search timers,
                    # when the latched declaration arrives. A failed activation refuses the
                    # goal (ROSPerceptionStale).
                    self._station_perception_for(
                        rskill_id=rskill_id, manifest=manifest, goal_handle=goal_handle
                    )
                    # The arms to the manifest's home pose: before every drive (station mode),
                    # or when the reasoner asked (start_from_home). Before the declarations
                    # and the grounding wait, so the target is grounded with the arms clear.
                    if from_home or (wanted is False and home_arms):
                        if manifest is not None:
                            # The skill's own gates first: one the robot cannot run is
                            # refused before the arms move (no weights load here).
                            self._check_manifest(manifest)
                        self._move_arms_home(goal_handle, rskill_id, required=from_home)
                        # The home move streamed chunks; the policy's own first chunk is
                        # still to come. The deadman reopens its first-chunk window once on
                        # this (openral-pro#109: an 8 s stream e-stop during the warm-up).
                        warming = ExecuteRskill.Feedback()
                        warming.state = "warming"
                        try:
                            goal_handle.publish_feedback(warming)
                        except Exception as exc:  # reason: a concurrent cancel ends the goal
                            self.get_logger().debug(
                                f"rskill_runner: warming feedback skipped: {exc!s}"
                            )
                    if wanted and home_arms:
                        self._home_after_goal = goal_handle  # home again when this goal ends
                    # After the settle wait and the home move, right before this goal declares:
                    # from here a base move that retires an allowance ends the goal (issue
                    # #790). Earlier, an exit could only retire a previous goal's leftovers.
                    self._watch_base_motion(rskill_id, manifest)
                    if declare:
                        self._arm_place_declaration(
                            req,
                            rskill_id=rskill_id,
                            trace_id=result.trace_id,
                            invocation_id=invocation_id,
                        )
                        self._publish_armed_grasp(
                            grasp,
                            rskill_id=rskill_id,
                            trace_id=result.trace_id,
                            invocation_id=invocation_id,
                        )
                    # Issue #418: wait for the armed TARGET queries to ground; refuses the
                    # goal (ROSPerceptionStale) under grounding_required. Before the skill
                    # loads: no motion on a refusal, and the detector is not yet evicted.
                    self._await_grounding(goal_handle)
                    self._await_workspace_armed(goal_handle)
                    if self._end_stopped_before_skill(goal_handle, result, span):
                        # A stop during the wait ends the goal here: loading the skill
                        # first (minutes for a VLA) delayed it, and a cancel could then
                        # mask the object-not-found cause (#421 review).
                        return result
                    # `allow_hand_contacts` waives the planner's hand clearance: the runner
                    # sets it for its own move home (`_plan_arms_home`), never a caller.
                    if '"allow_hand_contacts"' in str(getattr(req, "goal_params_json", "")):
                        from openral_core.exceptions import ROSReasonerInvalidPlan

                        raise ROSReasonerInvalidPlan(
                            "goal_params.allow_hand_contacts is the runner's own setting for "
                            "its move home; send the goal without it."
                        )
                    # Single GPU-resident skill: evict-on-switch,
                    # reuse-on-match, else resolve + cache (see _acquire_skill).
                    skill = self._acquire_skill(
                        rskill_id=rskill_id,
                        revision=revision,
                        prompt=req.prompt,
                        prompt_metadata_json=req.prompt_metadata_json,
                        # Empty string when the goal carries no
                        # structured params (today's default; PR3 wires
                        # the LLM to populate it).
                        goal_params_json=getattr(req, "goal_params_json", ""),
                    )
                    if self._resident_key[:1] == (rskill_id,):
                        # An unpinned goal may reuse a pinned preload: chunks carry the
                        # revision that runs, not the empty request.
                        with self._goal_lock:
                            self._active_skill_revision = self._resident_key[1]
                    self._check_skill_control_rate(skill, span)
                except (
                    ROSConfigError,
                    ROSCapabilityMismatch,
                    ROSPerceptionStale,
                    ROSPlanningError,
                ) as exc:
                    span.record_exception(exc)
                    self.get_logger().error(
                        f"rskill_runner.goal_rejected: kind={type(exc).__name__} reason={exc!s}"
                    )
                    result.success = False
                    result.failure_reason = f"{type(exc).__name__}: {exc!s}"
                    result.failure_kind = _failure_kind_for_exception(exc)
                    self._finalize_goal(goal_handle, "abort", result)
                    self._reset_active_goal()
                    return result
                except Exception as exc:  # reason: loading weights is torch work too
                    # A CUDA OOM while building the policy (``to_empty`` / ``.to(device)``)
                    # is a raw torch error, not a ROSError. Uncaught it escaped the
                    # callback: rclpy aborted with an EMPTY Result (``failure_kind=0
                    # reason=''``) and the reasoner kept re-dispatching the same load.
                    # Same labelling as the step path (``_classify_runtime_failure``).
                    if isinstance(exc, ROSEStopRequested):
                        # An e-stop in the pre-skill move home or settle wait: the in-rollout
                        # safety_estop result, not an empty abort.
                        self._end_safety_stopped(goal_handle, result, span, exc)
                        return result
                    if isinstance(exc, ROSSafetyViolation):
                        raise  # CLAUDE.md §1: reaches the safety supervisor, never a reason
                    span.record_exception(exc)
                    if isinstance(exc, ROSError):  # typed, e.g. a resolver's ROSRuntimeError
                        _reason = f"{type(exc).__name__}: {exc!s}"
                        _failure_kind = _failure_kind_for_exception(exc)
                    elif (_missing := missing_resource_error(exc)) is not None:
                        # A missing repo, revision, file or rejected token: retrying cannot
                        # fix it, so the reasoner retires the skill. One that may clear by
                        # itself (Hub 5xx, timeout) stays FAILURE_UNKNOWN below.
                        _reason = f"ROSConfigError: {_missing!s}"
                        _failure_kind = _failure_kind_for_exception(_missing)
                    else:
                        _reason, _failure_kind = self._classify_runtime_failure(exc)
                    self.get_logger().error(
                        f"rskill_runner.load_failed: kind={type(exc).__name__} reason={exc!s}"
                    )
                    if _reason.startswith("ROSGPUMemoryError:"):
                        _release_after_load_oom(exc)
                    result.success = False
                    result.failure_reason = _reason
                    result.failure_kind = _failure_kind
                    self._finalize_goal(goal_handle, "abort", result)
                    self._reset_active_goal()
                    return result

                self._active_skill = skill

                # CLAUDE.md §3 — deadline fallback (mandatory). ``deadline_s<=0``
                # is the LLM's documented "use the skill manifest's default"
                # sentinel; resolve it to the manifest's ``latency_budget.
                # max_execution_s`` (else a global default) so a VLA goal — which
                # never self-terminates — is bounded and the reasoner can
                # re-evaluate the attempt instead of hanging forever.
                # A goal's own ``deadline_s`` is capped to the manifest's ``max_execution_s``.
                requested_s = deadline_s
                deadline_s, _from_manifest = _resolved_deadline_s(
                    deadline_s,
                    getattr(skill, "manifest", None),
                    getattr(self, "manifest", None),
                )
                if requested_s > 0.0 and deadline_s != requested_s:
                    self.get_logger().info(
                        f"deadline_s={requested_s:g} capped to manifest "
                        f"max_execution_s={deadline_s:g}",
                    )
                elif deadline_s != requested_s:
                    self.get_logger().info(
                        f"deadline_s={requested_s:g} → resolved to {deadline_s:.0f}s "
                        f"({'manifest max_execution_s' if _from_manifest else 'global default'}); "
                        "a VLA never self-terminates (CLAUDE.md §3)",
                    )

                # Move the HAL to the manifest's in-distribution ``starting_pose`` before the
                # first inference tick — a checkpoint trained from a specific pose otherwise
                # sees an OOD state and drifts joints into their stops. Prefer the MoveIt
                # approach skill (collision-free MoveGroup plan); otherwise interpolate through
                # the normal candidate_action -> kernel -> safe_action path. Both are fatal on
                # failure: a policy must never start from an unverified pose.
                #
                # Record wall-clock just before the move: /joint_states is timer-published
                # (~30 Hz) and world_state re-stamps each JointState with wall-clock ARRIVAL
                # time, so the aggregator cache can still hold the PRE-reset pose for up to one
                # publish period + DDS + cross-node latency after motion completes (stale first
                # observation → OOD → self-collision wedge). Gate the first tick on a
                # joint state stamped at/after this instant.
                # A policy trained on a twin without gravity feed-forward runs without it,
                # from its starting pose on (reached as it was in training); on again at
                # the goal's end (`_home_at_goal_end`), before the move home. Every goal says
                # which it wants: a switch missed earlier never carries into this one.
                self._switch_gravity_compensation(
                    enabled=getattr(getattr(skill, "manifest", None), "gravity_compensation", True)
                    is not False
                )
                starting_pose_wall_ns = time.time_ns()
                self._abandoned_plan_wait_s = 0.0
                self._hal.begin_goal()
                if self._apply_starting_pose_or_abort(
                    skill,
                    goal_handle,
                    result,
                    span=span,
                    starting_pose_wall_ns=starting_pose_wall_ns,
                ):
                    return result

                # Frame the episode on the bus so a dataset
                # recorder (DatasetRecorderBridge) / `openral record` can
                # segment a deploy session. PHASE_END is published in the
                # ``finally`` so every exit path (estop / error / cancel /
                # success / safety re-raise) closes the episode with the
                # resolved success flag.
                # A goal-built declaration's lifetime floor is its budget, which starts now,
                # after every pre-execution wait (a scene / approach one keeps its own). A wait
                # for an abandoned MoveIt plan, above or below, makes no contact allowance last
                # longer: the one of the starting pose is taken out again here.
                if goal_grasp:
                    self._extend_grasp_declaration(deadline_s - self._abandoned_plan_wait_s)
                episode_task = req.prompt or rskill_id
                self._publish_episode_start(task_string=episode_task)
                try:
                    try:
                        self._wait_for_abandoned_plans(skill, goal_handle)
                        exit_reason = self._run_until_done_or_deadline(
                            goal_handle=goal_handle,
                            skill=skill,
                            deadline_s=deadline_s,
                        )
                    except ROSEStopRequested as exc:
                        # Latched by /openral/estop or HAL.estop(), or a safety stop a
                        # wrapped goal's stop_check raised (after cancelling that goal).
                        self._note_unterminated_wrapped(skill)
                        self._end_safety_stopped(goal_handle, result, span, exc)
                        return result
                    except ROSSafetyViolation:
                        # Never convert a safety violation into a soft failure_reason
                        # (CLAUDE.md §1) — let it reach the safety-supervisor boundary.
                        raise
                    except ROSError as exc:
                        self._note_unterminated_wrapped(skill)
                        safety_reason = self._stop_reason()
                        if safety_reason is not None and not isinstance(exc, ROSConfigError):
                            # Such as the deadman's stop for a cancel that was not confirmed.
                            self._end_safety_stopped(
                                goal_handle,
                                result,
                                span,
                                ROSEStopRequested(
                                    f"safety stop latched ({safety_reason}): {exc!s}"
                                ),
                            )
                            return result
                        if self._cancel_requested or goal_handle.is_cancel_requested:
                            # A wrapped wait that gave up because the goal was
                            # cancelled (``ROSActionRskill.stop_check``) ends as a
                            # cancel, not an abort. What failed is not lost.
                            span.record_exception(exc)
                            self.get_logger().warning(
                                f"rskill_runner.failed_as_cancelled: {type(exc).__name__}: {exc!s}"
                            )
                            self._drain_and_idle_hold(skill)
                            self._end_cancelled(goal_handle, result, span)
                            return result
                        # A typed runtime failure during execution (e.g. a wrapped
                        # ros_action skill whose goal could not be built from
                        # malformed goal_params_json, an inference timeout, a planning
                        # error). Previously these escaped the callback and the goal
                        # aborted with an EMPTY failure_reason, so the reasoner could
                        # not replan. Surface the typed reason so the replanning ladder
                        # can act on it.
                        span.record_exception(exc)
                        _kind = type(exc).__name__
                        self.get_logger().error(
                            f"rskill_runner.execute_failed: kind={_kind} reason={exc!s}"
                        )
                        result.success = False
                        result.failure_reason = f"{_kind}: {exc!s}"
                        result.failure_kind = _failure_kind_for_exception(exc)
                        self._finalize_goal(goal_handle, "abort", result)
                        self._reset_active_goal()
                        return result
                    except Exception as exc:  # reason: torch inference
                        # errors (CUDA OOM, dtype/quantization mismatch) are raw
                        # RuntimeErrors, NOT ROSError subclasses, so they escaped the
                        # callback uncaught → rclpy aborted with an EMPTY Result and the
                        # reasoner saw ``status=6 reason=''`` (misread as an infeasible
                        # workspace). Label a typed reason so the ladder can act.
                        # ROSSafetyViolation is re-raised above, so it never reaches here.
                        span.record_exception(exc)
                        _reason, _failure_kind = self._classify_runtime_failure(exc)
                        self.get_logger().error(
                            f"rskill_runner.execute_failed: kind={type(exc).__name__} "
                            f"reason={exc!s}"
                        )
                        result.success = False
                        result.failure_reason = _reason
                        result.failure_kind = _failure_kind
                        self._finalize_goal(goal_handle, "abort", result)
                        self._reset_active_goal()
                        return result

                    # The result is decided below: a station exit recorded until now
                    # requested the cancel it ends on, never a success over it.
                    self._close_base_watch()

                    # The per-tick guard runs before each step, so a step already
                    # running when a stop latched (a wrapped wait, a slow policy) ends
                    # here. A latched stop outranks a cancel and a completion, as it does
                    # inside a wrapped wait: neither is reported over it.
                    safety_reason = self._safety_abort_reason()
                    if safety_reason is not None:
                        self._end_safety_stopped(
                            goal_handle,
                            result,
                            span,
                            ROSEStopRequested(
                                f"goal ended ({exit_reason}) while a safety stop was latched "
                                f"({safety_reason})"
                            ),
                        )
                        return result

                    # Honour cancel — drain then idle-hold (F1 design).
                    if self._cancel_requested or goal_handle.is_cancel_requested:
                        self._drain_and_idle_hold(skill)
                        self._end_cancelled(goal_handle, result, span)
                        return result

                    # A lapsed budget is a FAILURE, not a quiet success. Every
                    # exit from the loop used to be a bare `return`, so this
                    # fell through to `success = True` and the reasoner's
                    # replanning ladder never saw the miss (CLAUDE.md §3 —
                    # deadline fallback is mandatory). Aborted with a typed
                    # reason, matching the ROSError path the ladder already
                    # parses.
                    if exit_reason == "deadline":
                        _miss = self._last_deadline_miss
                        self._drain_and_idle_hold(skill)
                        result.success = False
                        # ``clock_stalled: …`` (a graph clock that stopped) or
                        # ``deadline_exceeded: …``; both are FAILURE_DEADLINE_MISSED.
                        result.failure_reason = (
                            f"{_miss.kind}: {_miss.detail}"
                            if _miss is not None
                            else f"deadline_exceeded: elapsed=?s budget={deadline_s:.1f}s"
                        )
                        result.failure_kind = ExecuteRskill.Result.FAILURE_DEADLINE_MISSED
                        if _miss is not None and _miss.kind == "clock_stalled":
                            self._name_refused_stall(result, _miss.stalled_s)
                        self._finalize_goal(goal_handle, "abort", result)
                        self._reset_active_goal()
                        return result

                    result.success = True
                    result.failure_reason = ""
                    result.failure_kind = ExecuteRskill.Result.FAILURE_NONE
                    result.outcome_summary = self._goal_outcome_summary
                    self._finalize_goal(goal_handle, "succeed", result)
                    self._reset_active_goal()
                    return result
                finally:
                    self._publish_episode_end(
                        task_string=episode_task, success=bool(result.success)
                    )

        # ── Internal helpers ─────────────────────────────────────────────────

        def _resolve_and_check_skill(
            self,
            *,
            rskill_id: str,
            revision: str,
            prompt: str,
            prompt_metadata_json: str,
            goal_params_json: str = "",
        ) -> rSkillBase:
            """Gate the manifest (``_resolve_and_gate``), then build and check the skill."""
            resolved = self._resolve_and_gate(rskill_id=rskill_id, revision=revision)
            return self._build_and_check(
                rskill_id=rskill_id,
                revision=revision,
                resolved=resolved,
                prompt=prompt,
                prompt_metadata_json=prompt_metadata_json,
                goal_params_json=goal_params_json,
            )

        def _resolve_and_gate(self, *, rskill_id: str, revision: str) -> ResolvedRskill | None:
            """Resolve the skill's manifest and run ``check_manifest_gates`` — nothing loads.

            Only a two-phase resolver (``TwoPhaseSkillResolver``: production's
            ``ManifestSkillResolver``, or anything exposing the same ``resolve``
            / ``build``) can be gated this early. An opaque callable resolver
            returns a built skill, so it returns ``None`` here and is gated after
            the build (``_check_resolved_skill``).
            """
            resolver = self._skill_resolver
            assert resolver is not None  # invariant set in on_configure
            if not isinstance(resolver, TwoPhaseSkillResolver):
                return None
            resolved = self._goal_resolved
            if resolved is None or (resolved.rskill_id, resolved.revision) != (rskill_id, revision):
                resolved = resolver.resolve(rskill_id=rskill_id, revision=revision)
            self._check_manifest(resolved.manifest)
            return resolved

        def _build_and_check(
            self,
            *,
            rskill_id: str,
            revision: str,
            resolved: ResolvedRskill | None,
            prompt: str,
            prompt_metadata_json: str,
            goal_params_json: str,
        ) -> rSkillBase:
            """Build the skill (from ``resolved`` when gated) and run the post-build checks.

            A skill a post-build check refuses is already configured + activated
            (weights loaded) and is never made resident, so it is shut down here
            (``_shutdown_skill``) or its VRAM leaks on every retry.
            """
            resolver = self._skill_resolver
            assert resolver is not None  # invariant set in on_configure
            if resolved is not None:
                assert isinstance(resolver, TwoPhaseSkillResolver)  # set by _resolve_and_gate
                skill = resolver.build(
                    resolved,
                    prompt=prompt,
                    prompt_metadata_json=prompt_metadata_json,
                    goal_params_json=goal_params_json,
                    description=self._description,
                )
            else:
                skill = resolver(
                    rskill_id=rskill_id,
                    revision=revision,
                    prompt=prompt,
                    prompt_metadata_json=prompt_metadata_json,
                    goal_params_json=goal_params_json,
                    description=self._description,
                    commercial_deployment=commercial_deployment_from_env(),
                    ros_node=self,
                )
            try:
                self._check_resolved_skill(rskill_id, skill, gated=resolved is not None)
            except Exception:
                _shutdown_skill(skill, self.get_logger(), why="refused")
                raise
            return skill

        def _check_manifest(self, manifest: RSkillManifest) -> None:
            """``check_manifest_gates`` against this runner's robot, deployment and scene."""
            assert self._description is not None  # invariant from on_configure
            scene_convention = str(self.get_parameter("gripper_convention").value or "")
            check_manifest_gates(
                manifest,
                description=self._description,
                commercial_deployment=commercial_deployment_from_env(),
                scene_gripper_convention=scene_convention or None,
            )
            refusal = self._base_motion_refusal
            ros = manifest.ros_integration
            if refusal and ros is not None and ros.moves_base_itself:
                from openral_core.exceptions import ROSCapabilityMismatch

                raise ROSCapabilityMismatch(f"rSkill {manifest.name!r} refused: {refusal}")

        def _check_resolved_skill(self, rskill_id: str, skill: Any, *, gated: bool) -> None:
            """Post-build checks: the rSkillBase contract, the gates if not yet run, ACTIVE state.

            A skill from an opaque resolver gets ``check_manifest_gates`` here
            when it carries a manifest. A code-built skill without one has only
            its ``info`` to go on, so the kind rule cannot apply: it must declare
            ``role: s1``, and its embodiment tags (when it declares any) must
            intersect the robot's — a robot that declares none matches none,
            as on the manifest path.
            """
            from openral_core import RSkillManifest as _Manifest
            from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError
            from openral_core.schemas import RSkillState

            assert self._description is not None  # invariant from on_configure
            # `.info` is the rSkillBase contract, so its absence means the
            # resolver returned something that is not a runtime skill at all.
            # Dereferencing it raised a bare AttributeError, which escapes the
            # ROSError surface and reaches the operator as an ABORTED goal with
            # an EMPTY failure_reason and failure_kind 0 — no typed cause for
            # the reasoner's replanning ladder either (CLAUDE.md §5).
            info = getattr(skill, "info", None)
            if info is None:
                raise ROSConfigError(
                    f"resolver returned {type(skill).__name__} for "
                    f"rskill_id={rskill_id!r}, which has no `.info` and is "
                    "therefore not an rSkillBase; a resolver must return a "
                    "configured, activated runtime skill"
                )
            if not gated:
                manifest = getattr(skill, "manifest", None)
                if isinstance(manifest, _Manifest):
                    self._check_manifest(manifest)
                else:
                    if info.role != "s1":
                        raise ROSCapabilityMismatch(
                            f"skill {rskill_id!r} declares role={info.role!r}; "
                            "only s1 skills run on the ExecuteRskill path"
                        )
                    tags = set(info.embodiment_tags or [])
                    allowed = set(self._description.capabilities.embodiment_tags or [])
                    if tags and not tags & allowed:
                        raise ROSCapabilityMismatch(
                            f"skill embodiment_tags {sorted(tags)!r} disjoint from "
                            f"robot embodiment_tags {sorted(allowed)!r}"
                        )

            # Hand-validate that the skill is in a runnable state. The
            # resolver is expected to have driven `configure` + `activate`;
            # anything else is a contract violation we surface as a typed
            # error so the goal fails fast.
            if info.state is not RSkillState.ACTIVE:
                raise ROSConfigError(
                    f"resolver returned skill in state {info.state!r}; "
                    "expected ACTIVE — drive configure() + activate() first"
                )

        def _resolve_inference_labels(
            self, skill: rSkillBase
        ) -> tuple[str, str | None, int | None]:
            """Resolve engine + device + consumed-per-inference for the chunk span.

            Engine comes from the manifest runtime (torch / onnx / tensorrt);
            device from the policy adapter (lerobot ``.device`` convention);
            the third element is the manifest's ``n_action_steps`` — the
            number of actions the robot consumes before the next VLA
            inference, which is what ``inference.chunk_size`` means. All
            best-effort — a missing attribute renders "—" on the dashboard.
            """
            _manifest = getattr(skill, "manifest", None)
            _runtime = getattr(_manifest, "runtime", None)
            engine = str(getattr(_runtime, "value", _runtime) or "") or "torch"
            from openral_rskill._vla_core import resolve_inference_engine

            engine = resolve_inference_engine(skill, engine)
            _adapter = getattr(skill, "_adapter", None)
            _device = getattr(_adapter, "device", None) or getattr(skill, "device", None)
            consumed = getattr(_manifest, "n_action_steps", None) or getattr(
                _manifest, "chunk_size", None
            )
            return engine, (str(_device) if _device is not None else None), consumed

        def _new_execution_budget(self, budget_s: float) -> ExecutionBudget:
            """An ``ExecutionBudget`` on this node's clock (graph clock under ``use_sim_time``).

            ``use_sim_time`` is re-read per goal, so a node switched off sim time
            mid-session goes back to ``time.monotonic()``.
            """
            return node_execution_budget(self, budget_s)

        def _deadline_lapsed(self, budget: ExecutionBudget, chunks: int) -> bool:
            """Return True once the execution budget has lapsed, reporting the miss.

            Reports the REAL elapsed time rather than the budget — a blocking ``skill.step()``
            can overshoot a lot (144.5 s against a 45 s budget on the SO-101 bench, since the
            budget is only tested between steps) and rounding down to the limit would hide
            that. Emits ``openral.event.deadline_missed`` (dashboard-counted) and stashes the
            miss so the goal's ``failure_reason`` can quote it. A ``clock_stalled`` miss (the
            graph clock stopped advancing under ``use_sim_time``) is reported the same way,
            with its own log line and ``miss.kind`` on the span event.

            Args:
                budget: The goal's ``ExecutionBudget`` (``budget_s <= 0`` disables the check).
                chunks: Chunks published so far, for the operator log.

            Returns:
                ``True`` if the budget has lapsed and the loop must stop.
            """
            miss = budget.check()
            if miss is None:
                return False
            self._report_miss(
                miss, budget.budget_s, budget.on_graph_clock, chunks, "rskill.execute"
            )
            return True

        def _goal_deadline_lapsed(self, budget: ExecutionBudget, chunks: int) -> bool:
            """The goal's budget or its grasp declaration has lapsed (reported).

            A graded, released placement backing out (`_start_retreat`) is past both: its
            own window (`retreat_wait_s`, on the graph clock, ended before the declaration
            lapses) replaces them, and only the budget's wall backstops still apply, so a
            stalled or crawling `/clock` still ends it.
            """
            if self._retreat_by_ns is None:
                return self._deadline_lapsed(budget, chunks) or self._grasp_declaration_lapsing(
                    chunks
                )
            miss = budget.wall_check()
            if miss is None:
                return False
            self._report_miss(
                miss, budget.budget_s, budget.on_graph_clock, chunks, "rskill.execute"
            )
            return True

        def _grasp_allowance_lapsing(self) -> bool:
            """Whether the grasp declaration in force is within its expiry margin (no report)."""
            from openral_rskill.execution_budget import declaration_expiry_miss

            decl = self._active_grasp_declaration
            return decl is not None and (
                declaration_expiry_miss(
                    target_id=str(decl.target_id),
                    stamp_ns=int(decl.stamp_ns),
                    timeout_s=float(decl.timeout_s),
                    now_ns=int(self.get_clock().now().nanoseconds),
                )
                is not None
            )

        def _grasp_declaration_lapsing(self, chunks: int) -> bool:
            """Return True once the goal's grasp declaration is about to expire, reporting it.

            The kernel drops the declaration's contact exemption at its expiry, and a goal
            still running then fails as a collision the reasoner cannot explain (pro#51: the
            fingers mid-retry 11 mm into the carton, e-stopped 0.4 s after the drop). The goal
            ends first, as the same ``deadline_exceeded`` miss a lapsed budget is
            (``declaration_expiry_miss``), on the clock that stamped the declaration.
            """
            from openral_rskill.execution_budget import declaration_expiry_miss, graph_clock_fn

            decl = self._active_grasp_declaration
            if decl is None:
                return False
            miss = declaration_expiry_miss(
                target_id=str(decl.target_id),
                stamp_ns=int(decl.stamp_ns),
                timeout_s=float(decl.timeout_s),
                now_ns=int(self.get_clock().now().nanoseconds),
            )
            if miss is None:
                return False
            self._report_miss(
                miss,
                float(decl.timeout_s),
                graph_clock_fn(self) is not None,
                chunks,
                "rskill.execute:grasp_declaration",
            )
            return True

        def _report_miss(
            self, miss: Any, deadline_s: float, on_graph_clock: bool, chunks: int, operation: str
        ) -> None:
            """Log, trace and stash one miss as the goal's ``FAILURE_DEADLINE_MISSED`` evidence."""
            from openral_observability import semconv
            from opentelemetry import trace

            self.get_logger().warning(f"rskill_runner.{miss.kind}: {miss.detail} chunks={chunks}")
            trace.get_current_span().add_event(
                semconv.EVENT_DEADLINE_MISSED,
                {
                    "elapsed_s": round(miss.elapsed_s, 1),
                    "budget_s": deadline_s,
                    "miss.kind": miss.kind,
                    "on_graph_clock": on_graph_clock,
                },
            )
            self._last_deadline_miss = miss
            from openral_core import TimeoutEvidence
            from openral_msgs.action import ExecuteRskill

            self._goal_evidence = (
                int(ExecuteRskill.Result.FAILURE_DEADLINE_MISSED),
                TimeoutEvidence(
                    operation=f"{operation}:{miss.kind}",
                    deadline_s=deadline_s,
                    elapsed_s=max(miss.elapsed_s, 0.0),
                ).model_dump_json(),
            )

        def _run_until_done_or_deadline(  # noqa: PLR0911, PLR0912, PLR0915  # reason: one tick loop — safety/cancel/deadline gates, inference span, dispatch, feedback, pacing
            self,
            *,
            goal_handle: ServerGoalHandle,
            skill: rSkillBase,
            deadline_s: float,
        ) -> str:
            """Drive ``skill.step(snapshot)`` until done / cancelled / deadline.

            Returns:
                Why the loop exited — ``"completed"`` (``ROSRskillGoalSatisfied``, or an
                open-loop VLA ran to the caller's satisfaction), ``"deadline"`` (budget lapsed),
                or ``"cancelled"``. Distinct outcomes matter: on the SO-101 bench a 144.5 s
                first inference against a resolved 45 s budget must not report
                ``success=True`` — the reasoner's replanning ladder needs the deadline signal
                (CLAUDE.md §3, "deadline fallback mandatory").

            Note:
                Budget is checked *between* steps, so a blocking ``skill.step()`` can overrun it
                by up to one step duration. Reported ``elapsed_s`` is the true elapsed time, not
                the budget, so the overrun stays visible.

            Skips per-stage timing; staleness is read from the aggregator snapshot, not a
            ``WorldStateStamped`` typed array.
            """
            from openral_core.exceptions import (
                ROSDeadlineMissed,
                ROSError,
                ROSEStopRequested,
                ROSRskillGoalSatisfied,
                ROSSafetyViolation,
            )
            from openral_msgs.action import ExecuteRskill
            from openral_observability import inference_span

            assert self._aggregator is not None  # invariant set in on_configure
            assert self._hal is not None

            rate_hz = self._control_rate_hz()
            period_s = 1.0 / max(rate_hz, 1.0)
            budget = self._new_execution_budget(deadline_s)
            budget_wall_start_ns = time.time_ns()  # the deadman counts a result-only bound here
            from openral_rskill.ros_action_rskill import ROSActionRskill

            if isinstance(skill, ROSActionRskill):
                # A wrapped result-only goal (Nav2) blocks inside one ``step()``,
                # where this loop cannot check a safety stop, cancel or the budget;
                # hand all three in. A safety stop first: the wrapped server may be
                # driving the robot itself, so the stop must end its goal (the skill
                # cancels it and waits for the server to confirm), not only latch here.
                def _goal_ended() -> str | None:
                    safety_reason = self._safety_abort_reason()
                    if safety_reason is not None:
                        # Typed, so the cause reaches the runner as the stop it is,
                        # whatever the latch reads by the time the cancel is confirmed.
                        raise ROSEStopRequested(
                            f"safety stop latched ({safety_reason}) while waiting on the "
                            "wrapped goal"
                        )
                    if self._cancel_requested or goal_handle.is_cancel_requested:
                        return "cancel requested"
                    miss = budget.check()
                    if miss is None and self._grasp_declaration_lapsing(chunk_index):
                        miss = self._last_deadline_miss
                    return None if miss is None else f"{miss.kind}: {miss.detail}"

                skill.stop_check = _goal_ended
                skill.while_waiting = None
                skill.report_unconfirmed_cancel = None
                if skill.result_only:
                    announced = self._result_only_goal(
                        goal_handle,
                        str(skill.name),
                        float(budget.wall_bound_s),
                        wall_start_ns=budget_wall_start_ns,
                    )
                    skill.while_waiting = self._announce_result_only_goal(announced)
                    skill.report_unconfirmed_cancel = partial(
                        self._report_unconfirmed_cancel, announced
                    )
                    self._require_deadman(announced)

            def _grasp_lapsing() -> bool:
                # A placement backing out is past its declaration (`_goal_deadline_lapsed`).
                return self._retreat_by_ns is None and self._grasp_declaration_lapsing(chunk_index)

            # Absolute deadlines absorb tick work into the configured period.
            chunk_index, next_tick_deadline = 0, time.perf_counter()
            skill_info = getattr(skill, "info", None)
            skill_role = str(getattr(skill_info, "role", "")) if skill_info is not None else ""
            # Resolve inference engine + device once so the dashboard's Inference
            # card + the `inference.engine`/`inference.device` Identity latches
            # populate (best-effort — omitted attrs render "—").
            inference_engine, inference_device, consumed_per_inference = (
                self._resolve_inference_labels(skill)
            )
            while True:
                # The safety seam, not just the ``/openral/estop`` latch. A
                # single-slot policy publishes one chunk per tick, so
                # ``ROSPublishingHAL`` never enters its atomic-group apply-wait
                # and the check added there never runs: a latched kernel drops
                # every chunk in silence while this loop happily ticks on to the
                # execution budget, and the goal aborted as
                # ``deadline_exceeded`` / FAILURE_DEADLINE_MISSED. Same seam,
                # checked one layer up, so the safety stop is named on the
                # grouped AND the ungrouped dispatch path.
                self._raise_if_safety_aborted(f"about to dispatch inference tick {chunk_index + 1}")
                if self._cancel_requested or goal_handle.is_cancel_requested:
                    return "cancelled"
                if self._complete_requested:  # logged by `_on_complete`
                    self._goal_completed_by = "checker"
                    return "completed"
                if self._goal_deadline_lapsed(budget, chunk_index):
                    return "deadline"

                snapshot = self._aggregator.snapshot()
                # Issue #635: once the goal's `end_on_success` condition has settled the
                # policy is done, so the goal ends here instead of on its budget. A scene
                # that grades the goal's prompt decides instead: its success grade ends it.
                # Placed but still held: the arms stop now, only the grip follows the policy
                # (`_release_wait_over`), and the goal ends on the release or its wait.
                if self._goal_done(snapshot.tracked_objects, skill):
                    return "completed"
                # Wrap inference so the Inference card and the rskill.id /
                # rskill.role identity latches both populate. The store's
                # `_HEADLINE_FAMILIES` maps `rskill.chunk_inference`
                # (semconv.SPAN_RSKILL_CHUNK_INFERENCE) → the
                # Inference card; `_IDENTITY_KEYS` latches `rskill.id` /
                # `rskill.role` regardless of which span carries them.
                # `inference_span(**attrs)` prefixes kwargs with
                # ``inference.`` — set the literal rskill.* keys directly
                # via `set_attribute` so they keep their dotted names.
                span_context = (
                    inference_span(
                        chunk_index=chunk_index,
                        engine=inference_engine,
                        device=inference_device,
                    )
                    if inference_device
                    else inference_span(chunk_index=chunk_index, engine=inference_engine)
                )
                with span_context as inf_span:
                    if self._active_skill_id:
                        inf_span.set_attribute("rskill.id", self._active_skill_id)
                    if skill_role:
                        inf_span.set_attribute("rskill.role", skill_role)
                    try:
                        step_result = skill.step(snapshot)
                    except ROSRskillGoalSatisfied as completion:
                        # Wrapped-ROS rSkills (kind: ros_action / ros_service)
                        # raise this AFTER the measured joints reached the last
                        # waypoint (trajectory mode) or AFTER the wrapped server's
                        # result has been awaited (result-only mode, e.g.
                        # Nav2). It is a success signal, not an error — break
                        # the loop and let the caller close the goal with
                        # success=True. Logged so traces show why the loop
                        # exited.
                        self.get_logger().info(
                            f"rskill_runner.rskill_goal_satisfied "
                            f"rskill={self._active_skill_id}: {completion!s}"
                        )
                        self._goal_outcome_summary = str(completion)[:_OUTCOME_SUMMARY_MAX_CHARS]
                        self._goal_completed_by = "skill"
                        inf_span.set_attribute("rskill.completion", "goal_satisfied")
                        return "completed"
                    except ROSSafetyViolation:
                        raise
                    except ROSError as exc:
                        # The end of the grasp allowance as a plan failed is why the goal ends.
                        if (
                            not isinstance(skill, ROSActionRskill)
                            or isinstance(exc, ROSDeadlineMissed | ROSConfigError)
                            or not _grasp_lapsing()
                        ):
                            raise
                        self.get_logger().warning(
                            "rskill_runner.plan_failed as the grasp allowance ended: "
                            f"{type(exc).__name__}: {exc!s}"
                        )
                        inf_span.record_exception(exc)
                        self._note_unterminated_wrapped(skill)
                        return "deadline"
                    # ``step()`` may return a single ``Action``
                    # (legacy single-surface rskills) or ``list[Action]``
                    # (slot-dispatched multi-surface output, e.g. the
                    # RoboCasa pi0.5 cartesian-delta + gripper + body-twist
                    # split). Normalise to a list and emit one ActionChunk
                    # per entry; they inherit the same OTel trace_id by
                    # construction (the span context is set in
                    # ``inference_span``, which envelops every
                    # ``send_action`` call below).
                    actions = list(step_result) if isinstance(step_result, list) else [step_result]
                    inf_span.set_attribute("inference.actions_emitted", len(actions))
                    # Manifest `n_action_steps` is the truth; `horizon` is the
                    # fallback for manifest-less skills (in-tree test rSkills,
                    # single-step adapters) where the two coincide. Dropping it
                    # renders "—" on the Inference card for a value we know.
                    if _cs := consumed_per_inference or (actions[0].horizon if actions else None):
                        inf_span.set_attribute("inference.chunk_size", int(_cs))
                # A stop and its reset may both have landed while the step computed.
                self._raise_if_safety_aborted(f"about to send inference tick {chunk_index + 1}")
                # So may a cancel or the end of the grasp allowance: a MoveIt step plans for
                # seconds, and nothing of that plan goes out then.
                if self._cancel_requested or goal_handle.is_cancel_requested:
                    return "cancelled"
                if _grasp_lapsing():
                    return "deadline"
                # Stamp every slot chunk of THIS tick with the same
                # 1-based tick index (read by ROSPublishingHAL via its
                # tick_index_getter) so the dataset recorder groups them.
                self._current_tick_index = self._next_tick_index
                self._next_tick_index += 1
                self._send_tick(actions)
                chunk_index += 1

                feedback = ExecuteRskill.Feedback()
                feedback.progress = budget.progress()
                feedback.state = "executing"
                feedback.chunk_index = chunk_index
                feedback.chunks_total = 0  # unknown — rskills are open-loop
                try:
                    goal_handle.publish_feedback(feedback)
                except Exception as exc:  # reason: a concurrent cancel
                    # can move the goal terminal mid-tick; publishing feedback on it
                    # raises. Stop the loop cleanly and let the caller finalize.
                    self.get_logger().debug(
                        f"rskill_runner: publish_feedback skipped (goal not active): {exc!s}"
                    )
                    return "cancelled"

                next_tick_deadline = _pace_tick(next_tick_deadline, period_s)

        def _apply_starting_pose_or_abort(
            self,
            skill: Any,
            goal_handle: Any,
            result: Any,
            *,
            span: Any,
            starting_pose_wall_ns: int,
        ) -> bool:
            """Run the whole starting-pose preamble; abort the goal on failure.

            Moves the HAL to the manifest ``starting_pose``, then waits for the
            first matching ``/joint_states`` frame published after the motion began.

            Args:
                skill: The resolved rSkill whose manifest carries ``starting_pose``.
                goal_handle: The in-flight goal, finalized here on abort.
                result: The ``ExecuteRskill.Result`` to stamp on abort.
                span: The active ``rskill.execute`` span; a safety abort is
                    recorded on it so the trace shows the cause.
                starting_pose_wall_ns: Freshness cut-off for pose verification.

            Returns:
                ``True`` when the goal was aborted (the caller returns
                ``result`` immediately), ``False`` to proceed with execution.
            """
            from openral_core.exceptions import ROSError, ROSEStopRequested, ROSSafetyViolation

            try:
                failure = self._apply_starting_pose(skill, goal_handle)
                if failure is None:
                    if self._wait_for_starting_pose(skill, goal_handle, starting_pose_wall_ns):
                        return False
                    from openral_msgs.action import ExecuteRskill

                    failure = (int(ExecuteRskill.Result.FAILURE_CANCELLED), "cancelled")
            except ROSEStopRequested as exc:
                # A safety stop latched while the preamble was blocked — inside
                # the MoveIt approach replay or the post-reset joint-state wait.
                # Same Result shape as the in-rollout handler in
                # ``_execute_locked``, so the reasoner reads one contract
                # however far into the goal the stop landed. Without this the
                # raise escaped the execute callback and rclpy aborted the goal
                # with a DEFAULT (empty) Result: ``status=6 reason=''``.
                span.record_exception(exc)
                self.get_logger().error(f"rskill_runner.starting_pose_safety_abort: {exc!s}")
                result.success = False
                result.failure_reason = f"safety_estop:{exc!s}"
                result.failure_kind = _failure_kind_for_exception(exc)
                self._finalize_goal(goal_handle, "abort", result)
                self._reset_active_goal()
                return True
            except ROSSafetyViolation:
                raise
            except ROSError as exc:
                failure = (_failure_kind_for_exception(exc), f"{type(exc).__name__}: {exc!s}")
            failure_kind, reason = failure
            from openral_msgs.action import ExecuteRskill

            if failure_kind == int(ExecuteRskill.Result.FAILURE_CANCELLED):
                self._drain_and_idle_hold(skill)
                self._end_cancelled(goal_handle, result, span)
                return True
            self.get_logger().error(f"rskill_runner.starting_pose_failed: {reason}")
            result.success = False
            result.failure_reason = reason
            result.failure_kind = failure_kind
            self._finalize_goal(goal_handle, "abort", result)
            self._reset_active_goal()
            return True

        def _end_cancelled(self, goal_handle: Any, result: Any, span: Any) -> None:
            """End a cancelled goal (``FAILURE_CANCELLED``, or its typed cause).

            ``FAILURE_OBJECT_NOT_FOUND`` when the tracker exhausted the goal's object
            (issue #418), ``FAILURE_RUNTIME_ERROR`` when the base moved under an arm skill
            (issue #790): the causes of those cancels. A latched stop outranks them all: only a
            person's reset lets the robot go on.
            """
            from openral_msgs.action import ExecuteRskill

            result.success = False
            not_found = self._object_not_found
            base_moved = self._base_moved
            safety_reason = (
                self._stop_reason() if base_moved is None else self._safety_abort_reason()
            )
            if safety_reason is not None:
                # The kernel can latch a stop a millisecond after the exit that ended this goal
                # (the hand already in a contact the retired allowance covered): the stop is
                # the result, never "nothing is latched" (issue #790).
                from openral_core.exceptions import ROSEStopRequested

                self._end_safety_stopped(
                    goal_handle,
                    result,
                    span,
                    ROSEStopRequested(
                        f"{base_moved or 'cancelled'!s}; then a safety stop ({safety_reason})"
                    ),
                )
                return
            if base_moved is not None:
                # The kernel retired this goal's allowances for base motion (issue #790): a
                # typed runtime failure the reasoner reads with its evidence, not a cancel.
                span.record_exception(base_moved)
                result.failure_reason = f"{type(base_moved).__name__}: {base_moved!s}"
                result.failure_kind = ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
                self._finalize_goal(goal_handle, "abort", result)
            elif not_found is not None:
                # The reasoner abandoned this goal's object; a typed failure, recorded on
                # this goal's rskill.execute span. Only this cancel cause: a
                # ROSObjectNotInMemory raised elsewhere stays FAILURE_PERCEPTION_STALE
                # (_failure_kind_for_exception).
                span.record_exception(not_found)
                result.failure_reason = f"{type(not_found).__name__}: {not_found!s}"
                result.failure_kind = ExecuteRskill.Result.FAILURE_OBJECT_NOT_FOUND
                self._finalize_goal(goal_handle, "abort", result)
            else:
                result.failure_reason = "cancelled"
                result.failure_kind = ExecuteRskill.Result.FAILURE_CANCELLED
                self._finalize_goal(goal_handle, "canceled", result)
            self._reset_active_goal()

        def _end_safety_stopped(
            self, goal_handle: Any, result: Any, span: Any, exc: BaseException
        ) -> None:
            """End the goal as a safety stop: the one ``FAILURE_SAFETY_ESTOP`` result shape."""
            span.record_exception(exc)
            self.get_logger().error(f"rskill_runner.safety_abort: {exc!s}")
            result.success = False
            result.failure_reason = f"safety_estop:{exc!s}"
            result.failure_kind = _failure_kind_for_exception(exc)
            self._finalize_goal(goal_handle, "abort", result)
            self._reset_active_goal()

        def _note_unterminated_wrapped(self, skill: Any) -> None:
            """Remember a wrapped goal whose cancel was never confirmed (see ``_goal_cb``)."""
            future = getattr(skill, "unterminated_result_future", None)
            if future is not None and not future.done():
                self._unterminated_wrapped = (str(getattr(skill, "name", "?")), future)

        def _end_stopped_before_skill(self, goal_handle: Any, result: Any, span: Any) -> bool:
            """End a goal stopped before its skill loaded; ``True`` when it was ended.

            An e-stop is the in-rollout ``safety_estop`` result, a cancel ``_end_cancelled``'s.
            Nothing has been commanded yet, so there is nothing to drain.
            """
            from openral_core.exceptions import ROSEStopRequested

            if self._goal_stopped():
                self._end_safety_stopped(
                    goal_handle,
                    result,
                    span,
                    ROSEStopRequested("e-stop latched before the skill loaded"),
                )
                return True
            if self._cancel_requested or goal_handle.is_cancel_requested:
                self._end_cancelled(goal_handle, result, span)
                return True
            return False

        def _finalize_goal(
            self, goal_handle: ServerGoalHandle, transition: str, result: Any = None
        ) -> None:
            """Apply a terminal goal transition, tolerating a racing goal state.

            A manipulation goal's move home (``_home_at_goal_end``) runs first, while the goal
            is still active: a safety stop during it becomes this goal's result
            (``safety_estop:``, as a stop in the rollout does) and the transition an abort,
            instead of escaping after the goal has already succeeded.

            ``transition`` is ``abort`` / ``succeed`` / ``canceled``.
            The reasoner cancels an in-flight goal at the patience ceiling (and may
            re-dispatch); if that lands mid-tick, rclpy has already advanced the goal
            state and the transition raises ``RCLError: Failed to update goal state:
            goal_handle attempted invalid transition from state EXECUTING``. That error
            was escaping the execute callback uncaught, so rclpy aborted the goal with a
            DEFAULT (empty) Result — the reasoner then saw ``status=6 reason=''``. Make
            the transition best-effort so the populated Result is still returned.
            """
            if result is not None:
                transition = self._home_before_final(result, transition)
                if transition == "succeed" and goal_handle.is_cancel_requested:
                    # Cancelled while the goal-end home ran: the accepted cancel is answered.
                    from openral_msgs.action import ExecuteRskill

                    result.success = False
                    result.failure_reason = "cancelled"
                    result.failure_kind = ExecuteRskill.Result.FAILURE_CANCELLED
                    transition = "canceled"
            try:
                getattr(goal_handle, transition)()
            except Exception as exc:  # reason: RCLError on a racing goal state
                self.get_logger().warning(
                    f"rskill_runner: goal.{transition}() skipped (racing goal state): {exc!s}"
                )

        @staticmethod
        def _classify_runtime_failure(exc: BaseException) -> tuple[str, int]:
            """Classify a raw non-``ROSError`` execution failure.

            ``skill.step`` runs torch inference, so a CUDA OOM (``torch.cuda.OutOfMemoryError``)
            or a dtype/quantization mismatch surfaces as a plain ``RuntimeError`` — not a
            ``ROSError`` — and would otherwise escape into an empty-reason abort. Labels
            the common cases so the replanning ladder (and the operator) can act on the real
            cause instead of misreading it as a workspace/infeasibility failure.

            Returns:
                ``(failure_reason, failure_kind)`` from ONE message probe, so the string and the
                uint8 can never disagree: recognised torch failures name a ``ROSRuntimeError``
                subclass (``FAILURE_RUNTIME_ERROR``); anything unrecognised keeps its concrete
                type name (``FAILURE_UNKNOWN`` — never entered the OpenRAL exception surface).
            """
            from openral_msgs.action import ExecuteRskill

            text = str(exc)
            low = text.lower()
            if (
                "out of memory" in low
                or "outofmemory" in type(exc).__name__.lower()
                or re.search(r"\b(cublas_status_alloc_failed|cudaerrormemoryallocation)\b", low)
            ):
                return f"ROSGPUMemoryError: {text}", int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR)
            if "must have the same dtype" in low or "quantiz" in low:
                return f"ROSQuantizationError: {text}", int(
                    ExecuteRskill.Result.FAILURE_RUNTIME_ERROR
                )
            return f"{type(exc).__name__}: {text}", int(ExecuteRskill.Result.FAILURE_UNKNOWN)

        @staticmethod
        def _label_runtime_failure(exc: BaseException) -> str:
            """Typed ``failure_reason`` for a raw non-``ROSError`` execution failure.

            Thin projection of ``_classify_runtime_failure`` — kept so the
            string label has a single call site to read and the kind can never be
            computed from a different probe than the prose.
            """
            return RskillRunnerNode._classify_runtime_failure(exc)[0]

        def _wait_for_starting_pose(
            self,
            skill: Any,
            goal_handle: Any,
            starting_pose_wall_ns: int,
        ) -> bool:
            """Require a fresh observed starting pose before policy inference.

            Only a measured frame counts: the aggregator's ``fresh_joint_state`` (never the
            zeros ``snapshot`` substitutes before the first reading, so a near-zero pose is
            not "verified" by an arm nobody measured). When the newest frame at the timeout
            is fresh and stamped after the move ended and still misses, the goal fails
            ``ROSRuntimeError`` naming each joint, its residual and its tolerance
            (``starting_pose_misses``, also stamped as ``ControllerEvidence``
            ``state=starting_pose_not_reached``); otherwise (no fresh frame, or the stream
            stalled) it is ``ROSPerceptionStale``.
            """
            manifest = getattr(skill, "manifest", None)
            pose = getattr(manifest, "starting_pose", None) if manifest is not None else None
            if not pose:
                return True
            if self._aggregator is None:
                return True
            from openral_core import ControllerEvidence
            from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError
            from openral_msgs.action import ExecuteRskill

            assert self._description is not None
            names = [joint.name for joint in self._description.joints]
            bounds = self._starting_pose_bounds()
            description = self._description
            timeout_s = float(self.get_parameter("action_applied_timeout_s").value)
            # The move has returned: a residual is only the arm's if measured after now.
            move_ended_ns = time.time_ns()
            deadline = time.monotonic() + timeout_s
            last_miss: tuple[list[float], list[float]] | None = None
            while time.monotonic() < deadline:
                self._raise_if_safety_aborted("waiting for starting_pose verification")
                if self._cancel_requested or goal_handle.is_cancel_requested:
                    return False
                # No snapshot(): it opens a span per call, one every 5 ms poll.
                js = self._aggregator.fresh_joint_state()
                last_miss = None
                if js is not None and int(js.stamp_ns) >= starting_pose_wall_ns:
                    measured = self._joint_positions_in_manifest_order(js, names)
                    # A slot-subset pose holds the other joints at their measured value.
                    target = expand_starting_pose(pose, manifest, description, measured)
                    if starting_pose_reached(measured, target, bounds):
                        self.get_logger().info(
                            "rskill_runner.starting_pose_verified "
                            f"(age_ms={(time.time_ns() - int(js.stamp_ns)) / 1e6:.1f})"
                        )
                        return True
                    if int(js.stamp_ns) >= move_ended_ns:
                        last_miss = (measured, target)
                time.sleep(0.005)
            if last_miss is None:
                raise ROSPerceptionStale(
                    f"no fresh joint state reached starting_pose within {timeout_s:g} s"
                )
            misses = starting_pose_misses(last_miss[0], last_miss[1], bounds, names)
            self._goal_evidence = (
                int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR),
                ControllerEvidence(
                    controller_name="rskill_runner",
                    state="starting_pose_not_reached",
                    detail=json.dumps(
                        [
                            {"joint": name, "residual": residual, "tolerance": tolerance}
                            for name, residual, tolerance in misses
                        ]
                    ),
                ).model_dump_json(),
            )
            raise ROSRuntimeError(
                f"starting_pose not reached within {timeout_s:g} s: "
                f"(joint, target - measured, tolerance) {misses}"
            )

        def _apply_starting_pose(self, skill: Any, goal_handle: Any) -> tuple[int, str] | None:
            """Move the HAL to the manifest ``starting_pose``.

            Prefers the MoveIt approach skill (``approach_skill_id``). The fallback
            interpolates from live joint state and publishes each waypoint through
            ``ROSPublishingHAL``, so the C++ kernel checks the entire move. Any failure
            is fatal and cancellation is checked between waypoints.
            """
            manifest = getattr(skill, "manifest", None)
            starting_pose = (
                getattr(manifest, "starting_pose", None) if manifest is not None else None
            )
            if not starting_pose:
                return None
            target = [float(value) for value in starting_pose]
            assert self._description is not None
            names = [joint.name for joint in self._description.joints]
            held: frozenset[str] = frozenset()
            if len(target) != len(names):
                # A pose over only the slot-named joints (an OpenArm skill on the
                # OpenAMRobot v2): the other joints hold where they are measured. A pose
                # of neither width is refused before the HAL is read.
                measured = (
                    self._joint_positions_in_manifest_order(self._hal.read_state(), names)
                    if self._hal is not None
                    else []
                )
                target = expand_starting_pose(target, manifest, self._description, measured)
                from openral_rskill._policy_io import slot_state_joint_names

                held = frozenset(names) - frozenset(
                    slot_state_joint_names(manifest, self._description) or ()
                )
            if self.get_parameter("approach_skill_id").get_parameter_value().string_value:
                return self._dispatch_moveit_approach(target, goal_handle)
            return self._interpolate_starting_pose(target, goal_handle, held_joints=held)

        def _dispatch_moveit_approach(
            self, pose: list[float], goal_handle: Any
        ) -> tuple[int, str] | None:
            """Run the MoveIt approach rSkill retargeted at ``pose``.

            Resolves the ``approach_skill_id`` rSkill (``OpenRAL/rskill-moveit-multi-motion``)
            with the goal ``{"target": "joints", "joints": {name: value}}`` over ``pose`` (the
            next skill's ``starting_pose``), then runs it through the standard skill loop:
            ``ROSActionRskill`` sends the MoveGroup goal, MoveIt plans a collision-free
            trajectory (self + planning-scene/world), and each waypoint replays through
            ``/openral/candidate_action`` (the kernel checks every step).

            Returns ``None`` on success; otherwise ``(failure_kind, reason)`` — the
            typed uint8 the caller stamps on ``ExecuteRskill.Result.failure_kind``
            plus the prose it stamps on ``failure_reason``. The policy never starts
            from an unreachable / colliding state.
            """
            from openral_core.exceptions import ROSError, ROSSafetyViolation
            from openral_msgs.action import ExecuteRskill

            skill_id = self.get_parameter("approach_skill_id").get_parameter_value().string_value
            revision = (
                self.get_parameter("approach_skill_revision").get_parameter_value().string_value
                or "main"
            )
            # The unified MoveIt goal: every starting_pose joint MoveIt plans (the base and
            # the grippers stay where they are), by name; it plans in ``openral_all``.
            from openral_core.moveit_config import all_group_joints

            assert self._description is not None
            names = [joint.name for joint in self._description.joints]
            planned = set(all_group_joints(self._description))
            goal_params_json = json.dumps(
                {
                    "target": "joints",
                    "joints": {n: v for n, v in zip(names, pose, strict=True) if n in planned},
                    **self._moveit_arrival(),
                }
            )

            approach: rSkillBase | None = None
            try:
                approach = self._resolve_and_check_skill(
                    rskill_id=skill_id,
                    revision=revision,
                    prompt="approach_to_starting_pose",
                    prompt_metadata_json="",
                    goal_params_json=goal_params_json,
                )
                if not self._run_approach_skill(approach, goal_handle):
                    return (int(ExecuteRskill.Result.FAILURE_CANCELLED), "cancelled")
            except ROSSafetyViolation:
                # A safety stop is not a planning failure. ``ROSEStopRequested``
                # is a ``ROSError``, so without this it fell into the branch
                # below and the goal reported FAILURE_PLANNING_ERROR — the
                # reasoner's ladder would have replanned a route around an
                # "unreachable" pose while the kernel was in fact latched.
                # Let it reach ``_execute_locked``, which stamps
                # FAILURE_SAFETY_ESTOP.
                raise
            except ROSError as exc:
                return (
                    int(ExecuteRskill.Result.FAILURE_PLANNING_ERROR),
                    f"ROSPlanningError: MoveIt approach failed: {type(exc).__name__}: {exc!s}",
                )
            finally:
                if approach is not None:
                    with contextlib.suppress(Exception):
                        approach.shutdown()
            self.get_logger().info(
                f"MoveIt approach reached {len(pose)}-D starting_pose via {skill_id!r}."
            )
            # MoveIt plans no gripper: the starting pose's gripper targets go through the
            # kernel-checked ramp, every other joint held, so the verification that follows
            # finds the whole pose established.
            grippers = {j.name for j in self._description.joints if j.role == "gripper"}
            if grippers & set(names):
                return self._interpolate_starting_pose(
                    list(pose), goal_handle, held_joints=frozenset(set(names) - grippers)
                )
            return None

        def _run_approach_skill(  # noqa: PLR0912, PLR0915  # reason: one replay loop and what may end it
            self, approach: rSkillBase, goal_handle: Any, *, cancellable: bool = True
        ) -> bool:
            """Tick the approach skill to completion, publishing each waypoint.

            Mirrors the inner loop of ``_run_until_done_or_deadline`` but for the pre-skill
            approach: ``ROSActionRskill`` plans on the first ``step()`` (blocking, own result
            deadline) then emits the due ``JOINT_POSITION`` waypoint per ``step()`` — ticked at
            the control rate and replayed via ``self._hal.send_action`` onto
            ``/openral/candidate_action`` — raising ``ROSRskillGoalSatisfied`` once the measured
            joints reach the last waypoint.

            Each waypoint is gated on the safety seam first: a ``JOINT_POSITION`` waypoint
            carries no ``tick_group_size``, so ``ROSPublishingHAL`` never blocks on an apply-ack
            and would otherwise never notice a latched kernel silently dropping every step.

            Raises:
                ROSEStopRequested: When a safety stop is in effect before a waypoint or
                    while MoveIt plans (``_raise_if_safety_aborted``).
                ROSRuntimeError: If the trajectory exceeds ``_MAX_APPROACH_WAYPOINTS`` (a
                    runaway guard; real MoveIt trajectories are far smaller), or the goal's
                    grasp declaration is about to lapse (``_grasp_allowance_lapsing``).
            """
            from openral_core.exceptions import (
                ROSError,
                ROSRskillGoalSatisfied,
                ROSRuntimeError,
                ROSSafetyViolation,
            )
            from openral_rskill.ros_action_rskill import ROSActionRskill

            assert self._hal is not None
            assert self._aggregator is not None

            def _cancelled() -> bool:
                return cancellable and bool(
                    self._cancel_requested or goal_handle.is_cancel_requested
                )

            def _planning_ended() -> str | None:
                # Nothing moves while MoveIt plans: only a stop that was made ends that. A kernel
                # status that is merely old may be back by the first waypoint, which needs it.
                if self._stop_reason() is not None:
                    self._raise_if_safety_aborted("planning a MoveIt move")
                return _goal_ended()

            def _approach_ended() -> str | None:
                self._raise_if_safety_aborted("replaying a MoveIt move")
                return _goal_ended()

            def _goal_ended() -> str | None:
                if _cancelled():
                    return "cancel requested"
                if self._grasp_allowance_lapsing():
                    # Stop while the kernel still grants the held contact, never after.
                    raise ROSRuntimeError(
                        "the goal's grasp declaration is about to lapse: the MoveIt "
                        "move stops before its held-contact allowance does"
                    )
                return None

            allowance = (
                self._active_grasp_declaration is not None
                or self._active_place_declaration is not None
            )
            # Nor may a wait: the move home at a goal's end (not cancellable) then plans at once.
            waits = cancellable or not allowance
            if isinstance(approach, ROSActionRskill):
                # The planning step blocks for as long as MoveIt searches: what ends the goal
                # ends the search instead of waiting for it.
                approach.stop_check = _planning_ended
                # A plan that may take longer would make a contact allowance end later.
                approach.keep_result_deadline = allowance
            # The first step plans (MoveIt) and publishes nothing until the plan returns: the
            # deadman bounds that step by the plan's own deadline, not the 8 s stream
            # deadline (openral-pro#109: planning past 8 s on a loaded host e-stopped it).
            bound = getattr(approach, "dispatch_wall_bound_s", None)
            if isinstance(bound, float):
                self._announce_result_only_goal(
                    self._result_only_goal(
                        goal_handle,
                        str(getattr(approach, "name", "moveit")),
                        bound,
                        wall_start_ns=time.time_ns(),
                        until_next_chunk=True,
                    )
                )
            # The replay holds a waypoint until it is due / reached, so it must be ticked at
            # the control rate like the main loop, not spun.
            period_s = 1.0 / max(self._control_rate_hz(), 1.0)
            next_tick_deadline = time.perf_counter()
            self._approach_actions_sent = 0
            try:
                for _ in range(_MAX_APPROACH_WAYPOINTS):
                    next_tick_deadline = _pace_tick(next_tick_deadline, period_s)
                    if _approach_ended() is not None:
                        return False
                    if waits and isinstance(approach, ROSActionRskill):
                        # On the clock that times the grasp declaration.
                        began_ns = self.get_clock().now().nanoseconds
                        approach.let_abandoned_plans_end()
                        waited_ns = self.get_clock().now().nanoseconds - began_ns
                        self._abandoned_plan_wait_s += max(0, waited_ns) / 1e9
                    snapshot = self._aggregator.snapshot()
                    step_result = approach.step(snapshot)
                    # Again: the step may have planned for seconds since the check above.
                    if _approach_ended() is not None:
                        return False
                    actions = list(step_result) if isinstance(step_result, list) else [step_result]
                    self._current_tick_index = self._next_tick_index
                    self._next_tick_index += 1
                    for action in actions:
                        # Counted before it is sent: a kernel drop of the first waypoint is
                        # a refused motion, not a refused plan (`_plan_arms_home`).
                        self._approach_actions_sent += 1
                        self._hal.send_action(action)
            except ROSRskillGoalSatisfied:
                return True
            except ROSSafetyViolation:
                raise
            except ROSError as exc:
                # A stop or a cancel as the plan failed is why the goal ends, not the plan. Only a
                # stop that was made (`_stop_reason`), as for a goal of the reasoner.
                if isinstance(exc, ROSConfigError):
                    raise
                self.get_logger().warning(
                    f"rskill_runner.moveit_move_failed: {type(exc).__name__}: {exc!s}"
                )
                if self._stop_reason() is not None:
                    self._raise_if_safety_aborted(f"a MoveIt move failed ({exc!s})")
                if _goal_ended() is not None:
                    return False
                raise
            raise ROSRuntimeError(
                f"MoveIt approach exceeded {_MAX_APPROACH_WAYPOINTS} waypoints without "
                "completing — aborting (runaway guard)."
            )

        def _interpolate_starting_pose(
            self,
            pose: list[float],
            goal_handle: Any,
            *,
            held_joints: frozenset[str] = frozenset(),
        ) -> tuple[int, str] | None:
            """Publish a bounded starting-pose ramp through the safety kernel.

            ``held_joints`` are joints the pose did not name (``expand_starting_pose``
            set them to their measured value). The ramp does not command them: each
            waypoint names only the other joints and is zero-padded at the held ones
            (the ADR-0102 slot-row form), so the kernel takes their measured value and
            the HAL holds them. A held joint is therefore never range-checked, sent to a
            part that cannot take a joint target (a platform base), or placed at a
            measured value just past its declared limit.
            """
            from openral_msgs.action import ExecuteRskill

            assert self._description is not None
            assert self._hal is not None
            names = [joint.name for joint in self._description.joints]
            target = [float(value) for value in pose]
            validate_starting_pose(self._description, target, held_joints=held_joints)

            self._raise_if_safety_aborted("moving to starting_pose")
            current = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
            # Timed by the commanded joints only: a held joint (a base 10 m from the pose's
            # x) is never moved, so its residual must not stretch the ramp.
            timed = [
                c if n in held_joints else t for n, c, t in zip(names, current, target, strict=True)
            ]
            deltas = [end - start for start, end in zip(current, timed, strict=True)]
            rate_hz = self._control_rate_hz()
            # Skipped only within the manifest's tolerance: a looser `starting_pose_tolerance`
            # (a sim twin's arrival allowance) must not leave a joint that far off unramped.
            steps = starting_pose_ramp_steps(
                current, timed, self._starting_pose_bounds(arrival=False), rate_hz
            )
            if steps == 0:
                return None
            self.get_logger().info(
                "rskill_runner.starting_pose_ramp "
                f"max_delta={max(abs(d) for d in deltas):.3f} "
                f"duration_s={steps / rate_hz:.2f} steps={steps}"
            )
            next_deadline = time.perf_counter()
            for index in range(1, steps + 1):
                self._raise_if_safety_aborted("moving to starting_pose")
                if self._cancel_requested or goal_handle.is_cancel_requested:
                    return (int(ExecuteRskill.Result.FAILURE_CANCELLED), "cancelled")
                self._current_tick_index = self._next_tick_index
                self._next_tick_index += 1
                self._hal.send_action(
                    starting_pose_waypoint_action(
                        names, current, target, index / steps, held_joints=held_joints
                    )
                )
                next_deadline = _pace_tick(next_deadline, 1.0 / rate_hz)
            return None

        def _moveit_arrival(self) -> dict[str, float]:
            """``arrival_tolerance_rad`` for the runner's own MoveIt moves, or nothing.

            The same allowance the starting-pose arrival check takes (``starting_pose_tolerance``,
            set for an Isaac twin whose arms sag under gravity): a replay held to the default
            0.05 rad never counted a sagging shoulder home (aisle v23B: 0.083 rad).
            """
            from openral_rskill.ros_action_rskill import MAX_ARRIVAL_TOLERANCE_RAD

            tolerance = float(self.get_parameter("starting_pose_tolerance").value)
            if not tolerance > 0.05:  # the replay's default; never tighter (NaN: none)
                return {}
            return {"arrival_tolerance_rad": min(tolerance, MAX_ARRIVAL_TOLERANCE_RAD)}

        def _starting_pose_bounds(self, *, arrival: bool = True) -> list[tuple[float, float]]:
            """Per-joint (max speed, tolerance) for the starting-pose move.

            ``arrival``: the tolerance the arrival check accepts (``starting_pose_tolerance``
            when set); else the manifest's own, which decides whether the ramp is skipped.
            """
            tolerance = float(self.get_parameter("starting_pose_tolerance").value)
            return starting_pose_joint_bounds(
                float(self.get_parameter("starting_pose_max_delta_per_s").value),
                tolerance if arrival else 0.0,
                self._description,
            )

        def _control_rate_hz(self) -> float:
            """The tick rate: the `rate_hz` param, else the manifest's control rate.

            A manifest that declares no rate (sim-only robots today) ticks at
            the 30 Hz fallback with a warning naming the missing field (and the
            goal span records ``control.rate_source=fallback``); a real
            ros2_control HAL built from such a manifest has already refused to
            construct.
            """
            rate, source = resolve_control_rate_source(
                float(self.get_parameter("rate_hz").value), self._description
            )
            if source == "fallback":
                name = self._description.name if self._description is not None else "?"
                self.get_logger().warning(
                    f"robot {name!r} declares no action_spec.control_freq_hz and no "
                    f"rate_hz param was given; ticking at the {rate:g} Hz fallback. "
                    "Declare the field."
                )
            return rate

        def _check_skill_control_rate(self, skill: Any, span: Any) -> None:
            """Refuse a skill trained at another rate than this goal would tick at.

            Records the tick rate and where it came from on the goal span, so a
            fallback or a param override is visible in the trace.
            """
            rate, source = resolve_control_rate_source(
                float(self.get_parameter("rate_hz").value), self._description
            )
            span.set_attribute("control.rate_hz", rate)
            span.set_attribute("control.rate_source", source)
            contract = getattr(getattr(skill, "manifest", None), "action_contract", None)
            check_skill_control_rate(
                getattr(contract, "control_freq_hz", None),
                self._control_rate_hz(),
                skill_id=str(getattr(getattr(skill, "manifest", None), "name", "?")),
                robot=self._description.name if self._description is not None else "?",
            )

        @staticmethod
        def _joint_positions_in_manifest_order(state: Any, names: list[str]) -> list[float]:
            """Read a typed joint state in ``RobotDescription.joints`` order."""
            from openral_core.exceptions import ROSPerceptionStale

            state_names = list(state.name or [])
            positions = [float(value) for value in state.position]
            if state_names:
                if len(state_names) != len(positions) or len(set(state_names)) != len(state_names):
                    raise ROSPerceptionStale("joint state has mismatched or duplicate names")
                by_name = dict(zip(state_names, positions, strict=True))
                missing = [name for name in names if name not in by_name]
                if missing:
                    raise ROSPerceptionStale(f"joint state is missing joints {missing!r}")
                positions = [by_name[name] for name in names]
            elif len(positions) != len(names):
                raise ROSPerceptionStale(
                    f"unnamed joint state has {len(positions)} values; expected {len(names)}"
                )
            if not all(math.isfinite(value) for value in positions):
                raise ROSPerceptionStale("joint state contains a non-finite position")
            return positions

        def _drain_and_idle_hold(self, skill: rSkillBase) -> None:
            """Honour the F1 cancel semantics: ≤100 ms drain + idle-hold.

            For Day-1 we wait the configured drain window with a short
            sleep — the runner does not currently re-publish a hold
            chunk because the HAL lifecycle node (commit 3 — added in
            this PR's HAL consumer wiring) latches the last `safe_action`
            and brakes on `/openral/estop` independently. When the C++
            kernel lands and we route through it, this method republishes
            a single ``ActionChunk`` with the last commanded row.
            """
            del skill
            time.sleep(_CANCEL_DRAIN_S)

        def _publish_episode_start(self, *, task_string: str) -> None:
            """Publish an Episode(PHASE_START) marker. No-op if unconfigured."""
            self._publish_episode_marker(phase=0, task_string=task_string, success=False)

        def _publish_episode_end(self, *, task_string: str, success: bool) -> None:
            """Publish an Episode(PHASE_END) marker. No-op if unconfigured."""
            self._publish_episode_marker(phase=1, task_string=task_string, success=success)

        def _publish_unless_shut_down(self, publisher: Any, msg: Any, what: str) -> bool:
            """Publish ``msg``; ``False`` if the rclpy context was already shut down.

            SIGINT shuts the context down first, so a goal's execute callback that finishes
            after it publishes on a dead publisher (``InvalidHandle`` / ``RCLError``) — that is
            teardown, not a fault. Logged once at info. With the context up the error
            propagates unchanged.
            """
            try:
                publisher.publish(msg)
            except (InvalidHandle, RCLError):
                if self.context.ok():
                    raise
                if not self._shutdown_publish_logged:
                    self._shutdown_publish_logged = True
                    self.get_logger().info(
                        f"rskill_runner.publish_skipped_context_shutdown first={what}: "
                        "the rclpy context is shutting down"
                    )
                return False
            return True

        def _wait_for_abandoned_plans(self, skill: Any, goal_handle: Any) -> None:
            """Let MoveIt end the plans of earlier goals before this goal's budget starts.

            Nothing is announced to the deadman: the goal's first-chunk window covers this wait
            and the plan, and an announcement would replace it with a later end.

            Raises:
                ROSDeadlineMissed: The goal was cancelled meanwhile.
                ROSEStopRequested: A safety stop is in effect.
            """
            from openral_core.exceptions import ROSEStopRequested
            from openral_rskill.ros_action_rskill import ROSActionRskill

            if not isinstance(skill, ROSActionRskill) or skill.result_only:
                return

            def _goal_ended() -> str | None:
                safety_reason = self._safety_abort_reason()
                if safety_reason is not None:
                    raise ROSEStopRequested(
                        f"safety stop latched ({safety_reason}) before the MoveIt plan"
                    )
                cancelled = self._cancel_requested or goal_handle.is_cancel_requested
                return "cancel requested" if cancelled else None

            skill.stop_check = _goal_ended
            skill.let_abandoned_plans_end()

        def _result_only_goal(
            self,
            goal_handle: Any,  # reason: rclpy ServerGoalHandle is untyped
            rskill_id: str,
            bound_s: float,
            *,
            wall_start_ns: int,
            until_next_chunk: bool = False,
        ) -> Any:  # reason: rosidl message class, imported lazily
            """The ``ResultOnlyGoal`` for a goal that publishes no chunks.

            The bound is the one this runner enforces itself (``ExecutionBudget.wall_bound_s``).
            ``until_next_chunk``: only one blocking step publishes none (a MoveIt plan), and
            the window ends at the next chunk.
            """
            from openral_msgs.msg import ResultOnlyGoal

            msg = ResultOnlyGoal()
            msg.goal_uuid = [int(b) for b in goal_handle.goal_id.uuid]
            msg.wall_start.sec = wall_start_ns // 1_000_000_000
            msg.wall_start.nanosec = wall_start_ns % 1_000_000_000
            msg.rskill_id = rskill_id
            msg.wall_bound_s = bound_s
            msg.ends_at_next_chunk = until_next_chunk
            return msg

        def _report_unconfirmed_cancel(self, msg: Any, unconfirmed: bool) -> None:
            """Have the deadman watchdog stop the robot, or tell it that the goal has ended.

            ``ROSActionRskill.report_unconfirmed_cancel``. The deadman keeps the robot stopped
            through every reset until then, also when this runner's goal is long over or the
            runner has died. ``msg`` is the one the repeats send, so they carry it too. Waits up
            to ``_DEADMAN_STOPS_S`` for its answer and the stop: the goal then ends as stopped.
            Without an active deadman nothing stops the robot, and the log says so.
            """
            msg.cancel_unconfirmed = unconfirmed
            if not unconfirmed:
                msg.wall_bound_s = 0.0  # over: a deadman that starts now has nothing to watch
            self._unconfirmed_cancels[bytes(msg.goal_uuid)] = msg
            name, sent_at = msg.rskill_id, time.monotonic()
            try:
                if self._result_only_pub is not None:
                    self._publish_unless_shut_down(self._result_only_pub, msg, "unconfirmed cancel")
            except (InvalidHandle, RCLError) as exc:
                # Never out of the wait for the wrapped goal.
                self.get_logger().error(f"rskill_runner.cancel_report_failed error={exc!r}")
            if unconfirmed:
                while time.monotonic() - sent_at < _DEADMAN_STOPS_S and not (
                    self._is_watched(msg, sent_at) and self._goal_stopped()
                ):
                    time.sleep(0.02)
                if not self._is_watched(msg, sent_at):
                    stops = (
                        "NOTHING STOPS IT: no active deadman watchdog has answered on "
                        f"{_GOAL_WATCHED_TOPIC}. Press the E-stop"
                    )
                elif self._goal_stopped():
                    stops = "the deadman stops it, again after every reset"
                else:
                    stops = (
                        "the deadman has heard of it, but NO STOP HAS BEEN SEEN within "
                        f"{_DEADMAN_STOPS_S:g} s. Press the E-stop if the robot still moves"
                    )
                self.get_logger().error(
                    f"rskill_runner.cancel_unconfirmed: the server of {name!r} refused the cancel "
                    "or has not confirmed that the goal ended, and may still drive the robot; "
                    f"{stops}. Stop the goal at its own server, or restart the whole deploy. If "
                    "the platform drives its own base, this stop does not reach the base: use the "
                    "platform's own stop"
                )
            else:
                self.get_logger().info(f"rskill_runner.cancel_confirmed_late: {name!r} has ended")

        def _unlatch_announcement(self) -> None:
            """Replace the announcement that DDS keeps for a deadman that starts later.

            For a runner that is cleaned up: no goal status says any more that the goal is over,
            and such a deadman would stop the robot for it. An open unconfirmed cancel stays, and
            so does the last word that one has ended: it may not have been read yet.
            """
            if self._result_only_pub is None:
                return
            from openral_msgs.msg import ResultOnlyGoal

            said = sorted(
                self._unconfirmed_cancels.copy().values(), key=lambda m: m.cancel_unconfirmed
            )
            with contextlib.suppress(InvalidHandle, RCLError):  # ROS is closing: nothing is kept
                self._publish_unless_shut_down(
                    self._result_only_pub, said[-1] if said else ResultOnlyGoal(), "no goal"
                )

        def _on_goal_watched(self, msg: Any) -> None:  # reason: rclpy message
            goal, now = bytes(msg.goal_id.uuid), time.monotonic()
            self._goal_watched = (goal, now)
            # The deadman still holds the robot for a goal that has ended: it missed the message.
            said = self._unconfirmed_cancels.get(goal)
            if said is None or said.cancel_unconfirmed or now - self._end_repeated_at < 1.0:
                return
            self._end_repeated_at = now
            with contextlib.suppress(InvalidHandle, RCLError):  # it asks again after a reset
                self._publish_unless_shut_down(self._result_only_pub, said, "end of a goal")

        def _is_watched(self, msg: Any, since: float) -> bool:  # reason: rosidl message
            """Whether an active deadman has answered the ``ResultOnlyGoal`` ``msg`` since then."""
            goal, at = self._goal_watched
            return goal == bytes(msg.goal_uuid) and at >= since

        def _announce_result_only_goal(
            self,
            msg: Any,  # reason: rosidl message class, imported lazily
        ) -> Callable[[], None] | None:
            """Tell the deadman watchdog this goal publishes no chunks, and its wall bound.

            Without it the watchdog's first-chunk window e-stops every Nav2 goal longer
            than that window. A disabled budget announces nothing, so the goal keeps the
            first-chunk window.

            Returns what repeats the announcement, at most every ``_RESULT_ONLY_REPEAT_S``:
            the wait for the wrapped goal calls it (``ROSActionRskill.while_waiting``), so the
            repeats end when nobody waits any more. ``None`` when nothing was announced.
            """
            if self._result_only_pub is None or msg.wall_bound_s <= 0.0:
                return None
            if self._publish_unless_shut_down(self._result_only_pub, msg, "result-only goal"):
                self.get_logger().info(
                    f"rskill_runner.result_only_goal: {msg.rskill_id!r} publishes no chunks"
                    + (" until its plan returns" if msg.ends_at_next_chunk else "")
                    + f"; deadman bound {msg.wall_bound_s:.1f} s wall"
                )
            publisher, repeated_at = self._result_only_pub, -math.inf

            def _repeat() -> None:
                nonlocal repeated_at
                now = time.monotonic()
                if now - repeated_at < _RESULT_ONLY_REPEAT_S:
                    return
                repeated_at = now
                try:
                    self._publish_unless_shut_down(publisher, msg, "result-only goal")
                except (InvalidHandle, RCLError) as exc:
                    # Never out of the wait: it could not cancel the wrapped goal any more.
                    self.get_logger().error(
                        f"rskill_runner.result_only_repeat_failed error={exc!r}: without "
                        "repeats the deadman stops the robot"
                    )

            return _repeat

        def _publish_episode_marker(self, *, phase: int, task_string: str, success: bool) -> None:
            """Publish one ``openral_msgs/Episode`` boundary marker; bump idx on END."""
            if self._episode_pub is None:
                return
            from openral_msgs.msg import Episode

            msg = Episode()
            msg.stamp = self.get_clock().now().to_msg()
            msg.episode_idx = self._episode_counter
            msg.task_string = task_string
            msg.phase = int(phase)
            msg.success = bool(success)
            if not self._publish_unless_shut_down(self._episode_pub, msg, "episode marker"):
                return
            if int(phase) == Episode.PHASE_END:
                self._episode_counter += 1

        def _publish_active_task(self, text: str) -> None:
            """Announce (or clear with "") the executing instruction for the reward gate.

            Advisory-only (never actuation); a publish failure must never disturb the
            skill, so it is fully suppressed.
            """
            with contextlib.suppress(Exception):
                msg = self._active_task_msg_cls()
                msg.data = text
                self._active_task_pub.publish(msg)

        def _resolve_place_declaration(self, request: Any) -> Any:
            """The declaration in force for this goal, or ``None``.

            Precedence: the ``ExecuteRskill`` goal's own typed declaration (a
            reasoner grounding the place target per goal) over the node's
            ``place_declaration_json`` parameter (the deploy scene's committed
            declaration, which is how a direct dispatch declares at all — there
            is no reasoner in that loop). Neither present means no declaration,
            i.e. no place witness can arm and the mid-carry anti-scope stands
            exactly as it does today.
            """
            from openral_core import PlaceDeclaration

            if bool(getattr(request, "place_declaration_valid", False)):
                return PlaceDeclaration.from_idl(request.place_declaration)
            raw = self.get_parameter("place_declaration_json").get_parameter_value().string_value
            if raw:
                return PlaceDeclaration.model_validate_json(raw)
            if self.get_parameter("place_approach_enabled").get_parameter_value().bool_value:
                return self._goal_scope_place_declaration(
                    float(getattr(request, "deadline_s", 0.0)),
                    prompt=str(getattr(request, "prompt", "")),
                )
            return None

        def _goal_scope_place_declaration(self, deadline_s: float, *, prompt: str = "") -> Any:
            """The goal-scope place declaration (``place_approach_enabled``).

            Names no target surface, no object and no search box: the HAL's
            place-target leg measures the surface under whichever payload is
            carried and scopes the region to it. Under ``object_tracking: tracking``, when
            ``prompt`` names one of the declared ``place_zones_json`` zones, ``target_id`` is
            that zone's ``zone:<name>`` instead, and the object tracker publishes its box as
            the place region (Safety-WG review owed); when it names one slot declared at
            several stations (map-frame zones sharing the alias), it is the candidate set
            ``zone:<a>|<b>|...`` and the tracker keeps the one in reach
            (``place_zones_for_prompt``). ``on`` names one only when the deploy has no
            DESTINATION standing query (with one it uses the tracked destination, no zone). A
            prompt naming no zone, or an ambiguous set, keeps ``"surface"`` and is logged.
            The backstop is the goal
            deadline (120 s when unset), capped at 120 s — the grasp side's
            ``GraspDeclaration.MAX_TIMEOUT_S``, not ``PlaceDeclaration``'s looser
            600 s schema ceiling: a goal-scope declaration names nothing, so it
            gets the tighter bound. The runner retracts it at goal end anyway.
            Mirror of ``_goal_scope_grasp_declaration``.
            """
            from openral_core import GraspDeclaration, PlaceDeclaration, PlaceZone
            from pydantic import TypeAdapter

            target_id = "surface"
            raw = self.get_parameter("place_zones_json").get_parameter_value().string_value
            mode = self._object_tracking_mode()
            # A zone is the place allowance of `tracking`. Under `on` it would shadow the
            # tracked destination (`TrackerSession.place_region` resolves a zone first), so it
            # is named only when no DESTINATION query exists: a reasoner-driven goal with no
            # place_target and no standing destination query (AMR aisle, 2026-11-16: no place
            # allowance at all, the kernel stopped the place on the shelf). The goal's own
            # place declaration never reaches here (`_resolve_place_declaration`).
            from openral_core import ObjectRole

            destination = any(q.role is ObjectRole.DESTINATION for q in self._tracking_queries())
            if raw and (mode == "tracking" or (mode == "on" and not destination)):
                zones = TypeAdapter(list[PlaceZone]).validate_json(raw)
                base = self._description.base_frame if self._description is not None else ""
                matches = place_zones_for_prompt(prompt, zones, base_frame=base)
                if len(matches) == 1:
                    target_id = matches[0].target_id
                elif matches:
                    # Station mode: one slot declared at several stations, all in a fixed
                    # frame (map / odom). The tracker, which has tf2, keeps the one in reach
                    # at the base's pose (`zone_candidates_target_id`).
                    from openral_world_state.object_tracker.session import (
                        zone_candidates_target_id,
                    )

                    target_id = zone_candidates_target_id(matches)
                    self.get_logger().info(
                        f"rskill_runner.place_zone_candidates: the prompt {prompt!r} names "
                        f"{sorted(z.name for z in matches)} at several stations; the tracker "
                        "keeps the one in reach"
                    )
                else:
                    self.get_logger().warning(
                        f"rskill_runner.place_zone_unnamed: the prompt {prompt!r} names no "
                        f"single declared slot of {sorted(z.name for z in zones)}; no zone "
                        "is armed for this goal"
                    )
            ceiling = GraspDeclaration.MAX_TIMEOUT_S
            return PlaceDeclaration(
                target_id=target_id,
                timeout_s=min(deadline_s, ceiling) if deadline_s > 0.0 else ceiling,
                stamp_ns=0,
            )

        def _arm_place_declaration(
            self, request: Any, *, rskill_id: str, trace_id: str, invocation_id: str
        ) -> None:
            """Publish this goal's place declaration, stamped and attributable.

            Stamped here, at goal start, so the declaration's backstop window measures from the
            goal it belongs to. ``rskill_id`` / ``trace_id`` are overwritten from the live
            dispatch rather than trusted from the source — reconstructible from the trace alone
            (HZ-0097-2 mitigation 1).

            Any ``region`` on the incoming declaration is dropped: by contract (ADR-0097,
            2026-08-14 amendment) a region buys a reduced world-collision margin only when a
            producer measured the target in the occupancy grid's frame. This node is dispatch —
            it names a target, never measures one — so a region on a goal or in
            ``place_declaration_json`` describes an unobserved volume (HZ-0097-2/4). Dropping it
            costs nothing: the evidence producer attaches the measured region downstream, on the
            attachment publication the kernel reads.

            A supplied declaration (the goal's, or ``place_declaration_json``) that does not
            validate refuses the goal: a dispatcher that named a place hint never silently
            gets "place anywhere" (nor a run that can only stop on place contact). No
            declaration supplied is not a refusal — ``place_approach_enabled`` measures the
            surface under the payload.

            Raises:
                ROSConfigError: The supplied declaration does not validate.
            """
            from openral_core.exceptions import ROSConfigError

            try:
                declaration = self._with_queries(
                    self._resolve_place_declaration(request), place=True
                )
            except (ValueError, TypeError, ROSConfigError) as exc:
                self.get_logger().error(f"rskill_runner.place_declaration_rejected: {exc!s}")
                raise ROSConfigError(
                    f"the supplied place declaration does not validate, so the goal is "
                    f"refused: {exc!s}. Supply none to place on the surface measured under "
                    "the carried payload."
                ) from exc
            if declaration is None:
                return
            declaration = declaration.model_copy(
                update={
                    "rskill_id": rskill_id,
                    "trace_id": trace_id,
                    "invocation_id": invocation_id,
                    "stamp_ns": int(self.get_clock().now().nanoseconds),
                    "active": True,
                    # Dispatch never publishes a region; the producer measures it.
                    # `search_box` (a hint naming the surface) passes through unchanged.
                    "region": None,
                }
            )
            with self._declaration_lock:
                self._publish_place_declaration(declaration)
            self.get_logger().info(
                f"rskill_runner.place_declaration_armed target={declaration.target_id} "
                f"object={declaration.object_id or '<carried>'} rskill={rskill_id} "
                f"trace={trace_id or '<unset>'} timeout_s={declaration.timeout_s:.1f}"
            )

        def _retract_place_declaration(self) -> None:
            """Retract the declaration in force, if any (HZ-0097-3).

            Called on every terminal goal transition — success, failure, abort,
            cancel — and on ``/openral/estop``. Idempotent: retracting nothing
            is a no-op, so the repeated E-stop publications the deadman emits by
            design do not spam the bus.
            """
            with self._declaration_lock:
                declaration = self._active_place_declaration
                if declaration is None:
                    return
                retracted = declaration.model_copy(update={"active": False})
                if self._publish_place_declaration(retracted):
                    self.get_logger().info(
                        f"rskill_runner.place_declaration_retracted target={declaration.target_id}"
                    )

        def _publish_place_declaration(self, declaration: Any) -> bool:
            """Put one declaration on the wire and remember what is in force.

            A publish failure must never disturb the skill — but it must also
            never leave this node believing a declaration is armed that no
            consumer received, so the in-force record is only updated once the
            publish returned.
            """
            msg = self._place_declaration_msg_cls()
            declaration.fill_idl(msg)
            try:
                if not self._publish_unless_shut_down(
                    self._place_declaration_pub, msg, "place declaration"
                ):
                    return False
            except Exception as exc:  # reason: transport failure is advisory here
                self.get_logger().error(f"rskill_runner.place_declaration_publish_failed: {exc!s}")
                return False
            self._active_place_declaration = declaration if declaration.active else None
            return True

        def _object_tracking_mode(self) -> str:
            """The deploy's ``object_tracking`` mode (``off`` when unset)."""
            mode = self.get_parameter("object_tracking").get_parameter_value().string_value
            return mode or "off"

        def _tracking_queries(self) -> tuple[Any, ...]:
            """The standing ``ObjectQuery`` s this deploy tracks, ``()`` with tracking off.

            Raises:
                ValueError: ``object_queries_json`` does not validate.
            """
            from openral_core import ObjectQuery
            from pydantic import TypeAdapter

            raw = self.get_parameter("object_queries_json").get_parameter_value().string_value
            if self._object_tracking_mode() == "off" or not raw:
                return ()
            return tuple(TypeAdapter(list[ObjectQuery]).validate_json(raw))

        def _on_attachment_state(self, msg: Any) -> None:
            """Keep what the hands hold (the set the kernel checks as payload)."""
            self._held_object_ids = [
                str(o.object_id) for o in msg.objects if o.attach_link and not o.released_by_link
            ]
            decl = msg.grasp_declaration
            self._declaration_echo = (
                (int(decl.stamp_ns), bool(decl.workspace_region_valid))
                if msg.grasp_declaration_valid
                else (0, False)
            )
            place, goal_place = msg.place_declaration, self._active_place_declaration
            if (
                msg.place_declaration_valid
                and place.region_valid
                # This goal's own declaration (a late echo of the last goal's is not), in the
                # frame `hands_in_box` measures the hands in.
                and goal_place is not None
                and place.target_id == goal_place.target_id
                and self._description is not None
                and place.region.frame_id == self._description.base_frame
            ):
                # Kept past the release (the tracker resolves it only while a payload is
                # held): the base does not move during a manipulation goal.
                region = place.region
                p, q, h = region.pose.position, region.pose.orientation, region.half_extents
                self._place_box = ((p.x, p.y, p.z), (q.x, q.y, q.z, q.w), (h.x, h.y, h.z))

        def _on_tracked_objects(self, msg: Any) -> None:
            """Keep the tracker's newest set (issue #418 grounding wait)."""
            from openral_core import TrackedObjectSet

            try:
                self._tracked_set = TrackedObjectSet.from_idl(msg)
            except ValueError as exc:  # pydantic.ValidationError; a bad set grounds nothing
                self.get_logger().error(f"rskill_runner.tracked_objects_rejected: {exc!s}")
                self._tracked_set = None
            # Issue #635: every set the tracker publishes (its heartbeat too) is evidence
            # for the running goal's success condition, whatever the policy's tick rate.
            judge = self._goal_success_judge
            if judge is not None:
                judge.observe(self._tracked_set)

        def _resolve_success_condition(self, request: Any) -> SuccessCondition | None:
            """The success condition in force for this goal, or ``None`` (issue #635).

            The goal's own typed condition wins; else the one the deploy scene declares
            for this goal's prompt (``success_conditions_json``,
            ``success_condition_for_prompt``). A goal with another prompt — a wrapped
            Nav2 move, a different task — is judged by none.

            Raises:
                ROSConfigError: The supplied condition does not validate. A dispatcher
                    that said what success is never silently gets a run judged by nothing.
            """
            from pydantic import TypeAdapter

            try:
                if bool(getattr(request, "success_condition_valid", False)):
                    return SuccessCondition.from_idl(request.success_condition)
                raw = self.get_parameter("success_conditions_json")
                text = raw.get_parameter_value().string_value
                if not text:
                    return None
                declared = TypeAdapter(dict[str, SuccessCondition]).validate_json(text)
                condition = success_condition_for_prompt(str(request.prompt), declared)
                if condition is None:
                    self.get_logger().info(
                        f"rskill_runner.success_condition_unmatched: the scene declares "
                        f"conditions for {sorted(declared)}, none for this goal's prompt "
                        f"{str(request.prompt)!r}; its task outcome is not judged"
                    )
                return condition
            except (ValueError, TypeError) as exc:
                raise ROSConfigError(
                    f"the supplied success condition does not validate, so the goal is "
                    f"refused: {exc!s}"
                ) from exc

        def _success_condition_met(self, tracked: Any) -> bool:
            """True once a goal's ``end_on_success`` condition has settled (latched for the Result).

            The goal's ``SuccessJudge`` is fed by ``_on_tracked_objects``. ``tracked`` is
            the world-state snapshot's set: ``None`` (no tracker, or its set went stale)
            decides nothing. False with no condition declared, or one that only labels
            the result.
            """
            home = getattr(self, "_goal_home_condition", None)
            if home is not None:
                judged = self._arms_home_outcome()
                if not home.end_on_success or judged.verdict is not TaskVerdict.SUCCEEDED:
                    return False
                self._goal_task_outcome = judged
                self.get_logger().info(
                    f"rskill_runner.success_condition_met rskill={self._active_skill_id}: "
                    f"{judged.reason}"
                )
                return True
            judge = self._goal_success_judge
            if judge is None or tracked is None or not judge.condition.end_on_success:
                return False
            judged = judge.outcome()
            if judged.verdict is not TaskVerdict.SUCCEEDED:
                return False
            # The verdict that ends the goal is the one its Result reports.
            self._goal_task_outcome = judged
            self.get_logger().info(
                f"rskill_runner.success_condition_met rskill={self._active_skill_id}: "
                f"{judged.reason}"
            )
            return True

        def _arms_home_outcome(self) -> TaskOutcome:
            """An ``arms_at_home`` condition judged now: every hand at ``arms_home_pose``.

            ``succeeded`` when every hand is within ``arms_home_radius_m`` of where the
            manifest's ``arms_home_pose`` puts it, ``failed`` when one is further, ``unknown``
            with no such pose or no joint state.
            """

            def outcome(verdict: TaskVerdict, reason: str) -> TaskOutcome:
                return TaskOutcome(verdict=verdict, source="success_condition", reason=reason)

            off = self._hands_off_home()
            if off is None:
                return outcome(
                    TaskVerdict.UNKNOWN, "no arms_home_pose or no joint state to judge it on"
                )
            radius = float(self.get_parameter("arms_home_radius_m").value)
            if off <= radius:
                return outcome(
                    TaskVerdict.SUCCEEDED, f"every hand is within {radius:.2f} m of home"
                )
            return outcome(
                TaskVerdict.FAILED, f"a hand is {off:.2f} m from home (limit {radius:.2f} m)"
            )

        def _hands_off_home(self, pose: Mapping[str, float] | None = None) -> float | None:
            """``hands_off_pose`` for ``pose`` (default ``arms_home_pose``) now.

            ``None`` when the robot declares no ``arms_home_pose`` or no joint state is read.
            """
            from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError

            desc = self._description
            if desc is None or not desc.arms_home_pose or self._hal is None:
                return None
            pose = pose or desc.arms_home_pose
            names = [joint.name for joint in desc.joints]
            try:
                measured = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
            except (ROSPerceptionStale, ROSRuntimeError):  # stale, or none received yet
                return None
            return hands_off_pose(desc, pose, dict(zip(names, measured, strict=True)))

        def _on_scene_grade(self, msg: Any) -> None:
            """Keep the latest scene grade of the running goal's own prompt."""
            try:
                grade = json.loads(msg.data)
            except ValueError:
                self.get_logger().warning(f"rskill_runner.scene_grade_unreadable: {msg.data!r}")
                return
            if not isinstance(grade, dict):
                return
            with self._goal_lock:  # never interleaved with a goal swapping its prompt
                self._scene_grade = grade
                # Frozen once `_goal_done` decided on it: a regrade while the hand backs out
                # (the box settling) never rewrites the outcome (r4).
                if self._active_goal is not None and not getattr(self, "_goal_grade_frozen", False):
                    self._goal_scene_grade = (
                        goal_scene_grade(grade, self._goal_prompt) or self._goal_scene_grade
                    )

        def _release_wait_over(self) -> bool:
            """Freeze the arms on a graded placement; True once the release wait has lapsed.

            The scene graded the goal's prompt a placement (``scene_grade_placed``) but the
            goal did not end (``_scene_grade_met``): the hand still holds the object. Every
            arm joint is held at its measured position from here (``_send_tick``), the grip
            keeps following the policy so it lets go, and the goal ends on the release
            (``_scene_grade_met``) or ``PLACED_RELEASE_WAIT_S`` later on the graph clock,
            with the scene's grade as its outcome. A policy makes no further arm motion after
            the placement it was asked for (aisle m11b: graded complete, then pulled back out).
            """
            now_ns = int(self.get_clock().now().nanoseconds)
            if getattr(self, "_placed_hold", None) is None:
                grade = self._goal_scene_grade
                if grade is None or not scene_grade_placed(grade) or self._hal is None:
                    return False
                from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError

                assert self._description is not None
                names = [joint.name for joint in self._description.joints]
                try:
                    q = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
                except (ROSPerceptionStale, ROSRuntimeError):  # stale, or none received yet
                    return False  # nothing to freeze at yet: the next tick tries again
                self._placed_hold = dict(zip(names, q, strict=True))
                self._release_by_ns = now_ns + int(PLACED_RELEASE_WAIT_S * 1e9)
                self.get_logger().info(
                    f"rskill_runner.placed_arms_frozen rskill={self._active_skill_id}: the scene "
                    f"graded {grade.get('grade')!r} with the object still held; the grip "
                    f"follows the policy for up to {PLACED_RELEASE_WAIT_S:.0f} s"
                )
                return False
            if now_ns < self._release_by_ns:
                return False
            # Not ``_goal_completed_by = "scene"``: nothing was let go, so a partial grade
            # still in the hand reads failed (``_stamp_task_outcome``, review of #792).
            self.get_logger().warning(
                f"rskill_runner.placed_release_wait_over rskill={self._active_skill_id}: "
                f"no release seen in {PLACED_RELEASE_WAIT_S:.0f} s; the goal ends on the "
                "scene's grade"
            )
            return True

        def _goal_done(self, tracked: Any, skill: Any) -> bool:
            """True once the goal's own end condition holds and the hands are out of the slot.

            The scene's success grade, else the goal's success condition, else the release
            wait; then the policy's retreat from the placement box (`_start_retreat`).
            """
            if self._retreat_by_ns is not None:
                return self._retreat_over()
            # Decided and frozen in one step under the lock `_on_scene_grade` takes: a regrade
            # landing between the two would otherwise become the outcome.
            with self._goal_lock:
                done = (
                    self._scene_grade_met(tracked)
                    or (self._goal_scene_grade is None and self._success_condition_met(tracked))
                    or self._release_wait_over()
                )
                if done:
                    self._goal_grade_frozen = True
            return done and not self._start_retreat(skill, tracked)

        def _hands_in_place_box(self) -> list[str] | None:
            """The hands still inside the goal's placement box (empty: none, or no box).

            ``None`` when the joint state cannot be read: where the hands are is unknown.
            """
            from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError

            if self._place_box is None or self._description is None or self._hal is None:
                return []
            names = [joint.name for joint in self._description.joints]
            try:
                q = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
            except (ROSPerceptionStale, ROSRuntimeError):
                return None
            return hands_in_box(
                self._description,
                dict(zip(names, q, strict=True)),
                *self._place_box,
            )

        def _start_retreat(self, skill: Any, tracked: Any = None) -> bool:
            """Keep the goal running while the policy backs out of the placement box.

            False (the goal ends now, as graded) with something still held, no placement box,
            no hand inside it, or a policy that cannot be reset for the home prompt (logged
            and noted in the outcome summary). Otherwise the arms are freed, the grasp
            declaration (and its workspace region) is extended, and the policy is pointed at
            the scene's home prompt when it declares one (a
            ``SuccessCondition.arms_at_home``); without one it
            keeps its prompt. The goal then ends when every hand is out of the box, or
            ``retreat_wait_s`` later, or ``DECLARATION_EXPIRY_MARGIN_S`` before the grasp
            declaration (capped at ``GraspDeclaration.MAX_TIMEOUT_S``) or the place declaration
            would lapse, whichever is first (`_retreat_over`): the goal's own deadline is off,
            so the kernel must never drop the workspace, or the slot it is grown over, under a
            hand still in the slot. The scene grade is frozen from
            here (`_on_scene_grade`): the outcome is the grade the placement ended on.
            """
            from openral_core import GraspDeclaration, SuccessCondition
            from openral_rskill.execution_budget import DECLARATION_EXPIRY_MARGIN_S
            from pydantic import TypeAdapter

            inside = self._hands_in_place_box()
            # The tick's own snapshot (the one the grade was judged on), else the newest set.
            tracks = tracked if tracked is not None else self._tracked_set
            if not inside or still_held(self._held_object_ids, tracks):
                return False  # unknown (None) or out: end now, as before
            raw = self.get_parameter("success_conditions_json").get_parameter_value().string_value
            try:
                declared = TypeAdapter(dict[str, SuccessCondition]).validate_json(raw or "{}")
            except ValueError as exc:
                self.get_logger().warning(
                    f"rskill_runner.retreat_home_prompt_unreadable: success_conditions_json "
                    f"does not validate ({exc}); the retreat keeps the running prompt"
                )
                declared = {}
            home = next((p for p, c in declared.items() if c.arms_at_home), None)
            set_prompt = getattr(skill, "set_goal_prompt", None)
            self._extend_grasp_declaration(GraspDeclaration.MAX_TIMEOUT_S)
            now_ns = int(self.get_clock().now().nanoseconds)
            wait_s = float(self.get_parameter("retreat_wait_s").value)
            by_ns = now_ns + int(wait_s * 1e9)
            # Both declarations bound it: the grasp one carries the workspace region, the place
            # one the slot it is grown over (the tracker drops a lapsed one's zone).
            for decl in (self._active_grasp_declaration, self._active_place_declaration):
                if decl is None or float(decl.timeout_s) <= 0.0:
                    continue
                lapse_ns = int(decl.stamp_ns) + int(
                    (float(decl.timeout_s) - DECLARATION_EXPIRY_MARGIN_S) * 1e9
                )
                if lapse_ns <= now_ns:
                    return False  # a declaration is lapsing already: end now, as before
                by_ns = min(by_ns, lapse_ns)
            if home is not None and callable(set_prompt):
                try:
                    set_prompt(home)
                except ROSSafetyViolation:
                    raise  # CLAUDE.md §1: never a note
                except ROSError as exc:
                    # A policy that could not be reset takes no further step. The placement is
                    # graded: a failed goal would have the reasoner place it again.
                    note = f"retreat_not_started: {type(exc).__name__}: {exc!s}"
                    self.get_logger().error(
                        f"rskill_runner.{note} (hands_in_box={inside}); the goal ends as graded"
                    )
                    self._goal_outcome_summary = (self._goal_outcome_summary or note)[
                        :_OUTCOME_SUMMARY_MAX_CHARS
                    ]
                    return False
            self._placed_hold = None
            self._retreat_started_ns, self._retreat_by_ns = now_ns, by_ns
            self.get_logger().info(
                f"rskill_runner.retreat_started rskill={self._active_skill_id} "
                f"hands_in_box={inside} prompt={home or 'unchanged'!r} "
                f"wait_s={(by_ns - now_ns) / 1e9:.1f}: the goal's deadline is suspended until "
                "the hands are out (the outcome is already graded)"
            )
            return True

        def _retreat_over(self) -> bool:
            """True once every hand has left the placement box, or the retreat wait lapsed."""
            assert self._retreat_by_ns is not None
            now_ns = int(self.get_clock().now().nanoseconds)
            waited = (now_ns - self._retreat_started_ns) / 1e9
            inside = self._hands_in_place_box()
            if inside == []:
                self.get_logger().info(f"rskill_runner.retreat_done waited_s={waited:.2f}")
                note = f"retreat: hands out of the placement box after {waited:.1f} s"
                self._goal_outcome_summary = self._goal_outcome_summary or note
                return True
            if now_ns < self._retreat_by_ns:
                return False  # still inside, or unknown (a stale read): keep waiting
            # ponytail: no MoveIt from inside the slot (its first waypoint out was a kernel
            # stop, aisle m15/m16); the reasoner decides. Plan out here once the workspace
            # box covers the slot on every robot.
            where = ", ".join(inside) if inside else "hands (no joint state)"
            note = f"retreat_timeout: {where} still in the placement box"
            self.get_logger().warning(f"rskill_runner.{note} after {waited:.1f} s")
            self._goal_outcome_summary = self._goal_outcome_summary or note
            return True

        def _scene_grade_met(self, tracked: Any) -> bool:
            """True once the scene grades the running goal a success with the object let go.

            Latched for the Result. ``tracked`` is the world-state snapshot's tracked set: a
            grade that does not itself require release (``scene_grade_ends_goal``) ends the
            goal only once that set shows nothing held.
            """
            if not scene_grade_ends_goal(self._goal_scene_grade, tracked):
                return False
            outcome = scene_grade_outcome(self._goal_scene_grade)
            if outcome is None:
                return False
            self._goal_task_outcome = outcome
            self._goal_completed_by = "scene"
            self.get_logger().info(
                f"rskill_runner.scene_success_met rskill={self._active_skill_id}: {outcome.reason}"
            )
            return True

        @contextlib.contextmanager
        def _task_outcome_stamped(self, span_cm: Any, result: Any) -> Any:
            """Enter ``span_cm`` and, as the goal's body leaves it, stamp ``result``'s task outcome.

            Every terminal path of ``_execute_locked`` returns from inside the
            ``rskill.execute`` span, so this is the one place all of them pass with the
            span still open (an escaping exception, e.g. ``ROSSafetyViolation``, has no
            result to stamp).
            """
            with span_cm as span:
                yield span
                self._stamp_task_outcome(result, span)

        def _stamp_task_outcome(self, result: Any, span: Any) -> None:
            """Write the goal's ``TaskOutcome`` on its result, its span and the log (issue #635).

            A declared ``SuccessCondition`` decides, judged once more now, at goal end
            (``SuccessJudge``). With none declared, a goal the skill itself or a
            completion check ended is ``succeeded`` by that source; anything else is
            ``unknown`` — never a silent success.
            """
            from openral_msgs.action import ExecuteRskill

            # A scene that grades the goal's prompt decides; the tracker only without one.
            outcome = scene_grade_outcome(self._goal_scene_grade) or self._goal_task_outcome
            if (
                outcome is not None
                and outcome.verdict is TaskVerdict.PARTIAL
                and self._goal_completed_by != "scene"
                # Some of several objects placed is partial credit whatever the hand holds.
                and (self._goal_scene_grade or {}).get("in_progress") is not True
            ):
                # Ended on its budget, a stop or a cancel: a partial placement still in the
                # hand is not done (review of #792); only one let go reads partial.
                tracked = (
                    self._aggregator.snapshot().tracked_objects
                    if self._aggregator is not None
                    else None
                )
                if not scene_grade_ends_goal(self._goal_scene_grade, tracked):
                    outcome = TaskOutcome(
                        verdict=TaskVerdict.FAILED,
                        source="scene",
                        reason=(
                            f"{outcome.reason}; "
                            + (
                                "nothing showed the object was let go"
                                if tracked is None
                                else "the object was not let go"
                            )
                        )[: TaskOutcome.MAX_REASON_CHARS],
                    )
            if outcome is None and getattr(self, "_goal_home_condition", None) is not None:
                outcome = self._arms_home_outcome()  # judged on the joints as the goal ends
            judge = self._goal_success_judge
            if outcome is None and judge is not None and self._aggregator is not None:
                # A run that ended on its budget, a stop or a cancel is judged on what the
                # tracker holds now. The goal is already finalized: a judge that cannot
                # run must not cost the caller its Result, so it reads unknown.
                try:
                    if self._aggregator.snapshot().tracked_objects is None:
                        judge.observe(None)  # no tracker, or its set went stale
                    outcome = judge.outcome()
                except ROSSafetyViolation:
                    raise
                except (ROSError, ValueError) as exc:
                    self.get_logger().error(f"rskill_runner.task_outcome_unjudged: {exc!s}")
                    outcome = TaskOutcome(
                        verdict=TaskVerdict.UNKNOWN,
                        source="success_condition",
                        reason=f"the success condition could not be judged: {exc!s}"[
                            : TaskOutcome.MAX_REASON_CHARS
                        ],
                    )
            undecided = outcome is None or outcome.verdict is TaskVerdict.UNKNOWN
            if undecided and result.success and self._goal_completed_by:
                # The skill itself, or a completion check, said the goal is done, and no
                # condition refutes it (one that perception could not decide is named).
                said = (
                    "the skill reported its goal satisfied"
                    if self._goal_completed_by == "skill"
                    else "a completion check ended the goal (/openral/rskill/complete)"
                )
                if outcome is not None:
                    said = f"{said}; its success condition was undecided: {outcome.reason}"
                outcome = TaskOutcome(
                    verdict=TaskVerdict.SUCCEEDED,
                    source=self._goal_completed_by,
                    reason=said[: TaskOutcome.MAX_REASON_CHARS],
                )
            if outcome is None:
                outcome = TaskOutcome(
                    verdict=TaskVerdict.UNKNOWN, reason="no success condition judged this run"
                )
            kinds = ExecuteRskill.Result
            result.task_outcome = {
                TaskVerdict.SUCCEEDED: kinds.TASK_SUCCEEDED,
                TaskVerdict.PARTIAL: kinds.TASK_PARTIAL,
                TaskVerdict.FAILED: kinds.TASK_FAILED,
                TaskVerdict.UNKNOWN: kinds.TASK_UNKNOWN,
            }[outcome.verdict]
            result.task_outcome_json = outcome.model_dump_json()
            span.set_attribute("rskill.task_outcome", outcome.verdict.value)
            span.set_attribute("rskill.task_outcome.source", outcome.source)
            span.set_attribute("rskill.task_outcome.reason", outcome.reason)
            self.get_logger().info(
                f"rskill_runner.task_outcome verdict={outcome.verdict.value} "
                f"source={outcome.source} success={bool(result.success)} reason={outcome.reason}"
            )

        def _on_world_state_failure(self, msg: Any) -> None:
            """End the goal whose object query the tracker exhausted (issue #418).

            An ``exhausted`` ``ObjectQueryEvidence`` whose goal is keyed by this goal's
            armed grasp or place declaration (``"<kind>:<target_id>@<stamp_ns>"``) is the
            reasoner's human-handoff rung: the goal ends along the cancel path with
            ``ROSObjectNotInMemory`` (``FAILURE_OBJECT_NOT_FOUND``) instead of running on
            to its deadline.
            """
            from openral_core import FailureEvidence, ObjectQueryEvidence
            from openral_observability.failure_bus import KIND_OBJECT_QUERY
            from pydantic import TypeAdapter, ValidationError

            if int(msg.kind) != KIND_OBJECT_QUERY:
                return
            adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
            try:
                evidence = adapter.validate_json(msg.evidence_json)
            except ValidationError as exc:
                self.get_logger().error(f"rskill_runner.object_query_undecodable: {exc!s}")
                return
            if not isinstance(evidence, ObjectQueryEvidence) or evidence.escalation != "exhausted":
                return
            keys = {
                f"{kind}:{d.target_id}@{d.stamp_ns}"
                for kind, d in (
                    ("grasp", self._active_grasp_declaration),
                    ("place", self._active_place_declaration),
                )
                if d is not None
            }
            if evidence.goal_id not in keys:
                return
            with self._goal_lock:
                if self._active_goal is None or self._base_moved is not None:
                    # A station exit already ends this goal and wins in ``_end_cancelled``:
                    # keep its evidence (issue #790).
                    return
                self._object_not_found = evidence.to_exception()
                from openral_msgs.action import ExecuteRskill

                self._goal_evidence = (
                    int(ExecuteRskill.Result.FAILURE_OBJECT_NOT_FOUND),
                    evidence.model_dump_json(),
                )
                self._cancel_requested = True
            self.get_logger().error(
                f"rskill_runner.object_not_found goal={evidence.goal_id} "
                f"label={evidence.label!r}: ending the goal (FAILURE_OBJECT_NOT_FOUND)"
            )

        def _station_nodes(self) -> list[str]:
            """``station_perception_nodes`` without the declaration placeholder."""
            raw = self.get_parameter("station_perception_nodes").value or []
            return [str(n).strip().lstrip("/") for n in raw if str(n).strip()]

        def _goal_manifest(self, *, rskill_id: str, revision: str) -> RSkillManifest | None:
            """The manifest of the skill a goal names, or ``None`` when it cannot be read here.

            The resident skill's when it is the requested one, else the resolver's (no weights
            load); ``None`` for an opaque resolver.

            Raises:
                ROSConfigError: The resolver cannot resolve ``rskill_id``.
            """
            resident = self._resident_skill
            # The resident's revision, or any when the goal pins none (`_acquire_skill`'s rule).
            if (
                resident is not None
                and self._resident_key[:1] == (rskill_id,)
                and (not revision or self._resident_key[1] == revision)
            ):
                manifest = getattr(resident, "manifest", None)
                if manifest is not None:
                    return cast("RSkillManifest", manifest)
            resolver = self._skill_resolver
            if isinstance(resolver, TwoPhaseSkillResolver):
                self._goal_resolved = resolver.resolve(rskill_id=rskill_id, revision=revision)
                return self._goal_resolved.manifest
            return None

        def _station_perception_for(
            self, *, rskill_id: str, manifest: RSkillManifest | None, goal_handle: Any = None
        ) -> None:
            """Put the station perception in the state this skill's manifest needs.

            No-op without ``station_perception_nodes`` and ``station_perception_service``.
            ``manifest`` is the goal's (``_goal_manifest``). An arm / gripper skill activates
            the nodes (the segmenter) and switches the tracker's station perception on; a
            base-only skill switches it off and deactivates them, before its goal is sent.
            A skill that actuates nothing leaves both as they are, and so does the end of a
            goal: the perception stays on across the goals at one station (pick, then place)
            instead of reloading the segmenter per goal, and the next base-only goal turns it
            off. A skill whose manifest cannot be read here (an opaque resolver) is treated as
            a manipulation skill: perception on, the kernel retiring every allowance once the
            base moves.

            Raises:
                ROSPerceptionStale: A node did not become active, or the switch did not turn
                    on (named in the message). Turning off is best effort (logged): the base
                    leaving the station retires the tracks' allowances in the kernel anyway,
                    and a crashed segmenter must not stop every Nav2 goal.
            """
            nodes = self._station_nodes()
            service = self._station_service()
            if not nodes and not service:
                return
            wanted = station_perception_wanted(manifest) if manifest is not None else True
            why = (
                "manifest_unavailable"
                if manifest is None
                else "no_actuators"
                if wanted is None
                else "actuates_arm"
                if wanted
                else "base_only"
            )
            self.get_logger().info(
                f"rskill_runner.station_perception skill={rskill_id} wanted={wanted} why={why} "
                f"nodes={nodes} service={service or '-'}"
            )
            if wanted is None:
                return
            if wanted:
                self._wait_base_settled(rskill_id, goal_handle)
                if self._cancel_requested or (goal_handle and goal_handle.is_cancel_requested):
                    return  # cancelled while settling: nothing is switched on
                for node in nodes:  # the segmenter before the tracker that calls it
                    self._station_transition(node, active=True, raise_on_failure=True)
                self._station_switch(True, raise_on_failure=True)
            else:
                self._station_switch(False, raise_on_failure=False)
                for node in reversed(nodes):
                    self._station_transition(node, active=False, raise_on_failure=False)

        def _move_arms_home(
            self, goal_handle: Any, rskill_id: str, *, required: bool, cancellable: bool = True
        ) -> None:
            """Plan the joints ``arms_down_pose`` names to it with MoveIt, and wait for arrival.

            Never a blind joint ramp: a hand inside a tote swept straight to home goes
            through its wall (aisle h10: the arm stuck 0.17 / 0.42 rad short). ``move_group``
            plans in the ``openral_home`` group of the robot's generated model
            (``openral_core.moveit_config``) around the kernel's own voxels (the
            ``moveit_scene_node``), and every waypoint replays through the kernel. No
            ``move_group``: the move fails (``ROSPlanningError``); it never falls back.

            Nothing to do when every planned joint is already home (``arms_are_down``). The
            plan commands every joint of the ``openral_home`` group (``home_held_joints``
            are outside it), and arrival is checked for every one of them. A joint measured
            outside its range is planned home (MoveIt clamps the start state).

            Args:
                goal_handle: The goal, for cancellation between waypoints.
                rskill_id: The goal's skill, for the log.
                required: The reasoner asked (``start_from_home``): a robot without a home
                    pose refuses the goal. Otherwise a missing home pose is a no-op.
                cancellable: Whether the goal's cancel stops the move (not at a goal's end,
                    where the cancel being honoured is the goal's own).

            Raises:
                ROSConfigError: ``required`` and the robot declares no ``arms_down_pose``.
                ROSPlanningError: MoveIt could not plan or run the move.
                ROSRuntimeError: The joints did not reach the home pose in time.
                ROSEStopRequested: A safety stop during the move.
            """
            from openral_core.exceptions import ROSConfigError

            assert self._description is not None
            home = self._description.arms_down_pose
            if not home:
                if required:
                    raise ROSConfigError(
                        f"start_from_home: robot {self._description.name!r} declares no "
                        "arms_down_pose"
                    )
                if not self._arms_down_pose_missing_logged:
                    self._arms_down_pose_missing_logged = True
                    self.get_logger().info(
                        f"rskill_runner.arms_down_pose_missing robot={self._description.name}: "
                        "the arms are not moved before a drive"
                    )
                return
            assert self._hal is not None
            joints = self._description.joints
            names = [joint.name for joint in joints]
            measured = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
            if arms_are_down(joints, home, measured):
                return
            # A robot with a trained home is planned down only from it, or from close to the
            # down pose itself (a joint a hair off after an earlier move, aisle m17): a hand
            # still in a tote starts the plan in collision, and its first waypoint out is a
            # kernel stop (aisle m15, m16). The policy's home prompt retreats it first.
            off = self._hands_off_home()
            radius = float(self.get_parameter("arms_home_radius_m").value) if off else 0.0
            # An unreadable distance to the down pose is not "near it".
            down = self._hands_off_home(home) if off is not None else None
            near_down = down is not None and down <= radius
            if off is not None and off > radius and not near_down:
                from openral_core.exceptions import ROSPlanningError

                raise ROSPlanningError(
                    f"a hand is {off:.2f} m from arms_home_pose (limit {radius:.2f} m): run "
                    "the skill's home prompt first, the arms are lowered after it"
                )
            held = home_held_joints(joints, home)
            target = [m if n in held else home[n] for n, m in zip(names, measured, strict=True)]
            outcome = self._plan_arms_home(goal_handle, cancellable=cancellable)
            if outcome is None:
                self._wait_arms_stowed(target, held, names, goal_handle, cancellable=cancellable)
            self.get_logger().info(
                f"rskill_runner.arms_home skill={rskill_id} "
                f"outcome={'done' if outcome is None else outcome[1]}"
            )

        def _plan_arms_home(self, goal_handle: Any, *, cancellable: bool) -> tuple[int, str] | None:
            """Plan to the home pose with ``move_group`` and replay it through the kernel.

            Builds ``home_skill_id`` (a ``kind: ros_action`` MoveGroup joint-goal wrapper)
            retargeted at the home group and pose. The reasoner-facing dispatch gates are
            not applied: this is the runner's own move on a model generated from this
            robot's manifest, so any robot with a home pose can make it.

            Returns:
                ``None`` once the plan has run, or ``(FAILURE_CANCELLED, "cancelled")``.

            Raises:
                ROSPlanningError: MoveIt could not plan (no ``move_group``, start or goal in
                    collision, no path) even with the hand allowed the contacts the kernel
                    tolerates by phase (the one retry, after a refused plan), or the skill
                    could not be built.
                ROSEStopRequested: A safety stop during the replay, or one latched while
                    ``move_group`` was asked about a refused plan's start state.
            """
            from openral_core.exceptions import ROSPlanningError, ROSRuntimeError

            assert self._description is not None
            skill_id = str(self.get_parameter("home_skill_id").value)
            try:
                return self._plan_arms_home_once(
                    goal_handle, skill_id, cancellable=cancellable, hand_contacts=False
                )
            except ROSPlanningError as exc:
                cause = exc.__cause__
                refused = isinstance(cause, ROSRuntimeError) and not self._approach_actions_sent
                waivable = refused and bool(_START_IN_COLLISION.search(str(cause)))
                if refused and not waivable and _PLAN_FAILURE.search(str(cause)):
                    waivable = self._hand_in_carrier_clearance()
                    # A safety stop during the state check is the cause, not the refused
                    # plan; the plan's own failure is logged first.
                    self.get_logger().warning(f"rskill_runner.arms_home_refused {exc!s}")
                    self._raise_if_safety_aborted("checking the home plan's start state")
                if not waivable:
                    # It planned and moved (a stall or lapse), or MoveIt failed for another
                    # reason (a timeout, no server, an unconfirmed cancel, a goal in collision,
                    # a start colliding by more than the hand in a carrier): the hand's
                    # clearance is waived only for a start MoveIt itself calls in collision.
                    raise
                # MoveIt refused to plan (a skill stopped mid-pick leaves the hand in what the
                # robot carries, a start MoveIt calls in collision). Once more, the hand
                # allowed the contacts the kernel tolerates by phase, for this plan only.
                self.get_logger().warning(
                    f"rskill_runner.arms_home_retry allow_hand_contacts=true after: {exc!s}"
                )
            return self._plan_arms_home_once(
                goal_handle, skill_id, cancellable=cancellable, hand_contacts=True
            )

        def _hand_in_carrier_clearance(self) -> bool:
            """Whether ``move_group`` calls the current state in collision by hand vs carrier only.

            One ``/check_state_validity`` call (the client made in ``on_configure``) on the
            ``openral_home`` group with the
            monitored state (an empty diff). ``True`` only when the state is invalid and every
            contact is a pair ``allow_hand_contacts`` relaxes (``moveit_hand_contact_pairs``).
            ``False`` when move_group does not answer in ``_STATE_VALIDITY_TIMEOUT_S`` or the
            query fails: an unknown start never waives a clearance.
            """
            from openral_core.moveit_config import MOVEIT_HOME_GROUP, moveit_hand_contact_pairs

            assert self._description is not None
            if self._state_validity_client is None:  # no moveit_msgs at configure
                self.get_logger().warning("rskill_runner.start_state_unknown: no moveit_msgs")
                return False
            try:
                from moveit_msgs.srv import GetStateValidity

                request = GetStateValidity.Request()
                request.robot_state.is_diff = True
                request.group_name = MOVEIT_HOME_GROUP
                reply = self._station_call(
                    self._state_validity_client, request, _STATE_VALIDITY_TIMEOUT_S
                )
            except Exception as exc:  # reason: rclpy/IDL errors at teardown; unknown = no waiver
                self.get_logger().warning(f"rskill_runner.start_state_unknown: {exc!r}")
                return False
            if reply is None:
                self.get_logger().warning(
                    "rskill_runner.start_state_unknown: /check_state_validity did not answer"
                )
                return False
            pairs = {frozenset((c.contact_body_1, c.contact_body_2)) for c in reply.contacts}
            waivable = {frozenset(p) for p in moveit_hand_contact_pairs(self._description)}
            contacts = sorted("-".join(sorted(p)) for p in pairs)
            self.get_logger().info(
                f"rskill_runner.start_state valid={bool(reply.valid)} contacts={contacts}"
            )
            return not reply.valid and bool(pairs) and pairs <= waivable

        def _plan_arms_home_once(
            self, goal_handle: Any, skill_id: str, *, cancellable: bool, hand_contacts: bool
        ) -> tuple[int, str] | None:
            """One plan-and-replay of ``_plan_arms_home``; ``hand_contacts`` per the rSkill."""
            from openral_core.exceptions import ROSError, ROSPlanningError, ROSSafetyViolation
            from openral_msgs.action import ExecuteRskill

            goal: dict[str, object] = {"target": "named_pose", "named_pose": "home"}
            goal.update(self._moveit_arrival())
            if hand_contacts:
                goal["allow_hand_contacts"] = True
            goal_params = json.dumps(goal)
            resolver = self._skill_resolver
            skill: rSkillBase | None = None
            try:
                resolved = (
                    resolver.resolve(rskill_id=skill_id, revision="")
                    if isinstance(resolver, TwoPhaseSkillResolver)
                    else None
                )
                if resolved is not None:
                    _check_home_skill(resolved.manifest, commercial_deployment_from_env())
                skill = self._build_and_check(
                    rskill_id=skill_id,
                    revision="",
                    resolved=resolved,
                    prompt="move_home",
                    prompt_metadata_json="",
                    goal_params_json=goal_params,
                )
                if not self._run_approach_skill(skill, goal_handle, cancellable=cancellable):
                    return (int(ExecuteRskill.Result.FAILURE_CANCELLED), "cancelled")
            except ROSSafetyViolation:
                raise  # an e-stop or any other violation is never a planning failure
            except ROSError as exc:
                raise ROSPlanningError(
                    f"move home with MoveIt ({skill_id}) failed: {type(exc).__name__}: {exc!s}"
                ) from exc
            finally:
                if skill is not None:
                    with contextlib.suppress(Exception):
                        skill.shutdown()
            return None

        def _home_before_final(self, result: Any, transition: str) -> str:
            """Run the goal-end move home; an e-stop in it aborts the goal with its cause.

            Only ``ROSEStopRequested`` becomes the goal's result (as an e-stop in the rollout
            does); any other ``ROSSafetyViolation`` propagates to the safety supervisor.

            A goal that did not succeed and ends with something in a hand
            (``/openral/attachment_state``) skips the move and says so in its
            ``failure_reason``.
            """
            from openral_core.exceptions import ROSEStopRequested

            # getattr: tests build the node without __init__
            held = still_held(self._held_object_ids, getattr(self, "_tracked_set", None))
            if transition != "succeed" and held and self._home_after_goal is not None:
                # A goal that failed mid-carry: the reasoner decides (retry the skill, or
                # release), never a free-space move with something in the hand. The next
                # drive still plans the arms home first, and is refused if it cannot.
                self._home_after_goal = None
                note = f"holding {', '.join(held)}: the arms were not moved home"
                self.get_logger().warning(f"rskill_runner.arms_home_skipped {note}")
                reason = str(result.failure_reason)
                result.failure_reason = f"{reason}; {note}" if reason else note
                return transition
            try:
                self._home_at_goal_end()
            except ROSEStopRequested as exc:
                self.get_logger().error(f"rskill_runner.arms_home_safety_stop: {exc!s}")
                result.success = False
                result.failure_reason = f"safety_estop:{exc!s}"
                result.failure_kind = _failure_kind_for_exception(exc)
                return "abort"
            return transition

        def _home_at_goal_end(self) -> None:
            """Move the arms home as a manipulation goal ends, before its declarations go.

            Every end but a safety stop: success, failure and cancel (the cancel is the
            goal's, not this move's, so the move ignores it). Its failures are logged, not
            raised: the goal's own result stands, and the next drive's check retries. A
            safety stop during the move is raised (CLAUDE.md §1: never silenced).
            """
            # Every goal end comes through here (`_finalize_goal`, `_reset_active_goal`): a
            # skill's gravity feed-forward switch ends with it, before the move home, whose
            # MoveIt replay needs the arm on its waypoints (no sag).
            with self._goal_lock:
                # The result is decided (issue #790, ``_close_base_watch``): an exit during
                # this move ends nothing, nor relabels a failure already made.
                self._base_watch_epoch = None
            if getattr(self, "_gravity_off", False):  # tests build the node without __init__
                self._switch_gravity_compensation(enabled=True)
            self._placed_hold = None  # the move home is MoveIt's, never frozen
            goal_handle, self._home_after_goal = self._home_after_goal, None
            if goal_handle is None or self._goal_stopped():
                return
            from openral_core.exceptions import ROSError, ROSSafetyViolation

            with self._goal_lock:
                self._cancel_requested = False
            # A robot with a trained home leaves the arms where the goal ends: a retry or
            # the next manipulation starts from the policy's home, and the arms are lowered
            # only before a drive (``_move_arms_home`` in the drive's own goal), from there.
            # Lowering after every goal cost a MoveIt move down and a policy move back up
            # between two attempts at the same shelf (aisle m17).
            if self._hands_off_home() is not None:
                self.get_logger().info("rskill_runner.arms_down_deferred until the next drive")
                return
            # Otherwise the move starts wherever the policy stopped, maybe inside a tote: the
            # hand keeps its contact allowance for it (to the declaration cap; the replay
            # stops before it lapses, _grasp_allowance_lapsing), or the first waypoint out is
            # a kernel stop (aisle m15, m16).
            from openral_core import GraspDeclaration

            self._extend_grasp_declaration(GraspDeclaration.MAX_TIMEOUT_S)
            try:
                self._move_arms_home(
                    goal_handle, self._active_skill_id, required=False, cancellable=False
                )
            except ROSSafetyViolation:
                raise
            except ROSError as exc:
                self.get_logger().warning(f"rskill_runner.arms_home_failed at goal end: {exc!s}")

        def _wait_arms_stowed(
            self,
            target: list[float],
            held: frozenset[str],
            names: list[str],
            goal_handle: Any,
            *,
            cancellable: bool = True,
        ) -> None:
            """Block until the commanded joints measure at ``target``; raise if they never do.

            The ramp is paced on the wall clock, so a sim running slower than real time has
            published its last waypoint while the arms are still moving: the base must not
            start driving then. Bounded by ``action_applied_timeout_s`` on the graph clock
            (sim time under ``use_sim_time``: a 0.25x sim needs 4x the wall time), with a
            wall backstop as in ``_wait_base_settled``. Samples at least once.

            Raises:
                ROSRuntimeError: The arms were not at the stow pose within the timeout.
            """
            from openral_core.exceptions import ROSRuntimeError

            assert self._hal is not None
            bounds = self._starting_pose_bounds()
            timeout_s = float(self.get_parameter("action_applied_timeout_s").value)
            clock = self.get_clock()
            start_s = clock.now().nanoseconds * 1e-9
            wall_deadline = time.monotonic() + max(timeout_s * 20.0, 30.0)  # sim may crawl
            measured: list[float] = []
            while True:
                self._raise_if_safety_aborted("moving the arms home")
                if cancellable and (self._cancel_requested or goal_handle.is_cancel_requested):
                    return  # the goal ends on its own cancel check, before the base moves
                measured = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
                want = [
                    m if n in held else t for n, m, t in zip(names, measured, target, strict=True)
                ]
                if starting_pose_reached(measured, want, bounds) and within_limits(
                    self._description.joints if self._description else [], measured, held
                ):
                    return
                now_s = clock.now().nanoseconds * 1e-9
                if now_s - start_s >= timeout_s or time.monotonic() >= wall_deadline:
                    break
                time.sleep(0.02)
            off = [
                (n, round(t - m, 4))
                for n, m, t in zip(names, measured, target, strict=True)
                if n not in held and abs(t - m) > _STOW_HOLD_TOLERANCE
            ]
            raise ROSRuntimeError(
                f"arms not at the home pose within {timeout_s:g} s. (joint, home - measured): {off}"
            )

        def _wait_base_settled(self, rskill_id: str, goal_handle: Any = None) -> None:
            """Block until the base holds still (``base_settled``), or the timeout passes.

            The kernel anchors the station when this skill's allowances go live; a base still
            creeping from Nav2's final turn then leaves it within seconds and the skill aborts.
            Polls the HAL's cached ``/joint_states`` on the graph clock. No-op without
            ``base_joints`` or with ``base_settle_timeout_s`` 0.

            Returns early on the goal's cancel (the caller ends it before activating anything).

            Raises:
                ROSRuntimeError: The base was still moving at the timeout. The goal is
                    refused before anything is declared or activated: an arm skill on a
                    moving base loses its allowances mid-reach and latches the kernel.
                ROSEStopRequested: A safety stop latched while waiting.
            """
            from openral_core.exceptions import ROSRuntimeError

            base = list(self._description.base_joints or []) if self._description else []
            timeout_s = float(self.get_parameter("base_settle_timeout_s").value)
            if len(base) < 3 or timeout_s <= 0.0 or self._hal is None:  # [x, y, yaw]
                return
            window_s = float(self.get_parameter("base_settle_window_s").value)
            tol_m = float(self.get_parameter("base_settle_tolerance_m").value)
            tol_rad = float(self.get_parameter("base_settle_tolerance_rad").value)
            clock = self.get_clock()
            start_s = clock.now().nanoseconds * 1e-9
            wall_deadline = time.monotonic() + max(timeout_s * 20.0, 30.0)  # sim may crawl
            samples: list[tuple[float, float, float, float]] = []
            last_stamp: int | None = None
            while True:
                self._raise_if_safety_aborted("waiting for the base to settle")
                if self._cancel_requested or (goal_handle and goal_handle.is_cancel_requested):
                    return  # the goal ends on its own cancel check, before anything activates
                now_s = clock.now().nanoseconds * 1e-9
                try:
                    state = self._hal.read_state()
                    # One sample per /joint_states observation, timed when first seen on the
                    # graph clock: re-reading the cached frame is not a new observation.
                    if state.stamp_ns != last_stamp:
                        last_stamp = state.stamp_ns
                        pos = dict(zip(state.name, state.position, strict=False))
                        samples.append((now_s, pos[base[0]], pos[base[1]], pos[base[2]]))
                except (ROSError, KeyError) as exc:
                    # No sample this poll; the window then simply fills later.
                    self.get_logger().debug(f"rskill_runner.base_settle_read_failed {exc!r}")
                samples = [s for s in samples if s[0] >= now_s - window_s - 0.2]
                fresh = bool(samples) and now_s - samples[-1][0] <= _SETTLE_MAX_GAP_S
                if fresh and base_settled(
                    samples, window_s=window_s, tolerance_m=tol_m, tolerance_rad=tol_rad
                ):
                    self.get_logger().info(
                        f"rskill_runner.base_settled skill={rskill_id} "
                        f"waited_s={now_s - start_s:.2f} (graph clock)"
                    )
                    return
                if now_s - start_s > timeout_s or time.monotonic() > wall_deadline:
                    self.get_logger().warning(
                        f"rskill_runner.base_not_settled skill={rskill_id} after "
                        f"{now_s - start_s:.2f} s (graph clock): goal refused"
                    )
                    raise ROSRuntimeError(
                        f"the base did not hold still for {window_s:g} s within "
                        f"{timeout_s:g} s; {rskill_id} is not started on a moving base"
                    )
                time.sleep(0.02)

        def _station_service(self) -> str:
            return str(self.get_parameter("station_perception_service").value or "").strip()

        def _station_switch(self, on: bool, *, raise_on_failure: bool) -> None:
            """Switch the tracker's station perception (``station_perception_service``)."""
            from openral_core.exceptions import ROSPerceptionStale
            from std_srvs.srv import SetBool

            service = self._station_service()
            if not service:
                return
            timeout_s = float(self.get_parameter("station_perception_timeout_s").value)
            client = self._station_clients.get(service)
            if client is None:
                client = self.create_client(SetBool, service, callback_group=self._action_cb_group)
                self._station_clients[service] = client
            req = SetBool.Request()
            req.data = on
            reply = self._station_call(client, req, timeout_s)
            if reply is not None and bool(reply.success):
                self.get_logger().info(
                    f"rskill_runner.station_perception_switch service={service} on={on}"
                )
                return
            reason = f"station perception switch {service!r} did not turn {'on' if on else 'off'}"
            self.get_logger().error(f"rskill_runner.station_perception_failed: {reason}")
            if raise_on_failure:
                raise ROSPerceptionStale(reason)

        def _station_call(self, client: Any, request: Any, timeout_s: float) -> Any:
            """One service round trip on the reentrant group; ``None`` when it did not answer.

            ``timeout_s`` bounds the whole round trip, discovery included. An unanswered
            request is dropped from the client (``remove_pending_request``), so a late reply
            is not delivered to a future nobody waits on.
            """
            deadline = time.monotonic() + timeout_s
            if not client.wait_for_service(timeout_sec=timeout_s):
                return None
            done = threading.Event()
            future = client.call_async(request)
            future.add_done_callback(lambda _f: done.set())
            if not done.wait(max(0.0, deadline - time.monotonic())):
                client.remove_pending_request(future)
                future.cancel()
                return None
            return future.result()

        def _station_transition(self, node: str, *, active: bool, raise_on_failure: bool) -> None:
            """Drive ``node`` to ACTIVE (``active``) or INACTIVE; logs every transition."""
            from lifecycle_msgs.msg import State, Transition
            from lifecycle_msgs.srv import ChangeState, GetState
            from openral_core.exceptions import ROSPerceptionStale

            target = "active" if active else "inactive"
            timeout_s = float(self.get_parameter("station_perception_timeout_s").value)
            clients = self._station_clients.get(node)
            if clients is None:
                clients = (
                    self.create_client(
                        GetState, f"/{node}/get_state", callback_group=self._action_cb_group
                    ),
                    self.create_client(
                        ChangeState, f"/{node}/change_state", callback_group=self._action_cb_group
                    ),
                )
                self._station_clients[node] = clients
            get_client, change_client = clients

            def call(client: Any, request: Any) -> Any:
                return self._station_call(client, request, timeout_s)

            state = call(get_client, GetState.Request())
            current = None if state is None else int(state.current_state.id)
            goal_id = State.PRIMARY_STATE_ACTIVE if active else State.PRIMARY_STATE_INACTIVE
            if current == goal_id:
                self.get_logger().info(
                    f"rskill_runner.station_perception_unchanged node={node} state={target}"
                )
                return
            ok = False
            if current in (State.PRIMARY_STATE_ACTIVE, State.PRIMARY_STATE_INACTIVE):
                req = ChangeState.Request()
                req.transition.id = (
                    Transition.TRANSITION_ACTIVATE if active else Transition.TRANSITION_DEACTIVATE
                )
                # The label makes rclpy refuse a transition made redundant by another
                # activator since the read above, instead of raising in the target.
                req.transition.label = "activate" if active else "deactivate"
                reply = call(change_client, req)
                ok = reply is not None and bool(reply.success)
                if not ok:
                    # Refused or unanswered: the state, not the reply, decides (another
                    # activator may have reached the goal first).
                    state = call(get_client, GetState.Request())
                    ok = state is not None and int(state.current_state.id) == goal_id
            if ok:
                self.get_logger().info(
                    f"rskill_runner.station_perception_transition node={node} state={target}"
                )
                return
            reason = (
                f"station perception node {node!r} did not reach {target} "
                f"(state_id={current}, timeout_s={timeout_s:g})"
            )
            self.get_logger().error(f"rskill_runner.station_perception_failed: {reason}")
            if raise_on_failure:
                raise ROSPerceptionStale(reason)

        def _await_workspace_armed(self, goal_handle: Any) -> None:
            """Hold the goal's first motion until its declared workspace is confirmed (#866).

            The kernel arms a goal's #349 workspace from the producer's echo of the grasp
            declaration this goal just published; a chunk sent before that is checked with no
            workspace, so a hand still resting where the previous goal was allowed to touch
            latched an e-stop at step 0. Waits only when the declaration carries a
            ``workspace_box`` and object tracking runs (the producer). Bounded by
            ``workspace_armed_wait_s``; past it the goal proceeds with no workspace and says so.
            """
            decl = self._active_grasp_declaration
            if decl is None or decl.workspace_box is None or self._object_tracking_mode() == "off":
                return
            wait_s = self.get_parameter("workspace_armed_wait_s").get_parameter_value().double_value
            start = time.monotonic()
            while time.monotonic() - start < wait_s:
                if self._declaration_echo == (decl.stamp_ns, True):
                    # ponytail: the kernel reads the echo one relay later (world_state_fast,
                    # 30 Hz); 0.1 s covers three of its periods. A kernel ack if that ever races.
                    time.sleep(0.1)
                    self.get_logger().info(
                        f"rskill_runner.workspace_armed target={decl.target_id} "
                        f"waited_s={time.monotonic() - start:.2f}"
                    )
                    return
                if (
                    self._goal_stopped()
                    or self._cancel_requested
                    or goal_handle.is_cancel_requested
                ):
                    return
                time.sleep(0.02)
            self.get_logger().warning(
                f"rskill_runner.workspace_unarmed target={decl.target_id}: no confirmed "
                f"workspace within workspace_armed_wait_s={wait_s:g}s; proceeding without one"
            )

        def _await_grounding(self, goal_handle: Any) -> None:
            """Wait for the armed TARGET (``grounding_wait_s``) and CONTEXT queries to ground.

            CONTEXT queries hold the wait at most ``grounding_context_wait_s``.

            Only queries that rode the armed grasp declaration count (with none in force
            the tracker never got them, and nothing is waited for). A query is grounded
            when the tracker's newest set holds ``min_instances`` CONFIRMED / OCCLUDED /
            BOUND tracks of its label and role keyed to this declaration
            (``ungrounded_target_queries``). Logs ``grounding_ready`` or
            ``grounding_incomplete``.

            Raises:
                ROSPerceptionStale: ``grounding_required`` and a TARGET query is still
                    ungrounded after the wait (a CONTEXT one only ends the wait).
            """
            from openral_core import ObjectRole
            from openral_core.exceptions import ROSPerceptionStale

            decl = self._active_grasp_declaration
            # CONTEXT queries are waited for too, never required: the neighbours the hand may
            # brush explain their cells only once tracked (Spark R273, 2026-10-23: the hand
            # met a tote carton 0.6 s before its track was minted).
            queries = (
                tuple(
                    q
                    for q in decl.target_queries
                    if q.role in (ObjectRole.TARGET, ObjectRole.CONTEXT)
                )
                if decl is not None
                else ()
            )
            if not queries:
                return
            key = f"{decl.target_id}@{decl.stamp_ns}"  # the tracker's / kernel's declaration_key
            wait_s = self.get_parameter("grounding_wait_s").get_parameter_value().double_value
            required = self.get_parameter("grounding_required").get_parameter_value().bool_value
            wall_s = self.get_parameter("grounding_wait_wall_s").get_parameter_value().double_value
            context_s = min(
                wait_s,
                self.get_parameter("grounding_context_wait_s").get_parameter_value().double_value,
            )
            targets = tuple(q for q in queries if q.role is ObjectRole.TARGET)
            clock = self.get_clock()
            start_ns = clock.now().nanoseconds
            wall_start = time.monotonic()
            # ponytail: polled on the graph clock (sim time in sim), capped in wall time.
            # Event-driven if that ever matters.
            while True:
                missing = ungrounded_target_queries(queries, self._tracked_set, key)
                waited_s = (clock.now().nanoseconds - start_ns) / 1e9
                if not missing:
                    self.get_logger().info(
                        f"rskill_runner.grounding_ready key={key} waited_s={waited_s:.2f}"
                    )
                    return
                if (
                    waited_s >= wait_s
                    or (
                        waited_s >= context_s
                        and not ungrounded_target_queries(targets, self._tracked_set, key)
                    )
                    or time.monotonic() - wall_start >= wall_s
                    or self._goal_stopped()
                    or self._cancel_requested
                    or goal_handle.is_cancel_requested
                ):
                    break
                time.sleep(0.05)
            detail = (
                f"grounding_incomplete: queries {missing} not grounded within "
                f"grounding_wait_s={wait_s:g}s (context {context_s:g}s) / "
                f"grounding_wait_wall_s={wall_s:g}s wall "
                f"(waited {waited_s:.2f}s graph; declaration {key})"
            )
            target_missing = ungrounded_target_queries(targets, self._tracked_set, key)
            stopping = self._goal_stopped() or self._cancel_requested
            if required and target_missing and not stopping:
                raise ROSPerceptionStale(f"grounding_required: {detail}")
            self.get_logger().warning(
                f"rskill_runner.{detail}; proceeding with no exemption for them"
            )

        def _with_queries(self, declaration: Any, *, place: bool) -> Any:
            """``declaration`` with this deploy's tracking queries attached (issue #418).

            A grasp declaration gets the TARGET/CONTEXT queries as ``target_queries`` (each
            hinted with the declared hand's gripper joint when it names one), a place
            declaration the DESTINATION one as ``destination_query``; a declaration that
            already carries its own (a reasoner's goal) keeps them, and still gets the
            deploy's CONTEXT queries it does not name: the neighbours the hand may brush are
            the deployment's, not the goal's (Spark R273). With no declaration in
            force the queries cannot ride, and that is logged, never armed implicitly: a
            place declaration lets the sim attest a place witness.
            """
            from openral_core import ObjectRole

            queries = self._tracking_queries()
            if place:
                queries = tuple(q for q in queries if q.role is ObjectRole.DESTINATION)
            else:
                queries = tuple(q for q in queries if q.role is not ObjectRole.DESTINATION)
            if not queries:
                return declaration
            kind = "place" if place else "grasp"
            if declaration is None:
                self.get_logger().warning(
                    f"rskill_runner.{kind}_queries_unarmed: object tracking names "
                    f"{[q.label for q in queries]} but no {kind} declaration is in force "
                    "for this goal, so the tracker gets no such query"
                )
                return None
            if place:
                if declaration.destination_query is not None:
                    return declaration
                return declaration.model_copy(update={"destination_query": queries[0]})
            own = tuple(declaration.target_queries)
            if own:
                named = {(q.label.strip().casefold(), q.role) for q in own}
                queries = tuple(
                    q
                    for q in queries
                    if q.role is ObjectRole.CONTEXT
                    and (q.label.strip().casefold(), q.role) not in named
                )
            # The goal's own queries stay whole; the deploy's fill what the ceiling leaves
            # (model_copy does not re-validate `max_length`, the tracker's decode would).
            # TARGET queries first (stable), so the cap never drops the object the goal grasps.
            queries = tuple(sorted(queries, key=lambda q: q.role is not ObjectRole.TARGET))
            room = max(declaration.MAX_TARGET_QUERIES - len(own), 0)
            if len(queries) > room:
                self.get_logger().warning(
                    f"rskill_runner.grasp_queries_capped: {[q.label for q in queries[room:]]} "
                    f"dropped, the declaration already names {len(own)} of "
                    f"{declaration.MAX_TARGET_QUERIES} queries"
                )
                queries = queries[:room]
            if not queries:
                return declaration
            from openral_core import hand_joint

            hand = (
                hand_joint(self._description, declaration.contact_links)
                if self._description is not None
                else None
            )
            return declaration.model_copy(
                update={
                    "target_queries": own
                    + tuple(
                        q if q.hand is not None else q.model_copy(update={"hand": hand})
                        for q in queries
                    )
                }
            )

        def _resolve_grasp_declaration(self, request: Any, *, budget_s: float = 0.0) -> Any:
            """The grasp declaration in force for this goal, or ``None``.

            The goal's own typed declaration, completed from the ``grasp_declaration_json``
            parameter's (the deploy scene's) by ``merge_grasp_declarations`` (logged as
            ``rskill_runner.grasp_declaration_merged``, one source per field); else the
            scene's; else the approach one.
            """
            from openral_core import GraspDeclaration

            raw = self.get_parameter("grasp_declaration_json").get_parameter_value().string_value
            if bool(getattr(request, "grasp_declaration_valid", False)):
                goal = GraspDeclaration.from_idl(request.grasp_declaration)
                scene = GraspDeclaration.model_validate_json(raw) if raw else None
                merged, sources = merge_grasp_declarations(goal, scene, budget_s=budget_s)
                other_hand = sources.get("hand") == "different" and scene is not None
                if other_hand:
                    assert scene is not None
                    self._grasp_hand_note = (
                        f"the goal's grasp_target named the hand {list(goal.contact_links)}, "
                        f"but this deployment grasps with {list(scene.contact_links)}; "
                        "leave grasp_target.contact_links unset to use the deployment's hand"
                    )
                line = (
                    "rskill_runner.grasp_declaration_merged "
                    + " ".join(f"{k}={v}" for k, v in sorted(sources.items()))
                    + f" scene={scene.target_id if scene is not None else '-'}"
                )
                # One call site per severity: rclpy refuses a call site whose severity
                # changes between calls (ValueError "Logger severity cannot be changed"),
                # which rejected the whole declaration (Spark sp1, aisle m54).
                if other_hand:
                    assert scene is not None
                    self.get_logger().warning(
                        f"{line} goal_links={list(goal.contact_links)} scene_links="
                        f"{list(scene.contact_links)}: the goal names another hand, so no "
                        "scene box is taken"
                    )
                else:
                    self.get_logger().info(line)
                return merged
            if raw:
                return GraspDeclaration.model_validate_json(raw)
            if self.get_parameter("grasp_approach_enabled").get_parameter_value().bool_value:
                return self._goal_scope_grasp_declaration(
                    float(getattr(request, "deadline_s", 0.0))
                )
            return None

        def _goal_scope_grasp_declaration(self, deadline_s: float) -> Any:
            """The approach-armed goal-scope declaration, or ``None`` with no gripper.

            Names no target and no search box: the HAL's grasp-target leg narrows
            it to the ONE hand that approaches occupied cells and measures there.
            Every hand's contact links (``openral_core.gripper_hands``), so the
            leg may choose; the kernel accepts one hand per region-carrying
            declaration only. The backstop is the goal deadline (the ceiling
            when unset), capped at ``GraspDeclaration.MAX_TIMEOUT_S``; the runner
            retracts it at goal end anyway.
            """
            from openral_core import GraspDeclaration, gripper_hands

            if self._description is None:
                return None
            links = tuple(link for hand in gripper_hands(self._description) for link in hand)
            if not links:
                return None
            ceiling = GraspDeclaration.MAX_TIMEOUT_S
            return GraspDeclaration(
                target_id="approach",
                contact_links=links,
                timeout_s=min(deadline_s, ceiling) if deadline_s > 0.0 else ceiling,
                stamp_ns=0,
            )

        def _arm_grasp_declaration(
            self,
            request: Any,
            *,
            rskill_id: str,
            trace_id: str,
            invocation_id: str,
            require_queries: bool = False,
            budget_s: float = 0.0,
        ) -> None:
            """Resolve (``_grasp_declaration_for``) and publish (``_publish_armed_grasp``)."""
            self._publish_armed_grasp(
                self._grasp_declaration_for(
                    request, rskill_id=rskill_id, require_queries=require_queries, budget_s=budget_s
                ),
                rskill_id=rskill_id,
                trace_id=trace_id,
                invocation_id=invocation_id,
            )

        def _grasp_declaration_for(
            self,
            request: Any,
            *,
            rskill_id: str,
            require_queries: bool = False,
            budget_s: float = 0.0,
        ) -> Any:
            """This goal's grasp declaration, or ``None``; nothing is published.

            A malformed declaration is refused and logged; the goal runs with no declaration,
            i.e. no exemption. ``budget_s`` is the goal's resolved execution budget: the floor
            of a goal-built declaration's ``timeout_s`` (``merge_grasp_declarations``).

            ``require_queries`` (a grasping goal under object tracking, ``_grasps``): a goal
            that ends with no ``target_queries`` once the goal's, the scene's and the deploy's
            standing queries are resolved is refused, whether no declaration was in force, it
            did not validate, or it named no object. The tracker would open no query, never
            track the object, and the held payload would be checked as an untracked stand-in
            (Isaac shelf aisle, 2026-11-16).

            Raises:
                ROSReasonerInvalidPlan: ``require_queries`` and the goal names no object to
                    grasp.
            """
            from openral_core import ObjectRole
            from openral_core.exceptions import ROSConfigError, ROSReasonerInvalidPlan

            declaration = None
            try:
                declaration = self._with_queries(
                    self._resolve_grasp_declaration(request, budget_s=budget_s), place=False
                )
            except (ValueError, TypeError, ROSConfigError) as exc:
                self.get_logger().error(f"rskill_runner.grasp_declaration_rejected: {exc!s}")
            if declaration is not None:
                declaration = self._workspace_over_slot(declaration, str(request.prompt))
            # A TARGET query: the deploy's CONTEXT ones only describe the neighbours.
            if require_queries and (
                declaration is None
                or not any(q.role is ObjectRole.TARGET for q in declaration.target_queries)
            ):
                raise ROSReasonerInvalidPlan(
                    f"object tracking is on, so a manipulation goal must name the object it "
                    f"will grasp, and this {rskill_id!r} goal names none (no target query from "
                    "the goal, the scene or the deploy). Re-send the execute_rskill call with "
                    "grasp_target set: label = the visible object class the policy will grasp, "
                    "as a detector names it (e.g. 'box'); leave its contact_links unset unless "
                    "the task fixes the hand (the deployment supplies the grasping hand). The "
                    "goal was refused before any motion."
                )
            return declaration

        def _workspace_over_slot(self, declaration: Any, prompt: str) -> Any:
            """``declaration`` with its workspace grown over the one slot ``prompt`` names.

            ``workspace_with_place_zone`` with the hand's half-width; unchanged (and logged
            when refused) with no zones, no single named zone, or a box over the caps.
            """
            from openral_core import PlaceZone
            from pydantic import TypeAdapter

            raw = self.get_parameter("place_zones_json").get_parameter_value().string_value
            if not raw or declaration.workspace_box is None or self._description is None:
                return declaration
            try:
                zones = TypeAdapter(list[PlaceZone]).validate_json(raw)
            except ValueError as exc:  # pydantic's ValidationError is a ValueError
                self.get_logger().warning(
                    f"rskill_runner.workspace_over_slot_skipped why=bad_place_zones_json: {exc!s}"
                )
                return declaration
            matches = place_zones_for_prompt(prompt, zones, base_frame=self._description.base_frame)
            if len(matches) != 1:
                if matches:
                    # One slot at several stations (fixed-frame zones): which one is the
                    # tracker's choice at the base's pose; the runner has no tf2.
                    # ponytail: no growth on a mobile base; rebase the docked station's
                    # zone through tf2 here if the hand is refused at a slot's edge there.
                    self.get_logger().info(
                        "rskill_runner.workspace_over_slot_skipped why=station_candidates "
                        f"zones={sorted(z.name for z in matches)}"
                    )
                return declaration
            try:
                grown = workspace_with_place_zone(
                    declaration, matches[0].region, pad_m=hand_half_width_m(self._description)
                )
            except ValueError as exc:
                self.get_logger().warning(
                    f"rskill_runner.workspace_over_slot_refused zone={matches[0].name}: {exc!s}"
                )
                return declaration
            box = grown.workspace_box
            if grown is declaration:
                self.get_logger().info(
                    f"rskill_runner.workspace_over_slot_skipped why=frame_or_rotation "
                    f"zone={matches[0].name} zone_frame={matches[0].region.frame_id} "
                    f"box_frame={declaration.workspace_box.frame_id}"
                )
            elif box is not None:
                self.get_logger().info(
                    f"rskill_runner.workspace_over_slot zone={matches[0].name} "
                    f"xyz={tuple(round(v, 3) for v in box.pose.xyz)} "
                    f"half_extents={tuple(round(v, 3) for v in box.half_extents)}"
                )
            return grown

        def _publish_armed_grasp(
            self, declaration: Any, *, rskill_id: str, trace_id: str, invocation_id: str
        ) -> None:
            """Publish ``declaration`` (``None``: nothing), stamped and attributable.

            Clone of ``_arm_place_declaration``: ``rskill_id`` / ``trace_id`` /
            ``stamp_ns`` are overwritten from the live dispatch, and any
            ``region`` is dropped — dispatch names a target, only the evidence
            producer measures it (HZ-0115-2).
            """
            if declaration is None:
                return
            declaration = declaration.model_copy(
                update={
                    "rskill_id": rskill_id,
                    "trace_id": trace_id,
                    "invocation_id": invocation_id,
                    "stamp_ns": int(self.get_clock().now().nanoseconds),
                    "active": True,
                    # Dispatch never publishes a region; the producer measures it.
                    # `search_box` passes through unchanged: it only seeds perception.
                    "region": None,
                    # Nor a confirmed workspace (#349); `workspace_box` passes through.
                    "workspace_region": None,
                }
            )
            with self._declaration_lock:
                self._publish_grasp_declaration(declaration)
            self.get_logger().info(
                f"rskill_runner.grasp_declaration_armed target={declaration.target_id} "
                f"links={','.join(declaration.contact_links)} rskill={rskill_id} "
                f"trace={trace_id or '<unset>'} timeout_s={declaration.timeout_s:.1f}"
            )

        def _extend_grasp_declaration(self, budget_s: float) -> None:
            """Keep the goal's armed grasp declaration alive for the run that starts now.

            A goal-built declaration's ``timeout_s`` floor (``merge_grasp_declarations``)
            counts from arming, but the budget starts only now: after the station transitions,
            the grounding wait, the skill load and the starting pose. Once those waits ate half
            of ``GraspDeclaration.TIMEOUT_MARGIN_S``, the declaration is republished under the
            same key (``target_id`` / ``stamp_ns``: the tracker's goal is unchanged) to lapse
            ``budget_s`` + the margin from now, capped at ``GraspDeclaration.MAX_TIMEOUT_S``;
            past the cap the goal still ends before it lapses (``declaration_expiry_miss``).
            """
            with self._declaration_lock:
                decl = self._active_grasp_declaration
                if decl is None or self._goal_stopped():
                    return  # retracted (or stopping): never re-armed from here
                self._extend_live_grasp_declaration(decl, budget_s)

        def _extend_live_grasp_declaration(self, decl: Any, budget_s: float) -> None:
            """``_extend_grasp_declaration``'s republish, under ``_declaration_lock``."""
            from openral_core import GraspDeclaration

            margin = GraspDeclaration.TIMEOUT_MARGIN_S
            elapsed_s = max(0.0, (self.get_clock().now().nanoseconds - int(decl.stamp_ns)) / 1e9)
            wanted = min(elapsed_s + budget_s + margin, GraspDeclaration.MAX_TIMEOUT_S)
            # Republished only once the pre-execution waits ate half the margin.
            if float(decl.timeout_s) - elapsed_s - budget_s >= margin / 2 or wanted <= float(
                decl.timeout_s
            ):
                return
            if self._publish_grasp_declaration(decl.model_copy(update={"timeout_s": wanted})):
                self.get_logger().info(
                    f"rskill_runner.grasp_declaration_extended target={decl.target_id} "
                    f"timeout_s={decl.timeout_s:.1f}->{wanted:.1f} armed_s_ago={elapsed_s:.1f} "
                    f"budget_s={budget_s:.1f}"
                )

        def _retract_grasp_declaration(self) -> None:
            """Retract the grasp declaration in force, if any. Idempotent."""
            with self._declaration_lock:
                self._retract_grasp_declaration_locked()

        def _retract_grasp_declaration_locked(self) -> None:
            declaration = self._active_grasp_declaration
            if declaration is None:
                return
            if self._publish_grasp_declaration(declaration.model_copy(update={"active": False})):
                self.get_logger().info(
                    f"rskill_runner.grasp_declaration_retracted target={declaration.target_id}"
                )

        def _publish_grasp_declaration(self, declaration: Any) -> bool:
            """Put one grasp declaration on the wire and remember what is in force."""
            msg = self._grasp_declaration_msg_cls()
            declaration.fill_idl(msg, query_factory=self._object_query_msg_cls)
            try:
                if not self._publish_unless_shut_down(
                    self._grasp_declaration_pub, msg, "grasp declaration"
                ):
                    return False
            except Exception as exc:  # reason: transport failure is advisory here
                self.get_logger().error(f"rskill_runner.grasp_declaration_publish_failed: {exc!s}")
                return False
            self._active_grasp_declaration = declaration if declaration.active else None
            return True

        def _send_tick(self, actions: list[Any]) -> None:
            """Send one tick's actions, or, while held, the hold of the last ones sent."""
            assert self._hal is not None
            fresh = actions
            if self._command_hold:  # the policy still stepped; its actions are dropped
                if self._held is None:
                    self._held = self._hold_actions()
                actions = self._held
            elif (placed := getattr(self, "_placed_hold", None)) is not None:
                # Placed: the arms stay where they were measured, the grip follows the policy.
                assert self._description is not None
                names = [joint.name for joint in self._description.joints]
                grippers = {j.name for j in self._description.joints if j.role == "gripper"}
                gripped = [hold_action(a, placed, grippers, names) for a in actions]
                if all(h is not None for h in gripped):
                    actions = [h for h in gripped if h is not None]
                else:  # a command with no position to hold: hold the last one sent instead
                    if self._held is None:
                        self._held = self._hold_actions()
                    if len(self._held) == len(self._last_sent):
                        actions = self._held
                    # else not holdable either (a Cartesian arm command names no joints): the
                    # policy's actions go out whole, never a slot group short of a slot.
            else:
                self._held = None
                self._last_sent = actions
            if actions is self._held and actions:
                # A held tick goes out under this tick's number: a replayed number is
                # refused as a replay (``TickWatermark``) and nothing is applied.
                tick = int(getattr(fresh[0], "tick_index", 0)) if fresh else 0
                actions = [a.model_copy(update={"tick_index": tick}) for a in actions]
            for action in actions:
                self._hal.send_action(action)
                self._chunks_published += 1

        def _hold_actions(self) -> list[Any]:
            """The hold of the last tick's actions at the measured joints (`hold_action`)."""
            from openral_core.exceptions import ROSPerceptionStale

            assert self._hal is not None and self._description is not None
            names = [joint.name for joint in self._description.joints]
            try:
                q = self._joint_positions_in_manifest_order(self._hal.read_state(), names)
            except ROSPerceptionStale:
                return []  # no joint state to hold at: not holdable
            measured = dict(zip(names, q, strict=True))
            grippers = {j.name for j in self._description.joints if j.role == "gripper"}
            return [
                h
                for a in self._last_sent
                if (h := hold_action(a, measured, grippers, names)) is not None
            ]

        def _on_hold(self, request: Any, response: Any) -> Any:
            """``/openral/rskill/hold``: withhold (``data=True``) or resume sending commands.

            The policy keeps stepping while held; its actions are dropped, not queued.
            """
            holdable = bool(self._last_sent) and len(self._hold_actions()) == len(self._last_sent)
            with self._goal_lock:
                active = self._active_goal is not None
                self._command_hold = bool(request.data) and active and holdable
            if not request.data:
                response.success, response.message = True, "resumed"
            elif not active:
                response.success, response.message = False, "no active goal"
            else:
                response.success = holdable
                response.message = "held" if holdable else "nothing to hold (no position command)"
            self.get_logger().info(f"rskill_runner.command_hold {response.message}")
            return response

        def _on_complete(self, request: Any, response: Any) -> Any:
            """``/openral/rskill/complete``: end the running goal as a success.

            For a checker that verified the task (the policy itself emits no completion).
            """
            with self._goal_lock:
                active = self._active_goal is not None
                self._complete_requested = active
            response.success = active
            response.message = "completing" if active else "no active goal"
            self.get_logger().info(f"rskill_runner.complete_requested {response.message}")
            return response

        def _reset_active_goal(self) -> None:
            """Clear the per-goal state under the lock.

            The goal-end home move runs first, while the goal's declarations are live; the
            reset below runs whatever it raises (a safety stop is re-raised after it).
            """
            try:
                self._home_at_goal_end()
            finally:
                self._clear_goal_state()
                if self._action_server is None:  # cleaned up meanwhile
                    self._unlatch_announcement()

        def _switch_gravity_compensation(self, *, enabled: bool) -> None:
            """Publish the twin's gravity feed-forward switch (``/openral/sim/...``).

            Advisory to the HAL: a robot or backend without the switch ignores it.
            """
            msg = self._gravity_msg_cls()
            msg.data = enabled
            self._gravity_pub.publish(msg)
            self._gravity_off = not enabled
            self.get_logger().info(f"rskill_runner.gravity_compensation enabled={enabled}")

        def _clear_goal_state(self) -> None:
            # The declaration is scoped to this goal and dies with it — success,
            # failure, abort, or cancel, all of which land here (HZ-0097-3).
            self._retract_place_declaration()
            self._retract_grasp_declaration()
            with self._goal_lock:
                self._active_goal = None
                self._active_skill = None
                self._active_skill_id = ""
                self._active_skill_revision = ""
                self._cancel_requested = False
                self._command_hold = False
                self._complete_requested = False
                self._placed_hold = None
                self._last_sent = []
                self._held = None
                self._current_tick_index = 0
                # A grade from here on is of the ended goal, or seeds the next one.
                self._scene_grade = None
            # Reward-gate signal: nothing executing now.
            self._publish_active_task("")

        def _on_status_sent(self, msg: object, info: Any) -> None:  # reason: rclpy's info dict
            self._on_safety_status(msg, sent_ns=int(info["source_timestamp"]))

        def _on_safety_status(self, msg: object, sent_ns: int = 0) -> None:
            """Cache the newest ``/openral/safety_status`` (ADR-0096).

            The value is read by ``_safety_abort_reason`` when an apply-wait blocks. The
            stop count can latch the runner or end the running goal (ADR-0140). The
            receipt time is recorded on the monotonic clock alongside the
            message's own ``header.stamp`` so liveness survives a node whose
            ROS clock is sim-time.

            Once a kernel was heard, the Python pass-through's statuses no longer replace its
            own: its "clear" would cover a latched kernel, and a kernel between two of them
            would never count as alive. A latched one still stops this runner.
            """
            from openral_core.stop_epoch import PASSTHROUGH_FRAME_ID

            passthrough = msg.header.frame_id == PASSTHROUGH_FRAME_ID  # type: ignore[attr-defined]  # reason: untyped ROS message
            with self._safety_evidence_cv:
                before = self._safety_status
                kernel_heard = before is not None and before.header.frame_id != PASSTHROUGH_FRAME_ID
                # What tells a new status from the one that DDS keeps. A simulated kernel stamps
                # with /clock, which stands still while the robot is stopped: there it is the
                # time at which the middleware sent it, which a kept one repeats as well.
                by_send_time = sent_ns > 0 and self.get_parameter("hal_mode").value == "sim"
                sent = sent_ns if by_send_time else msg.header.stamp  # type: ignore[attr-defined]  # reason: untyped ROS message
                beside_kernel = passthrough and kernel_heard
                if not beside_kernel:
                    self._safety_status = msg
                    self._safety_status_recv_monotonic = time.monotonic()
                    if kernel_heard and self._safety_status_sent != sent:
                        self._kernel_alive_monotonic = self._safety_status_recv_monotonic
                    self._safety_status_sent = sent
                    self._safety_evidence_cv.notify_all()
            latched = bool(getattr(msg, "latched", False))
            if beside_kernel and not latched:
                return
            if not beside_kernel:
                self._note_station_epoch(msg)
            if latched:
                self._forget_commands("kernel latched")
            if not bool(getattr(msg, "latched", False)):
                self._end_goal_for_missed_stop(int(getattr(msg, "stop_epoch", 0)))
            # ADR-0140: a latched status names a stop a release must cover, and latches
            # this runner for a stop whose /openral/estop never reached it.
            if self._stop_gate.note_status(
                latched=latched, stop_epoch=int(getattr(msg, "stop_epoch", 0))
            ):
                self._latch_for_stop()
            if beside_kernel:
                return
            code = int(getattr(msg, "drop_reason", 0))
            # openral-pro#131: the tick the kernel refused last. Every refused tick is
            # published, with or without a change of `drop_reason`.
            refused: tuple[int, int] | None = None
            if tick := int(getattr(msg, "refused_tick_index", 0)):
                refused = (int(getattr(msg, "refused_runner_session_id", 0)), tick)
            before_key, key = self._last_status_key, (code, latched, refused)
            if refused and (before_key is None or before_key[2] != refused):
                # The status may already say DROP_NONE for the group's next slot.
                code = int(getattr(msg, "refused_reason", code))
            # The kernel republishes the standing status every second (its diagnostics
            # tick): a repeat is no new drop, and re-stamping it would let an apply-wait
            # that began after the drop end on it while its own tick is accepted.
            repeat = key == before_key
            self._last_status_key = key
            # DROP_NONE (255, "chunk accepted") is in the DROP_* range but drops nothing:
            # recorded, it overwrote the real cause of a timed-out apply-wait (Spark restock
            # seed 16, 2026-10-28: attached_unavailable reported as "drop_none").
            if (
                not repeat
                and code >= 100
                and code != int(getattr(type(msg), "DROP_NONE", 255))
                # A hold is an accepted (held) chunk, not a drop.
                and code != int(getattr(type(msg), "HOLD_WORKSPACE", -1))
                and not latched
            ):  # SafetyStatus DROP_*
                # `detail` elaborates `drop_reason`, which may be a later slot's.
                detail = str(getattr(msg, "detail", "") or "") if code == key[0] else ""
                label = drop_reason_label(code, type(msg))
                self._last_drop = (
                    self._safety_status_recv_monotonic,
                    f"{_SAFETY_STATUS_TOPIC}:{label}" + (f" ({detail})" if detail else ""),
                    _drop_exception_type(code, type(msg)),
                    label,
                    refused if code == int(getattr(msg, "refused_reason", -1)) else None,
                )

        def _watch_base_motion(self, rskill_id: str, manifest: RSkillManifest | None) -> None:
            """Start watching the kernel's ``station_epoch`` for this goal (issue #790).

            Watched: a skill that moves an arm, gripper or hand and does not drive the base
            itself (``actuates_manipulator`` and not ``actuates_base``, and no action slot names
            one of this robot's ``base_joints``). A whole-body policy moves its base on purpose,
            whether through a base actuator or a joint slot on the base joints; a base-only
            skill declares nothing to retire; a goal whose manifest was not read here keeps the
            old behaviour (unwatched). The watch starts at the newest epoch seen (none yet: the
            first status is the baseline), so an exit before this goal never ends it.
            """
            base = set(self._description.base_joints or ()) if self._description else set()
            contract = manifest.action_contract if manifest is not None else None
            slots_drive_base = (
                bool(base)
                and contract is not None
                and any(base & set(s.joint_names) for s in contract.slots or () if not s.discard)
            )
            watched = (
                manifest is not None
                and bool(manifest.actuates_manipulator)
                and not manifest.actuates_base
                and not slots_drive_base
            )
            with self._goal_lock:
                # -1: no status seen yet, the first one sets the baseline (never an exit).
                seen = self._station_epoch_seen
                self._base_watch_epoch = (-1 if seen is None else seen) if watched else None
            self.get_logger().debug(
                f"rskill_runner.base_motion_watch skill={rskill_id} watched={watched} "
                f"epoch={self._base_watch_epoch}"
            )

        def _close_base_watch(self) -> None:
            """End this goal's station watch: its result is decided (issue #790).

            Under ``_goal_lock``, like ``_note_station_epoch``: an exit it already recorded
            stands (its cancel is honoured), a later one ends nothing.
            """
            with self._goal_lock:
                self._base_watch_epoch = None

        def _note_station_epoch(self, msg: object) -> None:
            """End a watched goal when the kernel retired its allowances for base motion.

            ``SafetyStatus.station_epoch`` counts the kernel's station exits that retired a
            live allowance (grasp, place, workspace, tracked declaration, release window).
            Under a watch (``_watch_base_motion``) any change ends the goal along the cancel
            path: ``FAILURE_RUNTIME_ERROR`` with ``ControllerEvidence`` state ``base_moved``
            (``station_reset`` for a kernel cleanup or a clock reset, not a drive)
            (``_end_cancelled``), so the reasoner hears why at once instead of a later
            collision latch. Compared by value, never by level: the epoch rides every
            republished status.
            """
            epoch = int(getattr(msg, "station_epoch", 0) or 0)
            detail = str(getattr(msg, "station_detail", "") or "")
            with self._goal_lock:
                self._station_epoch_seen = epoch
                watch = self._base_watch_epoch
                if watch is None or epoch == watch or self._active_goal is None:
                    return
                if watch < 0:
                    self._base_watch_epoch = epoch  # the baseline (_watch_base_motion)
                    return
                self._base_watch_epoch = None  # once per goal
                rskill_id = self._active_skill_id or ""
                # Not a drive: a lower epoch (the kernel was cleaned up, its status reset) or a
                # clock that ran backwards (a sim reset teleports the base).
                cleanup = epoch < watch
                clock_reset = "reason=clock_reset" in detail
                if not detail:
                    detail = f"station_epoch {watch}->{epoch}" + (
                        " (the kernel's station state was reset)" if cleanup else ""
                    )
                if cleanup:
                    cause = "the kernel's station state was reset"
                elif clock_reset:
                    cause = "the clock ran backwards (a simulation reset)"
                else:
                    cause = "the mobile base moved"
                from openral_core import ControllerEvidence
                from openral_core.exceptions import ROSRuntimeError
                from openral_msgs.action import ExecuteRskill

                self._base_moved = ROSRuntimeError(
                    f"{cause} during {rskill_id}: the safety kernel retired its contact "
                    f"allowances ({detail})"
                )
                self._goal_evidence = (
                    int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR),
                    ControllerEvidence(
                        controller_name="safety_kernel.station",
                        state="station_reset" if cleanup or clock_reset else "base_moved",
                        detail=detail,
                    ).model_dump_json(),
                )
                self._cancel_requested = True
            self.get_logger().error(
                f"rskill_runner.base_moved skill={rskill_id} epoch={watch}->{epoch} "
                f"({detail}): ending the goal (FAILURE_RUNTIME_ERROR)"
            )

        def _safety_drop_reason(
            self, since_monotonic: float, tick: int
        ) -> tuple[str, type[Exception] | None] | None:
            """The newest non-latching kernel drop, if it is of ``tick``.

            The kernel names the tick it refused (``SafetyStatus.refused_tick_index``), and
            only that tick matches. A drop that names no tick (a publisher that does not set
            the field) counts when it was received at or after ``since_monotonic``.

            Injected into ``ROSPublishingHAL`` as ``drop_reason_getter``: a fail-closed drop
            (``voxel_stale``, ``state_unavailable``, ``place_advisory``, ...) latches nothing
            and the dropped tick is never applied, so the apply-wait ends there; this names the
            cause and the exception type it raises (``_drop_exception_type``), and records it
            for the goal's ``ControllerEvidence`` (``_attach_failure_evidence``). Non-blocking.

            Neither a standing status nor a collision report says this tick was refused: a held
            arm's brake leaves the status standing and sends collision reports while its chunks
            are accepted, and read as refused they went out unpaced, the HAL got incomplete slot
            groups and the sim stopped (restock rs1, rs4, rs6).
            """
            drop = self._last_drop
            if drop is None:
                return None
            if drop[4] is None:
                if drop[0] < since_monotonic:
                    return None
            elif drop[4] != (self._runner_session_id, tick):
                return None
            if drop[2] is not None:  # a refusal the goal outlives explains no failure
                self._explained_drop = (drop[3], drop[1])
            else:
                self._skipped_drop = (drop[3], drop[1])
            return drop[1], drop[2]

        def _name_refused_stall(self, result: Any, stalled_s: float) -> None:  # reason: ROS message
            """Give a ``clock_stalled`` result its cause when refused commands stopped the clock.

            A refusal the goal outlives (``payload_world``: a carried object would touch the
            scene) of one slot of a group leaves the simulated HAL waiting for that slot, so it
            steps neither the group nor its idle hold and ``/clock`` stands still
            (openral-pro#131). When such refusals (``ROSPublishingHAL.refused_run``) lasted as
            long as the stall, the reason names them and the evidence is the drop's
            ``ControllerEvidence``. The kind stays ``FAILURE_DEADLINE_MISSED``. Any other stall,
            a clock that never started, or one with a stop latched, is unchanged. The runner
            cannot see whether the group's other slot was accepted, so the reason states both
            facts and still quotes the stall.
            """
            from openral_core import ControllerEvidence

            run = self._hal.refused_run if self._hal is not None else None
            drop = self._skipped_drop
            if run is None or drop is None or stalled_s <= 0.0:
                return
            refused_s = time.monotonic() - run[0]
            if (
                refused_s < max(stalled_s - _REFUSED_STALL_SLACK_S, 0.25 * stalled_s)
                or self._safety_abort_reason() is not None
            ):
                return
            result.failure_reason = (
                f"command_refused: the safety kernel kept refusing commands for {refused_s:.1f}s, "
                f"up to tick {run[1]} ({drop[1]}), and the simulation stood still "
                f"[{result.failure_reason}]"
            )
            self._goal_evidence = (
                int(result.failure_kind),
                ControllerEvidence(
                    controller_name="safety_kernel", state=drop[0], detail=drop[1][:480]
                ).model_dump_json(),
            )
            self.get_logger().warning(f"rskill_runner.{result.failure_reason}")

        def _on_safety_failure(self, msg: Any) -> None:  # reason: ROS message untyped
            """Cache the newest ``/openral/failure/safety`` evidence per kind (store-only).

            Not only the kernel publishes there: the operator / hardware e-stop
            (``HumanEvidence``) and the deadman watchdog (``TimeoutEvidence``) do too, so a
            stop's evidence names who stopped it.
            """
            with self._safety_evidence_cv:
                self._safety_evidence[int(msg.kind)] = (
                    time.monotonic(),
                    str(msg.evidence_json or ""),
                )
                self._safety_evidence_cv.notify_all()

        def _name_stop_cause(self, result: Any, wait_s: float) -> None:  # reason: ROS message
            """Add the latched ``SafetyStatus`` cause to a stop's ``failure_reason``.

            ``/openral/estop`` and ``/openral/safety_status`` are separate topics, so the stop
            can end the goal before the status that explains it is delivered. The goal still
            ends at once; only its result waits, up to ``wait_s``. No wait when the reason
            already names the status, or when no safety publisher was ever heard.
            """
            if _SAFETY_STATUS_TOPIC in str(result.failure_reason) or self._safety_status is None:
                return
            with self._safety_evidence_cv:
                self._safety_evidence_cv.wait_for(
                    lambda: bool(getattr(self._safety_status, "latched", False)), timeout=wait_s
                )
                latched = bool(getattr(self._safety_status, "latched", False))
            cause = self._safety_abort_reason() if latched else None
            if cause is not None:
                result.failure_reason = f"{result.failure_reason}; stopped by {cause}"

        def _stop_evidence(self, wait_s: float) -> str | None:
            """The ``/openral/failure/safety`` report that explains this goal's safety stop.

            Received during this goal and not a perception drop. When the latched
            ``SafetyStatus`` names a ``FailureTrigger`` kind (its ``drop_reason`` below the
            ``DROP_*`` range), the report of that kind; otherwise, or when none of that
            kind arrives within ``wait_s``, the newest stop report. Waits up to ``wait_s``
            for it (``_SAFETY_EVIDENCE_WAIT_S``); ``None`` when nothing explains the stop.
            """
            from openral_msgs.msg import FailureTrigger

            status = self._safety_status
            code = int(getattr(status, "drop_reason", 255))
            want = code if status is not None and bool(status.latched) and code < 100 else None

            def stops() -> list[tuple[float, int, str]]:
                return sorted(
                    (stamp, kind, payload)
                    for kind, (stamp, payload) in self._safety_evidence.items()
                    if stamp >= self._goal_started_monotonic
                    and kind != int(FailureTrigger.KIND_PERCEPTION)
                )

            deadline = time.monotonic() + wait_s
            with self._safety_evidence_cv:
                self._safety_evidence_cv.wait_for(
                    lambda: (
                        any(k == want if want is not None else True for _t, k, _p in stops())
                        or time.monotonic() >= deadline
                    ),
                    timeout=wait_s,
                )
                found = stops()
            exact = [p for _t, k, p in found if k == want]
            if exact or found:
                return exact[-1] if exact else found[-1][2]
            self.get_logger().warning(
                f"rskill_runner.safety_evidence_missing: no /openral/failure/safety report "
                f"explained the stop within {wait_s:g} s (latched drop_reason={code})"
            )
            return None

        def _runtime_evidence(self, failure_reason: str) -> str | None:
            """``ControllerEvidence`` for a runtime fault whose cause is known, else ``None``.

            The skill's own typed faults (``ROSGPUMemoryError``, ``ROSQuantizationError``,
            named first in ``failure_reason`` by this node) and a kernel drop that left the
            action unapplied (``_explained_drop``: an unconfigured envelope, a voxel or
            attachment overflow). Their states pick the reasoner's hint: none of them is
            fixed by retrying the same skill.
            """
            from openral_core import ControllerEvidence

            states = {
                "ROSGPUMemoryError": "gpu_out_of_memory",
                "ROSQuantizationError": "quantization_mismatch",
            }
            name = failure_reason.split(":", 1)[0]
            if name in states:
                evidence = ControllerEvidence(
                    controller_name="rskill_runner",
                    state=states[name],
                    detail=failure_reason[:480],
                )
            elif self._explained_drop is not None:
                evidence = ControllerEvidence(
                    controller_name="safety_kernel",
                    state=self._explained_drop[0],
                    detail=self._explained_drop[1][:480],
                )
            else:
                return None
            return evidence.model_dump_json()

        def _note_grasp_hand(self, result: Any) -> Any:  # reason: ROS message untyped
            """Append the grasp-hand mismatch (``_grasp_hand_note``) to a failed goal's reason.

            Only to a failure the other hand can explain: a safety stop (the contact
            exemption names the goal's hand, not the one that grasped), a target that did not
            ground or was not found (no scene box was taken). A config, capability, runtime or
            deadline failure says nothing about the hand.
            """
            from openral_msgs.action import ExecuteRskill

            kinds = {
                int(ExecuteRskill.Result.FAILURE_SAFETY_ESTOP),
                int(ExecuteRskill.Result.FAILURE_PERCEPTION_STALE),
                int(ExecuteRskill.Result.FAILURE_OBJECT_NOT_FOUND),
            }
            if (
                result is not None
                and not bool(result.success)
                and self._grasp_hand_note
                and int(result.failure_kind) in kinds
            ):
                result.failure_reason = f"{result.failure_reason} (note: {self._grasp_hand_note})"
            return result

        def _attach_failure_evidence(self, result: Any) -> Any:  # reason: ROS message untyped
            """Stamp ``result.evidence_json`` on a failed goal; returns ``result``.

            The goal's own record explains its own kind (``TimeoutEvidence`` a
            ``FAILURE_DEADLINE_MISSED``, ``ObjectQueryEvidence`` a
            ``FAILURE_OBJECT_NOT_FOUND``). A safety stop carries the report that explains
            it (``_stop_evidence``: ``CollisionEvidence`` & co., waiting briefly for it); a
            stale-perception failure the newest ``PerceptionStaleEvidence`` received during
            this goal. Anything else (a cancel, a config or runtime fault) carries none:
            ``failure_reason`` already says it all.
            """
            from openral_core import FailureEvidence
            from openral_msgs.action import ExecuteRskill
            from openral_msgs.msg import FailureTrigger
            from pydantic import TypeAdapter, ValidationError

            if result is None or bool(result.success) or result.evidence_json:
                return result
            kind = int(result.failure_kind)
            if self._goal_evidence is not None and self._goal_evidence[0] == kind:
                result.evidence_json = self._goal_evidence[1]
                return result
            payload: str | None = None
            if kind == int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR):
                payload = self._runtime_evidence(str(result.failure_reason))
            elif kind == int(ExecuteRskill.Result.FAILURE_SAFETY_ESTOP):
                deadline = time.monotonic() + _SAFETY_EVIDENCE_WAIT_S
                self._name_stop_cause(result, _SAFETY_EVIDENCE_WAIT_S)
                payload = self._stop_evidence(max(0.0, deadline - time.monotonic()))
            elif kind == int(ExecuteRskill.Result.FAILURE_PERCEPTION_STALE):
                with self._safety_evidence_cv:
                    stale = self._safety_evidence.get(int(FailureTrigger.KIND_PERCEPTION))
                if stale is not None and stale[0] >= self._goal_started_monotonic:
                    payload = stale[1]
            if not payload:
                return result
            try:
                adapter: TypeAdapter[FailureEvidence] = TypeAdapter(FailureEvidence)
                adapter.validate_json(payload)
            except ValidationError as exc:
                self.get_logger().error(f"rskill_runner.safety_evidence_undecodable: {exc!s}")
                return result
            result.evidence_json = payload
            return result

        def _require_kernel(self) -> None:
            """Refuse a goal unless a live, unstopped safety kernel is heard.

            Always on a real robot; in a simulation when the graph has one (``graph_has_kernel``).

            Before anything is loaded or moved. An arm's action would only wait for a kernel
            that never answers, or move the robot when one comes up later; a wrapped goal
            whose server drives the robot itself (Nav2) would move it unchecked at once.
            Heard means a ``SafetyStatus`` within ``_SAFETY_STATUS_LIVENESS_S`` that is newer
            than the one before it: the kernel publishes one every second while active. The
            first one a new runner gets proves nothing, because DDS keeps it for late readers
            also after the kernel was deactivated; a goal that comes that early waits for the
            next. Its stamp (in a simulation its send time: ``/clock`` can stand still) is only ever
            compared with the kernel's own, so the clocks of two computers may differ. The Python
            pass-through, which checks less, does not count
            (``PASSTHROUGH_FRAME_ID``). A latched one refuses the goal in ``_goal_cb`` already.

            Raises:
                ROSEStopRequested: The kernel is latched (it stopped after the goal was
                    accepted).
                ROSRuntimeError: No kernel, or none lately. Retryable, never a config error:
                    that would retire a usable skill from the reasoner's palette.
            """
            from openral_core.exceptions import ROSEStopRequested

            if not self._needs_kernel:
                return
            with self._safety_evidence_cv:
                if self._safety_status is not None and self._kernel_alive_monotonic is None:
                    since_s = time.monotonic() - self._safety_status_recv_monotonic
                    self._safety_evidence_cv.wait_for(
                        lambda: self._kernel_alive_monotonic is not None,
                        timeout=max(0.0, _SAFETY_STATUS_SECOND_S - since_s),
                    )
                status, alive = self._safety_status, self._kernel_alive_monotonic
            if status is not None and bool(status.latched):
                raise ROSEStopRequested("the safety kernel is latched")
            age_s = time.monotonic() - (alive or 0.0)
            if alive is not None and age_s <= _SAFETY_STATUS_LIVENESS_S:
                return
            heard = "was not heard alive" if alive is None else f"was last heard {age_s:.1f} s ago"
            detail = (
                f"the safety kernel {heard} on {_SAFETY_STATUS_TOPIC}; the robot does not "
                "move without it. Start it (`openral deploy run` does; it must reach ACTIVE: "
                "`ros2 lifecycle get /openral_safety_kernel`), then send the goal again"
            )
            self._refuse_unguarded("safety_kernel", "safety_kernel_absent", detail)

        def _require_deadman(
            self,
            msg: Any,  # reason: rosidl message class, imported lazily
        ) -> None:
            """Refuse a goal without chunks until the deadman watches it.

            Nav2 moves the base by itself. If this runner died before the deadman had heard of
            the goal, nothing would stop the robot: in the first seconds of a deploy the two may
            not be connected yet. Waits up to ``_DEADMAN_HEARS_S`` for an answer to the
            announcement ``msg``. Only an active deadman gives one; another reader of the topic
            (a recorded bag) does not.

            Raises:
                ROSEStopRequested: A stop is latched.
                ROSRuntimeError: No answer. Retryable, like a missing kernel.
            """
            if not self._needs_deadman:
                return
            asked = time.monotonic()
            until, ask_at = asked + _DEADMAN_HEARS_S, asked
            while (now := time.monotonic()) < until:
                self._raise_if_safety_aborted("waiting for the deadman watchdog")
                if self._is_watched(msg, asked):
                    return
                if now >= ask_at and self._result_only_pub is not None:
                    ask_at = now + _DEADMAN_ASKED_AGAIN_S
                    with contextlib.suppress(InvalidHandle, RCLError):  # ROS is closing: refuse
                        self._publish_unless_shut_down(
                            self._result_only_pub, msg, "result-only goal"
                        )
                time.sleep(0.02)
            self._refuse_unguarded(
                "deadman_watchdog",
                "deadman_absent",
                f"no active deadman watchdog answered on {_GOAL_WATCHED_TOPIC} "
                f"within {_DEADMAN_HEARS_S:.0f} s; the server of this goal moves the robot by "
                "itself, and nothing would stop it if this runner died. Just after a start: send "
                "the goal again. Otherwise check `ros2 lifecycle get /openral_deadman_watchdog`",
            )

        def _refuse_unguarded(self, guard: str, state: str, detail: str) -> NoReturn:
            """End the goal: the node that would stop the robot is not there."""
            from openral_core import ControllerEvidence
            from openral_core.exceptions import ROSRuntimeError
            from openral_msgs.action import ExecuteRskill

            self._goal_evidence = (
                int(ExecuteRskill.Result.FAILURE_RUNTIME_ERROR),
                ControllerEvidence(
                    controller_name=guard, state=state, detail=detail
                ).model_dump_json(),
            )
            raise ROSRuntimeError(detail)

        def _goal_stopped(self) -> bool:
            """Whether a stop is latched, or was since the running goal was accepted.

            A goal loading a skill or computing a step can miss a stop and its reset
            altogether; going on after it would move the robot on the reset alone.
            """
            known = self._goal_stops_known
            return self._estop_latched or (known is not None and self._stops_latched > known)

        def _stop_reason(self) -> str | None:
            """``_safety_abort_reason``, but only for a stop that was made.

            A kernel status that is merely old forbids motion. It is no reason to send a goal
            that ended for another cause to a person's reset.
            """
            status = self._safety_status
            stopped = self._goal_stopped() or (status is not None and bool(status.latched))
            return self._safety_abort_reason() if stopped else None

        def _safety_abort_reason(self) -> str | None:
            """Return why a safety stop is in effect here, or ``None``.

            Injected into ``ROSPublishingHAL`` as ``safety_abort_getter``,
            called while the adapter's applied-condition lock is held — stays non-blocking
            (attribute reads + one clock call, no ROS I/O).

            Two independent sources, OR-ed, richest first:

            1. **Latched ``/openral/safety_status``** (ADR-0096). When ``latched``, names the
               actual fault (``kind_collision``, ``drop_envelope_unconfigured``, …) plus the
               publisher's ``detail`` — trusted regardless of age; staleness may never downgrade
               a latch to "clear".
            2. **``/openral/estop`` latch** — this node's own ``std_msgs/Empty`` subscription,
               standing on its own as belt-and-braces, and the answer when no SafetyStatus
               publisher is on the graph.

            HZ-0096-1 liveness rule sits between them: once a ``SafetyStatus`` has been seen,
            one gone silent past ``_SAFETY_STATUS_LIVENESS_S`` is reported as
            unknown-not-safe (the publisher may have died holding a latch). Can only ADD an
            abort to a wait otherwise about to fail as a bare 5 s apply-timeout; never suppresses
            one.
            """
            status_reason: str | None = None
            status = self._safety_status
            if status is not None:
                age_s = time.monotonic() - self._safety_status_recv_monotonic
                if bool(status.latched):
                    label = drop_reason_label(int(status.drop_reason), type(status))
                    detail = str(getattr(status, "detail", "") or "")
                    status_reason = f"{_SAFETY_STATUS_TOPIC}:{label}" + (
                        f" ({detail})" if detail else ""
                    )
                elif age_s > _SAFETY_STATUS_LIVENESS_S:
                    # Fail toward "assume unsafe" (HZ-0096-1 mitigation 4):
                    # the last thing we heard said clear, but the publisher
                    # has stopped proving it is alive.
                    status_reason = (
                        f"{_SAFETY_STATUS_TOPIC}:stale "
                        f"(last update {age_s:.1f}s ago > {_SAFETY_STATUS_LIVENESS_S:.1f}s; "
                        "safety publisher may be gone)"
                    )
            estop_reason = None
            if self._estop_latched:
                estop_reason = "/openral/estop"
            elif self._goal_stopped():
                estop_reason = "stopped while this goal was running; the reset does not resume it"
            if status_reason is None:
                return estop_reason
            # Both sources firing is the normal case for a latching fault: the
            # safety layer publishes the status AND the e-stop. Report both —
            # dropping the topic name would lose the fact that the
            # defense-in-depth latch is set too.
            return status_reason if estop_reason is None else f"{status_reason} + {estop_reason}"

        def _raise_if_safety_aborted(self, where: str) -> None:
            """Abort the goal as a safety stop if one is in effect right now.

            The single guard every blocking wait on the dispatch path calls, reading the same
            seam ``ROSPublishingHAL`` polls via its ``safety_abort_getter``
            (``_safety_abort_reason``) — consulted from every wait a latched safety layer can
            starve, not only the HAL's atomic-group apply-wait.

            Covers ``/openral/action_applied`` (silent once the kernel drops instead of
            republishing), a post-reset ``/joint_states`` frame (a latched HAL stops
            publishing — ``openral_hal.lifecycle`` skips the timer while ``self._estopped``),
            and the next tick of a policy whose chunks are all being dropped. None can
            distinguish "the safety layer stopped me" from "the stack is dead" without this
            guard — which is what keeps the real cause from being buried from the operator, the
            trace, and the reasoner's replanning ladder (CLAUDE.md §1.4).

            Args:
                where: What the caller was doing, in a form that reads after "while " — becomes
                    the tail of the raised message.

            Raises:
                ROSEStopRequested: When ``_safety_abort_reason`` names a reason. Callers
                    must let it propagate to ``_execute_locked``, which stamps
                    ``failure_reason="safety_estop:…"`` + ``failure_kind=FAILURE_SAFETY_ESTOP``.
            """
            from openral_core.exceptions import ROSEStopRequested

            reason = self._safety_abort_reason()
            if reason is None:
                return
            self.get_logger().error(f"rskill_runner.safety_abort: {where} ({reason})")
            raise ROSEStopRequested(f"safety stop latched ({reason}) while {where}")

        def _on_estop(self, _msg: object) -> None:
            """``/openral/estop`` callback: latch + abort the active goal.

            Idempotent: ``/openral/estop`` is published repeatedly by design
            (deadman heartbeats, the dashboard's multi-publish to beat discovery
            races), so only the FIRST message of a latch aborts + logs. Without
            this guard one e-stop click logged one "aborting in-flight goal" per
            published message, which read as several skill failures.
            """
            self._stop_gate.note_stop()  # every copy counts, latched already or not (ADR-0140)
            self._latch_for_stop()

        def _report_stop_held(self) -> None:
            """Tell the kernel of a stop this node holds that the kernel has not counted."""
            floor = self._stop_gate.unheard_floor(latched=self._estop_latched)
            if floor is not None:
                self._stop_held_pub.publish(self._stop_held_cls(data=floor))

        def _forget_commands(self, reason: str) -> None:
            """What was last commanded is no longer what the robot holds (``HeldJoints``)."""
            if self._hal is not None:
                self._hal.forget_commands(reason)

        def _latch_for_stop(self) -> None:
            """Latch and abort the active goal; idempotent while latched."""
            self._forget_commands("stop")
            if self._estop_latched:
                return
            # The in-flight goal aborts at its next guard: the per-tick check, or, for a
            # wrapped goal blocked in one step, its ``stop_check`` (which cancels the
            # wrapped server's goal and waits for it to confirm).
            self._estop_latched = True
            self._stops_latched += 1
            # An E-stop ends the place phase immediately, ahead of the goal's
            # own teardown (HZ-0097-3): a latched stop is exactly when a
            # lingering exemption would be least defensible.
            self._retract_place_declaration()
            self._retract_grasp_declaration()
            self.get_logger().error(
                "rskill_runner.estop_received; "
                f"aborting in-flight goal (rskill_id={self._active_skill_id!r})"
            )

        def _end_goal_for_missed_stop(self, stop_epoch: int) -> None:
            """End the running goal when the kernel's count shows a stop never heard here.

            No latch: the kernel has already released the stop, so nothing would free it.
            """
            if self._estop_latched or not self._stop_gate.missed_stop(stop_epoch):
                return
            self._forget_commands("missed stop")
            self._stops_latched += 1  # ``_goal_stopped``: a goal accepted before now ends
            # That goal may be over by now, and one accepted since keeps its declarations. No such
            # goal can come between in ``_latch_for_stop``: the runner takes none while latched,
            # and the release waits in the same callback group.
            with self._declaration_lock:
                if self._goal_stops_known is None or self._goal_stopped():
                    self._retract_place_declaration()
                    self._retract_grasp_declaration()
            self.get_logger().error(
                f"rskill_runner.missed_a_stop stop_epoch={stop_epoch}: the robot was stopped and "
                "reset, or the safety kernel restarted, while this runner heard nothing; ending "
                f"the running goal (rskill_id={self._active_skill_id!r}). Send it again."
            )

        def _on_estop_cleared(self, msg: object) -> None:
            """Clear the runner latch on /openral/estop_cleared so a new goal runs.

            Without this the runner stayed latched after a reset (every goal
            aborted immediately), mirroring the HAL gap. The kernel publishes it
            only once its cooldown gate has passed, and a release that does not
            cover every stop this runner holds is refused (ADR-0140).
            """
            stop_epoch = int(getattr(msg, "stop_epoch", 0))
            self._end_goal_for_missed_stop(stop_epoch)
            if not self._stop_gate.accept_release(stop_epoch):
                self.get_logger().warning(
                    f"rskill_runner.estop_clear_refused stop_epoch={stop_epoch} "
                    f"needs>={self._stop_gate.floor}: granted before a stop this runner holds."
                )
                return
            # A release, or the start of an operator jog: either way the arm may rest
            # somewhere this runner never sent it.
            self._forget_commands("stop released")
            if not self._estop_latched:
                return
            self._estop_latched = False
            self.get_logger().info("rskill_runner.estop_cleared; accepting new goals.")


def _ros_action_adapter_cls(builder: str | None) -> type[ROSActionRskill]:
    """Map a manifest ``goal_builder`` to its ``ROSActionRskill`` subclass.

    ``ros_integration.goal_builder`` selects a
    goal-lowering adapter over the base verbatim-``default_goal_json``
    engine: ``look_at`` → gaze pose, ``pose`` → generic Cartesian EEF,
    ``joint`` → joint-space goal. ``None`` keeps the base engine.
    """
    from openral_rskill.ros_action_rskill import ROSActionRskill

    if builder == "look_at":
        from openral_rskill.look_at_rskill import LookAtRskill

        return LookAtRskill
    if builder == "pose":
        from openral_rskill.pose_goal_rskill import PoseGoalRskill

        return PoseGoalRskill
    if builder == "joint":
        from openral_rskill.joint_goal_rskill import JointGoalRskill

        return JointGoalRskill
    return ROSActionRskill


def _check_home_skill(manifest: RSkillManifest, commercial_deployment: bool) -> None:
    """Refuse a ``home_skill_id`` that is not a plan-only MoveIt wrapper, or not licensed here.

    The runner's own move home skips the embodiment gate (the model is generated from this
    robot's manifest), so ``home_skill_id`` must name what that exemption is for: a
    ``ros_action`` ``MoveGroup`` wrapper that replays its plan (``result_trajectory_field``)
    with ``planning_options.plan_only`` (``ROSActionRskill`` enforces the merged goal's).
    The license gate still applies.

    Raises:
        ROSConfigError: Any other skill kind or interface, or a license that blocks this
            deployment.
    """
    from openral_core.exceptions import ROSConfigError
    from openral_rskill.loader import rSkill

    ros = manifest.ros_integration
    if (
        manifest.kind != "ros_action"
        or ros is None
        or ros.interface_type != "MoveGroup"
        or ros.kernel_bypass
    ):
        raise ROSConfigError(
            f"home_skill_id {manifest.name!r} is not a plan-only MoveIt (MoveGroup) wrapper "
            f"(kind={manifest.kind!r}); the move home runs only such a skill"
        )
    rSkill._check_license(manifest, commercial_use=commercial_deployment)


def check_manifest_gates(
    manifest: RSkillManifest,
    *,
    description: RobotDescription,
    commercial_deployment: bool,
    scene_gripper_convention: str | None = None,
) -> None:
    """The runner's dispatch gates on a skill's manifest, run before any weights load.

    In order:

    1. ``rSkill.check_dispatchable``: an ExecuteRskill kind (policy or wrapped
       ROS server) that names the embodiments it actuates;
    2. the license allows this deployment (``rSkill._check_license``);
    3. ``rSkill.check_compatibility`` against the robot: embodiment tags,
       capability flags, runtime / dtype against its compute spec, sensors,
       and the gripper encoding (``scene_gripper_convention`` overrides the end
       effector's in a simulated scene). The same umbrella ``openral sim run``
       and ``openral detect`` apply, so the three never disagree on a pairing.

    Raises:
        ROSCapabilityMismatch: Kind, embodiment, capability, sensor or gripper mismatch.
        ROSConfigError: The license blocks this deployment.
    """
    from openral_rskill.loader import rSkill

    rSkill.check_dispatchable(manifest)
    rSkill._check_license(manifest, commercial_use=commercial_deployment)
    rSkill.check_compatibility(
        manifest, description, scene_gripper_convention=scene_gripper_convention
    )


class ResolvedRskill(NamedTuple):
    """A skill's manifest resolved for dispatch, and where it came from.

    Attributes:
        rskill_id: The id the goal named.
        manifest: The validated manifest: what the gates check and what the
            build binds, the same object.
        manifest_path: The in-tree ``rskill.yaml``; for a Hub skill, the cached
            ``.../snapshots/<commit>/rskill.yaml`` the weight download is pinned to.
        in_tree: Whether it was found under the resolver's search paths.
        revision: The revision the goal asked for (``""`` = default branch).
    """

    rskill_id: str
    manifest: RSkillManifest
    manifest_path: Path
    in_tree: bool
    revision: str


@runtime_checkable
class TwoPhaseSkillResolver(Protocol):
    """A resolver the runner can gate before anything loads: ``resolve`` then ``build``.

    ``RskillRunnerNode`` checks a resolved manifest (``check_manifest_gates``)
    between the two calls, so a refused skill never downloads or loads weights
    and never evicts the resident one. ``ManifestSkillResolver`` is the
    production implementation; a wrapper (tracing, caching) keeps the gate as
    long as it exposes both methods. Any other callable is an opaque
    ``SkillResolver``, gated only after it has built the skill.
    """

    def resolve(self, *, rskill_id: str, revision: str) -> ResolvedRskill:
        """Return the validated manifest for ``rskill_id`` without loading any weights."""
        ...

    def build(
        self,
        resolved: ResolvedRskill,
        *,
        prompt: str,
        prompt_metadata_json: str,
        goal_params_json: str,
        description: RobotDescription | None,
    ) -> rSkillBase:
        """Build a configured + activated runtime skill from a gated ``resolved``."""
        ...


class ManifestSkillResolver:
    """Resolve an ``rskill_id`` in two steps: look up its manifest, then build the skill.

    The ``TwoPhaseSkillResolver`` the runner gates between the steps, so a
    refused skill never downloads or loads weights.

    ``resolve`` looks the id up by name under ``search_paths``
    (``manifest_paths_by_name``: first match in search-path order, read fresh on
    every dispatch), then — when ``hub_fallback`` and only for an id not found
    in-tree — fetches the Hub manifest alone (``rSkill.fetch_manifest``). An
    in-tree manifest that fails validation raises its own typed error; it is
    never replaced by a published copy of the same name.

    ``build`` binds exactly the manifest that was gated: a policy
    (``POLICY_KINDS``) through ``_build_runtime_skill_from_manifest``, after
    ``rSkill.install_snapshot`` for a Hub skill (pinned to the commit
    ``resolve`` fetched); a wrapped ROS server (``ROS_WRAPPER_KINDS``) as a
    ``ROSActionRskill`` on ``ros_node``, in-tree only — it has no weights, the
    manifest is the whole artefact.

    Calling the instance runs ``resolve`` + ``check_manifest_gates`` + ``build``
    in one go (the plain ``SkillResolver`` shape, for callers outside the runner).

    Args:
        search_paths: Directories holding ``<id>/rskill.yaml``; the reasoner seeds
            its palette from the same paths.
        hub_fallback: Resolve ids not found in-tree on the HF Hub.
        ros_node: Lifecycle node wrapped-ROS skills build their clients on
            (the runner itself); ``None`` refuses wrapped-ROS skills.
        scene_cameras: Camera keys forwarded to the policy factory.
        tf_lookup: TF lookup for wrapped-task-space layouts; ``None`` keeps the
            joint-space path.
        tf_lookup_getter: Zero-arg callable returning the current ``tf_lookup``,
            read at build time; wins over ``tf_lookup`` (the runner wires TF in
            ``on_configure``, after the resolver is built).
    """

    def __init__(
        self,
        *,
        search_paths: Sequence[str | Path] = (),
        hub_fallback: bool = True,
        ros_node: Any = None,
        scene_cameras: Sequence[str] = (),
        tf_lookup: Any = None,
        tf_lookup_getter: Callable[[], Any] | None = None,
    ) -> None:
        """Store the sources; reads nothing from disk until the first ``resolve``."""
        self._paths = [Path(p) for p in search_paths if str(p)]
        self._hub_fallback = hub_fallback
        self._ros_node = ros_node
        self._scene_cameras = tuple(str(c) for c in scene_cameras)
        self._tf_lookup = tf_lookup
        self._tf_lookup_getter = tf_lookup_getter

    def resolve(self, *, rskill_id: str, revision: str) -> ResolvedRskill:
        """Return the validated manifest for ``rskill_id`` without loading any weights.

        Raises:
            ROSConfigError: The in-tree manifest is invalid; the id is not in-tree
                and there is no Hub fallback (naming the known ids); or the Hub
                manifest cannot be fetched or is invalid.
        """
        from openral_rskill.loader import manifest_paths_by_name, parse_rskill_manifest, rSkill

        index = manifest_paths_by_name(self._paths)
        local = index.get(rskill_id)
        if local is not None:
            manifest = parse_rskill_manifest(local, source=rskill_id)
            return ResolvedRskill(rskill_id, manifest, local, True, revision)
        if not self._hub_fallback:
            raise ROSConfigError(
                f"rskill_id {rskill_id!r} not in local search paths "
                f"({[str(p) for p in self._paths]!r}); known ids: {sorted(index)!r}. "
                "The reasoner picked a skill the runner cannot resolve — "
                "either add it under one of the search paths or fix the "
                "reasoner's palette so it doesn't surface unresolvable ids.",
            )
        manifest, path = rSkill.fetch_manifest(rskill_id, revision=revision or None)
        return ResolvedRskill(rskill_id, manifest, path, False, revision)

    def build(
        self,
        resolved: ResolvedRskill,
        *,
        prompt: str,
        prompt_metadata_json: str,
        goal_params_json: str,
        description: RobotDescription | None,
    ) -> rSkillBase:
        """Build a configured + activated runtime skill from the gated ``resolved``.

        Raises:
            ROSCapabilityMismatch: ``resolved.manifest`` is not dispatchable.
            ROSConfigError: A wrapped-ROS skill that is not in-tree or has no
                ``ros_node``, or the policy cannot be bound.
        """
        from openral_rskill.loader import rSkill

        manifest = resolved.manifest
        rSkill.check_dispatchable(manifest)
        if manifest.kind in POLICY_KINDS:
            if resolved.in_tree:
                skill_dir = resolved.manifest_path.parent
            else:
                skill_dir = rSkill.install_snapshot(
                    resolved.rskill_id,
                    manifest,
                    resolved.manifest_path,
                    revision=resolved.revision or None,
                ).local_dir
            tf_lookup = (
                self._tf_lookup_getter() if self._tf_lookup_getter is not None else self._tf_lookup
            )
            return _build_runtime_skill_from_manifest(
                manifest=manifest,
                skill_dir=skill_dir,
                prompt=prompt,
                scene_cameras=self._scene_cameras,
                description=description,
                tf_lookup=tf_lookup,
            )
        if not resolved.in_tree or self._ros_node is None:
            raise ROSConfigError(
                f"wrapped-ROS rSkill {resolved.rskill_id!r} (kind={manifest.kind!r}) needs an "
                "in-tree manifest and a host node; it has no Hub weights to fall back to."
            )
        builder = (
            manifest.ros_integration.goal_builder if manifest.ros_integration is not None else None
        )
        if builder == "moveit":
            # The one MoveIt rSkill: the reasoner's goal in this robot's own terms,
            # lowered to the joint / pose / look-at adapter and its planning group.
            from openral_rskill.moveit_goal import lower_moveit_goal

            try:
                params = json.loads(goal_params_json) if goal_params_json else {}
            except json.JSONDecodeError as exc:
                raise ROSConfigError(f"MoveIt goal_params_json is not JSON: {exc}") from exc
            if description is None:
                raise ROSConfigError("the MoveIt rSkill needs the robot description")
            builder, lowered = lower_moveit_goal(params, description)
            goal_params_json = json.dumps(lowered)
        skill = _ros_action_adapter_cls(builder)(
            manifest=manifest,
            ros_node=self._ros_node,
            robot_description=description,
            prompt=prompt,
            prompt_metadata_json=prompt_metadata_json,
            goal_params_json=goal_params_json,
        )
        try:
            skill.configure()
            skill.activate()
        except BaseException:
            # Nothing else holds a skill that failed to come up.
            _shutdown_skill(skill, log, why="refused")
            raise
        return skill

    def __call__(
        self,
        *,
        rskill_id: str,
        revision: str,
        prompt: str,
        prompt_metadata_json: str,
        goal_params_json: str = "",
        description: RobotDescription | None,
        commercial_deployment: bool,
        scene_gripper_convention: str | None = None,
        ros_node: Any = None,
    ) -> rSkillBase:
        """``resolve`` + ``check_manifest_gates`` + ``build``; the bound ``ros_node`` wins.

        Raises:
            ROSConfigError: ``description`` is ``None`` (nothing to gate against),
                or as ``resolve`` / ``check_manifest_gates`` / ``build``.
            ROSCapabilityMismatch: As ``check_manifest_gates``.
        """
        del ros_node
        if description is None:
            raise ROSConfigError(
                f"cannot resolve rSkill {rskill_id!r} without a RobotDescription: the "
                "dispatch gates check the skill against the robot it will run on"
            )
        resolved = self.resolve(rskill_id=rskill_id, revision=revision)
        check_manifest_gates(
            resolved.manifest,
            description=description,
            commercial_deployment=commercial_deployment,
            scene_gripper_convention=scene_gripper_convention,
        )
        return self.build(
            resolved,
            prompt=prompt,
            prompt_metadata_json=prompt_metadata_json,
            goal_params_json=goal_params_json,
            description=description,
        )


def make_default_skill_resolver(
    ros_node: Any,
    *,
    search_paths: Sequence[str | Path] = (),
    scene_cameras: Sequence[str] = (),
    tf_lookup: Any = None,
    tf_lookup_getter: Any = None,
) -> ManifestSkillResolver:
    """Build the production resolver: in-tree first, then the HF Hub, wrapped-ROS on ``ros_node``.

    Args:
        ros_node: The host lifecycle node (the ``RskillRunnerNode`` itself).
        search_paths: In-tree manifest search paths. Wrapped-ROS skills need one;
            policies fall through to the HF Hub when empty.
        scene_cameras: See ``ManifestSkillResolver``.
        tf_lookup: See ``ManifestSkillResolver``.
        tf_lookup_getter: See ``ManifestSkillResolver``.
    """
    return ManifestSkillResolver(
        search_paths=search_paths,
        hub_fallback=True,
        ros_node=ros_node,
        scene_cameras=scene_cameras,
        tf_lookup=tf_lookup,
        tf_lookup_getter=tf_lookup_getter,
    )


def make_local_skill_resolver(
    search_paths: Sequence[str | Path],
    *,
    scene_cameras: Sequence[str] = (),
    tf_lookup: Any = None,
    tf_lookup_getter: Any = None,
) -> ManifestSkillResolver:
    """Build a resolver that loads policies strictly from in-tree manifests (no Hub, no ROS).

    An id outside ``search_paths`` raises ``ROSConfigError`` listing the known
    ids — the reasoner's palette is seeded from the same paths, so anything it
    can pick must resolve here.

    Args:
        search_paths: Directories containing ``<id>/rskill.yaml`` files.
        scene_cameras: See ``ManifestSkillResolver``.
        tf_lookup: See ``ManifestSkillResolver``.
        tf_lookup_getter: See ``ManifestSkillResolver``.
    """
    return ManifestSkillResolver(
        search_paths=search_paths,
        hub_fallback=False,
        scene_cameras=scene_cameras,
        tf_lookup=tf_lookup,
        tf_lookup_getter=tf_lookup_getter,
    )


def resolve_control_rate_hz(param_hz: float, description: RobotDescription | None) -> float | None:
    """Pick the runner's tick rate: an explicit param, else the manifest's rate.

    ``rate_hz > 0`` wins. Otherwise the robot's ``action_spec.control_freq_hz``
    is the rate — the field the real ros2_control HAL derives every trajectory
    deadline from (issue #303), so runner and HAL cannot disagree unless an
    operator overrides the param on purpose. ``None`` when neither declares a
    positive rate; the caller decides what that means (the node warns and
    ticks at 30 Hz, which only a sim-only manifest can reach).

    Example:
        >>> from openral_core.schemas import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> resolve_control_rate_hz(0.0, desc)
        30.0
        >>> resolve_control_rate_hz(15.0, desc)
        15.0
        >>> resolve_control_rate_hz(0.0, None) is None
        True
    """
    if param_hz > 0.0:
        return float(param_hz)
    return None if description is None else description.control_rate_hz


def starting_pose_joint_bounds(
    param_max_delta_per_s: float,
    param_tolerance_rad: float,
    description: RobotDescription | None,
) -> list[tuple[float, float]]:
    """Per-joint ``(max speed, arrival tolerance)`` for the move to a skill's starting pose.

    Each joint gets values in its own units: a prismatic joint the manifest's
    ``safety.starting_pose_max_joint_speed_m_s`` / ``starting_pose_tolerance_m``,
    every other joint ``..._rad_s`` / ``..._rad``. The speed is further capped at
    the joint's ``velocity_limit`` when declared. Declared per robot, never
    derived: a rated ``velocity_limit`` is a ceiling, not an approach speed —
    deriving from it put the OpenArm at 2 rad/s where every attended run had
    used 0.5 (issue #303). A positive param overrides the rad values only (the
    SO-100 twin tests set them); it never reaches a prismatic joint.

    Raises:
        ROSConfigError: If a value the robot's joint types need is neither
            passed nor declared in the manifest.

    Example:
        >>> from openral_core.schemas import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/sawyer/robot.yaml")
        >>> bounds = starting_pose_joint_bounds(0.0, 0.0, desc)
        >>> bounds[0], bounds[-1]  # right_j0 (revolute), right_gripper (prismatic)
        ((0.5, 0.05), (0.025, 0.0025))
    """
    if description is None:
        raise ROSConfigError("starting_pose_joint_bounds needs the robot description.")
    safety = description.safety

    def _declared(param: float, field: str) -> float:
        if param > 0.0:
            return float(param)
        value = getattr(safety, field)
        if value is None:
            raise ROSConfigError(
                f"robot {description.name!r} declares no safety.{field}; the runner's "
                "approach to a starting pose has no default. Declare it in the manifest."
            )
        return float(value)

    bounds: list[tuple[float, float]] = []
    for joint in description.joints:
        if joint.joint_type is JointType.PRISMATIC:
            speed = _declared(0.0, "starting_pose_max_joint_speed_m_s")
            tolerance = _declared(0.0, "starting_pose_tolerance_m")
        else:
            speed = _declared(param_max_delta_per_s, "starting_pose_max_joint_speed_rad_s")
            tolerance = _declared(param_tolerance_rad, "starting_pose_tolerance_rad")
        if joint.velocity_limit is not None and joint.velocity_limit > 0.0:
            speed = min(speed, float(joint.velocity_limit))
        bounds.append((speed, tolerance))
    return bounds


def expand_starting_pose(
    pose: Sequence[float],
    manifest: RSkillManifest | None,
    description: RobotDescription,
    measured: Sequence[float],
) -> list[float]:
    """A manifest ``starting_pose`` as one target per ``RobotDescription.joints`` entry.

    A pose as long as the robot's joints is already that. A pose as long as the joints
    the skill's ``action_contract.slots`` name (``slot_state_joint_names``, slot range
    order: an OpenArm skill's 16-D pose on the OpenAMRobot v2) sets those joints by name;
    every other joint (base, lift) keeps its ``measured`` position, so it holds.

    Raises:
        ROSConfigError: The pose fits neither width, or ``measured`` is not one value
            per robot joint.

    Example:
        >>> from openral_core.schemas import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> expand_starting_pose([0.1] * 6, None, desc, [0.0] * 6)
        [0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    """
    names = [j.name for j in description.joints]
    target = [float(v) for v in pose]
    if len(target) == len(names):
        return target
    from openral_rskill._policy_io import slot_state_joint_names

    slot_names = slot_state_joint_names(manifest, description)
    if slot_names is None or len(target) != len(slot_names):
        raise ROSConfigError(
            f"starting_pose has {len(target)} values; robot {description.name!r} has "
            f"{len(names)} joints and the skill's slots name "
            f"{'none' if slot_names is None else len(slot_names)}"
        )
    if len(measured) != len(names):
        raise ROSConfigError(
            f"measured joint state has {len(measured)} values; expected {len(names)}"
        )
    out = [float(v) for v in measured]
    for name, value in zip(slot_names, target, strict=True):
        out[names.index(name)] = value
    return out


def starting_pose_waypoint_action(
    names: Sequence[str],
    current: Sequence[float],
    target: Sequence[float],
    alpha: float,
    *,
    held_joints: Collection[str] = (),
) -> Action:
    """One starting-pose ramp waypoint, ``alpha`` of the way from ``current`` to ``target``.

    The joints in ``held_joints`` are not commanded: the action names only the others
    and is zero-padded at the held ones (the ADR-0102 slot-row form), so the safety
    kernel places them at their measured value and the HAL holds them. A platform base
    that takes only twists never receives a joint target, and a held joint measured
    past its limit is never published.

    A real HAL that maps rows by position cannot hold a joint, so there the runner completes
    the row before the kernel sees it (``hold_unnamed_joints``, ``openral_runner.HeldJoints``)
    or fails the goal with the reason, nothing sent.

    Example:
        >>> a = starting_pose_waypoint_action(
        ...     ["base_x", "j1"], [3.0, 0.0], [3.0, 1.0], 0.5, held_joints={"base_x"}
        ... )
        >>> a.joint_names, a.joint_targets
        (['j1'], [[0.0, 0.5]])
    """
    from openral_core.schemas import Action

    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[
            [
                0.0 if name in held_joints else start + (end - start) * alpha
                for name, start, end in zip(names, current, target, strict=True)
            ]
        ],
        joint_names=[name for name in names if name not in held_joints],
        stamp_ns=time.time_ns(),
    )


def validate_starting_pose(
    description: RobotDescription,
    target: Sequence[float],
    *,
    held_joints: Collection[str] = (),
) -> None:
    """Refuse a robot-order ``starting_pose`` target the ramp must not publish.

    Every value must be finite, and every joint the pose named must lie inside its
    ``position_limits``. ``held_joints`` (not named by a slot-subset pose, so set to
    their measured value by ``expand_starting_pose``) skip the range check: the ramp
    holds them, and a reading just past a declared limit must not abort the goal.

    Raises:
        ROSConfigError: Wrong width, a non-finite value, or a named joint out of range.

    Example:
        >>> from openral_core.schemas import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> validate_starting_pose(desc, [0.0] * 6)
    """
    if len(target) != len(description.joints):
        raise ROSConfigError(
            f"starting_pose has {len(target)} values; robot {description.name!r} "
            f"has {len(description.joints)} joints"
        )
    for joint, value in zip(description.joints, target, strict=True):
        if not math.isfinite(value):
            raise ROSConfigError(f"starting_pose[{joint.name!r}] is not finite")
        if (
            joint.name not in held_joints
            and joint.position_limits is not None
            and not (joint.position_limits[0] <= value <= joint.position_limits[1])
        ):
            raise ROSConfigError(
                f"starting_pose[{joint.name!r}]={value:g} is outside {joint.position_limits!r}"
            )


def starting_pose_reached(
    current: Sequence[float], target: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> bool:
    """True when every joint is within its own arrival tolerance of ``target``.

    Example:
        >>> starting_pose_reached([0.0, 0.03], [0.0, 0.0], [(0.5, 0.05), (0.025, 0.0025)])
        False
    """
    return all(
        abs(end - start) <= tolerance
        for start, end, (_, tolerance) in zip(current, target, bounds, strict=True)
    )


def starting_pose_misses(
    current: Sequence[float],
    target: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    names: Sequence[str],
) -> list[tuple[str, float, float]]:
    """``(joint, target - measured, tolerance)`` for every joint outside its tolerance.

    The complement of ``starting_pose_reached``: a non-finite residual is a miss (``nan``).
    Residuals are rounded to 4 decimals unless that would print a miss as within its
    tolerance (0.050004 against 0.05 stays unrounded).

    Example:
        >>> starting_pose_misses(
        ...     [0.0, 1.73, 0.0], [0.0, 1.797, 0.050004], [(0.5, 0.05)] * 3, ["j1", "j4", "j5"]
        ... )
        [('j4', 0.067, 0.05), ('j5', 0.050004, 0.05)]
        >>> starting_pose_misses([float("nan")], [0.0], [(0.5, 0.05)], ["j1"])
        [('j1', nan, 0.05)]
    """
    misses: list[tuple[str, float, float]] = []
    for name, start, end, (_, tolerance) in zip(names, current, target, bounds, strict=True):
        residual = end - start
        if abs(residual) <= tolerance:
            continue
        shown = round(residual, 4)
        misses.append((name, shown if abs(shown) > tolerance else residual, tolerance))
    return misses


def hold_action(
    action: Action,
    measured: Mapping[str, float],
    gripper_joints: Collection[str],
    manifest_names: Sequence[str],
) -> Action | None:
    """A one-step command that holds the arm where it is measured, the grip as commanded.

    The completion check's hold (2026-10-22). It must keep commanding: the deadman watchdog
    e-stops when ``safe_action`` goes quiet (Spark R225: 8.4 s without one while a VLM
    answered). It must not move: re-sending the last command's final step let the arm finish
    its chunk at 0.11 m/s into a collision (R232). So every arm joint is held at its
    ``measured`` position, and every gripper joint (``role: gripper``) and the ``gripper``
    field keep their last command, so a grasp is not loosened. ``joint_names`` default to
    ``manifest_names`` when the row is that long. ``None`` for a mode with no position to
    hold, an unnamed row of another length, or a joint with no measurement.

    Example:
        >>> from openral_core.schemas import Action, ControlMode
        >>> a = Action(
        ...     control_mode=ControlMode.JOINT_POSITION,
        ...     horizon=2,
        ...     joint_targets=[[0.0, 1.0, 0.1], [0.1, 1.1, 0.4]],
        ...     joint_names=["j1", "j2", "finger"],
        ... )
        >>> h = hold_action(a, {"j1": 0.05, "j2": 1.02, "finger": 0.3}, {"finger"}, [])
        >>> h.horizon, h.joint_targets
        (1, [[0.05, 1.02, 0.4]])
        >>> # OpenArm's slot group (ADR-0102): an arm slot padded to the manifest's width,
        >>> # naming the joints it owns, and a gripper slot. Owned joints are held.
        >>> arm = Action(
        ...     control_mode=ControlMode.JOINT_POSITION,
        ...     joint_targets=[[0.9, 0.0, 0.0]],
        ...     joint_names=["j1"],
        ...     tick_group_size=2,
        ... )
        >>> hold_action(arm, {"j1": 0.05}, {"finger"}, ["j1", "j2", "finger"]).joint_targets
        [[0.05, 0.0, 0.0]]
        >>> grip = Action(
        ...     control_mode=ControlMode.GRIPPER_POSITION, gripper=[0.7], ee_name="finger"
        ... )
        >>> hold_action(grip, {}, {"finger"}, []).gripper
        [0.7]
        >>> hold_action(
        ...     Action(control_mode=ControlMode.JOINT_VELOCITY, joint_velocities=[[0.0]]),
        ...     {},
        ...     set(),
        ...     [],
        ... )
    """
    stamp = time.time_ns()
    if action.control_mode in (ControlMode.GRIPPER_POSITION, ControlMode.GRIPPER_BINARY):
        # A gripper slot keeps its command: the grip is the policy's.
        if not action.gripper:
            return None
        return action.model_copy(
            update={"horizon": 1, "gripper": [action.gripper[-1]], "stamp_ns": stamp}
        )
    if action.control_mode is not ControlMode.JOINT_POSITION or not action.joint_targets:
        return None
    last = list(action.joint_targets[-1])
    owned = list(action.joint_names or ())
    if len(manifest_names) == len(last):
        # Full width: the columns are in robot order whatever order the slot names its joints
        # in (ADR-0102), and only the joints it owns are held (the padding stays as sent).
        layout, held = list(manifest_names), set(owned or manifest_names)
    elif len(owned) == len(last):
        layout, held = owned, set(owned)
    else:
        return None
    if any(n not in measured for n in held if n not in gripper_joints):
        return None
    row = [
        float(measured[n]) if n in held and n not in gripper_joints else v
        for n, v in zip(layout, last, strict=True)
    ]
    return action.model_copy(
        update={
            "horizon": 1,
            "joint_targets": [row],
            "joint_names": owned or layout,
            "gripper": None if not action.gripper else [action.gripper[-1]],
            "dex_hand_joints": (
                None if not action.dex_hand_joints else [list(action.dex_hand_joints[-1])]
            ),
            "stamp_ns": stamp,
        }
    )


#: A joint within this of its home value (rad, or m) is held, not commanded.
_STOW_HOLD_TOLERANCE = 1e-3


def home_held_joints(joints: Sequence[Any], home: Mapping[str, float]) -> frozenset[str]:
    """The joints a move to ``home`` never commands: outside the ``openral_home`` group.

    Every joint ``home`` does not name (the base joints among them) and every
    ``role: gripper`` joint (a jaw closed on an object stays closed). Every other joint is
    planned to its home value, even one already there: MoveIt moves the whole group along
    the path, so the arrival check covers every one of them.

    Example:
        >>> from types import SimpleNamespace as J
        >>> joints = [
        ...     J(name="base_yaw", role="base"),
        ...     J(name="lift", role="torso"),
        ...     J(name="arm_2", role="arm"),
        ...     J(name="jaw", role="gripper"),
        ... ]
        >>> sorted(home_held_joints(joints, {"lift": 0.0, "arm_2": -0.45, "jaw": 0.76}))
        ['base_yaw', 'jaw']
    """
    return frozenset(
        j.name for j in joints if j.name not in home or getattr(j, "role", None) == "gripper"
    )


def within_limits(
    joints: Sequence[Any], measured: Sequence[float], skip: Collection[str] = ()
) -> bool:
    """Whether every joint not in ``skip`` measures inside its ``position_limits``.

    Within ``_STOW_HOLD_TOLERANCE`` of a limit counts as inside: a joint resting on its hard
    stop reads a hair past it (the aisle AMR's lift at -1e-6 m, q5090 h18), and the move
    home could never arrive there (it waited out the deadman watchdog).

    Example:
        >>> from types import SimpleNamespace as J
        >>> lift = J(name="lift", position_limits=(0.0, 0.35))
        >>> within_limits([lift], [-1e-6]), within_limits([lift], [-0.002])
        (True, False)
        >>> within_limits([lift], [-0.002], {"lift"})
        True
    """
    slack = _STOW_HOLD_TOLERANCE
    for joint, m in zip(joints, measured, strict=True):
        limits = getattr(joint, "position_limits", None)
        if (
            joint.name not in skip
            and limits is not None
            and not limits[0] - slack <= m <= limits[1] + slack
        ):
            return False
    return True


def hands_off_pose(
    description: RobotDescription, pose: Mapping[str, float], measured: Mapping[str, float]
) -> float:
    """Largest distance (m) of a hand from where ``pose`` puts it; ``inf`` with no hand.

    Joints ``pose`` does not name stay as measured, so a lift or a base cancels out.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> zero = {j.name: 0.0 for j in d.joints}
        >>> hands_off_pose(d, {}, zero)
        0.0
        >>> hands_off_pose(d, {"shoulder_lift": 0.5}, zero) > 0.05
        True
    """
    import numpy as np
    from openral_core.kinematics import hand_positions

    actual = hand_positions(description, measured)
    target = hand_positions(description, {**measured, **pose})
    return max((float(np.linalg.norm(actual[k] - target[k])) for k in target), default=math.inf)


def arms_are_down(
    joints: Sequence[Any], home: Mapping[str, float], measured: Sequence[float]
) -> bool:
    """Whether every planned joint (``home_held_joints`` excluded) measures at its home value.

    Within ``_STOW_HOLD_TOLERANCE`` and inside its ``position_limits`` (``within_limits``,
    the move home's arrival check too): a joint resting on its hard stop is home, one
    measured further out of range is not (MoveIt clamps the start state and plans it back).

    Example:
        >>> from types import SimpleNamespace as J
        >>> joints = [J(name="lift", role="torso", position_limits=(0.0, 0.35))]
        >>> (
        ...     arms_are_down(joints, {"lift": 0.0}, [-1e-6]),
        ...     arms_are_down(joints, {"lift": 0.0}, [0.002]),
        ... )
        (True, False)
    """
    held = home_held_joints(joints, home)
    return within_limits(joints, measured, held) and all(
        abs(m - home[joint.name]) <= _STOW_HOLD_TOLERANCE
        for joint, m in zip(joints, measured, strict=True)
        if joint.name not in held
    )


def hands_in_box(
    description: RobotDescription,
    measured: Mapping[str, float],
    xyz: Sequence[float],
    quat_xyzw: Sequence[float],
    half_extents: Sequence[float],
) -> list[str]:
    """The hand links whose posed collision volumes overlap a base-frame box (issue #866).

    Each ``hand_links()`` volume posed at ``measured`` (``hand_link_boxes``, its bounding
    box, so an overlap is never missed), and each hand's origin (``hand_positions``, for a
    hand with no collision geometry). Base joints are zeroed: the box is in the base frame,
    the hand chain starts below it.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> zero = {j.name: 0.0 for j in d.joints}
        >>> sorted(hands_in_box(d, zero, (0, 0, 0), (0, 0, 0, 1), (5, 5, 5)))
        ['gripper', 'jaw', 'wrist']
        >>> hands_in_box(d, zero, (9, 9, 9), (0, 0, 0, 1), (0.1, 0.1, 0.1))
        []
    """
    import numpy as np
    from openral_core.geometry import homogeneous_from_quat_xyz
    from openral_core.kinematics import box_gap_lower_bound_m, hand_link_boxes, hand_positions

    based = {**measured, **dict.fromkeys(description.base_joints or (), 0.0)}
    x, y, z = (float(v) for v in xyz)
    qx, qy, qz, qw = (float(v) for v in quat_xyzw)
    pose = homogeneous_from_quat_xyz((x, y, z), (qx, qy, qz, qw))
    half = np.asarray(half_extents, dtype=np.float64)
    region = (pose[:3, 3], pose[:3, :3], half)
    inside = [
        link
        for link, box in hand_link_boxes(description, based)
        if box_gap_lower_bound_m(region, box) <= 0.0
    ]
    inv = np.linalg.inv(pose)
    inside += [
        hand
        for hand, p in hand_positions(description, based).items()
        if hand not in inside and bool(np.all(np.abs((inv @ np.append(p, 1.0))[:3]) <= half))
    ]
    return list(dict.fromkeys(inside))


def still_held(held_ids: list[str], tracked_set: Any) -> list[str]:
    """The ``held_ids`` the tracker does not report ``released`` (issue #866).

    In ``on`` mode a released payload keeps its attachment record (the exemption provider owns
    its release window), so the attachment state alone still names it as held.

    Example:
        >>> from openral_core import TrackedObjectSet
        >>> still_held(["trk:1"], None)
        ['trk:1']
        >>> still_held(["trk:1"], TrackedObjectSet(frame_id="base", stamp_ns=0, revision=0))
        ['trk:1']
    """
    from openral_core import TrackStatus

    if tracked_set is None:
        return list(held_ids)
    released = {o.object_id for o in tracked_set.objects if o.status is TrackStatus.RELEASED}
    return [i for i in held_ids if i not in released]


def starting_pose_ramp_steps(
    current: Sequence[float],
    target: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    rate_hz: float,
) -> int:
    """Ticks of the linear ramp to ``target``; ``0`` when already reached.

    Every joint moves along the same interpolation, so the ramp lasts as long as
    the joint that needs the most time at its own speed: no joint exceeds it.

    Example:
        >>> starting_pose_ramp_steps([0.0, 0.0], [0.5, 0.0], [(0.5, 0.05), (0.025, 0.0025)], 30.0)
        30
        >>> starting_pose_ramp_steps([0.0, 0.0], [0.0, 0.025], [(0.5, 0.05), (0.025, 0.0025)], 30.0)
        30
    """
    if starting_pose_reached(current, target, bounds):
        return 0
    return max(
        1,
        *(
            math.ceil(abs(end - start) / speed * rate_hz)
            for start, end, (speed, _) in zip(current, target, bounds, strict=True)
        ),
    )


def _with_scene_links(
    desc: RobotDescription | None, scene_links_json: str
) -> RobotDescription | None:
    """``desc`` with a sim scene's carrier links (``scene_links_json``), or as it is.

    Example:
        >>> from openral_core import RobotDescription, sim_scene_description
        >>> import json
        >>> base = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
        >>> box = {"shape": {"shape": "box", "half_extents_m": [0.1, 0.1, 0.01]}}
        >>> tote = {"prim": "Tote", "link": "lift_carriage_link", "collision": [box]}
        >>> scene = sim_scene_description(base, {"link_attachments": [tote]})
        >>> keys = {"fixed_attachments", "collision_geometry", "allowed_collision_pairs"}
        >>> links = json.dumps(scene.model_dump(mode="json", include=keys))
        >>> "Tote" in {f.child_link for f in _with_scene_links(base, links).fixed_attachments}
        True
        >>> _with_scene_links(base, "") is base
        True
    """
    if desc is None or not scene_links_json:
        return desc
    from openral_core import RobotDescription

    return RobotDescription.model_validate({**dict(desc), **json.loads(scene_links_json)})


def resolve_control_rate_source(
    param_hz: float, description: RobotDescription | None
) -> tuple[float, str]:
    """The tick rate and where it came from: ``rate_hz_param``, ``manifest`` or ``fallback``.

    ``fallback`` is the 30 Hz a manifest without ``action_spec.control_freq_hz``
    (sim-only robots today) ticks at; callers log it and the goal span records it.

    Example:
        >>> from openral_core.schemas import RobotDescription
        >>> pusht = RobotDescription.from_yaml("robots/pusht_2d/robot.yaml")  # no rate declared
        >>> resolve_control_rate_source(0.0, pusht)
        (30.0, 'fallback')
        >>> resolve_control_rate_source(0.0, RobotDescription.from_yaml("robots/widowx/robot.yaml"))
        (5.0, 'manifest')
    """
    if param_hz > 0.0:
        return float(param_hz), "rate_hz_param"
    rate = resolve_control_rate_hz(param_hz, description)
    if rate is None:
        return _FALLBACK_CONTROL_RATE_HZ, "fallback"
    return rate, "manifest"


def check_skill_control_rate(
    trained_hz: float | None, tick_hz: float, *, skill_id: str, robot: str
) -> None:
    """Refuse to run a skill at a rate other than the one it declares it was trained at.

    ``trained_hz`` is the skill's ``action_contract.control_freq_hz`` (``None`` =
    undeclared, not checked). There is no temporal resampler: one chunk row is
    executed per tick, so a 15 Hz policy ticked at 30 Hz commands twice its speed.

    Raises:
        ROSConfigError: The declared rate differs from ``tick_hz``.

    Example:
        >>> check_skill_control_rate(None, 30.0, skill_id="s", robot="ur5e")
        >>> check_skill_control_rate(30.0, 30.0, skill_id="s", robot="ur5e")
    """
    if trained_hz is None or math.isclose(trained_hz, tick_hz, rel_tol=1e-6):
        return
    raise ROSConfigError(
        f"rSkill {skill_id!r} was trained at {trained_hz:g} Hz "
        f"(action_contract.control_freq_hz) but robot {robot!r} ticks at {tick_hz:g} Hz; "
        "there is no action resampler, so its commanded speed would be off by "
        f"{tick_hz / trained_hz:.2f}x. Run it on a robot manifest (or rate_hz param) "
        "at its trained rate."
    )


def _require_positive_param(node: Any, name: str) -> float:  # reason: rclpy Node is untyped
    """Read a float ROS param that the launch must set; refuse a missing or non-positive one."""
    value = float(node.get_parameter(name).value)
    if value <= 0.0:
        raise ROSConfigError(
            f"rskill_runner_node param {name!r} is {value}; it has no default on purpose — "
            "the launch declares it with its rationale. Set it > 0."
        )
    return value


def _pace_tick(prev_deadline_s: float, period_s: float) -> float:
    """Sleep to the next absolute tick deadline, re-anchoring after overruns.

    Args:
        prev_deadline_s: The deadline (``time.perf_counter`` domain) that
            gated the previous tick.
        period_s: Tick period in seconds.

    Returns:
        The deadline to pass into the next call.
    """
    from openral_runner.clock import sleep_until

    deadline = prev_deadline_s + period_s
    now = time.perf_counter()
    if deadline < now:
        return now
    sleep_until(deadline)
    return deadline


def _decode_image_frames(
    image_frames: dict[str, Any],
    sensor_to_slot: dict[str, str],
    required_slots: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Decode ``WorldState.image_frames`` into a VLA-slot-keyed ``obs["images"]``.

    Each ``SensorFrame`` with inline ``data`` is decoded by
    ``decode_policy_image`` into an ``HxWxC`` array (uint8 colour/mono,
    uint16 depth; JPEG/PNG decoded to RGB; BGR8 reversed to RGB) and stored
    under its VLA slot (``sensor_name_to_slot``). Sensors absent from ``sensor_to_slot`` pass
    through under their own name. Frames without inline pixels (``data is
    None`` — topic / handle delivery) are not decoded — zero-copy handle
    frames travel via ``_collect_image_handles`` instead.

    Raises:
        ROSPerceptionStale: A frame carried inline bytes that could not be
            decoded (``runner.frame_skipped`` logs why) and its slot is in
            ``required_slots``: the policy would otherwise run blind on that view.
    """
    from openral_core.exceptions import ROSPerceptionStale
    from openral_runner.dataset_recorder_bridge import decode_policy_image

    images: dict[str, Any] = {}
    for name, frame in image_frames.items():
        # One decoder for the runner and the dataset recorder: dtype comes
        # from the encoding, so a DEPTH16 frame sitting next to the RGB
        # slots (the OpenArm bench's `head_zed`) decodes as uint16 instead
        # of aborting the whole observation, and a BGR8 camera reaches the
        # policy and the bag as the same RGB array.
        arr = decode_policy_image(frame)
        slot = sensor_to_slot.get(name, name)
        if arr is None:
            if frame.data is not None and slot in required_slots:
                raise ROSPerceptionStale(
                    f"sensor {name!r} ({frame.encoding.value}) feeds required policy slot "
                    f"{slot!r} but its frame could not be decoded (see runner.frame_skipped)"
                )
            continue
        images[slot] = arr
    return images


def _assemble_obs_images(
    obs: dict[str, Any],
    image_frames: dict[str, Any] | None,
    sensor_to_slot: dict[str, str],
    required_slots: tuple[str, ...] = (),
) -> None:
    """Populate ``obs["images"]`` (+ ``obs["image_handles"]`` when present).

    The zero-copy vision path: zero-copy GPU frames (co-located sensor leg) travel as
    NVMM descriptors alongside the decoded CPU frames; a TRT-attached SmolVLA
    adapter runs its vision encoder straight on the device pointers.
    """
    obs["images"] = (
        _decode_image_frames(image_frames, sensor_to_slot, required_slots) if image_frames else {}
    )
    if image_frames and (handles := _collect_image_handles(image_frames, sensor_to_slot)):
        obs["image_handles"] = handles


def _collect_image_handles(
    image_frames: dict[str, Any],
    sensor_to_slot: dict[str, str],
) -> dict[str, Any]:
    """Collect zero-copy GPU frames into a VLA-slot-keyed ``obs["image_handles"]``.

    The zero-copy vision path: a ``SensorFrame`` delivered
    by the co-located sensor leg carries ``handle`` (a CUDA device pointer
    into the reader's stable mirror) plus the ``nvbufsurface`` descriptor in
    ``metadata``. The descriptor dict (``gpu_ptr``/``width``/``height``/
    ``pitch``/…) is what the VLA's NVMM vision encoder consumes — pixels
    never touch host memory.
    """
    handles: dict[str, Any] = {}
    for name, frame in image_frames.items():
        if frame.handle is None:
            continue
        descriptor = (frame.metadata or {}).get("nvbufsurface")
        if descriptor is None:
            continue
        handles[sensor_to_slot.get(name, name)] = descriptor
    return handles


def goal_scene_grade(grade: dict[str, Any] | None, prompt: str) -> dict[str, Any] | None:
    """``grade`` when it is the scene's grade of ``prompt``, else ``None``.

    Example:
        >>> goal_scene_grade({"prompt": "p", "grade": "fail", "score": 0.0}, "p")["grade"]
        'fail'
        >>> goal_scene_grade({"prompt": "q", "grade": "fail", "score": 0.0}, "p") is None
        True
    """
    if grade is None or not prompt or grade.get("prompt") != prompt:
        return None
    return grade


PLACED_RELEASE_WAIT_S = 3.0
"""How long, on the graph clock, a goal the scene graded placed waits with the arms frozen
for the hand to let go (``_release_wait_over``) before it ends anyway."""

PARTIAL_PLACEMENT_MIN_SCORE = 0.5
"""The lowest scene score that is a placement (``partial``: at the target, short of its
success grade). Below it (``semi`` 0.25: lifted, resting off the target) the object was
not placed, so the goal is ``failed``, never a partial the reasoner counts as done."""


def scene_grade_placed(grade: dict[str, Any]) -> bool:
    """Whether the scene grades a placement (success or partial) that is not ``in_progress``.

    Example:
        >>> scene_grade_placed({"prompt": "p", "grade": "partial", "score": 0.5})
        True
        >>> scene_grade_placed({"prompt": "p", "grade": "semi", "score": 0.25})
        False
        >>> scene_grade_placed({"prompt": "p", "score": 1.0, "in_progress": True})
        False
    """
    outcome = scene_grade_outcome(grade)
    return (
        outcome is not None
        and outcome.verdict is not TaskVerdict.FAILED
        and grade.get("in_progress") is not True
    )


def scene_grade_ends_goal(grade: dict[str, Any] | None, tracked: Any) -> bool:
    """Whether a scene grade ends the goal: a placement (success or partial), let go.

    A ``partial`` placement is an outcome too: the goal ends and reports it
    (``TaskVerdict.PARTIAL``) instead of running the policy on to its budget. Not a grade
    the scene marks ``in_progress`` (a rubric's ``some_placed``: one of three oranges on the
    plate): the goal runs on, and that grade is its outcome only if it ends there.

    A rubric with ``require_released`` already grades a held object not placed. Without it
    a gripper holding the object still in the target passes, so the goal ends only once
    ``tracked`` (a ``TrackedObjectSet``) shows no ``BOUND`` track; with no tracked set it
    runs on (its outcome at the end is still the scene's grade).

    Example:
        >>> ok = {"prompt": "p", "grade": "complete", "score": 1.0, "require_released": True}
        >>> scene_grade_ends_goal(ok, None)
        True
        >>> scene_grade_ends_goal({**ok, "require_released": False}, None)
        False
        >>> scene_grade_ends_goal({**ok, "score": 0.5}, None)
        True
        >>> scene_grade_ends_goal({**ok, "score": 0.25}, None)
        False
        >>> scene_grade_ends_goal({**ok, "score": 0.0}, None)
        False
        >>> scene_grade_ends_goal({**ok, "score": 0.5, "in_progress": True}, None)
        False
    """
    if grade is None or not scene_grade_placed(grade):
        return False
    if grade.get("require_released") is True:
        return True
    from openral_core import TrackStatus

    objects = getattr(tracked, "objects", None)
    return objects is not None and all(o.status is not TrackStatus.BOUND for o in objects)


def scene_grade_outcome(grade: dict[str, Any] | None) -> TaskOutcome | None:
    """The ``TaskOutcome`` a scene's own success condition gives a goal, or ``None`` (no grade).

    ``grade`` is the HAL's ``/openral/sim/placement_grade`` for the goal's prompt. The
    rubric's success grade (its first, the only one scoring 1.0, whatever the scene names
    it) succeeds; a placement short of it (``partial``, score >= ``PARTIAL_PLACEMENT_MIN_SCORE``)
    is ``partial``; anything lower (``semi``: lifted, never at the target) or zero fails.
    A scene that grades the prompt decides the goal;
    the tracker's judgement is only for scenes without one.

    Example:
        >>> scene_grade_outcome({"prompt": "p", "grade": "complete", "score": 1.0}).verdict.value
        'succeeded'
        >>> scene_grade_outcome({"prompt": "p", "grade": "placed", "score": 1.0}).verdict.value
        'succeeded'
        >>> scene_grade_outcome({"prompt": "p", "grade": "partial", "score": 0.5}).verdict.value
        'partial'
        >>> scene_grade_outcome({"prompt": "p", "grade": "semi", "score": 0.25}).verdict.value
        'failed'
        >>> scene_grade_outcome({"prompt": "p", "grade": "fail", "score": 0.0}).verdict.value
        'failed'
        >>> scene_grade_outcome(None) is None
        True
    """
    if grade is None:
        return None
    name = str(grade.get("grade", ""))
    try:
        score = float(grade.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0  # an unreadable score is not a success
    if not score >= 0.0:  # NaN
        score = 0.0
    verdict = (
        TaskVerdict.SUCCEEDED
        if score >= 1.0
        else TaskVerdict.PARTIAL
        if score >= PARTIAL_PLACEMENT_MIN_SCORE
        else TaskVerdict.FAILED
    )
    return TaskOutcome(
        verdict=verdict,
        source="scene",
        reason=f"the scene graded the placement {name!r} (score {grade.get('score')})"[
            : TaskOutcome.MAX_REASON_CHARS
        ],
    )


def _effective_goal_prompt(manifest: RSkillManifest, prompt: str) -> str:
    """The prompt a policy is conditioned on: the goal's, else the checkpoint's own.

    Single-task finetunes are conditioned on one exact phrase (upstream typos
    included) and degrade on a paraphrase; before ``default_prompt`` existed the
    only source was ``ExecuteRskill.prompt``, so a hand-dispatched goal with no
    prompt fed the policy "" and an operator retyping it from the README could
    silently mis-condition it. Generalist checkpoints leave the field unset and
    keep the old behaviour (empty prompt stays empty).
    """
    if not prompt and manifest.default_prompt:
        log.info(
            "rskill_runner.default_prompt_applied",
            rskill=manifest.name,
            prompt=manifest.default_prompt,
        )
        return manifest.default_prompt
    return prompt


def _build_runtime_skill_from_manifest(
    *,
    manifest: RSkillManifest,
    skill_dir: Path,
    prompt: str,
    scene_cameras: tuple[str, ...] = (),
    description: RobotDescription | None = None,
    tf_lookup: Any = None,
) -> rSkillBase:
    """Mirror ``openral sim run`` end-to-end: manifest → VLASpec → make_policy → rSkillBase shim.

    Bridges the openral_sim ``PolicyAdapter`` Protocol (used by the
    eval runner) to the openral_rskill ``rSkillBase`` ABC (used by the
    F1 skill_runner action server). The shim:

    * exposes manifest fields through ``rSkillBase.info`` so the
      runner's embodiment / role / license gates pass;
    * drives ``configure → active`` so the runner sees an active
      skill;
    * forwards ``_step_impl(world_state)`` to ``adapter.step(obs, task)``
      after building an ``Observation`` from
      ``world_state.image_frames`` + ``joint_state``.

    ``manifest`` is bound as given (the runner passes the one it gated), never
    re-read from ``skill_dir``; ``skill_dir`` is where the weights live.
    If anything fails after the adapter is built, the adapter is closed before
    the error propagates: no skill holds it yet, so its weights or sidecar would
    otherwise stay allocated until the process exits.
    """
    from openral_core import VLASpec
    from openral_core.exceptions import ROSConfigError, ROSRuntimeError
    from openral_sim.factory import make_policy
    from openral_sim.policy_deps import (
        manifest_install_hint,
        purge_partial_imports,
    )

    prompt = _effective_goal_prompt(manifest, prompt)
    # This helper binds a policy adapter; ``ManifestSkillResolver.build`` sends
    # only ``POLICY_KINDS`` here. A direct caller with another kind gets a
    # typed refusal instead of ``make_policy`` on a manifest with no model_family.
    if manifest.kind not in POLICY_KINDS:
        raise ROSConfigError(
            f"_build_runtime_skill_from_manifest({manifest.name!r}): "
            f"kind={manifest.kind!r} is not a policy kind ({sorted(POLICY_KINDS)})."
        )
    # The runner's ``check_manifest_gates`` already ran this before any
    # download; repeated for direct callers, before any weights load. A
    # required camera the robot cannot serve would otherwise be dropped from
    # every observation and masked by the policy.
    if description is not None:
        from openral_rskill.loader import rSkill

        rSkill.check_sensors(manifest, list(description.sensors))
    policy_extra = dict(manifest.policy_extras)
    policy_extra["latency_budget_ms"] = manifest.latency_budget.per_chunk_ms
    # Deploy overlaps the next inference unless the manifest opts out. This
    # helper serves the deploy/runner path only — benchmark and `sim run` build
    # their policy elsewhere and stay synchronous, preserving published eval
    # semantics (they replan from each boundary's fresh observation).
    policy_extra.setdefault("chunk_prefetch", True)
    vla = VLASpec(
        id=manifest.model_family,
        # Pass the absolute local directory so the same resolver that
        # `openral sim run` uses can find the manifest on disk.
        weights_uri=str(skill_dir),
        device="auto",
        extra=policy_extra,
    )
    # The policy factories only access `env_cfg.vla`; a SimpleNamespace wrapper avoids building
    # a full Pydantic SimEnvironment (scene + task fields the runtime path doesn't need).
    # Mirrors what the sim CLI does internally.
    #
    # Deploy-sim's runtime_node forwards manifest SENSOR NAMES as `scene_cameras`, but the
    # adapter needs VLA slots (camera1/camera2/...) so `resolve_camera_keys` -> `_camera_keys`
    # lands where the checkpoint's `cam_alias` maps them (camera1 -> image). When the manifest
    # declares RGB sensors, derive slots from the robot but trim to the rSkill's required VLA
    # keys (a Franka can expose camera3 for VLABench while a LIBERO skill wants only
    # camera1/2). Slot-level overrides belong in the rSkill manifest's `extra["camera_keys"]`,
    # honoured first by `resolve_camera_keys`; obs-image keys realign in
    # `_PolicyAdapterSkill._step_impl`.
    effective_scene_cameras = required_vla_camera_slots(manifest, description) or scene_cameras
    env_stub = _SimpleEnvCfg(
        vla=vla,
        cameras=effective_scene_cameras,
        robot_description=description,
    )
    try:
        adapter = make_policy(env_stub)  # type: ignore[arg-type]
    except ImportError as exc:
        # Most policy factories (smolvla / pi05 / act / diffusion) live behind opt-in extras
        # groups (``sim`` / ``libero`` / ``metaworld`` / ``robocasa``); when that group isn't
        # installed the factory raises ``ImportError``/``ModuleNotFoundError`` deep inside
        # lerobot. Translate to ``ROSRuntimeError`` with an actionable install hint so the
        # action server reports a clean failure_reason instead of a stack-trace through lerobot
        # imports. The reasoner's pre-flight palette filter
        # (``openral_sim.policy_deps.filter_importable_manifests``) normally drops such skills
        # at boot; this branch is belt-and-braces for skills that snuck through (out-of-tree
        # families, drift in the family→imports map, …). ``torch`` is intentionally NOT
        # purged — its C++ side holds process-global state that breaks if removed from
        # ``sys.modules`` mid-process.
        purge_partial_imports(("lerobot", "transformers"))
        family = manifest.model_family
        install_hint = manifest_install_hint(manifest)
        raise ROSRuntimeError(
            f"failed to build {family!r} policy for rSkill "
            f"{manifest.name!r}: {type(exc).__name__}: {exc}. "
            f"{install_hint}"
        ) from exc
    try:
        return _make_policy_adapter_skill(
            manifest=manifest,
            adapter=adapter,
            prompt=prompt,
            description=description,
            tf_lookup=tf_lookup,
        )
    except BaseException:
        # The codec (``PolicyIOCodec.from_manifest``) or configure / activate
        # refused after the adapter loaded; no skill holds the adapter, so
        # release its weights / sidecar now.
        close = getattr(adapter, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # reason: the build error must reach the goal
                log.warning("rskill_runner.adapter_close_failed", error=str(exc))
        raise


class _SimpleSceneCfg:
    """Minimal `env_cfg.scene` carrier — only `.cameras` is read by pi05/SmolVLA."""

    def __init__(self, *, cameras: list[str] | tuple[str, ...]) -> None:
        self.cameras = tuple(cameras)


class _SimpleEnvCfg:
    """Minimal policy factory input with VLA, camera, and robot contracts."""

    def __init__(
        self,
        *,
        vla: object,
        cameras: list[str] | tuple[str, ...] = (),
        robot_description: RobotDescription | None = None,
    ) -> None:
        self.vla = vla
        self.scene = _SimpleSceneCfg(cameras=cameras)
        self.robot_description = robot_description


def _pad_joint_payload(
    slice_values: list[float],
    joint_names: list[str],
    name_to_idx: dict[str, int],
    n_dof_total: int,
    fill: list[float] | None = None,
) -> list[float]:
    """Pad a sub-slot JOINT_* slice to full-dof so the kernel n_dof check passes.

    The C++ safety kernel enforces ``chunk.n_dof ==
    envelope.n_dof`` for any JOINT_* mode (per-joint validation indexes
    into ``envelope.joint_*_max[]``). A slot-dispatched chunk that
    targets only a few joints (e.g. the rldx-rc365 3-D base
    JOINT_VELOCITY) therefore needs to be expanded into a full-dof
    vector with zeros at non-target joints. Zeros are within all
    velocity bounds, so the kernel's per-joint validation still runs
    correctly on the active joints.

    ``fill`` (one value per joint) replaces the zeros: a JOINT_POSITION row
    is checked against every joint's position limits, uncommanded ones
    included, so a joint whose limits exclude ``0.0`` (the dual Rizon's
    joint 7) must be padded inside them (``_position_fill``).

    Falls back to the raw slice when ``joint_names`` is empty or no
    description is available (legacy single-surface joint dispatch
    where the caller already produced the full-dof payload).
    """
    if not joint_names or n_dof_total == 0:
        return slice_values
    if len(slice_values) != len(joint_names):
        raise ValueError(
            f"_pad_joint_payload: slice len {len(slice_values)} does not match "
            f"joint_names len {len(joint_names)}"
        )
    padded = list(fill) if fill is not None else [0.0] * n_dof_total
    for i, name in enumerate(joint_names):
        idx = name_to_idx.get(name)
        if idx is None:
            raise ValueError(
                f"_pad_joint_payload: joint_names[{i}]={name!r} not in robot "
                f"description (have: {sorted(name_to_idx.keys())})"
            )
        padded[idx] = slice_values[i]
    return padded


def _position_fill(description: Any) -> list[float]:
    """Per joint, the in-limit value nearest ``0.0`` — padding for uncommanded position joints.

    ``0.0`` itself wherever the joint's ``position_limits`` admit it (or it declares
    none), so every robot whose limits span zero pads exactly as before.
    """
    out: list[float] = []
    for joint in description.joints:
        limits = joint.position_limits
        out.append(0.0 if limits is None else min(max(0.0, float(limits[0])), float(limits[1])))
    return out


def _slot_joint_names(slot: Any) -> list[str] | None:
    """The slot's declared joint names, or ``None`` when it declares none.

    ADR-0102. A JOINT_* slot is zero-padded to full dof by
    ``_pad_joint_payload``, so the emitted payload cannot say which joints
    it owns — and ``0.0`` is a legal joint target, so no introspection recovers
    it. Carrying the manifest's own ``ActionSlot.joint_names` through onto the
    ``Action`` (and across the wire) makes a sub-slot chunk self-describing,
    which is what lets a consumer route two SAME-MODE joint slots — the shape
    the OpenArm v2 bimanual contract and ``gr00t-n17-b1k`` both have.

    ``None`` (slot declared no names) preserves the pre-0102 meaning: a
    whole-vector action in ``RobotDescription.joints`` order.
    """
    names = getattr(slot, "joint_names", None)
    return list(names) if names else None


def _clip_input_bounds(slots: Sequence[ActionSlot], policy_action: Any) -> Any:
    """Clip each slot with ``input_bounds`` to its native controller-input range.

    The bounds are in the policy's normalized units (the native controllers clip before
    physical scaling), so this runs on the raw policy vector, before the codec converts
    units. Physical safety bounds remain supervisor-owned.
    """
    out = policy_action.copy()
    for slot in slots:
        if slot.input_bounds is not None and not slot.discard:
            lo, hi = slot.range
            out[lo : hi + 1] = out[lo : hi + 1].clip(*slot.input_bounds)
    return out


def _dispatch_slots(  # noqa: PLR0912  # reason: one branch per ActionSlot control mode; flat dispatch mirrors the manifest's slot list
    slots: list[ActionSlot],
    policy_action: Any,
    *,
    description: Any | None = None,
    cartesian_delta_scale: tuple[float, ...] | None = None,
) -> list[Action]:
    """Build one typed ``Action`` per non-discard ``ActionSlot``.

    ``manifest.action_contract.slots`` declares how the policy's flat action vector splits into
    typed sub-actions. ``openral_core.ActionContract``'s validator already enforced
    coverage (no gaps/overlaps/over-range) and per-mode field requirements at fixture load, so
    this loop trusts its inputs and only does the byte-routing.

    Args:
        slots: ``manifest.action_contract.slots``, a list of ``openral_core.ActionSlot``.
        policy_action: 1-D ``np.float32`` vector in policy order, indexed directly per slot
            range (already clipped by ``_clip_input_bounds``, converted to robot units and
            JOINT_POSITION-clamped inside the joint limits by ``PolicyIOCodec`` on the
            runtime path; this function does no clamping of its own).
        cartesian_delta_scale: Optional per-axis conversion from the policy's native Cartesian
            values to physical metres/radians for predictive safety. Raw policy bytes unchanged.
        description: Optional ``RobotDescription`` used to pad sub-slot JOINT_* chunks to
            full-dof (so the C++ safety kernel's ``chunk.n_dof == envelope.n_dof`` check accepts
            them). ``None`` passes JOINT_* chunks through at raw slice width.

    Returns:
        ``list[Action]`` — one per non-discard slot, all ``horizon=1``, sharing the enclosing
        ``inference_span``'s OTel trace_id.
    """
    from openral_core.schemas import Action, ControlMode

    joint_name_to_idx: dict[str, int] = {}
    n_dof_total: int = 0
    position_fill: list[float] | None = None
    if description is not None:
        n_dof_total = len(description.joints)
        joint_name_to_idx = {j.name: i for i, j in enumerate(description.joints)}
        position_fill = _position_fill(description)

    out: list[Action] = []
    for slot in slots:
        if slot.discard:
            continue
        lo, hi = slot.range
        sl = [float(v) for v in policy_action[lo : hi + 1].tolist()]
        mode = slot.control_mode
        if mode is ControlMode.JOINT_POSITION:
            payload = _pad_joint_payload(
                sl, slot.joint_names, joint_name_to_idx, n_dof_total, position_fill
            )
            out.append(
                Action(
                    control_mode=mode,
                    horizon=1,
                    joint_targets=[payload],
                    joint_names=_slot_joint_names(slot),
                )
            )
        elif mode is ControlMode.JOINT_VELOCITY:
            payload = _pad_joint_payload(sl, slot.joint_names, joint_name_to_idx, n_dof_total)
            out.append(
                Action(
                    control_mode=mode,
                    horizon=1,
                    joint_velocities=[payload],
                    joint_names=_slot_joint_names(slot),
                )
            )
        elif mode is ControlMode.JOINT_TORQUE:
            payload = _pad_joint_payload(sl, slot.joint_names, joint_name_to_idx, n_dof_total)
            out.append(
                Action(
                    control_mode=mode,
                    horizon=1,
                    joint_torques=[payload],
                    joint_names=_slot_joint_names(slot),
                )
            )
        elif mode is ControlMode.CARTESIAN_DELTA:
            out.append(
                Action(
                    control_mode=mode,
                    horizon=1,
                    cartesian_delta=[tuple(sl)],
                    cartesian_delta_scale=cartesian_delta_scale,
                    ee_name=slot.ee,
                    frame_id=slot.frame,
                )
            )
        elif mode is ControlMode.CARTESIAN_TWIST:
            out.append(
                Action(
                    control_mode=mode,
                    horizon=1,
                    cartesian_twist=[tuple(sl)],
                    ee_name=slot.ee,
                    frame_id=slot.frame,
                )
            )
        elif mode is ControlMode.BODY_TWIST:
            # ``Action.body_twist`` is a list of 6-tuples
            # ``(vx, vy, vz, wx, wy, wz)``. A 3-D planar twist slice
            # (RoboCasa: forward, side, yaw) pads the 4 missing
            # components with 0.0 — the convention the panda_mobile HAL
            # already consumes on /cmd_vel (linear.z, angular.x,
            # angular.y stay zero on a holonomic planar base).
            if len(sl) == 3:
                vx, vy, wz = sl
                twist = (vx, vy, 0.0, 0.0, 0.0, wz)
            elif len(sl) == 6:
                twist = tuple(sl)  # type: ignore[assignment]  # reason: length 6 checked
            else:
                raise ValueError(
                    f"_dispatch_slots: BODY_TWIST slot must be 3-D (planar base) "
                    f"or 6-D (full twist); got width {len(sl)} on slot range "
                    f"[{lo}, {hi}]"
                )
            out.append(
                Action(control_mode=mode, horizon=1, body_twist=[twist], frame_id=slot.frame)
            )
        elif mode in (ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION):
            out.append(Action(control_mode=mode, horizon=1, gripper=sl, ee_name=slot.ee))
        elif mode is ControlMode.COMPOSITE_MODE:
            # Slot width is 1 (validated by ActionSlot).
            out.append(Action(control_mode=mode, horizon=1, composite_mode=sl))
        else:
            raise ValueError(
                f"_dispatch_slots: unsupported control_mode {mode!r} on slot "
                f"range [{lo}, {hi}]. Supported: joint_*, cartesian_delta, "
                "cartesian_twist, body_twist, gripper_*."
            )
    group_size = len(out)
    for action in out:
        action.tick_group_size = group_size
    return out


def _policy_action_to_actions(
    policy_action: Any,
    *,
    codec: PolicyIOCodec,
    slots: Sequence[ActionSlot] | None,
    description: RobotDescription | None,
    cartesian_delta_scale: tuple[float, ...] | None,
) -> Action | list[Action]:
    """Raw policy vector → the typed ``Action``(s) the safety kernel sees.

    The codec runs on BOTH paths, so a degrees checkpoint reaches the wire in radians
    and a ``[0, 100]`` gripper as a ``[0, 1]`` fraction whether or not the manifest
    declares slots (the slot path used to receive the raw vector):

    * ``slots`` → ``input_bounds`` clip in policy units, per-slot unit conversion in
      policy order + JOINT_POSITION clamp inside the limits (``PolicyIOCodec``, named
      or description-order channels), then ``_dispatch_slots``
      (one ``Action`` per non-discard slot; JOINT_* slots padded to full dof).
    * no slots → permute to robot order + convert, pre-clamp strictly inside the
      ``RobotDescription`` position limits (so an OOD target the kernel would reject
      moves to the limit instead of estopping), one JOINT_POSITION ``Action``.

    Returns:
        ``list[Action]`` on the slot path, a single ``Action`` otherwise.
    """
    from openral_core.schemas import Action, ControlMode

    if slots:
        return _dispatch_slots(
            list(slots),
            codec.to_robot_action(_clip_input_bounds(slots, policy_action), slots=slots),
            description=description,
            cartesian_delta_scale=cartesian_delta_scale,
        )
    robot_action = codec.clamp(codec.to_robot_action(policy_action))
    return Action(
        control_mode=ControlMode.JOINT_POSITION,
        horizon=1,
        joint_targets=[list(map(float, robot_action))],
    )


def _make_policy_adapter_skill(
    *,
    manifest: RSkillManifest,
    adapter: object,
    prompt: str,
    description: RobotDescription | None = None,
    tf_lookup: Any = None,
) -> rSkillBase:
    """Instantiate the rSkillBase shim around a `PolicyAdapter`.

    Imports `openral_rskill.base.rSkillBase` lazily — the import transitively pulls torch /
    lerobot, paid only on a real skill resolve.

    Args:
        manifest: ``RSkillManifest`` whose ``embodiment_tags`` / ``role`` / ``latency_budget`` /
            ``state_contract`` the shim exposes through ``rSkillBase.info``.
        adapter: Built ``openral_sim.policy.PolicyAdapter`` — driven by
            ``adapter.step(obs, prompt)`` per tick.
        prompt: Operator-supplied natural-language instruction, routed into ``obs["task"]``
            every step.
        description: ``RobotDescription`` used to build the robot-order ↔ policy-order joint
            permutation. Optional — when absent the joint permutation is skipped.
        tf_lookup: Optional ``openral_state_adapter.TfLookup`` callable. When set AND the
            manifest declares a registered ``state_contract.layout``, ``_step_impl`` assembles
            ``obs["state"]`` via that layout's assembler instead of the raw joint-state slice.
            ``None`` preserves the joint-space path (every VLA shipped before state-contract
            bindings).

    ``obs["state"]`` substitution paths in ``_step_impl`` (either sets ``state_assembled`` and
    skips the joint-permutation + rad/deg conversion; if a manifest declares both, the layout
    assembler runs second and wins):

    1. ``policy_extras.use_world_state_policy_state`` — manifest opts in to the simulator-native
       ``WorldState.policy_state`` vector (BEHAVIOR-1K R1Pro 61-D contract), staleness-gated via
       ``ROSPerceptionStale``.
    2. ``tf_lookup`` + ``state_contract.layout`` — see above.
    """
    import numpy as np
    from openral_core.exceptions import ROSPerceptionStale, ROSRuntimeError
    from openral_rskill._policy_io import PolicyIOCodec
    from openral_rskill.base import rSkillBase

    # The one policy<->robot codec (joint order, deg<->rad, gripper scale, clamp), built
    # from the manifest's action_contract + the robot description and applied on BOTH the
    # whole-vector joint path and the slot path (see `_policy_action_to_actions`). A
    # joint-position contract without joint_units is a ROSConfigError (issue #135).
    codec = PolicyIOCodec.from_manifest(manifest, description, adapter=adapter)
    # Sensor-name -> VLA-slot map (camera1/camera2/...) so `_step_impl`
    # rekeys `obs["images"]` to what the adapter looks up. Built once at
    # skill-build time; see `sensor_name_to_slot`.
    sensor_to_slot = sensor_name_to_slot(description)
    # Slots the policy cannot run without: an undecodable frame on one of these
    # raises instead of silently dropping the view (see `_decode_image_frames`).
    required_slots = required_vla_camera_slots(manifest, description)
    # Print to stderr so the diagnostic shows up in the launch's
    # stitched-together stdout (structlog's OTel sink doesn't surface
    # there). One-time event at build-time — keeps the per-step
    # console quiet.
    print(
        f"[rskill_runner_node] policy_adapter.skill_built "
        f"skill={getattr(manifest, 'name', '?')!r} "
        f"joint_units={'degrees' if codec.joint_units_are_degrees else 'radians'} "
        f"(manifest) "
        f"perm={codec.robot_to_policy} "
        f"is_gripper={codec.policy_is_gripper} "
        f"gripper_scale={codec.gripper_scale:g} "
        f"calibration={codec.calibration or None}",
        file=sys.stderr,
        flush=True,
    )

    class _PolicyAdapterSkill(rSkillBase):
        """``rSkillBase`` shim over an ``openral_sim.policy.PolicyAdapter``.

        The adapter (built via ``openral_sim.factory.make_policy``)
        is the same runtime object ``openral sim run`` drives — same
        weights, same preprocessor, same action contract. This shim
        exposes the manifest's contract through ``info`` and routes
        the runner's ``step(world_state)`` calls onto
        ``adapter.step(observation, instruction)``.
        """

        def __init__(self) -> None:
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
            # Duck-typed PolicyAdapter: unit tests pass partial adapters (no spec/device).
            self._adapter: Any = adapter
            self._prompt = prompt
            # Hold the full manifest so the F1 skill_runner can read
            # fields the rSkillBase ABC doesn't expose (e.g.
            # ``starting_pose`` for the checked pre-inference move).
            self.manifest = manifest
            # When the manifest declares a wrapped-task-space
            # layout AND its assembler is registered, _step_impl
            # substitutes the assembled vector for the raw joint-state
            # slice. None = preserve the joint-space path.
            self._tf_lookup = tf_lookup
            # Debug-only obs/action capture. When ``OPENRAL_DUMP_OBS_TICK``
            # is set to a comma-separated list of policy-tick indices
            # (e.g. ``1,50,200``), ``_step_impl`` pickles the full
            # (obs, raw_policy_action) tuple to
            # ``OPENRAL_DUMP_OBS_PATH``/``<rskill>_tickNN.pkl`` for the
            # listed ticks and a sibling ``...tickNN_camera<key>.npy``
            # per camera key. Default unset → zero overhead.
            # Lets a deploy_sim vs sim_run side-by-side compare the exact
            # bytes the rldx adapter sees on each path without writing a
            # production code path.

            _dump_env = os.environ.get("OPENRAL_DUMP_OBS_TICK", "").strip()
            self._dump_ticks: set[int] = set()
            if _dump_env:
                for raw_tok in _dump_env.split(","):
                    tok = raw_tok.strip()
                    if tok.isdigit():
                        self._dump_ticks.add(int(tok))
            self._dump_path = os.environ.get("OPENRAL_DUMP_OBS_PATH", "/tmp/openral_obs_dump")

        def _configure_impl(self) -> None:
            """No-op — `make_policy` already built the adapter."""

        def on_warmup(self) -> None:
            """Run one dummy forward before the first real tick.

            ``rSkillBase.activate()`` calls this ahead of ``_activate_impl``.
            The first CUDA inference pays cuDNN autotune and kernel JIT —
            measured at 330 ms against a 33 ms budget on the ACT so101-pen
            checkpoint, so tick 1 was a guaranteed deadline miss and, under
            ``DeadlineOverrunPolicy.DROP``, the robot's first commanded
            action was discarded. Same wall-clock either way; this just
            moves it to where the operator is already waiting.

            Runs ``adapter.step`` on a synthetic observation for every
            adapter, in-process and sidecar alike (XR-1, LingBot, RLDX).
            Non-fatal by contract: a warm-up is an optimisation and must
            never be why a skill fails to activate, so any failure is logged
            as ``rskill_runner.warmup_failed`` and the skill activates cold.
            """
            # Warm the EXACT path a tick runs — `adapter.step` with a
            # synthetic observation shaped like the cell's cameras and state —
            # not a bare policy forward. A bare `select_action` warm-up (the
            # since-removed `warm_up_lerobot_policy`) ran on the main thread and the first real
            # tick still cost 306-357 s on a Jetson AGX Orin under a live
            # graph (2026-09-22): the chunk executor's background thread,
            # its autocast context, the preprocessor on real-sized frames and
            # the RTC/prefetch plumbing all pay their own first-call costs,
            # and the deadman's 120 s first-chunk window cannot absorb them.
            # A warm second dispatch in the same process took 426 ms, which
            # is the number this has to move into the preload.
            try:
                obs = self._warmup_observation()
                self._adapter.step(obs, self._prompt or "")
                if hasattr(self._adapter, "reset"):
                    # Drop the synthetic chunk (and join any prefetch it
                    # launched) so tick 1 starts from a clean buffer.
                    self._adapter.reset()
            except Exception as exc:  # reason: an optimisation must never block activate
                log.warning("rskill_runner.warmup_failed", skill=self.name, error=str(exc))
                return
            log.info("rskill_runner.warmed_up", skill=self.name, path="adapter.step")

        def _warmup_observation(self) -> dict[str, Any]:
            """A zero observation with the cell's camera sizes and the policy's state width."""
            import numpy as np

            sizes: dict[str, tuple[int, int]] = {}
            for sensor in getattr(description, "sensors", []) or []:
                intr = getattr(sensor, "intrinsics", None)
                if intr is not None and getattr(sensor, "modality", None) == "rgb":
                    sizes[sensor.name] = (int(intr.height), int(intr.width))
            required = required_vla_camera_slots(self.manifest, description)
            images: dict[str, Any] = {}
            for sensor_name, slot in sensor_to_slot.items():
                if required and slot not in required:
                    continue
                h, w = sizes.get(sensor_name, (224, 224))
                images[slot] = np.zeros((h, w, 3), dtype=np.uint8)
            contract = getattr(self.manifest, "state_contract", None)
            state_dim = int(getattr(contract, "dim", 0) or 0)
            if not state_dim:
                if description is None:
                    from openral_core.exceptions import ROSConfigError

                    raise ROSConfigError(
                        "warm-up needs the policy's state width: declare "
                        "state_contract.dim in rskill.yaml or run with a robot description"
                    )
                state_dim = len(description.joints)
            return {
                "task": self._prompt or "",
                "state": np.zeros(state_dim, dtype=np.float32),
                "images": images,
            }

        def _activate_impl(self) -> None:
            """Reset the adapter's per-episode state (action queue, RNG)."""
            if hasattr(self._adapter, "reset"):
                self._adapter.reset()

        def set_goal_prompt(self, prompt: str) -> None:
            """Point the loaded policy at a new goal's prompt; start a fresh episode.

            The runner keeps this skill resident per ``(rskill_id, revision)``
            and calls this when a goal reuses it. The prompt is read per step
            (``adapter.step(obs, prompt)``), so no reload is needed. The adapter
            is reset so the previous goal's buffered chunk (and any prefetch
            it launched, inferred from the old prompt) is dropped: the first
            chunk of this goal is inferred from this goal's prompt.
            """
            self._prompt = _effective_goal_prompt(manifest, prompt)
            log.info("rskill_runner.goal_prompt_set", skill=self.name, prompt=self._prompt)
            if hasattr(self._adapter, "reset"):
                self._adapter.reset()

        def _deactivate_impl(self) -> None:
            """No-op — the adapter stays loaded for the next activate."""

        def _shutdown_impl(self) -> None:
            """Release GPU memory / file handles owned by the adapter."""
            if hasattr(self._adapter, "close"):
                self._adapter.close()

        def _dump_obs_to_disk(
            self,
            *,
            tick: int,
            obs: dict[str, object],
            raw_policy_action: Any,
            robot_action_pre_clamp: Any,
        ) -> None:
            """Pickle a snapshot of one policy tick for offline diff.

            File layout under ``self._dump_path``:
              * ``<rskill>_tick<NN>.pkl`` — dict with keys ``obs_state``
                (numpy), ``raw_policy_action`` (numpy),
                ``robot_action_pre_clamp`` (numpy), ``prompt`` (str),
                ``image_keys`` (list[str]), ``image_shapes`` (dict),
                ``manifest_name``, ``manifest_version``, ``tick``.
              * ``<rskill>_tick<NN>_camera<key>.npy`` — one file per
                camera, full uint8 HWC array.

            Camera arrays go to ``.npy`` rather than into the pickle so
            you can also `np.load(...)` and PIL-show them without
            unpickling Pydantic objects, and so the pickle stays small
            and grep-friendly. Failures here are swallowed — the dump
            is debug instrumentation, never load-bearing.
            """
            import pickle  # reason: defer; debug-only
            from pathlib import Path

            try:
                root = Path(self._dump_path)
                root.mkdir(parents=True, exist_ok=True)
                stem = f"{getattr(self.manifest, 'name', 'skill').replace('/', '_')}_tick{tick:04d}"
                images = obs.get("images") or {}
                image_shapes: dict[str, tuple[int, ...]] = {}
                if isinstance(images, dict):
                    for k, v in images.items():
                        arr = np.asarray(v)
                        image_shapes[str(k)] = tuple(arr.shape)
                        np.save(root / f"{stem}_camera{k}.npy", arr)
                payload = {
                    "tick": tick,
                    "manifest_name": getattr(self.manifest, "name", "?"),
                    "manifest_version": getattr(self.manifest, "version", "?"),
                    "prompt": self._prompt,
                    "obs_state": np.asarray(obs.get("state"))
                    if obs.get("state") is not None
                    else None,
                    "raw_policy_action": np.asarray(raw_policy_action),
                    "robot_action_pre_clamp": np.asarray(robot_action_pre_clamp),
                    "image_keys": sorted(image_shapes.keys()),
                    "image_shapes": image_shapes,
                }
                with (root / f"{stem}.pkl").open("wb") as f:
                    pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
                print(
                    f"[rskill_runner_node] obs_dump tick={tick} wrote "
                    f"{root / f'{stem}.pkl'} + {len(image_shapes)} camera npy(s)",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception as exc:  # reason: debug dump never load-bearing
                print(
                    f"[rskill_runner_node] obs_dump tick={tick} failed: {exc!r}",
                    file=sys.stderr,
                    flush=True,
                )

        def _step_impl(self, world_state: Any) -> Action | list[Action]:
            obs: dict[str, object] = {"task": self._prompt}
            js = world_state.joint_state
            robot_state = np.asarray(list(js.position), dtype=np.float32)
            # When the manifest declares a wrapped-task-space
            # ``state_contract.layout`` whose assembler is registered AND
            # a ``tf_lookup`` is wired, substitute the assembled vector
            # for the raw joint-state slice. The assembler reads live
            # ``/tf`` + the per-robot bindings the manifest declares;
            # the joint-permutation path below is skipped because the
            # layout's field order is the contract.
            state_assembled = False
            sc = getattr(self.manifest, "state_contract", None)
            layout = getattr(sc, "layout", None) if sc is not None else None
            bindings = getattr(sc, "bindings", None) if sc is not None else None
            if manifest.reads_world_state_policy_state:
                raw_policy_state = getattr(world_state, "policy_state", None)
                if raw_policy_state is None:
                    raise ROSRuntimeError(
                        f"rSkill {self.manifest.name!r} requires WorldState.policy_state, "
                        "but no /openral/policy_state sample has arrived."
                    )
                if getattr(world_state, "diagnostics", {}).get("policy_state") != "ok":
                    raise ROSPerceptionStale(
                        f"rSkill {self.manifest.name!r} requires fresh policy_state."
                    )
                policy_state = np.asarray(raw_policy_state, dtype=np.float32).reshape(-1)
                expected_dim = getattr(sc, "dim", None) if sc is not None else None
                if expected_dim is not None and policy_state.shape != (int(expected_dim),):
                    raise ROSRuntimeError(
                        f"rSkill {self.manifest.name!r} requires policy_state dim "
                        f"{expected_dim}, got {policy_state.shape[0]}."
                    )
                obs["state"] = policy_state
                state_assembled = True
            if self._tf_lookup is not None and layout is not None and bindings is not None:
                # Deferred import keeps the runner module load light
                # (openral_state_adapter pulls numpy + the layout
                # registry); the registry lookup is a single dict
                # check per step.
                from openral_state_adapter import assemble_state, registered_layouts

                if layout in registered_layouts():
                    joint_positions = dict(zip(js.name, js.position, strict=False))
                    obs["state"] = assemble_state(
                        layout,
                        bindings,
                        joint_positions,
                        self._tf_lookup,
                    )
                    state_assembled = True
            # Robot-order radians state → the checkpoint's joint order + units via the codec
            # (see `openral_rskill._policy_io.PolicyIOCodec`). E.g. OpenArm: rad → deg for
            # the 7 arm joints per side. The LeRobot OpenArm
            # dataset's state+action features are in DEGREES (decoded from
            # `policy_preprocessor_step_3_normalizer_processor.safetensors` —
            # `observation.state.q50[left_joint4]` is 96.4, the bent-elbow home pose in degrees,
            # ≈ π/2 rad). Sending 1.57 (radians) to a policy that's seen 90 (degrees) puts every
            # joint deep in the lower tail of the QUANTILES normalizer and triggers "all joints
            # slam to max". Gripper channels are never rad↔deg converted, only scaled by
            # ``action_contract.gripper_scale``.
            if not state_assembled:
                obs["state"] = codec.to_policy_state(robot_state)
            # Deploy-sim keys `world_state.image_frames` by the manifest
            # sensor NAME; VLA adapters look up `obs["images"]` by the VLA
            # slot (camera1/camera2/...). `sensor_to_slot` realigns the two
            # so the adapter + `openral sim run` agree (see
            # `sensor_name_to_slot` / `_decode_image_frames`).
            _assemble_obs_images(obs, world_state.image_frames, sensor_to_slot, required_slots)

            action_array = self._adapter.step(obs, self._prompt)
            # Reorder policy-order action → robot-order action so the
            # safety_kernel + HAL apply each value to the joint the
            # envelope's per-index limits describe. PolicyAdapter returns
            # a 1-D float32 per-step action; wrap as a single-horizon
            # JOINT_POSITION Action. The adapter's action_contract may
            # be cartesian_delta — the safety_kernel + HAL chain
            # interprets the bytes as joint targets; a downstream OSC /
            # IK shim translates if the adapter's output semantics
            # differ.
            policy_action = np.asarray(action_array, dtype=np.float32)
            # Whole-vector view for the diagnostics below; the dispatched Actions are built
            # by `_policy_action_to_actions`, which applies the same codec on every path.
            robot_action = codec.to_robot_action(policy_action)
            # One-shot stderr diagnostic so the launch's stdout shows
            # what's actually being commanded. Print the FIRST step
            # (or every 50th) to catch policy saturation without spam.
            self._step_count = getattr(self, "_step_count", 0) + 1
            if self._dump_ticks and self._step_count in self._dump_ticks:
                self._dump_obs_to_disk(
                    tick=self._step_count,
                    obs=obs,
                    raw_policy_action=policy_action,
                    robot_action_pre_clamp=robot_action,
                )
            if self._step_count == 1 or self._step_count % 50 == 0:
                obs_state_v = obs.get("state")
                obs_state_dump = (
                    [f"{float(v):+.3f}" for v in np.asarray(obs_state_v).tolist()]
                    if obs_state_v is not None
                    else "?"
                )
                print(
                    f"[rskill_runner_node] policy_step "
                    f"step={self._step_count} "
                    f"|act|max={float(np.abs(robot_action).max()):.3f} "
                    f"state_to_policy={obs_state_dump} "
                    f"raw_policy_action={[f'{float(v):+.3f}' for v in policy_action.tolist()]} "
                    f"robot_action_pre_clamp={[f'{float(v):+.3f}' for v in robot_action.tolist()]}",
                    file=sys.stderr,
                    flush=True,
                )
            # When the manifest declares ``action_contract.slots`` (or a representation with
            # a canonical slot layout), the vector is split into one typed ``Action`` per slot
            # (cartesian → OSC controller, body twist → /cmd_vel, gripper → gripper
            # actuator); otherwise it is one whole-vector JOINT_POSITION ``Action``. Both paths
            # go through the codec — see ``_policy_action_to_actions``.
            ac = getattr(self.manifest, "action_contract", None)
            slots = getattr(ac, "slots", None) if ac is not None else None
            if (
                not slots
                and ac is not None
                and getattr(ac, "representation", None) is not None
                and description is not None
            ):
                # A skill that declares only ``representation`` (no explicit ``slots``) gets the
                # canonical slot layout for its action space, so the runner dispatches
                # cartesian_delta + gripper instead of defaulting the whole vector to
                # JOINT_POSITION (rejected on franka: ``n_dof 7 != 8``). Joint representations
                # return ``None`` and fall through to the legacy whole-vector JOINT_POSITION path
                # below. ``description is not None`` keeps a no-manifest resolve (cartesian
                # slots need the robot's primary EE) on the legacy path instead of raising in
                # ``canonical_slots_for_representation``.
                from openral_core.schemas import canonical_slots_for_representation

                slots = canonical_slots_for_representation(
                    ac.representation, dim=ac.dim, description=description
                )
            return _policy_action_to_actions(
                policy_action,
                codec=codec,
                slots=slots,
                description=description,
                cartesian_delta_scale=getattr(ac, "cartesian_delta_scale", None),
            )

    skill = _PolicyAdapterSkill()
    skill.configure()
    skill.activate()
    return skill


def main(args: list[str] | None = None) -> int:
    """Entry point for ``ros2 run openral_rskill_ros rskill_runner_node``.

    Bootstraps the standalone-mode rskill_runner_node: a freshly
    constructed ``RobotDescription`` stub plus a fresh
    ``WorldStateAggregator``. Production launches use
    ``openral_rskill_ros.compose.compose_so100_runtime`` to share the
    aggregator with the colocated ``world_state_node``.

    ``joint_state_staleness_limit_s`` has no default (issue #303): pass it as a
    ROS parameter (``--ros-args -p joint_state_staleness_limit_s:=0.5``) or
    ``on_configure`` refuses, naming it. ``deploy_e2e.launch.py`` declares it
    for production runs.
    """
    if not _ROS2_AVAILABLE:
        print("rclpy not found — cannot start rskill_runner_node without ROS 2.", file=sys.stderr)
        return 1

    from openral_core import (
        ControlMode,
        EmbodimentKind,
        JointSpec,
        JointType,
        RobotCapabilities,
        RobotDescription,
        SafetyEnvelope,
    )
    from openral_core.ros_signals import spin_until_signal
    from openral_core.unread_output import never_block_on_output
    from openral_world_state import WorldStateAggregator

    never_block_on_output()  # a log line that nobody reads must not hold up a stop
    rclpy.init(args=args)
    description = RobotDescription(
        name="robot",
        embodiment_kind=EmbodimentKind.MANIPULATOR,
        joints=[
            JointSpec(
                name=f"j{i}",
                joint_type=JointType.REVOLUTE,
                parent_link=f"link_{i}",
                child_link=f"link_{i + 1}",
            )
            for i in range(6)
        ],
        capabilities=RobotCapabilities(
            supported_control_modes=[ControlMode.JOINT_POSITION],
        ),
        safety=SafetyEnvelope(),
    )
    aggregator = WorldStateAggregator(description)
    node = RskillRunnerNode(
        robot_description=description,
        aggregator=aggregator,
    )
    try:
        try:
            spin_until_signal(node)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass  # context already shut down by the SIGINT handler
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()  # idempotent — no-op if context already shut down
    return 0


if __name__ == "__main__":
    sys.exit(main())

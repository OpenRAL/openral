"""WorldStateAggregator — tf2-aware, injectable snapshot producer.

Collects joint state, sensor image refs, EE poses, base pose, and battery
level from injected update callables and produces a ``WorldState`` Pydantic
snapshot on demand.

Diagnostics: each tracked component (joint state, sensor bundle, EE) gets a
``WorldState.diagnostics`` entry — ``"ok"`` (updated within
``staleness_limit_s``), ``"stale"`` (not), or ``"error"`` (latched via
``set_error``). Staleness is **latched**: once stale, a component stays
``"stale"`` until a fresh update arrives, so the Reasoner sees it across
snapshot boundaries.

Hot path: ``snapshot`` is the only hot-path method — it locks, samples
all injected state, classifies staleness, and returns an immutable model.
Update methods are called from ROS 2 subscriber callbacks.

Example:
    >>> import time
    >>> from openral_core import (
    ...     RobotDescription,
    ...     EmbodimentKind,
    ...     JointSpec,
    ...     JointType,
    ...     RobotCapabilities,
    ...     SafetyEnvelope,
    ...     ControlMode,
    ... )
    >>> from openral_core.schemas import JointState
    >>> from openral_world_state.aggregator import WorldStateAggregator
    >>> desc = RobotDescription(
    ...     name="test",
    ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
    ...     joints=[
    ...         JointSpec(
    ...             name="j0", joint_type=JointType.REVOLUTE, parent_link="base", child_link="link0"
    ...         )
    ...     ],
    ...     capabilities=RobotCapabilities(supported_control_modes=[ControlMode.JOINT_POSITION]),
    ...     safety=SafetyEnvelope(),
    ... )
    >>> agg = WorldStateAggregator(desc)
    >>> agg.update_joint_state(JointState(name=["j0"], position=[0.0], stamp_ns=time.time_ns()))
    >>> ws = agg.snapshot()
    >>> ws.joint_state.name
    ['j0']
    >>> ws.diagnostics["joint_state"]
    'ok'
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Literal

import structlog
from openral_core.schemas import (
    AttachedCollisionObject,
    DetectedObject,
    GraspDeclaration,
    JointState,
    PlaceDeclaration,
    Pose6D,
    RobotDescription,
    SensorFrame,
    TrackedObjectSet,
    WorldState,
)
from openral_observability import metrics as ral_metrics
from openral_observability import producer as _producer
from openral_observability import semconv
from opentelemetry import trace

__all__ = ["WorldStateAggregator"]


def _tracer() -> trace.Tracer:
    # Resolved per call — never cache at module import. Caching binds to
    # whatever TracerProvider was global at import time and silently
    # swallows spans when downstream code (or tests) swap the provider.
    return trace.get_tracer("openral")


log = structlog.get_logger(__name__)

DiagStatus = Literal["ok", "warn", "stale", "error"]

# Snapshot rate advertised in diagnostics; not enforced here (ROS node does that).
DEFAULT_RATE_HZ: float = 30.0
# One staleness window covers every heterogeneous-rate component (30 Hz joint
# state, 10 Hz cameras/depth). 0.1 s == the camera period (10 Hz), so any
# scheduling jitter made the camera diagnostics flap OK↔STALE every snapshot.
# 0.5 s gives a comfortable margin over the slowest expected stream while still
# flagging a genuinely dead component. This is a freshness indicator, not a
# safety gate (the C++ kernel owns enforcement).
DEFAULT_STALENESS_S: float = 0.5
# policy_state is step-locked, not rate-locked: the HAL publishes it once per
# env.step capture (never a latched republish, so the wedged-sim case IS
# observable), and a heavy sidecar sim (BEHAVIOR-1K on the 8 GB reference
# host) legitimately steps at ~1 s wall per step. 5 s covers the slowest
# normal stepping with margin while still flagging a wedged sidecar in
# seconds rather than its 120 s ZMQ timeout.
DEFAULT_POLICY_STATE_STALENESS_S: float = 5.0
# The object tracker heartbeats `/openral/tracked_objects` at >= 2 Hz (issue #418): three
# missed beats and the relayed set goes invalid. *Calibration point.*
DEFAULT_TRACKED_OBJECTS_STALE_S: float = 1.5


class WorldStateAggregator:
    """Aggregates sensor data and produces ``WorldState`` snapshots.

    The aggregator holds no ROS 2 imports.  All data arrives via typed update
    methods called from subscriber callbacks in the enclosing ROS 2 lifecycle
    node.  ``snapshot`` can be called from any thread; internal state is
    protected by a reentrant lock.

    Args:
        description: Normative ``RobotDescription`` for the target robot.
            Used to initialise diagnostic keys for all declared sensor bundles
            and end-effectors.
        staleness_limit_s: Maximum age (seconds) for a component reading
            before it is classified as ``"stale"``. Default ``0.5 s``.
        image_staleness_limit_s: Camera-specific age threshold. Defaults to
            ``staleness_limit_s``; deploy sim raises it for slow rendered frames.
        policy_state_staleness_limit_s: Separate window for the step-locked
            ``policy_state`` component, published once per simulator step
            rather than at a fixed rate. Default ``5.0 s`` — see
            ``DEFAULT_POLICY_STATE_STALENESS_S``.
        clock_fn: Callable returning the current time in nanoseconds; defaults
            to ``time.time_ns``. Override in tests. Stamps arrivals/staleness
            only — place-declaration liveness uses the attachment stream's own
            clock (see ``update_attached_objects``), never this one.
        tracked_objects_stale_s: Age past which the object tracker's last set is dropped
            from the snapshot, on ``clock_fn`` until ``use_tracked_clock`` names the
            tracker's own. Default ``1.5 s`` — ``DEFAULT_TRACKED_OBJECTS_STALE_S``.

    Example:
        >>> from openral_core.schemas import JointState
        >>> from openral_world_state.aggregator import WorldStateAggregator
        >>> import time
        >>> from openral_core import (
        ...     RobotDescription,
        ...     EmbodimentKind,
        ...     JointSpec,
        ...     JointType,
        ...     RobotCapabilities,
        ...     SafetyEnvelope,
        ...     ControlMode,
        ... )
        >>> desc = RobotDescription(
        ...     name="t",
        ...     embodiment_kind=EmbodimentKind.MANIPULATOR,
        ...     joints=[
        ...         JointSpec(
        ...             name="j0",
        ...             joint_type=JointType.REVOLUTE,
        ...             parent_link="base",
        ...             child_link="l0",
        ...         )
        ...     ],
        ...     capabilities=RobotCapabilities(
        ...         supported_control_modes=[ControlMode.JOINT_POSITION]
        ...     ),
        ...     safety=SafetyEnvelope(),
        ... )
        >>> agg = WorldStateAggregator(desc)
        >>> agg.update_joint_state(JointState(name=["j0"], position=[0.5], stamp_ns=time.time_ns()))
        >>> agg.snapshot().joint_state.position
        [0.5]
    """

    def __init__(
        self,
        description: RobotDescription,
        *,
        staleness_limit_s: float = DEFAULT_STALENESS_S,
        image_staleness_limit_s: float | None = None,
        policy_state_staleness_limit_s: float = DEFAULT_POLICY_STATE_STALENESS_S,
        clock_fn: Callable[[], int] | None = None,
        tracked_objects_stale_s: float = DEFAULT_TRACKED_OBJECTS_STALE_S,
    ) -> None:
        """Initialise the aggregator; does not open any connection."""
        self.description = description
        self._staleness_limit_ns: int = int(staleness_limit_s * 1e9)
        self._image_staleness_limit_ns: int = int(
            (staleness_limit_s if image_staleness_limit_s is None else image_staleness_limit_s)
            * 1e9
        )
        self._policy_state_staleness_limit_ns: int = int(policy_state_staleness_limit_s * 1e9)
        self._clock_fn: Callable[[], int] = clock_fn or time.time_ns
        self._lock = threading.RLock()
        self._tracked_stale_ns: int = int(tracked_objects_stale_s * 1e9)
        self._tracked_clock_fn: Callable[[], int] = self._clock_fn
        # The Layer-2 tracker's newest set (issue #418) and its arrival on `_tracked_clock_fn`.
        self._tracked_objects: TrackedObjectSet | None = None
        self._tracked_objects_rx_ns: int = 0

        # ── Tracked state (all protected by _lock) ────────────────────────
        self._joint_state: JointState | None = None
        self._joint_state_stamp_ns: int = 0

        # sensor_name → (topic_ref, stamp_ns)
        self._images: dict[str, tuple[str, int]] = {}
        # sensor_name → (SensorFrame, stamp_ns) — actual bytes for the
        # consumer that wants pixels in-process (skill_runner →
        # rSkill). Populated by `update_image_frame`; surfaced through
        # `WorldState.image_frames` so a Skill can read pixels without
        # opening its own ROS subscription.
        self._image_frames: dict[str, tuple[SensorFrame, int]] = {}
        # ee_name → (Pose6D, stamp_ns)
        self._ee_poses: dict[str, tuple[Pose6D, int]] = {}
        # base pose + stamp
        self._base_pose: Pose6D | None = None
        self._base_pose_stamp_ns: int = 0
        self._base_twist: tuple[float, float, float, float, float, float] | None = None
        self._policy_state: list[float] | None = None
        self._policy_state_stamp_ns: int = 0
        # battery
        self._battery_pct: float | None = None
        # latest object-memory snapshot (already deduped/evicted by
        # ObjectMemory in the enclosing node). Stored verbatim; no staleness
        # logic here (the memory owns lifecycle and refreshes every tick).
        self._detected_objects: list[DetectedObject] = []
        # Atomic attached-payload snapshot keyed by stable world object id.
        self._attached_objects: dict[str, AttachedCollisionObject] = {}
        self._attachment_revision: int = 0
        self._attachment_stamp_ns: int = 0
        # ADR-0097 (+2026-08-14 amendment): place-phase declaration for the
        # carried payload, replaced atomically with the attachment set it
        # scopes to; re-evaluated per attachment message (HZ-0097-3) so a
        # dead dispatcher can't leave a region armed.
        #
        # Liveness uses the ATTACHMENT STREAM'S own clock (`_attachment_stamp_ns`
        # — the rSkill runner's ROS clock, sim time under `use_sim_time`), never
        # `_clock_fn` (wall `time.time_ns`): comparing against `_clock_fn` once
        # put every sim-stamped declaration ~1.79e18 ns past its backstop and
        # published `place_declaration=None` forever. See `snapshot`.
        #
        # HZ-0097-3/-4 coverage: (1) the producer heartbeat re-runs the backstop
        # each beat, so an outlived declaration drops on the next message; (2) a
        # stopped stream can't expire it here, but also starves the kernel's
        # `attached_collision_deadline_s` freshness gate, which then refuses
        # every candidate action, not just the allowance; (3) the kernel
        # re-checks `place_declaration_live()` per action on its own ROS clock —
        # the declaration's actual domain.
        self._place_declaration: PlaceDeclaration | None = None
        # Grasp-phase declaration (real pick-and-place design §2.1): same
        # envelope, same atomic replacement, same stream-clock liveness gate as
        # the place declaration above.
        self._grasp_declaration: GraspDeclaration | None = None
        # latched diagnostics for explicitly set errors
        self._forced_errors: dict[str, DiagStatus] = {}
        # Stale components from the previous snapshot — used by snapshot() to
        # emit a ``staleness_latched`` span event only on the tick where a
        # component first goes stale (not every tick it stays stale).
        self._prev_stale_components: set[str] = set()
        # Once: without a provider every look-up makes a new meter, and OTel keeps them all.
        self._stale_gauge = ral_metrics.get_world_state_components_stale()
        # Same for latched errors so we don't re-emit on every snapshot.
        self._prev_latched_errors: set[str] = set()

        # Initialise diagnostic keys from description
        self._sensor_names: set[str] = {
            s.name for bundle in description.sensor_bundles for s in bundle.sensors
        }
        # End-effector poses are lazily registered (like cameras, see
        # update_ee_pose / update_image_frame): a declared EE only appears in
        # the diagnostics once it has received at least one pose. Pre-populating
        # from description.end_effectors meant every robot reported its
        # gripper(s) permanently STALE whenever no pose source was wired (the
        # tf2/forward-kinematics EE feed is not active on the sim deploy path),
        # which is pure noise. Track what the description *declares* separately
        # for reference/logging without forcing it into the stale ledger.
        self._declared_ee_names: frozenset[str] = (
            frozenset(ee.name for ee in description.end_effectors)
            if description.end_effectors
            else frozenset()
        )
        self._ee_names: set[str] = set()

        log.info(
            "world_state.aggregator.init",
            robot=description.name,
            staleness_limit_s=staleness_limit_s,
            image_staleness_limit_s=self._image_staleness_limit_ns / 1e9,
            sensor_count=len(self._sensor_names),
            ee_count=len(self._declared_ee_names),
        )

    # ── Update methods (called from ROS 2 subscriber callbacks) ──────────────

    def update_joint_state(self, state: JointState) -> None:
        """Record a fresh joint state reading.

        Args:
            state: Latest ``JointState`` from the ``/joint_states`` topic.
        """
        with self._lock:
            self._joint_state = state
            self._joint_state_stamp_ns = self._clock_fn()
        log.debug("world_state.joint_state.updated", robot=self.description.name)

    def update_image(self, sensor_name: str, topic: str, stamp_ns: int) -> None:
        """Record a fresh image frame arrival for a named sensor.

        Args:
            sensor_name: Matches a ``SensorSpec.name`` in the description.
            topic: ROS 2 topic the image was published on.
            stamp_ns: Frame timestamp in nanoseconds.
        """
        with self._lock:
            self._images[sensor_name] = (topic, self._clock_fn())
        log.debug("world_state.image.updated", sensor=sensor_name)

    def update_policy_state(self, values: list[float]) -> None:
        """Record the simulator-native policy proprioception vector."""
        with self._lock:
            self._policy_state = [float(value) for value in values]
            self._policy_state_stamp_ns = self._clock_fn()
        log.debug(
            "world_state.policy_state.updated",
            robot=self.description.name,
            dim=len(values),
        )

    def update_image_frame(self, sensor_name: str, frame: SensorFrame) -> None:
        """Record an inline pixel payload for a named sensor.

        Unlike ``update_image`` (topic ref only), stores the actual
        ``SensorFrame`` so ``snapshot`` carries pixels inline via
        ``WorldState.image_frames`` — the path a Skill uses without its
        own ROS subscription (CLAUDE.md §3, Layer 1→2→3). Accepts sensor
        names not declared in ``RobotDescription.sensor_bundles``: synthetic
        digital-twin cameras live in the active MJCF, not the robot manifest.

        Args:
            sensor_name: Camera id; key in ``WorldState.image_frames``.
            frame: Validated ``SensorFrame`` (``data``/``topic``/``handle``).
        """
        stamp = self._clock_fn()
        with self._lock:
            self._image_frames[sensor_name] = (frame, stamp)
            # Mirror into `_images` so the diagnostics + the
            # `WorldState.images` topic map stay populated even for
            # sensors that are not in the robot.yaml. Use the frame's
            # `topic` when set, otherwise a placeholder.
            self._images[sensor_name] = (
                frame.topic if frame.topic is not None else f"<inline:{sensor_name}>",
                stamp,
            )
            self._sensor_names.add(sensor_name)
        log.debug(
            "world_state.image_frame.updated",
            sensor=sensor_name,
            encoding=str(frame.encoding),
            width=frame.width,
            height=frame.height,
        )

    def update_ee_pose(self, ee_name: str, pose: Pose6D) -> None:
        """Record a fresh end-effector pose from a tf2 lookup.

        Args:
            ee_name: Matches an ``EndEffectorSpec.name`` in the description.
            pose: Current 6D pose in the world frame.
        """
        with self._lock:
            self._ee_poses[ee_name] = (pose, self._clock_fn())
            # Lazy registration: only EEs that have actually been observed enter
            # the diagnostics ledger (see __init__ for why pre-population is noise).
            self._ee_names.add(ee_name)
        log.debug("world_state.ee_pose.updated", ee=ee_name)

    def update_base_pose(
        self,
        pose: Pose6D,
        twist: tuple[float, float, float, float, float, float] | None = None,
    ) -> None:
        """Record a fresh base link pose (and optional twist) from tf2.

        Args:
            pose: Base link 6D pose in the world/map frame.
            twist: Optional (vx, vy, vz, wx, wy, wz) twist.
        """
        with self._lock:
            self._base_pose = pose
            self._base_pose_stamp_ns = self._clock_fn()
            self._base_twist = twist
        log.debug("world_state.base_pose.updated")

    def update_battery(self, pct: float) -> None:
        """Record the latest battery percentage.

        Args:
            pct: Battery percentage in [0, 100].
        """
        with self._lock:
            self._battery_pct = pct

    def update_detected_objects(self, objects: list[DetectedObject]) -> None:
        """Replace the remembered detected-object set.

        Called from the world-state node's memory tick with the current
        ``ObjectMemory`` output (already associated, frozen, and evicted). A
        copy is stored so later external mutation of ``objects`` cannot alter
        the snapshot.

        Args:
            objects: Current spatial-memory objects, anchored in the map frame.
        """
        with self._lock:
            self._detected_objects = list(objects)
        log.debug("world_state.detected_objects.updated", count=len(objects))

    def update_attached_objects(
        self,
        objects: list[AttachedCollisionObject],
        *,
        revision: int = 0,
        stamp_ns: int | None = None,
        place_declaration: PlaceDeclaration | None = None,
        grasp_declaration: GraspDeclaration | None = None,
    ) -> None:
        """Atomically replace the attached-payload set.

        Args:
            objects: Complete current attachment set. Object ids must be unique.
            revision: Monotonic producer revision.
            stamp_ns: Producer confirmation time; arrival time when omitted.
            place_declaration: The place-phase declaration the evidence producer
                resolved for this payload, with its measured region (ADR-0097's
                2026-08-14 amendment), or ``None`` for no place phase. Replaced
                atomically with the attachment set it scopes to, so the kernel
                can never apply a region and an attachment snapshot that
                disagree. A declaration already retracted or expired is stored
                as ``None``.

                Liveness is evaluated against ``stamp_ns`` (this message's own
                stream-clock stamp) — the only clock it is comparable with. This
                is the single evaluation point; ``snapshot`` publishes what
                is stored here.
            grasp_declaration: The grasp-phase declaration the evidence
                producer resolved, with its measured region, or ``None``.
                Stored atomically with the set and gated on ``is_live`` against
                the same ``stamp_ns`` as ``place_declaration``; a set that
                carries none clears it.

        Raises:
            ValueError: If ids duplicate or the revision moves backwards.
        """
        by_id = {obj.object_id: obj for obj in objects}
        if len(by_id) != len(objects):
            raise ValueError("Attached collision object ids must be unique.")
        # With no producer stamp the arrival moment IS the stream's clock reading,
        # so `_clock_fn` is the right "now" for that case and only that case.
        applied_stamp_ns = self._clock_fn() if stamp_ns is None else stamp_ns
        live_declaration = (
            place_declaration
            if place_declaration is not None and place_declaration.is_live(now_ns=applied_stamp_ns)
            else None
        )
        live_grasp = (
            grasp_declaration
            if grasp_declaration is not None and grasp_declaration.is_live(now_ns=applied_stamp_ns)
            else None
        )
        with self._lock:
            if revision < self._attachment_revision:
                raise ValueError(
                    f"Attachment revision moved backwards: "
                    f"{revision} < {self._attachment_revision}."
                )
            # The producer republishes its latched set on a heartbeat; log the
            # set changing, not every confirmation of it.
            changed = (
                by_id != self._attached_objects
                or live_declaration != self._place_declaration
                or live_grasp != self._grasp_declaration
            )
            self._attached_objects = by_id
            self._attachment_revision = revision
            self._attachment_stamp_ns = applied_stamp_ns
            self._place_declaration = live_declaration
            self._grasp_declaration = live_grasp
        if changed:
            log.info(
                "world_state.attached_objects.updated",
                count=len(objects),
                place_target=live_declaration.target_id if live_declaration is not None else None,
                place_region=live_declaration is not None and live_declaration.region is not None,
                grasp_target=live_grasp.target_id if live_grasp is not None else None,
                grasp_region=live_grasp is not None and live_grasp.region is not None,
            )

    def update_tracked_objects(self, tracked: TrackedObjectSet) -> None:
        """Store the object tracker's newest ``TrackedObjectSet`` (issue #418).

        Relayed verbatim on the fast stream; the kernel judges frame, caps, revision and
        stamp. A set not refreshed within ``tracked_objects_stale_s`` (arrival time on the
        clock ``use_tracked_clock`` names, the one the tracker heartbeats on at >= 2 Hz) is
        dropped from the snapshot, i.e. ``tracked_objects_valid`` false: no tracker
        publishing.

        Args:
            tracked: The tracker's whole set.
        """
        with self._lock:
            self._tracked_objects = tracked
            self._tracked_objects_rx_ns = self._tracked_clock_fn()

    def use_tracked_clock(self, clock_fn: Callable[[], int]) -> None:
        """Age the tracked set on ``clock_fn`` (ns), the clock its producer heartbeats on.

        The tracker heartbeats on ROS time, sim time under ``use_sim_time``. Aged on the
        wall ``clock_fn`` instead, a 2 Hz sim-time beat on a sim running at half real time
        arrives about every second of wall time, so a slow fit pushed it past the 1.5 s
        window and the snapshot dropped a live set (Isaac R23/R26: each tracked object lost
        its kernel explanation for about a second, mid-contact).

        Args:
            clock_fn: Callable returning that clock's current time in nanoseconds.

        Example:
            >>> from openral_core import RobotDescription
            >>> from openral_core.schemas import TrackedObjectSet
            >>> desc = RobotDescription.from_yaml("robots/franka_panda/robot.yaml")
            >>> wall, ros = [0], [0]
            >>> agg = WorldStateAggregator(desc, clock_fn=lambda: wall[0])
            >>> agg.use_tracked_clock(lambda: ros[0])
            >>> empty = TrackedObjectSet(frame_id="panda_link0", stamp_ns=0, revision=0)
            >>> agg.update_tracked_objects(empty)
            >>> wall[0], ros[0] = 2_000_000_000, 700_000_000  # 2 s wall, 0.7 s sim
            >>> agg.snapshot().tracked_objects is not None
            True
            >>> ros[0] = 1_600_000_000
            >>> agg.snapshot().tracked_objects is None
            True
        """
        with self._lock:
            self._tracked_clock_fn = clock_fn
            # A set received on the old clock has no age on the new one: drop it.
            self._tracked_objects = None
            self._tracked_objects_rx_ns = 0

    def _live_tracked(self) -> TrackedObjectSet | None:
        """The tracker's set, or ``None`` once stale: never an old set as a live one."""
        if self._tracked_clock_fn() - self._tracked_objects_rx_ns > self._tracked_stale_ns:
            return None
        return self._tracked_objects

    def set_error(self, component: str, status: DiagStatus = "error") -> None:
        """Latch an explicit diagnostic status for a named component.

        Use to surface hardware faults or driver errors that go beyond
        mere staleness.  The forced status persists until ``clear_error``
        is called.

        Args:
            component: Diagnostic key (e.g. ``"joint_state"``, sensor name).
            status: Diagnostic level to latch; typically ``"error"`` or
                ``"warn"``.
        """
        with self._lock:
            self._forced_errors[component] = status
        log.warning("world_state.error.latched", component=component, status=status)

    def clear_error(self, component: str) -> None:
        """Remove a forced diagnostic entry for a named component.

        Args:
            component: Diagnostic key to clear.
        """
        with self._lock:
            self._forced_errors.pop(component, None)

    def fresh_joint_state(self) -> JointState | None:
        """The received joint state while its diagnostic reads ``"ok"``, else ``None``.

        ``None`` before the first reading (where ``snapshot`` substitutes zeros), once the
        reading is older than ``staleness_limit_s``, and while ``"joint_state"`` carries a
        latched status. No span or metric: for a caller polling one stream in a tight loop.
        """
        with self._lock:
            if (
                self._joint_state is None
                or "joint_state" in self._forced_errors
                or self._clock_fn() - self._joint_state_stamp_ns > self._staleness_limit_ns
            ):
                return None
            return self._joint_state

    # ── Snapshot (hot path) ───────────────────────────────────────────────────

    def snapshot(self) -> WorldState:
        """Produce a typed ``WorldState`` snapshot from current aggregated data.

        Staleness is evaluated at call time. Components older than
        ``staleness_limit_s`` appear as ``"stale"`` in
        ``WorldState.diagnostics``. Latched errors override staleness.

        Emits a ``world_state.snapshot`` OTel span recording
        ``openral.world_state.components_stale`` and
        ``openral.world_state.has_latched_error``, plus a transition-only
        ``openral.event.staleness_latched`` / ``..._error_latched`` event and a
        per-component ``openral.world_state.staleness_ms`` histogram entry.

        Returns:
            An immutable ``WorldState`` snapshot.
        """
        with (
            self._lock,
            _tracer().start_as_current_span(semconv.SPAN_WORLD_STATE_SNAPSHOT) as span,
        ):
            now_ns = self._clock_fn()
            diag: dict[str, str] = {}
            ages_ms: dict[str, float] = {}

            # Joint state
            if self._joint_state is None:
                # Create a zeroed state so Skills always get a valid object;
                # mark diagnostic as stale.
                joint_count = len(self.description.joints)
                joint_names = [j.name for j in self.description.joints]
                js = JointState(
                    name=joint_names,
                    position=[0.0] * joint_count,
                    velocity=[0.0] * joint_count,
                    effort=[],  # not measured: zeros would read as an unloaded arm
                    stamp_ns=now_ns,
                )
                diag["joint_state"] = "stale"
            else:
                js = self._joint_state
                age_ns = now_ns - self._joint_state_stamp_ns
                diag["joint_state"] = "ok" if age_ns <= self._staleness_limit_ns else "stale"
                ages_ms["joint_state"] = age_ns / 1e6

            if self._policy_state is not None:
                policy_age_ns = now_ns - self._policy_state_stamp_ns
                diag["policy_state"] = (
                    "ok" if policy_age_ns <= self._policy_state_staleness_limit_ns else "stale"
                )
                ages_ms["policy_state"] = policy_age_ns / 1e6

            # Images — topic refs from last received frames
            images: dict[str, str] = {}
            for sensor_name in self._sensor_names:
                if sensor_name in self._images:
                    topic, stamp = self._images[sensor_name]
                    age_ns = now_ns - stamp
                    diag[sensor_name] = (
                        "ok" if age_ns <= self._image_staleness_limit_ns else "stale"
                    )
                    images[sensor_name] = topic
                    ages_ms[sensor_name] = age_ns / 1e6
                else:
                    diag[sensor_name] = "stale"

            # EE poses
            ee_poses: dict[str, Pose6D] = {}
            for ee_name in self._ee_names:
                if ee_name in self._ee_poses:
                    pose, stamp = self._ee_poses[ee_name]
                    age_ns = now_ns - stamp
                    diag[ee_name] = "ok" if age_ns <= self._staleness_limit_ns else "stale"
                    ee_poses[ee_name] = pose
                    ages_ms[ee_name] = age_ns / 1e6
                else:
                    diag[ee_name] = "stale"

            # Forced errors override staleness classification
            diag.update(self._forced_errors)

            self._emit_snapshot_telemetry(span, diag, ages_ms)
            # Surface the embodiment view on the same span the dashboard
            # consumes — ee poses (named) + battery + joint stamp + the
            # per-component diagnostics list. Stale data still flows so
            # the dashboard can render a warn pill on the stale row.
            _producer.record_ee_poses(span, ee_poses)
            if self._battery_pct is not None:
                span.set_attribute("openral.world_state.battery_pct", float(self._battery_pct))
            span.set_attribute("openral.world_state.diagnostics_keys", sorted(diag.keys()))
            span.set_attribute(
                "openral.world_state.diagnostics_values",
                [diag[k] for k in sorted(diag.keys())],
            )
            span.set_attribute(semconv.HAL_JOINT_NAMES, list(js.name))
            span.set_attribute(
                semconv.HAL_JOINT_POSITIONS,
                [round(float(v), 3) for v in js.position],
            )

            # Inline pixel payloads: surface every camera that fed
            # `update_image_frame` since the last reset. The Pydantic
            # field is Optional; pass None when nothing has arrived so
            # the snapshot stays cheap when no cameras are wired.
            image_frames: dict[str, SensorFrame] | None = None
            if self._image_frames:
                image_frames = {n: f for n, (f, _) in self._image_frames.items()}

            return WorldState(
                stamp_ns=now_ns,
                joint_state=js,
                base_pose=self._base_pose,
                base_twist=self._base_twist,
                policy_state=list(self._policy_state) if self._policy_state is not None else None,
                ee_poses=ee_poses,
                images=images,
                image_frames=image_frames,
                battery_pct=self._battery_pct,
                attached_objects=[
                    self._attached_objects[object_id]
                    for object_id in sorted(self._attached_objects)
                ],
                attachment_revision=self._attachment_revision,
                attachment_stamp_ns=self._attachment_stamp_ns,
                # Published verbatim: liveness was decided in
                # `update_attached_objects`, against this stream's own clock.
                # `now_ns` is `_clock_fn` — a DIFFERENT clock — and re-checking
                # here against it is what silently killed every sim-time
                # declaration. Between attachment messages World State holds no
                # reading of the stream's clock, so it cannot expire a stored
                # declaration on its own and does not pretend to; see the
                # HZ-0097-3 note in `__init__` for what does.
                place_declaration=self._place_declaration,
                grasp_declaration=self._grasp_declaration,
                diagnostics=diag,
                detected_objects=list(self._detected_objects),
                tracked_objects=self._live_tracked(),
            )

    def _emit_snapshot_telemetry(
        self,
        span: trace.Span,
        diag: dict[str, str],
        ages_ms: dict[str, float],
    ) -> None:
        """Lift this tick's snapshot diagnostics onto the span + metric instruments.

        Called from inside ``snapshot`` under ``self._lock``. Compares
        the current stale / latched-error sets against the previous tick
        to fire ``openral.event.staleness_latched`` /
        ``openral.event.error_latched`` events only on transitions.
        """
        stale_now = {k for k, v in diag.items() if v == "stale"}
        errors_now = set(self._forced_errors)
        components_stale = len(stale_now)
        has_latched_error = bool(errors_now)

        span.set_attribute(semconv.WORLD_STATE_COMPONENTS_STALE, components_stale)
        span.set_attribute(semconv.WORLD_STATE_HAS_LATCHED_ERROR, has_latched_error)

        # Per-component staleness histogram. Ages are only known for
        # components we've seen at least one update from; never-seen
        # components contribute to ``components_stale`` but not to the
        # histogram (they have no age to record).
        staleness_hist = ral_metrics.get_world_state_staleness_ms()
        # The deadline rides along per component so camera and policy-state
        # windows render accurately without changing metric cardinality.
        for component, age_ms in ages_ms.items():
            if component in self._sensor_names:
                staleness_deadline_ms = self._image_staleness_limit_ns / 1e6
            elif component == "policy_state":
                staleness_deadline_ms = self._policy_state_staleness_limit_ns / 1e6
            else:
                staleness_deadline_ms = self._staleness_limit_ns / 1e6
            ral_metrics.record_histogram_ms(
                staleness_hist,
                age_ms,
                attributes={
                    semconv.LABEL_COMPONENT: component,
                    semconv.METRIC_THRESHOLD_MS: staleness_deadline_ms,
                },
            )

        # Every time: a gauge is exported only in an interval in which it was set.
        self._stale_gauge.set(components_stale)

        # Transition-only events: stale on this tick that wasn't stale last
        # tick, error latched this tick that wasn't latched last tick.
        for component in sorted(stale_now - self._prev_stale_components):
            if component not in ages_ms:
                # NEVER RECEIVED, which is not the same as "went stale" — and
                # this event means the latter. All three component families
                # above classify a component with no data as `"stale"` while
                # leaving it out of `ages_ms` (there is no age to report), so
                # `ages_ms` membership is exactly "has had data at least once".
                #
                # Without this guard every bringup emitted a WARN nobody can
                # act on: `world_state` subscribes before the HAL publishes its
                # first `joint_state`, so on a real SO-101 the row landed at
                # T+0.00 and the HAL activated 0.25 s later. WARNING is the one
                # band an operator cannot filter away, which makes a
                # guaranteed-every-run warning the most expensive kind of noise.
                #
                # A component that never arrives at all is still visible — it
                # holds `diag[...] = "stale"` on the world-state card and keeps
                # `openral.world_state.components_stale` above zero — it just
                # does not claim to have *latched*, because it never had a
                # fresh state to fall from.
                continue
            span.add_event(
                semconv.EVENT_STALENESS_LATCHED,
                attributes={
                    semconv.WORLD_STATE_COMPONENT: component,
                    semconv.SENSORS_AGE_MS: ages_ms[component],
                },
            )

        for component in sorted(errors_now - self._prev_latched_errors):
            span.add_event(
                semconv.EVENT_ERROR_LATCHED,
                attributes={
                    semconv.WORLD_STATE_COMPONENT: component,
                    "status": self._forced_errors[component],
                },
            )

        self._prev_stale_components = stale_now
        self._prev_latched_errors = errors_now

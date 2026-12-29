"""Single sim/real HAL construction seam.

``build_hal`` turns a ``RobotDescription`` + ``mode`` into a
``HAL``. ROS lifecycle nodes (``deploy sim``),
the runner factory (``deploy run``), and the deploy-sim CLI all route
through it, so HAL *type* lives only in the manifest's ``hal:`` block.

Routing: ``mode="sim"`` + ``sim_env_yaml`` builds
``SimAttachedHAL`` around the scene's
``SimRollout`` (bypasses ``hal.sim``); plain
``mode="sim"`` uses ``hal.sim``, or derives
``MujocoArmHAL.from_description`` when ``hal.sim`` is ``None`` and a
``sim:`` block exists; ``mode="real"`` uses ``hal.real`` with ``transport``
kwargs (``port``, ``robot_ip``, ``fci_ip``). Missing HAL →
``ROSCapabilityMismatch``; ``sim_env_yaml`` with ``mode="real"`` →
``ROSConfigError``.

Construction: a constructor accepting ``description`` receives it;
otherwise the class self-describes from its accepted ``transport`` keys.
"""

from __future__ import annotations

import difflib
import inspect
from collections.abc import Mapping
from typing import Literal, cast

import structlog
from openral_core import RobotDescription, SceneComposition, sim_scene_description
from openral_core.code_refs import import_code_ref
from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError
from pydantic import BaseModel, ConfigDict, model_validator

from openral_hal._mujoco_arm import MujocoArmHAL
from openral_hal.protocol import HAL

log = structlog.get_logger(__name__)

__all__ = [
    "HAL_NODE_PARAMETERS",
    "UrdfJointMap",
    "build_hal",
    "hal_joint_states_topic",
    "refuse_unknown_hal_defaults",
    "ros_control_hal",
    "twin_scene_composition",
    "urdf_joint_map",
    "urdf_joint_names",
]

HalMode = Literal["sim", "real"]

#: What ``--hal`` and a scene's ``hal.defaults`` may set on the HAL node itself: the parameters
#: that ``openral_hal.lifecycle`` declares, less those it hands to the driver (``port``, ...).
HAL_NODE_PARAMETERS = frozenset(
    [
        "attachment_kernel_checked",
        "attachment_kernel_link_names",
        "camera_publish_rate_hz",
        "cmd_vel_topic",
        "depth_max_range_m",
        "depth_pixel_stride",
        "depth_publish_rate_hz",
        "hal_mode",
        "hal_transport_json",
        "odom_publish_rate_hz",
        "publish_rate_hz",
        "robot_yaml",
        "scan_max_range_m",
        "scan_min_range_m",
        "scan_n_beams",
        "scan_publish_rate_hz",
        "scene_composition_json",
        "self_filter_period_target",
        "sim_env_yaml",
        "tracking_fault_tolerance_m",
        "tracking_fault_tolerance_rad",
        "tracking_fault_window_s",
        "urdf_joint_curves",
        "urdf_joint_names",
        "urdf_joint_offsets",
        "urdf_joint_scales",
        "viewer_enabled",
        "viewer_sync_rate_hz",
        "vision_attachment_camera",
        "vision_attachment_camera_info_topic",
        "vision_attachment_deadline_s",
        "vision_attachment_depth_topic",
        "vision_attachment_enabled",
        "vision_attachment_evidence_timeout_s",
        "vision_attachment_grasp_target_approach_m",
        "vision_attachment_grasp_target_enabled",
        "vision_attachment_grasp_target_freeze_s",
        "vision_attachment_grasp_target_margin_m",
        "vision_attachment_grasp_target_min_cells",
        "vision_attachment_grasp_target_min_cover",
        "vision_attachment_grasp_target_occluder_margin_m",
        "vision_attachment_grasp_target_premeasure",
        "vision_attachment_grasp_target_rate_hz",
        "vision_attachment_grasp_target_support_probe_margin_m",
        "vision_attachment_grasp_target_support_search_below_m",
        "vision_attachment_grid_max_age_s",
        "vision_attachment_jaw_tip_frames",
        "vision_attachment_mask_depth_max_skew_s",
        "vision_attachment_place_target_enabled",
        "vision_attachment_place_target_extrinsic_error_m",
        "vision_attachment_place_target_freeze_s",
        "vision_attachment_place_target_rate_hz",
        "vision_attachment_place_target_search_depth_m",
        "vision_attachment_publish_attachment_state",
        "vision_attachment_release_clear_m",
        "vision_attachment_release_timeout_s",
        "vision_attachment_self_filtered_cloud_topic",
        "vision_attachment_service",
        "vision_attachment_tcp_frame",
        "vision_attachment_tf_frames",
        "vision_attachment_trigger_max_gap_s",
    ]
)


def twin_scene_composition(
    description: RobotDescription, scene_composition: SceneComposition | None
) -> SceneComposition | None:
    """The MJCF composition a bare MuJoCo twin of ``description`` is built from, or ``None``.

    The one rule, used by ``deploy sim`` (what it forwards to the HAL node) and by the
    HAL node (what it composes into the twin's ``mjcf_path``): the scene's own
    ``composition`` wins — the scene owns its arena — else the robot manifest's
    ``scene_defaults.composition``; ``None`` builds the bare robot MJCF. A composed
    scene runs on the twin (``MujocoArmHAL``), never scene-attached: whether a deploy
    scene is a bare twin at all is ``openral_cli.deploy_sim._scene_builds_bare_twin``.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/ur5e/robot.yaml")
        >>> twin_scene_composition(d, None) is None
        True
    """
    if scene_composition is not None:
        return scene_composition
    defaults = description.scene_defaults
    return defaults.composition if defaults is not None else None


def build_hal(
    description: RobotDescription,
    *,
    mode: HalMode,
    transport: dict[str, object] | None = None,
    sim_env_yaml: str | None = None,
) -> HAL:
    """Construct the simulation or real-hardware HAL for ``description``.

    Args:
        description: The robot manifest (typically loaded via
            ``RobotDescription.from_yaml``).
        mode: ``"sim"`` for the simulation HAL (``deploy sim`` / ``sim run``
            harness), ``"real"`` for the real-hardware HAL (``deploy run``).
        transport: Constructor kwargs for the real HAL (serial ``port``,
            ``robot_ip``, ``fci_ip``, …). Keys the target constructor does not
            accept are dropped. Ignored by the derived sim path. Merged
            **over** the manifest's ``hal.parameters.defaults``, so
            an explicit ``deploy run`` transport override wins.
        sim_env_yaml: Path to a SimScene YAML. When
            provided with ``mode="sim"``, returns a
            ``SimAttachedHAL`` wrapping the
            scene's ``SimRollout``; bypasses the
            bare-twin / ``hal.sim`` class. Mutually exclusive with
            ``mode="real"`` — raises ``ROSConfigError``
            if both are supplied.

    Returns:
        An un-connected HAL instance.

    Raises:
        ROSCapabilityMismatch: The robot has no HAL for ``mode`` (sim-only
            robot asked for ``"real"``, or real-only robot asked for
            ``"sim"`` with no ``sim:`` block to derive from), or its real HAL
            declares itself unsupported (``refuse_unsupported_real_hal``).
        ROSConfigError: ``hal.parameters.defaults`` holds a key that no HAL of the robot
            takes (``refuse_unknown_hal_defaults``), ``mode`` is invalid, ``sim_env_yaml`` is
            supplied
            with ``mode="real"``, or a declared entrypoint is malformed /
            unresolvable.

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/so100_follower/robot.yaml")  # doctest: +SKIP
        >>> hal = build_hal(desc, mode="sim")  # doctest: +SKIP
    """
    # The manifest's hal.parameters.defaults supply the HAL's
    # construction kwargs (serial port, robot_ip, …) so a parameterised robot
    # needs no bespoke lifecycle subclass. Explicit ``transport`` overrides
    # them; _construct() then drops any key the constructor does not accept (the
    # manifest serves both modes, so it may hold a setting of the other one).
    refuse_unknown_hal_defaults(description, mode="real" if mode == "real" else "sim")
    # The joint-state window is a typed safety field, not a free-form default
    # (the schema refuses both); it reaches every HAL that takes
    # `staleness_limit_s`, sim-derived included, as before.
    staleness = description.safety.joint_state_staleness_limit_s
    resolved = {
        **description.hal.parameters.defaults,
        **({} if staleness is None else {"staleness_limit_s": staleness}),
        **(transport or {}),
    }
    if sim_env_yaml is not None and mode != "sim":
        raise ROSConfigError(
            "build_hal: sim_env_yaml is only valid with mode='sim' "
            f"(got mode={mode!r}); a real-hardware HAL never attaches a sim scene."
        )
    if mode == "sim":
        if sim_env_yaml is not None:
            # Deploy sim attaches the scene's SimRollout behind a
            # SimAttachedHAL (the scene owns physics + pixels). Bypasses the
            # bare twin / hal.sim class. openral_sim imported lazily so
            # openral_hal stays import-safe without the sim group.
            from openral_hal.sim_attached import SimAttachedHAL
            from openral_hal.sim_bringup import build_sim_env_from_yaml, sim_scene_backend_options

            env, seed = build_sim_env_from_yaml(sim_env_yaml, robot_id_fallback=description.name)
            # The robot as the scene runs it: its control rate (the time base
            # SimAttachedHAL.connect checks, the proprio rate) and its simulated sensors.
            scene_description = sim_scene_description(
                description, sim_scene_backend_options(sim_env_yaml)
            )
            return SimAttachedHAL(env, scene_description, env_reset_seed=seed)
        entry = description.hal.sim
        if entry is None:
            if description.sim is None:
                raise ROSCapabilityMismatch(
                    f"robot {description.name!r} has no simulation HAL: hal.sim is "
                    "null and there is no `sim:` block to derive MujocoArmHAL from. "
                    "It needs a simulation scene, or real hardware if its real HAL is supported."
                )
            # Same transport as the class-based HALs, under one renamed key:
            # `deploy sim` composes a scene MJCF via
            # openral_hal.lifecycle._compose_scene_mjcf as `mjcf_path`, but
            # from_description spells it `mjcf_path_override`. Must be
            # renamed, not dropped — so100/so101 (`hal.sim: null`) need the
            # composed scene.
            derived = dict(resolved)
            if "mjcf_path" in derived:
                derived["mjcf_path_override"] = derived.pop("mjcf_path")
            return _construct(MujocoArmHAL.from_description, description, derived)
        return _construct(_import_object(entry, setting="hal.sim"), description, resolved)
    if mode == "real":
        refuse_unsupported_real_hal(description, resolved)
        entry = description.hal.real
        if entry is None:
            raise ROSCapabilityMismatch(
                f"robot {description.name!r} has no real-hardware HAL (hal.real is "
                "null); it is simulation-only — use `deploy sim` / `sim run`."
            )
        return _construct(_import_object(entry, setting="hal.real"), description, resolved)
    raise ROSConfigError(f"build_hal: unknown mode {mode!r}; expected 'sim' or 'real'.")


def hal_joint_states_topic(
    description: RobotDescription,
    *,
    mode: HalMode,
    hal_node_name: str,
    override: str | None = None,
) -> str | None:
    """The ``JointState`` topic the deploy runtime's Python nodes should read.

    A real ros2_control arm's global ``/joint_states`` is the
    ``joint_state_broadcaster``'s full-rate stream (0.5-1 kHz); every message
    wakes the runtime's Python executor and starves an in-process VLA of the
    GIL. Every HAL lifecycle node already republishes its state rate-limited on
    ``~/joint_states`` (at ``action_spec.control_freq_hz``), so a real HAL that
    ``HALLifecycleNodeBase`` wires to a ``RosControlTransport`` points the
    runtime there. Every other HAL (serial SO-100, interbotix ALOHA, any sim
    HAL) publishes ``/joint_states`` itself at its own rate and is left alone.

    Membership mirrors ``_attach_ros_control_transport``: ``mode == "real"``
    and the manifest's ``hal.real`` class exposes every
    ``RosControlDrivable`` member, checked on the class without constructing
    it (construction may open a bus).

    Args:
        description: The robot manifest.
        mode: ``"sim"`` or ``"real"``, as passed to ``build_hal``.
        hal_node_name: The HAL lifecycle node's name (``openral_hal_<robot_id>``).
        override: ``DeployRuntime.joint_states_topic``; wins when set.

    Returns:
        The topic, or ``None`` for the default ``/joint_states``.

    Raises:
        ROSConfigError: ``hal.real`` is a malformed or unimportable entrypoint.

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/ur5e/robot.yaml")  # doctest: +SKIP
        >>> node = "openral_hal_ur5e"
        >>> hal_joint_states_topic(desc, mode="real", hal_node_name=node)  # doctest: +SKIP
        '/openral_hal_ur5e/joint_states'
    """
    if override:
        return override
    return f"/{hal_node_name}/joint_states" if ros_control_hal(description, mode=mode) else None


def _part_entries(settings: Mapping[str, object]) -> list[str]:
    """The drivers of a composed robot's parts, from its driver settings; else empty."""
    parts = settings.get("parts")
    return [
        str(p["entry"])
        for p in (parts if isinstance(parts, list) else [])
        if isinstance(p, dict) and "entry" in p
    ]


def refuse_unsupported_real_hal(
    description: RobotDescription, settings: Mapping[str, object] | None = None
) -> None:
    """Refuse the real HAL of a robot whose real HAL is written but not supported.

    Reads ``HALBase.real_unsupported`` on the ``hal.real`` class, and on the class of each part
    in ``settings``, without constructing it. So each one must load here. A
    subclass inherits the refusal: one you validated on your own arm is accepted once it sets
    ``real_unsupported = None`` and the manifest's ``hal.real`` names it.

    Args:
        description: The robot manifest.
        settings: The driver settings in force: a scene or ``--hal`` may replace the manifest's
            ``parts``. Without them no part is read.

    Raises:
        ROSCapabilityMismatch: One of these classes declares itself unsupported.
        ROSConfigError: ``hal.real`` or a part is a malformed or unimportable entrypoint.

    Example:
        >>> from openral_core import RobotDescription
        >>> refuse_unsupported_real_hal(RobotDescription.from_yaml("robots/ur5e/robot.yaml"))
    """
    if description.hal.real is None:
        return
    classes = [_import_object(description.hal.real, setting="hal.real")]
    classes += [_import_object(e, setting="hal part") for e in _part_entries(settings or {})]
    for cls in classes:
        reason = getattr(cls, "real_unsupported", None)
        if reason:
            raise ROSCapabilityMismatch(
                f"robot {description.name!r} is supported in simulation only: {reason}. Run it "
                "with `openral deploy sim`, or `openral sim run` if it has only benchmark scenes."
            )


def _settings_of(ctor: object) -> tuple[set[str], bool]:
    """The settings a HAL constructor names, and whether it also takes any other (``**kwargs``)."""
    if not callable(ctor):
        return set(), True
    try:
        params = inspect.signature(ctor).parameters.values()
    except (TypeError, ValueError):  # it has none to read; `_construct` calls it all the same
        return set(), True
    named = {p.name for p in params if p.kind is not inspect.Parameter.VAR_KEYWORD}
    # Not values a file can hold: the manifest itself and the transport's callables.
    settings = {n for n in named - {"description"} if not n.endswith("_fn")}
    return settings, any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def refuse_unknown_hal_defaults(
    description: RobotDescription,
    overrides: Mapping[str, object] | None = None,
    *,
    mode: HalMode,
) -> None:
    """Refuse a driver setting that none of the robot's HALs takes.

    ``build_hal`` drops a key the constructor does not take, so a misspelled one would leave
    the driver's default in force without a word. The settings serve both modes: one of
    the simulation HAL is fine on a real robot, and the other way round. A composed robot's
    settings are those of its parts. Reads constructor signatures; constructs nothing. A robot
    with a HAL that takes ``**kwargs`` of its own is not checked.

    A HAL that cannot be imported here may be the one that takes a key no other does. A real
    run is then refused. A simulation goes on and logs it (``hal.settings_not_checked``).

    Args:
        description: The robot manifest, for its ``hal.parameters.defaults``.
        overrides: What the scene's ``hal.defaults`` and ``--hal`` set on top. They may also
            name a parameter of the HAL node.
        mode: ``"real"`` for whatever leads to a real run.

    Raises:
        ROSConfigError: Names every such key, with the closest real one or the settings. In
            ``"real"`` mode also: a part of a composed robot in its manifest does not load.

    Example:
        >>> from openral_core import RobotDescription
        >>> ur5e = RobotDescription.from_yaml("robots/ur5e/robot.yaml")
        >>> refuse_unknown_hal_defaults(ur5e, {"viewer_enabled": False}, mode="real")
    """
    defaults, hal = description.hal.parameters.defaults, description.hal
    given = overrides or {}
    known: set[str] = set()
    if hal.sim is None and description.sim is not None:
        known |= _settings_of(MujocoArmHAL.from_description)[0] | {"mjcf_path"}
    entries = [entry for entry in (hal.real, hal.sim) if entry is not None]
    if not (defaults or given) or not (known or entries):
        return
    own_parts = _part_entries(defaults)
    unread = []
    open_ended = False
    for entry in dict.fromkeys(entries + own_parts + _part_entries(given)):
        try:
            settings, takes_any = _settings_of(_import_object(entry))
        except ROSConfigError as exc:
            if mode == "real" and entry in own_parts:  # the launch reads it, replaced or not
                raise ROSConfigError(
                    f"robot {description.name!r}: a part in hal.parameters.defaults.parts does "
                    f"not load: {exc}"
                ) from exc
            unread.append(str(exc))
            continue
        # ComposedHAL hands the rest to its parts.
        open_ended |= takes_any and "parts" not in settings
        known |= settings
    wrong = {
        "hal.parameters.defaults": sorted(set(defaults) - known),
        "the scene's hal.defaults or --hal": sorted(
            set(given) - set(defaults) - known - HAL_NODE_PARAMETERS
        ),
    }
    if open_ended or not any(wrong.values()):
        return
    if unread and mode != "real":
        log.warning(
            "hal.settings_not_checked",
            robot=description.name,
            settings=sorted(key for keys in wrong.values() for key in keys),
            reason=unread,
        )
        return
    found = []
    also = ""
    for place, keys in wrong.items():
        names = known
        if place != "hal.parameters.defaults" and keys:
            names = known | HAL_NODE_PARAMETERS
            also = ", and for a scene or --hal those of the HAL node, such as viewer_enabled"
        named = []
        for key in keys:
            near = difflib.get_close_matches(key, sorted(names), n=1)
            named.append(f"`{key}`" + (f" (did you mean `{near[0]}`?)" if near else ""))
        if named:
            found.append(f"{place} holds {', '.join(named)}")
    if unread:
        raise ROSConfigError(
            f"robot {description.name!r}: {' and '.join(found)}, which no driver that loads here "
            f"takes. It may belong to one that does not load: {'; '.join(unread)}. A real run "
            "does not start with a setting that nobody could check: correct the key or delete "
            "it, or make that driver load."
        )
    raise ROSConfigError(
        f"robot {description.name!r}: {' and '.join(found)}, which "
        "its driver does not take, so it would do nothing. "
        f"The settings are {sorted(known)}{also}. "
        "Correct the key or delete it."
    )


def hal_needs_whole_joint_rows(description: RobotDescription, *, mode: HalMode) -> bool:
    """Whether the runner must complete a partial joint row before it is published.

    True for a real HAL that declares ``HALBase.needs_whole_joint_rows``, read on the class
    without constructing it, and for a composed one when any of its parts does. Sim HALs hold
    an unnamed joint themselves.

    Raises:
        ROSConfigError: ``hal.real`` is a malformed or unimportable entrypoint.

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> hal_needs_whole_joint_rows(desc, mode="real")
        True
        >>> hal_needs_whole_joint_rows(desc, mode="sim")
        False
    """
    if mode != "real" or description.hal.real is None:
        return False
    entries = [description.hal.real, *_part_entries(description.hal.parameters.defaults)]
    return any(getattr(_import_object(e), "needs_whole_joint_rows", False) for e in entries)


def ros_control_hal(description: RobotDescription, *, mode: HalMode) -> bool:
    """Whether the HAL node wires ``description``'s HAL to a ``RosControlTransport``.

    Mirrors ``_attach_ros_control_transport``: ``mode == "real"`` and the manifest's
    ``hal.real`` class exposes every ``RosControlDrivable`` member, checked on the class
    without constructing it (construction may open a bus). Such a robot's vendor
    ``joint_state_broadcaster`` publishes URDF-named joint states; every other HAL
    (serial SO-101, interbotix ALOHA, any sim HAL) publishes the manifest's.

    Raises:
        ROSConfigError: ``hal.real`` is a malformed or unimportable entrypoint.

    Example:
        >>> from openral_core import RobotDescription
        >>> so101 = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> ros_control_hal(so101, mode="real"), ros_control_hal(so101, mode="sim")
        (False, False)
    """
    if mode != "real" or description.hal.real is None:
        return False
    from openral_hal.ros_control_transport import RosControlDrivable

    cls = _import_object(description.hal.real, setting="hal.real")
    members: frozenset[str] = RosControlDrivable.__protocol_attrs__  # type: ignore[attr-defined]  # reason: typing's 3.12 protocol member set, no public accessor before 3.13
    return all(hasattr(cls, m) for m in members)


def vendor_publishes_urdf_joint_states(description: RobotDescription, *, mode: HalMode) -> bool:
    """Whether a vendor ``joint_state_broadcaster`` publishes EVERY URDF joint's state.

    True for a ``ros_control_hal`` robot whose ros2_control HAL owns all of its joints.
    A HAL class that sets ``urdf_joint_states_from_hal = True`` (``ComposedHAL``: an
    arm on ros2_control beside a base and lift that are not) is not covered by the
    broadcaster, so the HAL publishes the URDF-named state itself, or the joints
    outside the broadcaster never reach ``robot_state_publisher``.

    Example:
        >>> from openral_core import RobotDescription
        >>> amr = RobotDescription.from_yaml("robots/openamrobot_v2/robot.yaml")
        >>> vendor_publishes_urdf_joint_states(amr, mode="real")
        False
    """
    if not ros_control_hal(description, mode=mode):
        return False
    assert description.hal.real is not None
    return not getattr(_import_object(description.hal.real), "urdf_joint_states_from_hal", False)


class UrdfJointMap(BaseModel):
    """What ``robot_state_publisher`` is sent per manifest joint: name and URDF-unit value.

    Parallel to ``RobotDescription.joints``: the URDF joint ``names[i]`` (``""`` = none)
    is sent ``scales[i] * u_i + offsets[i]``, ``u_i`` manifest joint ``i``'s position
    through its calibration curve ``curves[i]`` (``JointSpec.urdf_curve``; ``None`` or an
    empty ``curves`` = the position itself) — the manifest's own kinematic map for a
    gripper whose channel is not its URDF finger, so ``/tf`` poses the jaw where the
    kernel's collision model does (``urdf_joint_map``).

    Example:
        >>> UrdfJointMap(names=("a", "jaw"), scales=(1.0, 1.74533), offsets=(0.0, 0.0)).names
        ('a', 'jaw')
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    names: tuple[str, ...]
    scales: tuple[float, ...]
    offsets: tuple[float, ...]
    curves: tuple[tuple[tuple[float, float], ...] | None, ...] = ()

    @model_validator(mode="after")
    def _parallel(self) -> UrdfJointMap:
        if not len(self.names) == len(self.scales) == len(self.offsets) or (
            self.curves and len(self.curves) != len(self.names)
        ):
            raise ValueError(
                f"names / scales / offsets / curves have {len(self.names)} / "
                f"{len(self.scales)} / {len(self.offsets)} / {len(self.curves)} entries; they "
                "are parallel to the manifest joints (curves may be empty)"
            )
        return self

    def curves_param(self) -> list[float]:
        """``curves`` as the HAL's flat ``urdf_joint_curves`` parameter.

        Per joint ``[n, x0, u0, …, x(n-1), u(n-1)]``, ``n = 0`` for no curve; ``[]`` when no
        joint has one (``openral_hal.lifecycle.urdf_joint_curves`` reads it back).

        Example:
            >>> UrdfJointMap(
            ...     names=("a", "jaw"),
            ...     scales=(1.0, 1.0),
            ...     offsets=(0.0, 0.0),
            ...     curves=(None, ((0.0, 0.8), (1.0, 0.0))),
            ... ).curves_param()
            [0.0, 2.0, 0.0, 0.8, 1.0, 0.0]
        """
        if not any(self.curves):
            return []
        out: list[float] = []
        for curve in self.curves:
            out.append(float(len(curve or ())))
            out.extend(float(v) for point in curve or () for v in point)
        return out


def urdf_joint_map(description: RobotDescription, urdf_xml: str) -> UrdfJointMap | None:
    """The URDF joint and URDF-unit value each manifest joint's state drives, or ``None``.

    Names as ``urdf_joint_names``. Units: a gripper channel is a fraction (``[0, 1]``),
    not the URDF jaw's radians, and ``robot_state_publisher`` reads whatever it is sent
    as the URDF joint's own unit — the SO-101 jaw was posed at ``f`` rad instead of
    ``1.74533 f`` (21.5 deg off in the LeIsaac PickOrange deploy trial g19), the DROID
    Robotiq's ``finger_joint`` at ``f`` instead of ``pi/4 (1 - f)``. So when a
    ``mimic_joints`` row driven by manifest joint ``J`` poses the very link a URDF joint
    ``U`` moves (``U``'s ``<child>``), and ``U`` is not itself a URDF ``<mimic>`` (whose
    value ``robot_state_publisher`` derives from its leader), ``J``'s state is sent to
    ``U`` as ``multiplier * u + offset`` — the manifest's map, the one the safety kernel
    and the self-filter pose that link with. ``u`` is ``J``'s state through its
    ``JointSpec.urdf_curve`` when it has one (``curves``; issue #533), else the state
    itself. ``None`` when every joint maps to itself with unit scale and no curve
    (``robot_state_publisher`` can read ``/joint_states`` as is).

    Raises:
        ROSConfigError: ``urdf_xml`` is not parseable XML.

    Example:
        >>> from openral_core import RobotDescription
        >>> d = RobotDescription.from_yaml("robots/so101_follower/robot.yaml")
        >>> urdf = open("robots/so101_follower/so101_follower.urdf").read()
        >>> m = urdf_joint_map(d, urdf)
        >>> i = [j.name for j in d.joints].index("gripper")
        >>> m.names[i], round(m.scales[i], 5), m.offsets[i]
        ('gripper', 1.74533, 0.0)
    """
    import xml.etree.ElementTree as ET  # reason: stdlib, only on this launch-time path

    try:
        root = ET.fromstring(urdf_xml)  # the manifest's own URDF, not untrusted input
    except ET.ParseError as exc:
        raise ROSConfigError(f"urdf_joint_map: the URDF does not parse: {exc}") from exc
    # URDF joints robot_state_publisher takes a value for: moving, not a URDF <mimic>.
    driven_by_child: dict[str, str] = {}
    for joint in root.iter("joint"):
        child = joint.find("child")
        if joint.get("type") == "fixed" or child is None or joint.find("mimic") is not None:
            continue
        driven_by_child[str(child.get("link"))] = str(joint.get("name"))
    names = list(urdf_joint_names(description, urdf_xml) or [j.name for j in description.joints])
    scales = [1.0] * len(names)
    offsets = [0.0] * len(names)
    index = {j.name: i for i, j in enumerate(description.joints)}
    for mimic in description.mimic_joints:
        urdf_joint = driven_by_child.get(mimic.child_link)
        leader = index.get(mimic.mimics)
        if urdf_joint is None or leader is None:
            continue
        names[leader] = urdf_joint
        scales[leader] = float(mimic.multiplier)
        offsets[leader] = float(mimic.offset)
    curves = tuple(j.urdf_curve for j in description.joints)
    if (
        names == [j.name for j in description.joints]
        and all(s == 1.0 and o == 0.0 for s, o in zip(scales, offsets, strict=True))
        and not any(curves)
    ):
        return None
    return UrdfJointMap(
        names=tuple(names),
        scales=tuple(scales),
        offsets=tuple(offsets),
        curves=curves if any(curves) else (),
    )


def urdf_joint_names(description: RobotDescription, urdf_xml: str) -> list[str]:
    """The URDF joint each manifest joint's state drives, or ``[]`` when the names agree.

    A sim HAL publishes ``JointState`` under the manifest's logical joint names
    (``left_joint1``) — what the kernel, the runner and every Skill read. The
    manifest's URDF may name the same joints differently (the OpenArm's vendored
    URDF says ``openarm_left_joint1``, which ``JointSpec.sim_joint_name`` carries),
    and ``robot_state_publisher`` only moves links whose URDF joint names it is
    sent: under the logical names every moving link is missing from ``/tf``, so
    nothing that looks a link up through tf2 (the vision attachment leg's TCP and
    attach link, the octomap bridge's payload clearing) can work. On real hardware
    the vendor's ``joint_state_broadcaster`` already publishes the URDF names.

    Each joint maps to its own ``name`` when the URDF declares it, else to its
    ``sim_joint_name`` when the URDF declares that, else to ``""`` (no URDF joint;
    left out of the renamed stream).

    Args:
        description: The robot manifest.
        urdf_xml: The URDF ``robot_state_publisher`` is given.

    Returns:
        URDF names parallel to ``description.joints``, or ``[]`` when every joint is
        already named as in the URDF (no renamed stream is needed).

    Raises:
        ROSConfigError: ``urdf_xml`` is not parseable XML.

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/openarm/robot.yaml")  # doctest: +SKIP
        >>> urdf = open("robots/openarm/openarm.urdf").read()  # doctest: +SKIP
        >>> urdf_joint_names(desc, urdf)[:2]  # doctest: +SKIP
        ['openarm_left_joint1', 'openarm_left_joint2']
    """
    import xml.etree.ElementTree as ET  # reason: stdlib, only on this launch-time path

    try:
        root = ET.fromstring(urdf_xml)  # the manifest's own URDF, not untrusted input
    except ET.ParseError as exc:
        raise ROSConfigError(f"urdf_joint_names: the URDF does not parse: {exc}") from exc
    declared = {j.get("name") for j in root.iter("joint")}
    names = []
    for joint in description.joints:
        if joint.name in declared:
            names.append(joint.name)
        elif joint.sim_joint_name and joint.sim_joint_name in declared:
            names.append(joint.sim_joint_name)
        else:
            names.append("")
    if names == [joint.name for joint in description.joints]:
        return []
    return names


def _construct(obj: object, description: RobotDescription, transport: dict[str, object]) -> HAL:
    """Instantiate ``obj``, threading ``description`` and/or ``transport``.

    Passes ``description`` only when the constructor names that parameter;
    filters ``transport`` to the constructor's accepted kwargs unless it
    declares ``**kwargs``.
    """
    if not callable(obj):
        raise ROSConfigError(f"HAL entrypoint resolved to a non-callable {obj!r}.")
    try:
        params = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return cast(HAL, obj(**transport))
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = dict(transport) if has_var_kw else {k: v for k, v in transport.items() if k in params}
    if "description" in params and "description" not in kwargs:
        kwargs["description"] = description
    return cast(HAL, obj(**kwargs))


def _import_object(path: str, *, setting: str = "hal entrypoint") -> object:
    """Resolve a ``"module.path:Attribute"`` HAL entrypoint via ``import_code_ref``.

    Only ``openral_*`` modules are admitted (``OPENRAL_ALLOW_EXTERNAL_PLUGINS=1`` widens
    it), re-checked here although the manifest schema already checked it.

    Raises:
        ROSConfigError: The string is malformed or refused, the module is not
            importable, or the attribute is absent.
    """
    return import_code_ref(path, setting=setting)

"""Hypothesis fuzz tests for all openral_core Pydantic models.

Property tested: round-trip serialization guarantee.
  For any valid model instance:
    model → model_dump_json() → model_validate_json() == model
  And the serialized JSON must validate against the model's own JSON Schema.

Run with:
    uv run pytest tests/unit/test_schemas_fuzz.py -v
"""

from __future__ import annotations

import json
import math
from typing import get_args

import jsonschema
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from openral_core.schemas import (
    _MODERN_PROCESSOR_FAMILIES,
    _REGISTRY_ID_PATTERN,
    Action,
    ActuatorRequirement,
    ApproachViewpoint,
    AttachedCollisionObject,
    AttachedCollisionPrimitive,
    AttachmentEvidenceKind,
    BoxShape,
    CameraSimPlacement,
    CapsuleShape,
    ClockAuthority,
    ClockEpoch,
    CollisionEvidence,
    ComputeSpec,
    ControlMode,
    ControlModeSemantics,
    DeployRuntime,
    DetectedObject,
    DeviceInfo,
    EmbodimentKind,
    EndEffectorSpec,
    ExecuteRskillTool,
    ForceObserverSpec,
    FrameEncoding,
    GraspDeclaration,
    GraspOutcomeEvidence,
    GraspTargetRef,
    GripperClosureCalibration,
    GripperConvention,
    HalConfig,
    HalEntrypoints,
    Hand,
    IntrinsicsPinhole,
    JointFriction,
    JointSpec,
    JointState,
    JointType,
    LinkCollisionGeometry,
    LinkInertial,
    MimicJoint,
    NavGoal,
    ObjectQuery,
    ObjectQueryEvidence,
    ObjectRole,
    OccupancyGridRef,
    OvbDetectorConfig,
    PhysicsBackend,
    PlaceDeclaration,
    PlaceRegion,
    PlaceTargetRef,
    PlaceZone,
    Pose6D,
    QuantizationBackend,
    QuantizationConfig,
    QuantizationDtype,
    ReasonerModel,
    RecallObjectMatch,
    RecallObjectQuery,
    RecallObjectResult,
    RecallObjectTool,
    ResolvePlaceQuery,
    ResolvePlaceResult,
    ResolvePlaceTool,
    RobotCapabilities,
    RobotDescription,
    RobotUnit,
    RosIntegration,
    RSkillAction,
    RSkillEvalBenchmark,
    RSkillEvalResult,
    RSkillEvalSource,
    RSkillLatencyBudget,
    RSkillLicensePosture,
    RSkillManifest,
    RSkillProcessors,
    RSkillRuntime,
    RunResult,
    SafetyEnvelope,
    SceneGraph,
    SceneSpec,
    SegmenterContract,
    SegmenterEngine,
    SensorBundle,
    SensorDeployBinding,
    SensorFrame,
    SensorModality,
    SensorOverlay,
    SensorReaderBackend,
    SensorReaderConfig,
    SensorSpec,
    SimEnvironment,
    SimGripperDescription,
    SpatialEdge,
    SpatialNode,
    SpatialNodeKind,
    SpatialRelationKind,
    SphereShape,
    SuccessCondition,
    TaskOutcome,
    TaskSpec,
    TaskVerdict,
    TickResult,
    VisionAttachmentRuntime,
    VLASpec,
    WaitTool,
    WorldState,
)
from pydantic import ValidationError

# ─── Shared primitive strategies ──────────────────────────────────────────────

_name = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-/"),
    min_size=1,
    max_size=64,
)
_topic = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_/"),
    min_size=1,
    max_size=128,
)
_safe_float = st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6)
_pos_float = st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1e4)
_ns = st.integers(min_value=0, max_value=10**18)
_prob = st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=1.0)

# ─── Model strategies ─────────────────────────────────────────────────────────

_intrinsics_st = st.builds(
    IntrinsicsPinhole,
    width=st.integers(min_value=1, max_value=4096),
    height=st.integers(min_value=1, max_value=4096),
    fx=_pos_float,
    fy=_pos_float,
    cx=_pos_float,
    cy=_pos_float,
)

_xyz = st.tuples(_safe_float, _safe_float, _safe_float)
_camera_sim_placement_st = st.builds(
    CameraSimPlacement,
    parent_body=st.none() | _name,
    pos=_xyz,
    target=_xyz,
    fovy_deg=st.none()
    | st.floats(allow_nan=False, allow_infinity=False, min_value=1.0, max_value=179.0),
)

_sensor_spec_st = st.builds(
    SensorSpec,
    name=_name,
    modality=st.sampled_from(list(SensorModality)),
    frame_id=_name,
    rate_hz=_pos_float,
    ros2_topic=_topic,
    ros2_msg_type=_name,
    catalog_id=st.none()
    | st.sampled_from(["generic/usb_uvc_rgb", "intel/realsense_d435i", "luxonis/oak_d_pro"]),
    sim_placement=st.none() | _camera_sim_placement_st,
)

_sensor_overlay_st = st.builds(
    SensorOverlay,
    name=_name,
    deploy_binding=st.none()
    | st.builds(
        SensorDeployBinding,
        backend=st.sampled_from(list(SensorReaderBackend)),
        backend_params=st.dictionaries(_name, _name | st.integers(), max_size=3),
        max_age_ms=st.integers(min_value=1, max_value=10_000),
    ),
    ros2_topic=st.none() | _topic,
    static_transform_xyz_rpy=st.none() | st.tuples(*[_safe_float] * 6),
    intrinsics=st.none() | _intrinsics_st,
)

_sensor_bundle_st = st.builds(
    SensorBundle,
    bundle_name=_name,
    sensors=st.lists(_sensor_spec_st, min_size=1, max_size=3),
)

_closure_calibration_st = st.builds(
    GripperClosureCalibration,
    closed_position=st.floats(min_value=-1.0, max_value=1.0),
    closed_rest_offset=st.floats(min_value=0.0, max_value=0.1),
    stall_gap=st.floats(min_value=1e-4, max_value=0.5),
    settle_tolerance=st.floats(min_value=1e-5, max_value=0.05),
    close_band=st.none() | st.floats(min_value=1e-4, max_value=1.0),
)

_joint_spec_st = st.builds(
    JointSpec,
    name=_name,
    joint_type=st.sampled_from(list(JointType)),
    parent_link=_name,
    child_link=_name,
    closure_calibration=st.none() | _closure_calibration_st,
    fixed_jaw_link=st.none(),
)


@st.composite
def _urdf_curve_st(draw: st.DrawFn) -> tuple[tuple[float, float], ...]:
    """A valid ``JointSpec.urdf_curve``: values strictly increasing, URDF values monotonic."""
    n = draw(st.integers(min_value=2, max_value=5))
    steps = st.floats(min_value=1e-3, max_value=0.5)
    x0 = draw(st.floats(min_value=-1.0, max_value=1.0))
    u0 = draw(st.floats(min_value=-1.0, max_value=1.0))
    sign = draw(st.sampled_from([1.0, -1.0]))
    xs, us = [x0], [u0]
    for _ in range(n - 1):
        xs.append(xs[-1] + draw(steps))
        us.append(us[-1] + sign * draw(steps))
    return tuple(zip(xs, us, strict=True))


_curved_gripper_st = st.builds(
    JointSpec,
    name=_name,
    joint_type=st.sampled_from([JointType.REVOLUTE, JointType.PRISMATIC]),
    parent_link=_name,
    child_link=_name,
    role=st.just("gripper"),
    urdf_curve=_urdf_curve_st(),
)

_end_effector_st = st.builds(
    EndEffectorSpec,
    name=_name,
    kind=st.sampled_from(["parallel_gripper", "suction", "dexterous_hand", "tool", "none"]),
    hand=st.sampled_from(list(Hand)),
    n_dof=st.integers(min_value=1, max_value=16),
)

_capabilities_st = st.builds(
    RobotCapabilities,
    can_lift_kg=_pos_float,
    embodiment_tags=st.lists(_name, max_size=5),
    supported_control_modes=st.lists(st.sampled_from(list(ControlMode)), max_size=4),
)

_compute_spec_st = st.builds(
    ComputeSpec,
    compute_tops=_pos_float,
    system_memory_gb=_pos_float,
    gpu_vram_gb=_pos_float,
)

_reasoner_model_st = st.builds(
    ReasonerModel,
    id=_name,
    display_name=_name,
    dialect=st.sampled_from(["anthropic", "openai"]),
    hosting=st.sampled_from(["cloud", "managed_local", "byo_local"]),
    served_model_id=_name,
    default_endpoint=st.none() | st.sampled_from(["managed", "http://127.0.0.1:8000/v1"]),
    auth_required=st.booleans(),
    tool_choice=st.sampled_from(["required", "auto"]),
    max_tokens_default=st.none() | st.integers(min_value=1, max_value=131072),
    max_skill_tools=st.none() | st.integers(min_value=1, max_value=64),
    min_gpu_vram_gb=st.none()
    | st.floats(allow_nan=False, allow_infinity=False, min_value=0.1, max_value=1024.0),
    required_dtype=st.none() | st.sampled_from(list(QuantizationDtype)),
    weights_license=st.none() | _name,
)

_safety_st = st.builds(
    SafetyEnvelope,
    max_ee_speed_m_s=_pos_float,
    max_ee_accel_m_s2=_pos_float,
    max_joint_speed_factor=st.floats(
        allow_nan=False, allow_infinity=False, min_value=0.01, max_value=1.0
    ),
    max_force_n=_pos_float,
    max_torque_nm=_pos_float,
    contact_force_threshold_n=_pos_float,
    cycle_time_violation_threshold_ms=_pos_float,
)

# `check_code_ref` admits only "module.path:attribute" in an openral_* package.
_code_ref = st.from_regex(
    r"openral_[a-z]{1,8}(\.[a-z_]{1,8}){0,2}:[A-Za-z_][A-Za-z0-9_]{0,10}", fullmatch=True
)

_hal_entrypoints_st = st.builds(
    HalEntrypoints,
    sim=st.none() | _code_ref,
    real=st.none() | _code_ref,
)

_robot_description_st = st.builds(
    RobotDescription,
    name=_name,
    embodiment_kind=st.sampled_from(list(EmbodimentKind)),
    joints=st.lists(_joint_spec_st, min_size=1, max_size=6),
    end_effectors=st.lists(_end_effector_st, max_size=2),
    sensors=st.lists(_sensor_spec_st, max_size=3),
    capabilities=_capabilities_st,
    safety=_safety_st,
    sdk_kind=st.sampled_from(["open", "closed_with_api", "closed"]),
    # Sim-only: a manifest with `hal.real` must also declare its control rate,
    # every kernel-read safety field and joint velocity limits (the real-hardware
    # contract), which tests/unit/test_robot_description_real_contract.py pins.
    hal=st.builds(HalEntrypoints, sim=st.none() | _code_ref, real=st.none()),
    compute_edge=st.one_of(st.none(), _compute_spec_st),
    compute_local=st.one_of(st.none(), _compute_spec_st),
    compute_cloud=st.one_of(st.none(), _compute_spec_st),
)

_joint_state_st = st.builds(
    JointState,
    name=st.lists(_name, min_size=1, max_size=12),
    position=st.lists(_safe_float, min_size=1, max_size=12),
    stamp_ns=_ns,
)

_pose6d_st = st.builds(
    Pose6D,
    xyz=st.tuples(_safe_float, _safe_float, _safe_float),
    quat_xyzw=st.tuples(_safe_float, _safe_float, _safe_float, _safe_float),
    frame_id=_name,
)


_robot_unit_st = st.builds(
    RobotUnit,
    robot_id=_name,
    unit=_name,
    sensors=st.lists(_sensor_overlay_st, max_size=3),
)

_detected_object_st = st.builds(
    DetectedObject,
    label=_name,
    confidence=_prob,
    pose=_pose6d_st,
    existence=st.none() | _prob,
)

# Grasp region: every half-extent <= 0.15 m keeps the box under both
# GraspDeclaration caps (0.20 m, 8 * 0.15^3 = 0.027 m^3 < 0.03 m^3).
_grasp_region_st = st.builds(
    PlaceRegion,
    frame_id=_name,
    pose=_pose6d_st,
    half_extents=st.tuples(
        *[st.floats(min_value=1e-3, max_value=0.15, allow_nan=False) for _ in range(3)]
    ),
    evidence_ref=_name,
    stamp_ns=_ns,
)
_grasp_declaration_st = st.builds(
    GraspDeclaration,
    target_id=_name,
    object_id=st.text(max_size=16),
    contact_links=st.lists(_name, min_size=1, max_size=3).map(tuple),
    rskill_id=st.text(max_size=16),
    trace_id=st.text(max_size=16),
    timeout_s=st.floats(min_value=1e-3, max_value=GraspDeclaration.MAX_TIMEOUT_S),
    stamp_ns=_ns,
    active=st.booleans(),
    region=st.none() | _grasp_region_st,
    # #349: under the grasp caps is under the workspace caps too.
    workspace_box=st.none() | _grasp_region_st,
    workspace_region=st.none() | _grasp_region_st,
)

_place_declaration_st = st.builds(
    PlaceDeclaration,
    target_id=_name,
    object_id=st.text(max_size=16),
    rskill_id=st.text(max_size=16),
    trace_id=st.text(max_size=16),
    timeout_s=st.floats(min_value=1e-3, max_value=PlaceDeclaration.MAX_TIMEOUT_S),
    stamp_ns=_ns,
    active=st.booleans(),
    region=st.none() | _grasp_region_st,
    search_box=st.none() | _grasp_region_st,
)

_zone_name = st.from_regex(r"[a-z0-9]{1,6}(_[a-z0-9]{1,6}){0,3}", fullmatch=True)
# A zone's name and aliases never repeat (PlaceZone refuses it): draw them as one unique list.
_zone_names = st.lists(_zone_name, min_size=1, max_size=4, unique=True)
_place_zone_st = st.builds(
    lambda names, region: PlaceZone(name=names[0], aliases=tuple(names[1:]), region=region),
    names=_zone_names,
    # A zone's pose is in its region's frame (PlaceZone refuses a mismatch).
    region=_grasp_region_st.map(
        lambda r: r.model_copy(update={"pose": r.pose.model_copy(update={"frame_id": r.frame_id})})
    ),
)

_nav_goal_st = st.builds(
    NavGoal,
    name=_zone_name,
    aliases=st.lists(_zone_name, max_size=3).map(tuple),
    # Planar: z = 0 and a unit yaw-only quaternion (NavGoal refuses anything else).
    pose=st.builds(
        lambda x, y, yaw, frame: Pose6D(
            xyz=(x, y, 0.0),
            quat_xyzw=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
            frame_id=frame,
        ),
        _safe_float,
        _safe_float,
        st.floats(min_value=-math.pi, max_value=math.pi),
        _name,
    ),
    description=st.none() | _name,
)

_grasp_target_ref_st = st.builds(
    GraspTargetRef,
    label=_name,
    object_id=st.none() | _name,
    contact_links=st.lists(_name, max_size=3),
)
_place_target_ref_st = st.one_of(
    st.builds(PlaceTargetRef, label=_name, object_id=st.none() | _name),
    st.builds(PlaceTargetRef, label=_name, place_node_id=_name),
)
_execute_rskill_tool_st = st.builds(
    ExecuteRskillTool,
    rskill_id=_name,
    prompt=st.text(max_size=16),
    grasp_target=st.none() | _grasp_target_ref_st,
    place_target=st.none() | _place_target_ref_st,
)

_world_state_st = st.builds(
    WorldState,
    stamp_ns=_ns,
    joint_state=_joint_state_st,
    detected_objects=st.lists(_detected_object_st, max_size=4),
    grasp_declaration=st.none() | _grasp_declaration_st,
)

_action_st = st.builds(
    Action,
    control_mode=st.sampled_from(list(ControlMode)),
    horizon=st.integers(min_value=1, max_value=64),
    confidence=_prob,
    stamp_ns=_ns,
    runner_session_id=st.integers(min_value=0, max_value=2**64 - 1),
)

# ─── Collision geometry ──────────────────────────────────────────────────────────

_radius = st.floats(allow_nan=False, allow_infinity=False, min_value=1e-3, max_value=1.0)
_capsule_shape_st = st.builds(
    CapsuleShape,
    radius_m=_radius,
    length_m=st.floats(allow_nan=False, allow_infinity=False, min_value=0.0, max_value=2.0),
)
_sphere_shape_st = st.builds(SphereShape, radius_m=_radius)
_box_shape_st = st.builds(
    BoxShape,
    half_extents_m=st.tuples(*([_radius] * 3)),
)
_collision_shape_st = st.one_of(_capsule_shape_st, _sphere_shape_st, _box_shape_st)


@st.composite
def _attached_collision_object(draw: st.DrawFn) -> AttachedCollisionObject:
    object_id = draw(_name)
    attach_link = draw(_name)
    pose = draw(_pose6d_st).model_copy(update={"frame_id": attach_link})
    primitives = [
        AttachedCollisionPrimitive(
            shape=draw(_collision_shape_st),
            pose_in_object=draw(_pose6d_st).model_copy(update={"frame_id": object_id}),
        )
        for _ in range(draw(st.integers(min_value=1, max_value=4)))
    ]
    return AttachedCollisionObject(
        object_id=object_id,
        attach_link=attach_link,
        touch_links=draw(st.lists(_name, min_size=1, max_size=4, unique=True)),
        primitives=primitives,
        pose_in_link=pose,
        mass_kg=draw(st.one_of(st.none(), st.floats(min_value=0.0, max_value=100.0))),
        confidence=draw(_prob),
        evidence_kind=draw(st.sampled_from(list(AttachmentEvidenceKind))),
        evidence_ref=draw(st.one_of(st.none(), _name)),
        stamp_ns=draw(_ns),
    )


_link_collision_geometry_st = st.builds(
    LinkCollisionGeometry,
    link_name=_name,
    shape=_collision_shape_st,
    origin_xyz_rpy=st.tuples(*([_safe_float] * 6)),
)

# A follower link of the collision tree (URDF <mimic>): a finite, non-zero
# multiplier, a moving joint type, distinct parent and child.
_mimic_joint_st = st.builds(
    MimicJoint,
    name=_name,
    parent_link=_name.map(lambda n: f"{n}_parent"),
    child_link=_name.map(lambda n: f"{n}_child"),
    mimics=_name,
    multiplier=st.one_of(
        st.floats(min_value=0.01, max_value=1e3), st.floats(min_value=-1e3, max_value=-0.01)
    ),
    offset=_safe_float,
    joint_type=st.sampled_from([JointType.REVOLUTE, JointType.CONTINUOUS, JointType.PRISMATIC]),
    axis_xyz=st.tuples(_safe_float, _safe_float, _safe_float),
    origin_xyz=st.tuples(_safe_float, _safe_float, _safe_float),
    origin_rpy=st.tuples(_safe_float, _safe_float, _safe_float),
    sim_joint_name=st.none() | _name,
)

_occupancy_grid_ref_st = st.builds(
    OccupancyGridRef,
    frame_id=_name,
    resolution_m=_pos_float.filter(lambda x: x > 0.0),
    width=st.integers(min_value=0, max_value=4096),
    height=st.integers(min_value=0, max_value=4096),
    origin=_pose6d_st,
    data_topic=_topic,
)

_clock_authority_st = st.one_of(
    st.builds(ClockAuthority.host_wall, clock_id=_name),
    st.builds(
        ClockAuthority.simulation,
        clock_id=_name,
        timestep_s=st.one_of(
            st.none(),
            st.floats(allow_nan=False, allow_infinity=False, min_value=1e-6, max_value=1.0),
        ),
        publishes_ros_clock=st.booleans(),
    ),
    st.builds(
        ClockAuthority.hardware_synced,
        clock_id=_name,
        epoch=st.sampled_from([ClockEpoch.UNIX, ClockEpoch.HARDWARE]),
    ),
)

_opt_bool = st.none() | st.booleans()
_vision_attachment_st = st.builds(
    VisionAttachmentRuntime,
    # enabled requires every driver topic; topics are filled so both states are drawn.
    enabled=st.booleans(),
    camera=_name,
    rgb_topic=_topic,
    rgb_camera_info_topic=_topic,
    depth_topic=_topic,
    depth_camera_info_topic=_topic,
    segmenter_manifest=_name,
    deadline_s=st.floats(min_value=0.01, max_value=5.0),
    evidence_timeout_s=st.floats(min_value=0.01, max_value=5.0),
    tf_frames=st.dictionaries(_name, _name, max_size=3),
    grasp_target_enabled=st.booleans(),
    grasp_target_margin_m=st.floats(min_value=0.0, max_value=0.05),
    place_target_enabled=st.booleans(),
    release_timeout_s=st.floats(min_value=0.01, max_value=30.0),
)
_deploy_runtime_st = st.builds(
    DeployRuntime,
    enable_slam=_opt_bool,
    enable_nav2=_opt_bool,
    enable_octomap=_opt_bool,
    enable_octomap_kernel_check=_opt_bool,
    enable_object_detector=_opt_bool,
    object_detector_onnx=st.none() | _name,
    object_detector_manifest=st.none() | _name,
    object_detector_query=st.none() | _name,
    object_detector_locators=st.none() | st.lists(_name, max_size=3),
    enable_reward_monitor=_opt_bool,
    reward_monitor_manifest=st.none() | _name,
    reward_monitor_task=st.none() | _name,
    enable_critic=_opt_bool,
    spatial_memory_ingest=_opt_bool,
    approach_skill_id=st.none() | _name,
    slam_visual_impl=st.none() | st.sampled_from(["isaac_ros", "pycuvslam"]),
    # distinct pair — the model_validator rejects two equal names.
    slam_stereo_cameras=st.none() | st.lists(_name, min_size=2, max_size=2, unique=True).map(tuple),
    vision_attachment=st.none() | _vision_attachment_st,
    grasp_allowance_enabled=st.booleans(),
)

_collision_evidence_st = st.builds(
    CollisionEvidence,
    collision_kind=st.sampled_from(["self", "world", "peer"]),
    link_a=_name,
    link_b_or_object=_name,
    # -1 is the kernel's REACTIVE (measured-state) sentinel, not a step index.
    horizon_step=st.integers(min_value=CollisionEvidence.REACTIVE_HORIZON_STEP, max_value=64),
    min_distance_m=_safe_float,
)

_object_query_evidence_st = st.builds(
    ObjectQueryEvidence,
    escalation=st.sampled_from(["unresolved", "exhausted"]),
    goal_id=_name,
    query_id=_name,
    label=_name,
    role=st.sampled_from(list(ObjectRole)),
    waited_s=st.floats(min_value=0.0, max_value=1e4, allow_nan=False),
    attempts=st.integers(min_value=0, max_value=10_000),
    last_seen=st.none(),
)

_grasp_outcome_evidence_st = st.builds(
    GraspOutcomeEvidence,
    outcome=st.sampled_from(["miss", "attach"]),
    gripper_joint=_name,
    jaw_link=_name,
    hand_link=_name,
    consecutive_misses=st.integers(min_value=1, max_value=1_000),
    target_id=st.one_of(st.just(""), _name),
    region_armed=st.booleans(),
    short_of_command=st.one_of(st.none(), _safe_float),
    settle_spread=st.one_of(st.none(), _pos_float),
)

# ─── Round-trip helper ────────────────────────────────────────────────────────

_FUZZ_SETTINGS = settings(
    max_examples=50,
    suppress_health_check=[HealthCheck.too_slow],
    # reason: pytest --cov instrumentation pushes per-example past the 200ms default on CI
    deadline=None,
)


def _round_trip_and_validate(cls: type, instance: object) -> None:
    """Serialize → deserialize and JSON Schema validate."""
    serialized = instance.model_dump_json()  # type: ignore[attr-defined]
    reloaded = cls.model_validate_json(serialized)  # type: ignore[attr-defined]
    assert reloaded == instance, f"Round-trip failed for {cls.__name__}"

    data = json.loads(serialized)
    schema = cls.model_json_schema()  # type: ignore[attr-defined]
    jsonschema.validate(data, schema)


# ─── Fuzz tests ───────────────────────────────────────────────────────────────


@_FUZZ_SETTINGS
@given(_clock_authority_st)
def test_fuzz_clock_authority(instance: ClockAuthority) -> None:
    """ClockAuthority round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ClockAuthority, instance)


@_FUZZ_SETTINGS
@given(_intrinsics_st)
def test_fuzz_intrinsics_pinhole(instance: IntrinsicsPinhole) -> None:
    """IntrinsicsPinhole round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(IntrinsicsPinhole, instance)


@_FUZZ_SETTINGS
@given(_camera_sim_placement_st)
def test_fuzz_camera_sim_placement(instance: CameraSimPlacement) -> None:
    """CameraSimPlacement round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(CameraSimPlacement, instance)


@_FUZZ_SETTINGS
@given(_sensor_spec_st)
def test_fuzz_sensor_spec(instance: SensorSpec) -> None:
    """SensorSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SensorSpec, instance)


@_FUZZ_SETTINGS
@given(_sensor_overlay_st)
def test_fuzz_sensor_overlay(instance: SensorOverlay) -> None:
    """SensorOverlay round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SensorOverlay, instance)


@_FUZZ_SETTINGS
@given(_robot_unit_st)
def test_fuzz_robot_unit(instance: RobotUnit) -> None:
    """RobotUnit round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RobotUnit, instance)


@_FUZZ_SETTINGS
@given(_sensor_bundle_st)
def test_fuzz_sensor_bundle(instance: SensorBundle) -> None:
    """SensorBundle round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SensorBundle, instance)


@_FUZZ_SETTINGS
@given(_joint_spec_st)
def test_fuzz_joint_spec(instance: JointSpec) -> None:
    """JointSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(JointSpec, instance)


@_FUZZ_SETTINGS
@given(_curved_gripper_st, st.floats(min_value=-3.0, max_value=3.0))
def test_fuzz_curved_gripper_joint_spec(instance: JointSpec, value: float) -> None:
    """A curved gripper round-trips, and its URDF value stays inside the curve's range."""
    _round_trip_and_validate(JointSpec, instance)
    assert instance.urdf_curve is not None
    us = [u for _, u in instance.urdf_curve]
    assert min(us) - 1e-12 <= instance.urdf_value(value) <= max(us) + 1e-12


@_FUZZ_SETTINGS
@given(_end_effector_st)
def test_fuzz_end_effector_spec(instance: EndEffectorSpec) -> None:
    """EndEffectorSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(EndEffectorSpec, instance)


@_FUZZ_SETTINGS
@given(_capabilities_st)
def test_fuzz_robot_capabilities(instance: RobotCapabilities) -> None:
    """RobotCapabilities round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RobotCapabilities, instance)


@_FUZZ_SETTINGS
@given(_compute_spec_st)
def test_fuzz_compute_spec(instance: ComputeSpec) -> None:
    """ComputeSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ComputeSpec, instance)


@_FUZZ_SETTINGS
@given(_reasoner_model_st)
def test_fuzz_reasoner_model(instance: ReasonerModel) -> None:
    """ReasonerModel round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ReasonerModel, instance)


@_FUZZ_SETTINGS
@given(_safety_st)
def test_fuzz_safety_envelope(instance: SafetyEnvelope) -> None:
    """SafetyEnvelope round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SafetyEnvelope, instance)


@_FUZZ_SETTINGS
@given(_hal_entrypoints_st)
def test_fuzz_hal_entrypoints(instance: HalEntrypoints) -> None:
    """HalEntrypoints round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(HalEntrypoints, instance)


@_FUZZ_SETTINGS
@given(_robot_description_st)
def test_fuzz_robot_description(instance: RobotDescription) -> None:
    """RobotDescription round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RobotDescription, instance)


@_FUZZ_SETTINGS
@given(_joint_state_st)
def test_fuzz_joint_state(instance: JointState) -> None:
    """JointState round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(JointState, instance)


@_FUZZ_SETTINGS
@given(_pose6d_st)
def test_fuzz_pose6d(instance: Pose6D) -> None:
    """Pose6D round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(Pose6D, instance)


@_FUZZ_SETTINGS
@given(_detected_object_st)
def test_fuzz_detected_object(instance: DetectedObject) -> None:
    """DetectedObject round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(DetectedObject, instance)


@_FUZZ_SETTINGS
@given(_world_state_st)
def test_fuzz_world_state(instance: WorldState) -> None:
    """WorldState round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(WorldState, instance)


@_FUZZ_SETTINGS
@given(_grasp_target_ref_st)
def test_fuzz_grasp_target_ref(instance: GraspTargetRef) -> None:
    """GraspTargetRef round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(GraspTargetRef, instance)


@_FUZZ_SETTINGS
@given(_place_target_ref_st)
def test_fuzz_place_target_ref(instance: PlaceTargetRef) -> None:
    """PlaceTargetRef round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(PlaceTargetRef, instance)


@_FUZZ_SETTINGS
@given(_execute_rskill_tool_st)
def test_fuzz_execute_rskill_tool_with_targets(instance: ExecuteRskillTool) -> None:
    """ExecuteRskillTool with named targets round-trips and validates against its schema."""
    _round_trip_and_validate(ExecuteRskillTool, instance)


@_FUZZ_SETTINGS
@given(_place_declaration_st)
def test_fuzz_place_declaration(instance: PlaceDeclaration) -> None:
    """PlaceDeclaration (with an optional search box) round-trips and validates."""
    _round_trip_and_validate(PlaceDeclaration, instance)


@_FUZZ_SETTINGS
@given(_place_zone_st)
def test_fuzz_place_zone(instance: PlaceZone) -> None:
    """PlaceZone round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(PlaceZone, instance)


@_FUZZ_SETTINGS
@given(
    st.builds(
        SuccessCondition,
        object_label=st.text(min_size=1, max_size=64),
        # A region's orientation is a rotation (a zero quaternion is refused), posed in
        # the region's own frame.
        region=_grasp_region_st.filter(lambda r: sum(q * q for q in r.pose.quat_xyzw) > 1e-6).map(
            lambda r: r.model_copy(
                update={"pose": r.pose.model_copy(update={"frame_id": r.frame_id})}
            )
        ),
        min_count=st.integers(min_value=1, max_value=32),
        settle_s=st.floats(min_value=1e-3, max_value=60.0, allow_nan=False),
        max_evidence_gap_s=st.floats(min_value=1e-3, max_value=60.0, allow_nan=False),
        end_on_success=st.booleans(),
    )
)
def test_fuzz_success_condition(instance: SuccessCondition) -> None:
    """SuccessCondition (issue #635) round-trips and validates; no evidence is never a success."""
    from openral_core.success import SuccessJudge

    _round_trip_and_validate(SuccessCondition, instance)
    judge = SuccessJudge(instance)
    judge.observe(None)
    assert judge.outcome().verdict is TaskVerdict.UNKNOWN


@_FUZZ_SETTINGS
@given(
    st.builds(
        TaskOutcome,
        verdict=st.sampled_from(TaskVerdict),
        source=st.sampled_from(["success_condition", "skill", "checker", "none"]),
        reason=st.text(max_size=TaskOutcome.MAX_REASON_CHARS),
        object_ids=st.lists(st.text(max_size=16), max_size=4).map(tuple),
        resting=st.integers(min_value=0, max_value=32),
        required=st.integers(min_value=0, max_value=32),
        held_s=st.floats(min_value=0.0, max_value=600.0, allow_nan=False),
    )
)
def test_fuzz_task_outcome(instance: TaskOutcome) -> None:
    """TaskOutcome (issue #635) round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(TaskOutcome, instance)


@_FUZZ_SETTINGS
@given(_nav_goal_st)
def test_fuzz_nav_goal(instance: NavGoal) -> None:
    """NavGoal round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(NavGoal, instance)


@_FUZZ_SETTINGS
@given(_grasp_declaration_st)
def test_fuzz_grasp_declaration(instance: GraspDeclaration) -> None:
    """GraspDeclaration round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(GraspDeclaration, instance)


@_FUZZ_SETTINGS
@given(_capsule_shape_st)
def test_fuzz_capsule_shape(instance: CapsuleShape) -> None:
    """CapsuleShape round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(CapsuleShape, instance)


@_FUZZ_SETTINGS
@given(_sphere_shape_st)
def test_fuzz_sphere_shape(instance: SphereShape) -> None:
    """SphereShape round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SphereShape, instance)


@_FUZZ_SETTINGS
@given(_link_collision_geometry_st)
def test_fuzz_link_collision_geometry(instance: LinkCollisionGeometry) -> None:
    """LinkCollisionGeometry round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(LinkCollisionGeometry, instance)


# Issue #373 observer model: non-negative masses / principal inertias / friction,
# any finite products of inertia and COM, unique link and joint names.
_link_inertial_st = st.builds(
    LinkInertial,
    link=_name,
    mass_kg=_pos_float,
    com_xyz_m=st.tuples(_safe_float, _safe_float, _safe_float),
    inertia_kgm2=st.tuples(
        _pos_float, _pos_float, _pos_float, _safe_float, _safe_float, _safe_float
    ),
)
_joint_friction_st = st.builds(
    JointFriction,
    joint=_name,
    armature_kgm2=_pos_float,
    viscous_nm_s_per_rad=_pos_float,
    coulomb_nm=_pos_float,
    offset_nm=_safe_float,
)
_force_observer_st = st.builds(
    ForceObserverSpec,
    source=_name,
    gravity_xyz_m_s2=st.tuples(_safe_float, _safe_float, _safe_float),
    gain_per_s=st.floats(min_value=1e-3, max_value=1e4),
    coulomb_velocity_rad_s=st.floats(min_value=1e-4, max_value=10.0),
    limit_margin_rad=_pos_float,
    links=st.lists(_link_inertial_st, min_size=1, max_size=4, unique_by=lambda x: x.link),
    joints=st.lists(_joint_friction_st, max_size=4, unique_by=lambda x: x.joint),
)


@_FUZZ_SETTINGS
@given(
    st.dictionaries(
        _name,
        st.floats(allow_nan=False, allow_infinity=False, min_value=1e-3, max_value=1e3),
        max_size=3,
    )
)
def test_fuzz_safety_envelope_external_torque_ceilings(ceilings: dict[str, float]) -> None:
    """The #373 per-joint ceiling map round-trips (kept off ``_safety_st``: a
    ``RobotDescription`` refuses a ceiling on a joint it does not have)."""
    _round_trip_and_validate(SafetyEnvelope, SafetyEnvelope(max_external_joint_torque_nm=ceilings))


@_FUZZ_SETTINGS
@given(_force_observer_st)
def test_fuzz_force_observer_spec(instance: ForceObserverSpec) -> None:
    """ForceObserverSpec (and its LinkInertial / JointFriction rows) round-trips."""
    _round_trip_and_validate(ForceObserverSpec, instance)


@_FUZZ_SETTINGS
@given(_mimic_joint_st)
def test_fuzz_mimic_joint(instance: MimicJoint) -> None:
    """MimicJoint round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(MimicJoint, instance)
    assert instance.value_at(0.0) == instance.offset


@_FUZZ_SETTINGS
@given(_link_collision_geometry_st)
def test_fuzz_collision_shape_tag_survives_round_trip(instance: LinkCollisionGeometry) -> None:
    """The union re-validates to the *same variant*, and refuses the tag's removal.

    ``_round_trip_and_validate`` compares by equality, which a wrong-variant
    resolution could in principle satisfy; this asserts variant identity
    directly. It also pins the twin hazards of a defaulted discriminator:
    a dump must always carry the tag, and a payload stripped of it must be
    rejected rather than structurally guessed.
    """
    payload = json.loads(instance.model_dump_json())
    assert payload["shape"]["shape"] == instance.shape.shape, "dump dropped the discriminator"

    reloaded = LinkCollisionGeometry.model_validate(payload)
    assert type(reloaded.shape) is type(instance.shape)
    assert reloaded == instance

    del payload["shape"]["shape"]
    with pytest.raises(ValidationError) as excinfo:
        LinkCollisionGeometry.model_validate(payload)
    assert excinfo.value.errors()[0]["type"] == "union_tag_not_found"


@_FUZZ_SETTINGS
@given(_attached_collision_object())
def test_fuzz_attached_collision_object(instance: AttachedCollisionObject) -> None:
    """AttachedCollisionObject round-trips through JSON and validates its schema."""
    _round_trip_and_validate(AttachedCollisionObject, instance)


@_FUZZ_SETTINGS
@given(_occupancy_grid_ref_st)
def test_fuzz_occupancy_grid_ref(instance: OccupancyGridRef) -> None:
    """OccupancyGridRef round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(OccupancyGridRef, instance)


@_FUZZ_SETTINGS
@given(_collision_evidence_st)
def test_fuzz_collision_evidence(instance: CollisionEvidence) -> None:
    """CollisionEvidence round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(CollisionEvidence, instance)


_object_query_st = st.builds(
    ObjectQuery,
    label=st.text(min_size=1, max_size=12),
    count=st.just("all"),
    role=st.sampled_from(list(ObjectRole)),
    synonyms=st.tuples(*[st.text(min_size=1, max_size=8)] * 2),
    min_instances=st.integers(min_value=1, max_value=4),
)


@_FUZZ_SETTINGS
@given(_object_query_st)
def test_fuzz_object_query(instance: ObjectQuery) -> None:
    """ObjectQuery (issue #418, with synonyms) round-trips and validates against its schema."""
    _round_trip_and_validate(ObjectQuery, instance)


@_FUZZ_SETTINGS
@given(_object_query_evidence_st)
def test_fuzz_object_query_evidence(instance: ObjectQueryEvidence) -> None:
    """ObjectQueryEvidence (issue #418) round-trips and validates against its schema."""
    _round_trip_and_validate(ObjectQueryEvidence, instance)


@_FUZZ_SETTINGS
@given(_grasp_outcome_evidence_st)
def test_fuzz_grasp_outcome_evidence(instance: GraspOutcomeEvidence) -> None:
    """GraspOutcomeEvidence (issue #353) round-trips and validates against its schema."""
    _round_trip_and_validate(GraspOutcomeEvidence, instance)


@_FUZZ_SETTINGS
@given(_action_st)
def test_fuzz_action(instance: Action) -> None:
    """Action round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(Action, instance)


# ─── Quantization / device strategies ────────────────────────────────────────

_quant_config_st = st.builds(
    QuantizationConfig,
    dtype=st.sampled_from(list(QuantizationDtype)),
    backend=st.sampled_from(list(QuantizationBackend)),
    per_channel=st.booleans(),
    calibration_dataset=st.one_of(st.none(), _name),
)

_device_info_st = st.builds(
    DeviceInfo,
    device_str=st.sampled_from(["cpu", "cuda:0", "cuda:1", "mps"]),
    gpu_memory_bytes=st.integers(min_value=0, max_value=128 * (1 << 30)),
    cuda_compute_capability=st.one_of(
        st.none(),
        st.tuples(st.integers(min_value=3, max_value=12), st.integers(min_value=0, max_value=9)),
    ),
    cpu_count=st.integers(min_value=1, max_value=256),
    arch=st.sampled_from(["x86_64", "aarch64", "apple_silicon"]),
)


@_FUZZ_SETTINGS
@given(_quant_config_st)
def test_fuzz_quantization_config(instance: QuantizationConfig) -> None:
    """QuantizationConfig round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(QuantizationConfig, instance)


@_FUZZ_SETTINGS
@given(_device_info_st)
def test_fuzz_device_info(instance: DeviceInfo) -> None:
    """DeviceInfo round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(DeviceInfo, instance)


# ─── rSkill strategies ───────────────────────────────────────────────────────

# Latency budget fields are constrained to ``> 0`` (Field(gt=0)); use a strict
# positive float strategy so hypothesis doesn't generate invalid examples.
_strict_pos_float = st.floats(allow_nan=False, allow_infinity=False, min_value=1e-3, max_value=1e6)

_rskill_latency_budget_st = st.builds(
    RSkillLatencyBudget,
    per_chunk_ms=_strict_pos_float,
    warmup_ms=st.one_of(st.none(), _strict_pos_float),
    load_ms=st.one_of(st.none(), _strict_pos_float),
)

# V1: name + fallback_skill_id are HF-Hub regex-validated; build owner/repo
# pairs from the ASCII alnum + dot/underscore/hyphen alphabet (the regex
# only allows these characters; broader Unicode letters fail validation).
_HUB_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
_hub_segment = st.text(alphabet=_HUB_ALPHABET, min_size=1, max_size=12).filter(
    lambda s: s[0].isalnum()
)
_hub_id = st.builds(lambda owner, repo: f"{owner}/{repo}", _hub_segment, _hub_segment)

# V1: SemVer-validated.
_semver = st.builds(
    lambda a, b, c: f"{a}.{b}.{c}",
    st.integers(min_value=0, max_value=999),
    st.integers(min_value=0, max_value=999),
    st.integers(min_value=0, max_value=999),
)

# V1/V2: open registry ids (EmbodimentTag / BenchmarkName / ModelFamily) —
# any string matching the schema's pattern; membership is a registry / CI
# concern (tests/unit/test_manifest_registry_ids.py). Exclude "custom" from
# the embodiment-tag fuzz: it triggers the embodiment_extra cross-validator +
# per-actuator n_dof / vla_action_key requirement, which has its own coverage
# in test_rskill_manifest.py. Fuzzing it here would degenerate into a filter
# against the cross-validator.
_registry_id = st.from_regex(_REGISTRY_ID_PATTERN, fullmatch=True)
_embodiment_tag = _registry_id.filter(lambda t: t != "custom")
_benchmark_name = _registry_id
# Mix the modern-processor families in so their processors branch is drawn.
_model_family = st.one_of(st.sampled_from(sorted(_MODERN_PROCESSOR_FAMILIES)), _registry_id)

# V1: weights_uri is a bare rSkill ref (name, path, or HF repo ID). Build bare names for fuzz.
_weights_uri = st.builds(lambda owner, repo: f"hf://{owner}/{repo}", _hub_segment, _hub_segment)

# V2: actuators_required is required, min_length=1. For non-"custom"
# embodiments the manifest may leave n_dof / vla_action_key as None
# (loader-side auto-fill); fuzz both branches.
_action_key_chars = st.characters(
    whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="._"
)

_GRIPPER_KINDS = (ControlMode.GRIPPER_BINARY, ControlMode.GRIPPER_POSITION)
_CARTESIAN_KINDS = (
    ControlMode.CARTESIAN_POSE,
    ControlMode.CARTESIAN_DELTA,
    ControlMode.CARTESIAN_TWIST,
)
_OTHER_KINDS = tuple(
    k for k in ControlMode if k not in _GRIPPER_KINDS and k not in _CARTESIAN_KINDS
)


def _semantics_for_kind(kind: ControlMode) -> st.SearchStrategy[ControlModeSemantics]:
    """Build kind-appropriate ControlModeSemantics (rSkill self-containment audit Gap 2).

    Gripper kinds require ``gripper_convention``; cartesian kinds require
    ``reference_frame``; other kinds forbid both.
    """
    mode = st.sampled_from(["absolute", "delta"])
    if kind in _GRIPPER_KINDS:
        return st.builds(
            ControlModeSemantics,
            mode=mode,
            gripper_convention=st.sampled_from(list(get_args(GripperConvention))),
        )
    if kind in _CARTESIAN_KINDS:
        return st.builds(
            ControlModeSemantics,
            mode=mode,
            reference_frame=st.text(alphabet=_action_key_chars, min_size=1, max_size=32),
        )
    return st.builds(ControlModeSemantics, mode=mode)


@st.composite
def _build_actuator_requirement(draw: st.DrawFn) -> ActuatorRequirement:
    kind = draw(st.sampled_from(list(ControlMode)))
    return ActuatorRequirement(
        kind=kind,
        n_dof=draw(st.one_of(st.none(), st.integers(min_value=1, max_value=64))),
        vla_action_key=draw(
            st.one_of(
                st.none(),
                st.text(alphabet=_action_key_chars, min_size=1, max_size=32),
            )
        ),
        control_mode_semantics=draw(_semantics_for_kind(kind)),
    )


_actuator_requirement_st = _build_actuator_requirement()

# V1 + audit: modern model_family values require a processors block.
# Generate URIs that match _PROCESSOR_URI_PATTERN (file tail required).
_hub_processor_uri = st.builds(
    lambda owner, repo, fname: f"hf://{owner}/{repo}/{fname}.json",
    _hub_segment,
    _hub_segment,
    st.sampled_from(["policy_preprocessor", "policy_postprocessor", "stats", "normalize_buf"]),
)


@st.composite
def _build_processors(draw: st.DrawFn) -> RSkillProcessors:
    pre = draw(_hub_processor_uri)
    post = draw(_hub_processor_uri.filter(lambda u: u != pre))
    return RSkillProcessors(preprocessor_uri=pre, postprocessor_uri=post)


_processors_st = _build_processors()

# Source the modern-family set from the schema module itself so a new
# `model_family` (e.g. molmoact2) doesn't drift the fuzz strategy out of sync
# with the manifest validator it exercises.
_MODERN_FAMILIES = _MODERN_PROCESSOR_FAMILIES


@st.composite
def _build_rskill_manifest(draw: st.DrawFn) -> RSkillManifest:
    family = draw(_model_family)
    # Modern families require processors; act may omit (legacy path).
    if family in _MODERN_FAMILIES:
        processors: RSkillProcessors | None = draw(_processors_st)
    else:
        processors = draw(st.one_of(st.none(), _processors_st))
    weights_uri = draw(_weights_uri)
    return RSkillManifest(
        name=draw(_hub_id),
        version=draw(_semver),
        license=draw(st.sampled_from(list(RSkillLicensePosture))),
        role="s1",  # kind="vla" pins role (RSKILL_ROLE_BY_KIND)
        kind="vla",
        model_family=family,
        embodiment_tags=draw(st.lists(_embodiment_tag, min_size=1, max_size=3, unique=True)),
        runtime=draw(st.sampled_from(list(RSkillRuntime))),
        quantization=draw(_quant_config_st),
        weights_uri=weights_uri,
        # A LoRA base: any other hf:// repo (never the adapter's own).
        base_weights_uri=draw(
            st.one_of(st.none(), _weights_uri.filter(lambda u: u != weights_uri))
        ),
        chunk_size=draw(st.integers(min_value=1, max_value=1000)),
        latency_budget=draw(_rskill_latency_budget_st),
        actuators_required=draw(st.lists(_actuator_requirement_st, min_size=1, max_size=3)),
        min_vram_gb=draw(
            st.one_of(
                st.none(),
                st.dictionaries(
                    keys=st.sampled_from(list(QuantizationDtype)),
                    values=st.floats(
                        min_value=0.1,
                        max_value=128.0,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    min_size=1,
                    max_size=4,
                ),
            )
        ),
        # V1 forbids self-referential fallback; sample from a disjoint id space
        # by prefixing "fb-" so the equality check never trips.
        fallback_skill_id=draw(
            st.one_of(
                st.none(),
                st.builds(lambda h: f"fb-{h}", _hub_id),
            )
        ),
        benchmarks=draw(st.dictionaries(keys=_benchmark_name, values=_prob, max_size=4)),
        description=draw(st.text(min_size=1, max_size=500)),
        actions=draw(
            st.lists(
                st.sampled_from(list(RSkillAction)),
                min_size=1,
                max_size=4,
                unique=True,
            ),
        ),
        objects=draw(st.lists(st.text(min_size=1, max_size=16), max_size=4)),
        scenes=draw(st.lists(st.text(min_size=1, max_size=16), max_size=4)),
        processors=processors,
    )


_rskill_manifest_st = _build_rskill_manifest()


@_FUZZ_SETTINGS
@given(_rskill_latency_budget_st)
def test_fuzz_rskill_latency_budget(instance: RSkillLatencyBudget) -> None:
    """RSkillLatencyBudget round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RSkillLatencyBudget, instance)


@_FUZZ_SETTINGS
@given(_rskill_manifest_st)
def test_fuzz_rskill_manifest(instance: RSkillManifest) -> None:
    """RSkillManifest round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RSkillManifest, instance)


_segmenter_contract_st = st.builds(
    SegmenterContract,
    engine=st.sampled_from(list(SegmenterEngine)),
    max_prompt_points=st.integers(min_value=1, max_value=64),
    multimask=st.booleans(),
    min_mask_area_px=st.integers(min_value=1, max_value=1 << 20),
)


@_FUZZ_SETTINGS
@given(_segmenter_contract_st)
def test_fuzz_segmenter_contract(instance: SegmenterContract) -> None:
    """SegmenterContract round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SegmenterContract, instance)


# ─── SimEnvironment strategies ───────────────────────────────────────────────

# ``SimEnvironment`` enforces ``task.scene_id == scene.id`` cross-field, so we
# build the SceneSpec / TaskSpec / VLASpec independently and then compose
# inside the SimEnvironment strategy with that invariant respected.

_scene_spec_st = st.builds(
    SceneSpec,
    id=_name,
    backend=st.sampled_from(list(PhysicsBackend)),
    assets_uri=st.one_of(st.none(), _name),
    observation_height=st.integers(min_value=1, max_value=4096),
    observation_width=st.integers(min_value=1, max_value=4096),
    cameras=st.lists(_name, max_size=4),
)


@st.composite
def _task_spec_for_scene(draw: st.DrawFn, scene_id: str) -> TaskSpec:
    return TaskSpec(
        id=draw(_name),
        scene_id=scene_id,
        instruction=draw(st.text(max_size=128)),
        max_steps=draw(st.integers(min_value=1, max_value=10_000)),
        success_key=draw(_name),
    )


_vla_spec_st = st.builds(
    VLASpec,
    id=_name,
    weights_uri=_name,
    device=st.sampled_from(["auto", "cpu", "cuda:0", "mps"]),
    quantization=st.one_of(st.none(), _quant_config_st),
    deterministic=st.booleans(),
)


@st.composite
def _sim_environment_st(draw: st.DrawFn) -> SimEnvironment:
    scene = draw(_scene_spec_st)
    task = draw(_task_spec_for_scene(scene.id))
    vla = draw(_vla_spec_st)
    return SimEnvironment(
        robot_id=draw(_name),
        scene=scene,
        task=task,
        vla=vla,
        seed=draw(st.integers(min_value=0, max_value=10_000)),
        n_episodes=draw(st.integers(min_value=1, max_value=1000)),
        record_video=draw(st.booleans()),
    )


@_FUZZ_SETTINGS
@given(_scene_spec_st)
def test_fuzz_scene_spec(instance: SceneSpec) -> None:
    """SceneSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SceneSpec, instance)


@_FUZZ_SETTINGS
@given(_vla_spec_st)
def test_fuzz_vla_spec(instance: VLASpec) -> None:
    """VLASpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(VLASpec, instance)


@_FUZZ_SETTINGS
@given(_task_spec_for_scene("any_scene"))
def test_fuzz_task_spec(instance: TaskSpec) -> None:
    """TaskSpec round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(TaskSpec, instance)


@_FUZZ_SETTINGS
@given(_sim_environment_st())
def test_fuzz_sim_environment(instance: SimEnvironment) -> None:
    """SimEnvironment round-trips while preserving the ``task.scene_id == scene.id`` invariant."""
    _round_trip_and_validate(SimEnvironment, instance)
    assert instance.task.scene_id == instance.scene.id


# ─── Inference runner schemas ─────────────────────────────────────────────────
#
# SensorFrame has a mutual-exclusion invariant on (data | topic | handle), so
# the strategy below splits across the three valid carry-modes.


@st.composite
def _sensor_frame_data_st(draw: st.DrawFn) -> SensorFrame:
    """SensorFrame instance carrying inline bytes."""
    return SensorFrame(
        sensor_id=draw(_name),
        stamp_monotonic_ns=draw(_ns),
        stamp_wall_ns=draw(_ns),
        encoding=draw(st.sampled_from(list(FrameEncoding))),
        width=draw(st.integers(min_value=1, max_value=4096)),
        height=draw(st.integers(min_value=1, max_value=4096)),
        channels=draw(st.integers(min_value=1, max_value=4)),
        data=draw(st.binary(min_size=1, max_size=64)),
    )


@st.composite
def _sensor_frame_topic_st(draw: st.DrawFn) -> SensorFrame:
    """SensorFrame instance carrying a ROS topic ref."""
    return SensorFrame(
        sensor_id=draw(_name),
        stamp_monotonic_ns=draw(_ns),
        stamp_wall_ns=draw(_ns),
        encoding=draw(st.sampled_from(list(FrameEncoding))),
        width=draw(st.integers(min_value=1, max_value=4096)),
        height=draw(st.integers(min_value=1, max_value=4096)),
        channels=draw(st.integers(min_value=1, max_value=4)),
        topic=draw(_topic),
    )


@st.composite
def _sensor_frame_handle_st(draw: st.DrawFn) -> SensorFrame:
    """SensorFrame instance carrying an opaque in-process handle."""
    return SensorFrame(
        sensor_id=draw(_name),
        stamp_monotonic_ns=draw(_ns),
        stamp_wall_ns=draw(_ns),
        encoding=draw(st.sampled_from(list(FrameEncoding))),
        width=draw(st.integers(min_value=1, max_value=4096)),
        height=draw(st.integers(min_value=1, max_value=4096)),
        channels=draw(st.integers(min_value=1, max_value=4)),
        handle=draw(st.integers(min_value=0, max_value=2**63 - 1)),
    )


_sensor_frame_st = st.one_of(
    _sensor_frame_data_st(),
    _sensor_frame_topic_st(),
    _sensor_frame_handle_st(),
)


@_FUZZ_SETTINGS
@given(_sensor_frame_st)
def test_fuzz_sensor_frame(instance: SensorFrame) -> None:
    """SensorFrame round-trips through JSON for every carry-mode (data | topic | handle)."""
    _round_trip_and_validate(SensorFrame, instance)
    populated = [bool(instance.data), instance.topic is not None, instance.handle is not None]
    assert sum(populated) == 1


@st.composite
def _sensor_reader_config_st(draw: st.DrawFn) -> SensorReaderConfig:
    """SensorReaderConfig respecting the publish_to_ros ↔ publish_topic invariant."""
    publish = draw(st.booleans())
    topic = draw(_topic) if publish else None
    rate = draw(_pos_float.filter(lambda x: x > 0)) if publish else None
    frame_id = draw(st.none() | _name) if publish else None
    camera_info = draw(st.none() | _intrinsics_st) if publish else None
    return SensorReaderConfig(
        sensor_id=draw(_name),
        # Only the gstreamer backend has a ROS tee; the others refuse publish_to_ros.
        backend=(
            SensorReaderBackend.GSTREAMER
            if publish
            else draw(st.sampled_from(list(SensorReaderBackend)))
        ),
        backend_params=draw(st.dictionaries(_name, st.text(max_size=32), max_size=4)),
        max_age_ms=draw(st.integers(min_value=1, max_value=10_000)),
        publish_to_ros=publish,
        publish_topic=topic,
        publish_rate_hz=rate,
        publish_frame_id=frame_id,
        publish_camera_info=camera_info,
    )


@_FUZZ_SETTINGS
@given(_sensor_reader_config_st())
def test_fuzz_sensor_reader_config(instance: SensorReaderConfig) -> None:
    """SensorReaderConfig round-trips and enforces publish_to_ros ↔ publish_topic."""
    _round_trip_and_validate(SensorReaderConfig, instance)
    if instance.publish_to_ros:
        assert instance.publish_topic is not None
    else:
        assert instance.publish_topic is None
        assert instance.publish_frame_id is None and instance.publish_camera_info is None


_hal_config_st = st.builds(
    HalConfig,
    adapter=_name,
    transport=st.dictionaries(_name, st.text(max_size=64), max_size=4),
    params=st.dictionaries(_name, st.text(max_size=64), max_size=4),
)


@_FUZZ_SETTINGS
@given(_hal_config_st)
def test_fuzz_hal_config(instance: HalConfig) -> None:
    """HalConfig round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(HalConfig, instance)


_tick_result_st = st.builds(
    TickResult,
    stamp_ns=_ns,
    tick_idx=st.integers(min_value=0, max_value=10**9),
    sensors_ms=_pos_float,
    world_state_ms=_pos_float,
    inference_ms=_pos_float,
    safety_ms=_pos_float,
    hal_ms=_pos_float,
    tick_ms=_pos_float,
    chunk_index=st.one_of(st.none(), st.integers(min_value=0, max_value=1024)),
    safety_violations=st.lists(_name, max_size=3),
    action_applied=st.booleans(),
)


@_FUZZ_SETTINGS
@given(_tick_result_st)
def test_fuzz_tick_result(instance: TickResult) -> None:
    """TickResult round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(TickResult, instance)


_run_result_st = st.builds(
    RunResult,
    n_ticks=st.integers(min_value=0, max_value=10**6),
    success=st.one_of(st.none(), st.booleans()),
    budget_violations=st.integers(min_value=0, max_value=10**6),
    avg_inference_ms=_pos_float,
    p99_inference_ms=_pos_float,
    avg_tick_ms=_pos_float,
    p99_tick_ms=_pos_float,
    trace_id=st.one_of(st.none(), _name),
    save_dir=st.one_of(st.none(), _name),
)


@_FUZZ_SETTINGS
@given(_run_result_st)
def test_fuzz_run_result(instance: RunResult) -> None:
    """RunResult round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RunResult, instance)


# ─── Spatial memory — scene graph ─────────────────────────────────────────────────


@st.composite
def _build_spatial_node(draw: st.DrawFn, node_id: str | None = None) -> SpatialNode:
    is_container = draw(st.booleans())
    occludes = is_container and draw(st.booleans())
    first = draw(_ns)
    last = first + draw(st.integers(min_value=0, max_value=10**9))
    return SpatialNode(
        node_id=node_id if node_id is not None else draw(_name),
        kind=draw(st.sampled_from(list(SpatialNodeKind))),
        pose=draw(_pose6d_st),
        label=draw(st.text(max_size=16)),
        confidence=draw(_prob),
        bbox_3d=draw(st.one_of(st.none(), st.tuples(*([_safe_float] * 6)))),
        embedding_ref=draw(st.one_of(st.none(), _name)),
        is_container=is_container,
        occludes_contents=occludes,
        first_seen_ns=first,
        last_seen_ns=last,
        observation_count=draw(st.integers(min_value=1, max_value=1000)),
    )


_spatial_node_st = _build_spatial_node()

_spatial_edge_st = st.builds(
    SpatialEdge,
    src=_name,
    dst=_name,
    kind=st.sampled_from(list(SpatialRelationKind)),
)


@st.composite
def _build_scene_graph(draw: st.DrawFn) -> SceneGraph:
    ids = draw(st.lists(_name, min_size=1, max_size=5, unique=True))
    nodes = [draw(_build_spatial_node(node_id=node_id)) for node_id in ids]
    n_edges = draw(st.integers(min_value=0, max_value=5))
    edges = [
        SpatialEdge(
            src=draw(st.sampled_from(ids)),
            dst=draw(st.sampled_from(ids)),
            kind=draw(st.sampled_from(list(SpatialRelationKind))),
        )
        for _ in range(n_edges)
    ]
    return SceneGraph(nodes=nodes, edges=edges)


_scene_graph_st = _build_scene_graph()


@st.composite
def _build_recall_object_query(draw: st.DrawFn) -> RecallObjectQuery:
    text = draw(st.text(max_size=16))
    # At least one of text/label must be non-empty (RecallObjectQuery validator).
    label = draw(st.text(min_size=0 if text else 1, max_size=16))
    return RecallObjectQuery(
        text=text,
        label=label,
        near=draw(st.one_of(st.none(), _pose6d_st)),
        max_age_ns=draw(st.one_of(st.none(), _ns)),
        limit=draw(st.integers(min_value=1, max_value=100)),
    )


_recall_object_query_st = _build_recall_object_query()

_approach_viewpoint_st = st.builds(
    ApproachViewpoint,
    pose=_pose6d_st,
    standoff_m=st.floats(allow_nan=False, allow_infinity=False, min_value=1e-3, max_value=5.0),
    camera_frame_id=_name,
)

_recall_object_match_st = st.builds(
    RecallObjectMatch,
    node_id=_name,
    label=st.text(max_size=16),
    pose=_pose6d_st,
    score=_prob,
    last_seen_ns=_ns,
    approach=st.one_of(st.none(), _approach_viewpoint_st),
    inside_container_id=st.one_of(st.none(), _name),
)

_recall_object_result_st = st.builds(
    RecallObjectResult,
    matches=st.lists(_recall_object_match_st, max_size=4),
)

_resolve_place_query_st = st.builds(
    ResolvePlaceQuery,
    reference=_name,
    kind=st.one_of(st.none(), st.sampled_from(list(SpatialNodeKind))),
)

_resolve_place_result_st = st.builds(
    ResolvePlaceResult,
    node_id=_name,
    goal=_pose6d_st,
    path_node_ids=st.lists(_name, max_size=5),
)


@_FUZZ_SETTINGS
@given(_spatial_node_st)
def test_fuzz_spatial_node(instance: SpatialNode) -> None:
    """SpatialNode round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SpatialNode, instance)


@_FUZZ_SETTINGS
@given(_spatial_edge_st)
def test_fuzz_spatial_edge(instance: SpatialEdge) -> None:
    """SpatialEdge round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SpatialEdge, instance)


@_FUZZ_SETTINGS
@given(_scene_graph_st)
def test_fuzz_scene_graph(instance: SceneGraph) -> None:
    """SceneGraph round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(SceneGraph, instance)


@_FUZZ_SETTINGS
@given(_recall_object_query_st)
def test_fuzz_recall_object_query(instance: RecallObjectQuery) -> None:
    """RecallObjectQuery round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RecallObjectQuery, instance)


@_FUZZ_SETTINGS
@given(_approach_viewpoint_st)
def test_fuzz_approach_viewpoint(instance: ApproachViewpoint) -> None:
    """ApproachViewpoint round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ApproachViewpoint, instance)


@_FUZZ_SETTINGS
@given(_recall_object_match_st)
def test_fuzz_recall_object_match(instance: RecallObjectMatch) -> None:
    """RecallObjectMatch round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RecallObjectMatch, instance)


@_FUZZ_SETTINGS
@given(_recall_object_result_st)
def test_fuzz_recall_object_result(instance: RecallObjectResult) -> None:
    """RecallObjectResult round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RecallObjectResult, instance)


@_FUZZ_SETTINGS
@given(_resolve_place_query_st)
def test_fuzz_resolve_place_query(instance: ResolvePlaceQuery) -> None:
    """ResolvePlaceQuery round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ResolvePlaceQuery, instance)


@_FUZZ_SETTINGS
@given(_resolve_place_result_st)
def test_fuzz_resolve_place_result(instance: ResolvePlaceResult) -> None:
    """ResolvePlaceResult round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ResolvePlaceResult, instance)


# ─── Reasoner read-only query tools ───────────────────────────────────────────────

_recall_object_tool_st = st.builds(
    RecallObjectTool,
    query=_name,
    limit=st.integers(min_value=1, max_value=100),
    rationale=st.text(max_size=24),
)

_resolve_place_tool_st = st.builds(
    ResolvePlaceTool,
    reference=_name,
    rationale=st.text(max_size=24),
)


@_FUZZ_SETTINGS
@given(_recall_object_tool_st)
def test_fuzz_recall_object_tool(instance: RecallObjectTool) -> None:
    """RecallObjectTool round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(RecallObjectTool, instance)


@_FUZZ_SETTINGS
@given(_resolve_place_tool_st)
def test_fuzz_resolve_place_tool(instance: ResolvePlaceTool) -> None:
    """ResolvePlaceTool round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(ResolvePlaceTool, instance)


_wait_tool_st = st.builds(
    WaitTool,
    rationale=st.text(max_size=24),
)


@_FUZZ_SETTINGS
@given(_wait_tool_st)
def test_fuzz_wait_tool(instance: WaitTool) -> None:
    """WaitTool round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(WaitTool, instance)


@_FUZZ_SETTINGS
@given(_deploy_runtime_st)
def test_fuzz_deploy_runtime(instance: DeployRuntime) -> None:
    """DeployRuntime round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(DeployRuntime, instance)


@_FUZZ_SETTINGS
@given(_vision_attachment_st)
def test_fuzz_vision_attachment_runtime(instance: VisionAttachmentRuntime) -> None:
    """VisionAttachmentRuntime round-trips through JSON and validates against its schema."""
    _round_trip_and_validate(VisionAttachmentRuntime, instance)


_eval_result_st = st.builds(
    RSkillEvalResult,
    source=st.builds(
        RSkillEvalSource,
        paper=st.just("https://huggingface.co/datasets/HappyEthan/metal_pick_place"),
        model_variant=st.just("pi05"),
        evaluated_by=st.just("OpenRAL:openral benchmark run"),
        reproduced_locally=st.booleans(),
    ),
    benchmark=st.builds(
        RSkillEvalBenchmark,
        name=st.just("makermods_metal_pick_place"),
        protocol=st.just("3 episodes per task"),
        robot=st.just("makermods_metal"),
        simulator=st.just("metal_pick_place"),
    ),
    results=st.fixed_dictionaries({"avg_success_rate": st.floats(0.0, 1.0)}),
    grade_counts=st.one_of(
        st.none(),
        st.dictionaries(
            st.sampled_from(["complete", "partial", "semi", "fail"]),
            st.integers(min_value=0, max_value=30),
        ),
    ),
)


_ros_integration_st = st.builds(
    RosIntegration,
    # check_ros_interface_package admits only rosidl IDL package names.
    package=st.from_regex(r"[a-z][a-z0-9_]{0,10}_msgs", fullmatch=True),
    interface_type=_name,
    interface_name=_name.map(lambda n: f"/{n}"),
    result_trajectory_field=st.one_of(st.none(), _name),
    default_goal_json=st.dictionaries(_name, st.integers(), max_size=3).map(json.dumps),
    ros_dependencies=st.lists(_name, max_size=3),
    completes_task_on_success=st.booleans(),
    goal_builder=st.sampled_from([None, "joint", "pose", "look_at"]),
)


@_FUZZ_SETTINGS
@given(_eval_result_st)
def test_fuzz_rskill_eval_result(instance: RSkillEvalResult) -> None:
    """RSkillEvalResult (incl. the optional grade_counts) round-trips + validates its schema."""
    _round_trip_and_validate(RSkillEvalResult, instance)


@_FUZZ_SETTINGS
@given(_ros_integration_st)
def test_fuzz_ros_integration(instance: RosIntegration) -> None:
    """RosIntegration (incl. the opt-in completes_task_on_success) round-trips."""
    _round_trip_and_validate(RosIntegration, instance)


_ovb_detector_config_st = st.builds(
    OvbDetectorConfig,
    base_pipeline_uri=st.from_regex(
        r"hf://[A-Za-z0-9][A-Za-z0-9._-]{0,15}/[A-Za-z0-9._-]{1,15}@[0-9a-f]{40}", fullmatch=True
    ),
    transformer_subfolder=st.from_regex(
        r"[A-Za-z0-9._-]{1,12}(/[A-Za-z0-9._-]{1,12}){0,3}", fullmatch=True
    ),
    num_inference_steps=st.integers(min_value=1, max_value=200),
    guidance_scale=st.floats(min_value=0.0, max_value=20.0, allow_nan=False),
    seed=st.integers(min_value=0, max_value=2**31),
)


@_FUZZ_SETTINGS
@given(_ovb_detector_config_st)
def test_fuzz_ovb_detector_config(instance: OvbDetectorConfig) -> None:
    """OvbDetectorConfig (DetectorContract.ovb) round-trips + validates its schema."""
    _round_trip_and_validate(OvbDetectorConfig, instance)


_name_st = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=12)
_sim_gripper_st = st.one_of(
    st.builds(
        SimGripperDescription,
        joint=_name_st,
        ctrl_range=st.tuples(st.floats(-1, 0), st.floats(0, 1)),
        qpos_addrs=st.lists(st.integers(0, 40), min_size=1, max_size=2).map(tuple),
        qpos_scale=st.floats(0.001, 1.0),
    ),
    st.builds(
        SimGripperDescription,
        end_effector=_name_st,
        ctrl_range=st.tuples(st.floats(-1, 0), st.floats(0, 1)),
        qpos_addrs=st.lists(st.integers(0, 40), min_size=1, max_size=2).map(tuple),
        qpos_scale=st.floats(0.001, 1.0),
        actuator_index=st.integers(0, 40),
    ),
)


@_FUZZ_SETTINGS
@given(_sim_gripper_st)
def test_fuzz_sim_gripper_description(instance: SimGripperDescription) -> None:
    """SimGripperDescription (joint or end-effector target) round-trips through JSON."""
    _round_trip_and_validate(SimGripperDescription, instance)


def test_sim_gripper_needs_exactly_one_target() -> None:
    """A gripper names a joint or an end effector; an end effector needs an actuator."""
    common = {"ctrl_range": (0.0, 0.03), "qpos_addrs": (6, 7), "qpos_scale": 0.06}
    for bad in ({}, {"joint": "g", "end_effector": "gripper"}, {"end_effector": "gripper"}):
        with pytest.raises(ValueError, match=r"sim\.grippers"):
            SimGripperDescription(**common, **bad)

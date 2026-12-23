"""Tests for ``openral_safety.envelope_loader``.

Exercises the robot ⨯ skill envelope intersection algebra, the
loosening-rejection contract, and the flat-YAML kernel
bridge format. No mocks (CLAUDE.md §1.11): every fixture is a real
``openral_core.RobotDescription`` / ``RSkillManifest``
constructed from real in-tree YAMLs.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import Any, cast

import pytest
import yaml
from openral_core import (
    ControlMode,
    EmbodimentKind,
    JointSpec,
    JointType,
    RobotCapabilities,
    RobotDescription,
    RSkillManifest,
    SafetyEnvelope,
)
from openral_core.exceptions import ROSConfigError
from openral_safety.envelope_loader import (
    compute_intersection,
    kernel_params_from_envelope,
    merge_deploy_envelope,
    merge_extra_allowed_pairs,
)
from pydantic import ValidationError

# ── Fixtures ────────────────────────────────────────────────────────────────


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _so100() -> RobotDescription:
    """Load the real SO-100 follower manifest."""
    return RobotDescription.from_yaml(str(_REPO_ROOT / "robots/so100_follower/robot.yaml"))


def _minimal_skill_dict() -> dict[str, object]:
    return {
        "schema_version": "0.1",
        "name": "openral/rskill-test-skill",
        "version": "0.1.0",
        "license": "apache-2.0",
        "role": "s1",
        "kind": "vla",
        "model_family": "smolvla",
        "embodiment_tags": ["so100_follower"],
        "runtime": "pytorch",
        "weights_uri": "hf://lerobot/smolvla_base@main",
        "chunk_size": 16,
        "latency_budget": {"per_chunk_ms": 100.0},
        "actuators_required": [
            {
                "kind": "joint_position",
                "control_mode_semantics": {"mode": "absolute"},
            }
        ],
        "processors": {
            "preprocessor_uri": "hf://lerobot/smolvla_base/policy_preprocessor.json",
            "postprocessor_uri": "hf://lerobot/smolvla_base/policy_postprocessor.json",
        },
        "description": "Envelope-loader test rSkill fixture.",
        "actions": ["generalist"],
    }


def _skill_with_envelope(envelope: dict[str, object]) -> RSkillManifest:
    d = _minimal_skill_dict()
    d["envelope"] = envelope
    return RSkillManifest.model_validate(d)


def _toy_robot(
    *,
    workspace_min: tuple[float, float, float] | None = (-0.4, -0.4, 0.0),
    workspace_max: tuple[float, float, float] | None = (0.4, 0.4, 0.6),
    max_force_n: float = 10.0,
    max_ee_speed: float = 0.5,
    deadman: bool = True,
    n_joints: int = 3,
    pos_limits: tuple[float, float] | None = (-1.0, 1.0),
    velocity_limit: float | None = 4.5,
    effort_limit: float | None = 5.0,
) -> RobotDescription:
    """Build a toy RobotDescription for envelope-intersection unit tests.

    Real fixtures (so100, franka_panda) cover the integration paths; this
    toy builder makes per-joint and box-shape edge cases tractable.
    """
    joints = [
        JointSpec(
            name=f"j{i}",
            joint_type=JointType.REVOLUTE,
            parent_link="base" if i == 0 else f"link_{i - 1}",
            child_link=f"link_{i}",
            position_limits=pos_limits,
            velocity_limit=velocity_limit,
            effort_limit=effort_limit,
            actuator_kind="servo",
        )
        for i in range(n_joints)
    ]
    return RobotDescription(
        name="toy_robot",
        embodiment_kind=EmbodimentKind.MANIPULATOR,
        joints=joints,
        capabilities=RobotCapabilities(
            supported_control_modes=[ControlMode.JOINT_POSITION],
            embodiment_tags=["toy"],
        ),
        safety=SafetyEnvelope(
            workspace_box_min_xyz=workspace_min,
            workspace_box_max_xyz=workspace_max,
            max_force_n=max_force_n,
            max_ee_speed_m_s=max_ee_speed,
            deadman_required=deadman,
        ),
    )


# ── compute_intersection: no skill ──────────────────────────────────────────


class TestIntersectionNoSkill:
    def test_robot_alone_yields_robot_ceiling(self) -> None:
        robot = _toy_robot()
        intersection = compute_intersection(robot, None)
        assert intersection.robot_name == "toy_robot"
        assert intersection.rskill_id == ""
        assert intersection.rskill_revision == ""
        assert intersection.max_force_n == 10.0
        assert intersection.max_ee_speed_m_s == 0.5
        assert intersection.workspace_box_min_xyz == (-0.4, -0.4, 0.0)
        assert intersection.workspace_box_max_xyz == (0.4, 0.4, 0.6)
        assert intersection.deadman_required is True

    def test_n_dof_counts_only_actuated_joints(self) -> None:
        robot = _toy_robot(n_joints=5)
        intersection = compute_intersection(robot, None)
        assert intersection.n_dof == 5
        assert len(intersection.joint_position_min) == 5
        assert len(intersection.joint_position_max) == 5
        assert len(intersection.joint_velocity_max) == 5
        assert len(intersection.joint_torque_max) == 5

    def test_joint_velocity_is_pre_multiplied_by_speed_factor(self) -> None:
        # max_joint_speed_factor defaults to 0.7; toy robot's velocity_limit=4.5.
        robot = _toy_robot(velocity_limit=4.5)
        intersection = compute_intersection(robot, None)
        for v in intersection.joint_velocity_max:
            assert math.isclose(v, 4.5 * 0.7)

    def test_real_so100_intersection_no_skill(self) -> None:
        robot = _so100()
        intersection = compute_intersection(robot, None)
        assert intersection.robot_name == "so100_follower"
        # SO-100 has 6 actuated joints (5 arm + 1 gripper).
        assert intersection.n_dof == 6
        # From robots/so100_follower/robot.yaml: max_force_n=10.0.
        assert intersection.max_force_n == 10.0
        # Workspace box from the manifest.
        assert intersection.workspace_box_min_xyz == (-0.4, -0.4, 0.0)
        assert intersection.workspace_box_max_xyz == (0.4, 0.4, 0.6)

    def test_missing_joint_limits_become_inf(self) -> None:
        robot = _toy_robot(pos_limits=None, velocity_limit=None, effort_limit=None)
        intersection = compute_intersection(robot, None)
        for lo, hi, v, t in zip(
            intersection.joint_position_min,
            intersection.joint_position_max,
            intersection.joint_velocity_max,
            intersection.joint_torque_max,
            strict=True,
        ):
            assert math.isinf(lo) and lo < 0
            assert math.isinf(hi) and hi > 0
            assert math.isinf(v)
            assert math.isinf(t)


class TestDeployEnvelope:
    def test_partial_deploy_envelope_keeps_robot_siblings(self) -> None:
        robot = _toy_robot(max_force_n=50.0, max_ee_speed=0.2)
        deploy = SafetyEnvelope(max_force_n=10.0)
        merged = merge_deploy_envelope(robot.safety, deploy)
        assert merged.max_force_n == 10.0
        assert merged.max_ee_speed_m_s == 0.2

    def test_deploy_loosen_rejected(self) -> None:
        robot = _toy_robot(max_force_n=10.0)
        with pytest.raises(ROSConfigError, match="deploy envelope"):
            merge_deploy_envelope(robot.safety, SafetyEnvelope(max_force_n=20.0))

    @pytest.mark.parametrize(
        "fields",
        [
            {"workspace_box_min_xyz": None, "workspace_box_max_xyz": None},
            {"workspace_box_min_xyz": None},
            {"workspace_box_max_xyz": None},
        ],
        ids=["both", "min", "max"],
    )
    def test_a_null_box_cannot_remove_the_robot_box(self, fields: dict[str, None]) -> None:
        robot = RobotDescription.from_yaml(str(_REPO_ROOT / "robots/so101_follower/robot.yaml"))
        assert robot.safety.workspace_box_min_xyz is not None
        with pytest.raises(ROSConfigError, match="deploy envelope sets workspace_box"):
            merge_deploy_envelope(robot.safety, SafetyEnvelope.model_validate(fields))

    def test_a_null_box_is_accepted_where_the_robot_has_none(self) -> None:
        robot = RobotDescription.from_yaml(str(_REPO_ROOT / "robots/so101_follower/robot.yaml"))
        boxless = robot.safety.model_copy(
            update={"workspace_box_min_xyz": None, "workspace_box_max_xyz": None}
        )
        deploy = SafetyEnvelope(workspace_box_min_xyz=None, workspace_box_max_xyz=None)
        assert merge_deploy_envelope(boxless, deploy).workspace_box_min_xyz is None

    def test_robot_deploy_skill_box_intersects_componentwise(self) -> None:
        robot = _toy_robot(workspace_min=(-1.0, -1.0, 0.0), workspace_max=(1.0, 1.0, 1.0))
        deploy = SafetyEnvelope(
            workspace_box_min_xyz=(-0.5, -0.2, 0.0),
            workspace_box_max_xyz=(0.8, 0.7, 0.9),
        )
        skill = _skill_with_envelope(
            {
                "workspace_box_min_xyz": [-0.4, -0.8, 0.1],
                "workspace_box_max_xyz": [0.6, 0.3, 0.8],
            }
        )
        intersection = compute_intersection(robot, skill, deploy=deploy)
        assert intersection.workspace_box_min_xyz == (-0.4, -0.2, 0.1)
        assert intersection.workspace_box_max_xyz == (0.6, 0.3, 0.8)


class TestExtraAllowedCollisionPairs:
    def test_adds_and_dedupes_pairs(self) -> None:
        params = {
            "self_collision_enabled": True,
            "collision_link_names": ["base", "upper", "forearm"],
            "collision_allowed_pairs": [0, 1],
        }
        out = merge_extra_allowed_pairs(params, [("forearm", "upper"), ("upper", "base")])
        assert out["collision_allowed_pairs"] == [0, 1, 1, 2]

    def test_unknown_link_rejected(self) -> None:
        params = {
            "self_collision_enabled": True,
            "collision_link_names": ["base"],
            "collision_allowed_pairs": [],
        }
        with pytest.raises(ROSConfigError, match="valid collision links"):
            merge_extra_allowed_pairs(params, [("base", "missing")])

    def test_no_geometry_is_noop(self) -> None:
        params = {"self_collision_enabled": False}
        assert merge_extra_allowed_pairs(params, [("a", "b")]) == params


# ── compute_intersection: tighter skill ─────────────────────────────────────


class TestIntersectionTighterSkill:
    def test_tighter_max_force_wins(self) -> None:
        robot = _toy_robot(max_force_n=50.0)
        skill = _skill_with_envelope({"max_force_n": 20.0})
        intersection = compute_intersection(robot, skill)
        assert intersection.max_force_n == 20.0
        assert intersection.rskill_id == "openral/rskill-test-skill"
        assert intersection.rskill_revision == "0.1.0"

    def test_tighter_max_ee_speed_wins(self) -> None:
        robot = _toy_robot(max_ee_speed=1.0)
        skill = _skill_with_envelope({"max_ee_speed_m_s": 0.2})
        intersection = compute_intersection(robot, skill)
        assert intersection.max_ee_speed_m_s == 0.2

    def test_tighter_workspace_box_wins(self) -> None:
        robot = _toy_robot(
            workspace_min=(-1.0, -1.0, 0.0),
            workspace_max=(1.0, 1.0, 1.0),
        )
        skill = _skill_with_envelope(
            {
                "workspace_box_min_xyz": [-0.3, -0.3, 0.1],
                "workspace_box_max_xyz": [0.3, 0.3, 0.8],
            }
        )
        intersection = compute_intersection(robot, skill)
        assert intersection.workspace_box_min_xyz == (-0.3, -0.3, 0.1)
        assert intersection.workspace_box_max_xyz == (0.3, 0.3, 0.8)

    def test_tighter_speed_factor_is_propagated_to_per_joint_velocity(self) -> None:
        # Robot factor 0.7, skill 0.4 → joint_velocity_max scaled by 0.4.
        robot = _toy_robot(velocity_limit=4.5)
        skill = _skill_with_envelope({"max_joint_speed_factor": 0.4})
        intersection = compute_intersection(robot, skill)
        for v in intersection.joint_velocity_max:
            assert math.isclose(v, 4.5 * 0.4)

    def test_skill_setting_deadman_only_tightens_logical_or(self) -> None:
        # robot=False, skill=True → required (OR).
        robot = _toy_robot(deadman=False)
        skill = _skill_with_envelope({"deadman_required": True})
        intersection = compute_intersection(robot, skill)
        assert intersection.deadman_required is True


# ── compute_intersection: loosening rejected ────────────────────────────────


class TestLooseningRejected:
    def test_max_force_loosening_rejected(self) -> None:
        robot = _toy_robot(max_force_n=10.0)
        skill = _skill_with_envelope({"max_force_n": 100.0})
        with pytest.raises(ROSConfigError, match="max_force_n"):
            compute_intersection(robot, skill)

    def test_max_ee_speed_loosening_rejected(self) -> None:
        robot = _toy_robot(max_ee_speed=0.5)
        skill = _skill_with_envelope({"max_ee_speed_m_s": 5.0})
        with pytest.raises(ROSConfigError, match="max_ee_speed_m_s"):
            compute_intersection(robot, skill)

    def test_workspace_loosening_on_min_rejected(self) -> None:
        robot = _toy_robot(
            workspace_min=(-0.4, -0.4, 0.0),
            workspace_max=(0.4, 0.4, 0.6),
        )
        skill = _skill_with_envelope(
            {
                "workspace_box_min_xyz": [-1.0, -0.4, 0.0],  # Loose on x.
                "workspace_box_max_xyz": [0.4, 0.4, 0.6],
            }
        )
        with pytest.raises(ROSConfigError, match="workspace_box_min_xyz"):
            compute_intersection(robot, skill)

    def test_workspace_loosening_on_max_rejected(self) -> None:
        robot = _toy_robot(
            workspace_min=(-0.4, -0.4, 0.0),
            workspace_max=(0.4, 0.4, 0.6),
        )
        skill = _skill_with_envelope(
            {
                "workspace_box_min_xyz": [-0.4, -0.4, 0.0],
                "workspace_box_max_xyz": [0.4, 0.4, 99.0],  # Loose on z-max.
            }
        )
        with pytest.raises(ROSConfigError, match="workspace_box_max_xyz"):
            compute_intersection(robot, skill)

    def test_deadman_clear_rejected(self) -> None:
        # robot=True, skill=False → loosening.
        robot = _toy_robot(deadman=True)
        skill = _skill_with_envelope({"deadman_required": False})
        with pytest.raises(ROSConfigError, match="deadman_required"):
            compute_intersection(robot, skill)

    def test_workspace_half_set_rejected(self) -> None:
        robot = _toy_robot()
        skill = _skill_with_envelope(
            {"workspace_box_min_xyz": [-0.3, -0.3, 0.0]}  # No max.
        )
        with pytest.raises(ROSConfigError, match="both must be set together"):
            compute_intersection(robot, skill)

    @pytest.mark.parametrize("corner", ["workspace_box_min_xyz", "workspace_box_max_xyz"])
    def test_a_lone_corner_is_refused_when_the_robot_has_no_box(self, corner: str) -> None:
        # The kernel enforces a box only with both corners: a lone one bounded nothing.
        boxless = _toy_robot(workspace_min=None, workspace_max=None)
        lone = SafetyEnvelope.model_validate({corner: [0.1, 0.1, 0.1]})
        half = boxless.model_copy(update={"safety": lone})
        with pytest.raises(ROSConfigError, match="must be set together"):
            compute_intersection(half, None)
        with pytest.raises(ROSConfigError, match="must be set together"):
            compute_intersection(boxless, None, deploy=lone)
        with pytest.raises(ROSConfigError, match="must be set together"):
            compute_intersection(boxless, _skill_with_envelope({corner: [0.1, 0.1, 0.1]}))

    def test_an_inverted_box_is_refused(self) -> None:
        robot = _toy_robot(workspace_min=(0.0, 0.0, 0.9), workspace_max=(0.4, 0.4, 0.6))
        with pytest.raises(ROSConfigError, match="min <= max"):
            compute_intersection(robot, None)


class TestUnusableLimitsAreRefusedAtLoad:
    """A NaN limit never trips ``value > limit``: the manifest that carries one must not load."""

    @staticmethod
    def _manifest() -> dict[str, Any]:
        raw = yaml.safe_load((_REPO_ROOT / "robots/ur5e/robot.yaml").read_text())
        assert isinstance(raw, dict)
        return raw

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("position_limits", [math.nan, 1.0]),
            ("position_limits", [-1.0, math.nan]),
            ("position_limits", [1.0, -1.0]),
            ("velocity_limit", math.nan),
            ("velocity_limit", -1.0),
            ("effort_limit", math.nan),
            ("origin_xyz", [0.0, math.nan, 0.0]),
            ("origin_rpy", [math.inf, 0.0, 0.0]),
            ("axis_xyz", [0.0, 0.0, math.nan]),
        ],
    )
    def test_joint(self, field: str, value: object) -> None:
        raw = self._manifest()
        RobotDescription.model_validate(raw)
        raw["joints"][1][field] = value
        with pytest.raises(ValidationError, match=field):
            RobotDescription.model_validate(raw)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("workspace_box_min_xyz", [0.0, 0.0, math.nan]),
            ("max_ee_speed_m_s", math.nan),
            ("max_ee_speed_m_s", -0.1),
            ("max_joint_speed_factor", math.nan),
            ("max_torque_nm", math.nan),
            ("max_cartesian_step_m", math.nan),
            ("self_collision_margin_m", math.nan),
        ],
    )
    def test_envelope(self, field: str, value: object) -> None:
        raw = self._manifest()
        raw["safety"][field] = value
        with pytest.raises(ValidationError, match=field):
            RobotDescription.model_validate(raw)

    def test_an_infinite_limit_still_means_no_bound(self) -> None:
        raw = self._manifest()
        raw["joints"][1]["position_limits"] = [-math.inf, math.inf]
        raw["joints"][1]["velocity_limit"] = math.inf
        robot = RobotDescription.model_validate(raw)
        params = kernel_params_from_envelope(compute_intersection(robot, None))
        assert params["joint_velocity_max"][1] == math.inf  # type: ignore[index]  # reason: the param dict is typed object


# ── kernel_params_from_envelope ─────────────────────────────────────────────


class TestKernelParamsFromEnvelope:
    """The Python → C++-kernel-ROS-params converter.

    Legacy ``write_envelope_file``/``load_envelope_files`` (flattened the
    envelope to a YAML file the kernel slurped) were removed with this contract.
    Exactly one transport now: per-field ROS parameters.
    """

    @pytest.mark.parametrize(
        "field",
        ["joint_position_min", "joint_position_max", "joint_velocity_max", "joint_torque_max"],
    )
    def test_a_nan_joint_limit_is_refused(self, field: str) -> None:
        intersection = compute_intersection(_toy_robot(), None)
        broken = dataclasses.replace(intersection, **{field: (1.0, math.nan, 1.0)})
        with pytest.raises(ValueError, match="NaN limit"):
            kernel_params_from_envelope(broken)

    def test_round_trips_robot_ceiling(self) -> None:
        robot = _toy_robot()
        intersection = compute_intersection(robot, None)
        params = kernel_params_from_envelope(intersection)
        assert params["n_dof"] == 3
        assert params["robot_name"] == "toy_robot"
        assert params["joint_position_min"] == list(intersection.joint_position_min)
        assert params["joint_position_max"] == list(intersection.joint_position_max)
        assert params["joint_velocity_max"] == list(intersection.joint_velocity_max)
        assert params["joint_torque_max"] == list(intersection.joint_torque_max)
        assert params["max_force_n"] == 10.0
        assert params["workspace_box_min_xyz"] == [-0.4, -0.4, 0.0]
        assert params["workspace_box_max_xyz"] == [0.4, 0.4, 0.6]

    def test_inf_joint_limits_pass_through(self) -> None:
        """Unbounded joints (no manifest limit) become ±inf — kernel reads as
        ``no enforcement on this joint``."""
        robot = _toy_robot(pos_limits=None, velocity_limit=None, effort_limit=None)
        intersection = compute_intersection(robot, None)
        params = kernel_params_from_envelope(intersection)
        for v in cast(list[float], params["joint_position_max"]):
            assert math.isinf(v) and v > 0
        for v in cast(list[float], params["joint_position_min"]):
            assert math.isinf(v) and v < 0

    def test_workspace_box_omitted_when_unset(self) -> None:
        """No workspace box → keys absent; launch_ros rejects empty
        ``double_array`` parameters, so omission is the contract."""
        robot = _toy_robot(workspace_min=None, workspace_max=None)
        intersection = compute_intersection(robot, None)
        params = kernel_params_from_envelope(intersection)
        assert "workspace_box_min_xyz" not in params
        assert "workspace_box_max_xyz" not in params

    def test_cartesian_step_bounds_pass_through(self) -> None:
        """max_cartesian_step_m/_rad reach the kernel params."""
        robot = _toy_robot()
        robot.safety.max_cartesian_step_m = 0.05
        robot.safety.max_cartesian_step_rad = 0.2
        intersection = compute_intersection(robot, None)
        params = kernel_params_from_envelope(intersection)
        assert params["max_cartesian_step_m"] == 0.05
        assert params["max_cartesian_step_rad"] == 0.2

    def test_cartesian_step_bounds_default_to_unbounded(self) -> None:
        robot = _toy_robot()  # no max_cartesian_step_* declared
        intersection = compute_intersection(robot, None)
        params = kernel_params_from_envelope(intersection)
        assert math.isinf(cast(float, params["max_cartesian_step_m"]))
        assert math.isinf(cast(float, params["max_cartesian_step_rad"]))


# ── gripper channels: per end effector, in its own convention ────────────────


def _openarm() -> RobotDescription:
    return RobotDescription.from_yaml(str(_REPO_ROOT / "robots" / "openarm" / "robot.yaml"))


class TestGripperChannels:
    """``gripper_*`` kernel params come from each end effector's command range."""

    def test_each_jaw_keeps_its_own_range_not_the_intersection(self) -> None:
        """OpenArm's jaws are mirrored ([0, 0.785] / [-0.785, 0]); their
        intersection is [0, 0], which would refuse every command."""
        params = kernel_params_from_envelope(compute_intersection(_openarm(), None))
        assert params["gripper_ee_names"] == ["left_gripper", "right_gripper"]
        assert params["gripper_command_min"] == [0.0, -0.7854]
        assert params["gripper_command_max"] == [0.7854, 0.0]

    def test_normalized_convention_supplies_its_own_range(self) -> None:
        robot = RobotDescription.from_yaml(
            str(_REPO_ROOT / "robots" / "panda_mobile" / "robot.yaml")
        )
        params = kernel_params_from_envelope(compute_intersection(robot, None))
        assert params["gripper_ee_names"] == ["panda_gripper"]
        assert params["gripper_command_min"] == [-1.0]
        assert params["gripper_command_max"] == [1.0]

    def test_scene_convention_replaces_the_end_effector_range(self) -> None:
        """LIBERO's robosuite env consumes [-1, 1] on the same Franka whose own
        twin takes [0, 1]."""
        robot = RobotDescription.from_yaml(
            str(_REPO_ROOT / "robots" / "franka_panda" / "robot.yaml")
        )
        own = kernel_params_from_envelope(compute_intersection(robot, None))
        assert (own["gripper_command_min"], own["gripper_command_max"]) == ([0.0], [1.0])
        libero = kernel_params_from_envelope(
            compute_intersection(robot, None, gripper_convention="normalized_close_symmetric")
        )
        assert (libero["gripper_command_min"], libero["gripper_command_max"]) == ([-1.0], [1.0])

    def test_a_physical_scene_convention_is_refused(self) -> None:
        with pytest.raises(ROSConfigError, match="no intrinsic range"):
            compute_intersection(_openarm(), None, gripper_convention="raw_joint_rad")

    def test_robot_without_gripper_channel_omits_the_params(self) -> None:
        params = kernel_params_from_envelope(compute_intersection(_toy_robot(), None))
        assert "gripper_ee_names" not in params

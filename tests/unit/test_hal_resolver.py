"""Unit tests for ``openral_hal.build_hal`` — the single sim/real HAL
construction seam.

The resolver is what makes ``deploy sim`` deterministically build a
**simulation** HAL and ``deploy run`` a **real** HAL, with the choice driven
only by the manifest's ``hal:`` block (never env config). These tests pin:

* sim mode → a simulation HAL (explicit subclass *or* derived ``MujocoArmHAL``);
* real mode → the real-hardware HAL, with ``transport`` kwargs threaded through;
* a robot lacking the requested mode → typed ``ROSCapabilityMismatch``;
* a malformed / unresolvable entrypoint → typed ``ROSConfigError``.

Fixtures are the real ``robots/<id>/robot.yaml`` manifests (CLAUDE.md §1.11 —
no ``"foo"`` placeholders).
"""

from __future__ import annotations

import ast
import copy
import inspect
from pathlib import Path
from typing import cast

import pytest
import structlog.testing
from openral_core import HalEntrypoints, RobotDescription
from openral_core.exceptions import ROSCapabilityMismatch, ROSConfigError
from openral_hal import build_hal
from openral_hal.resolver import (
    HAL_NODE_PARAMETERS,
    HalMode,
    _settings_of,
    refuse_unknown_hal_defaults,
)
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(robot_id: str) -> RobotDescription:
    return RobotDescription.from_yaml(str(REPO_ROOT / "robots" / robot_id / "robot.yaml"))


class TestSimMode:
    """``mode="sim"`` always yields a simulation HAL."""

    def test_explicit_sim_subclass(self) -> None:
        """h1 names ``H1MujocoHAL`` explicitly → that class is built, bound to the manifest."""
        from openral_hal.h1 import H1MujocoHAL

        desc = _load("h1")
        hal = build_hal(desc, mode="sim")
        assert isinstance(hal, H1MujocoHAL)
        assert hal.description is desc

    def test_pure_data_arm_derives_mujoco_arm_hal(self) -> None:
        """franka's ``hal.sim`` is null → the generic ``MujocoArmHAL`` over the manifest."""
        from openral_hal._mujoco_arm import MujocoArmHAL

        desc = _load("franka_panda")
        hal = build_hal(desc, mode="sim")
        assert type(hal) is MujocoArmHAL
        assert hal.description is desc

    def test_derived_mujoco_arm_when_sim_entry_null(self) -> None:
        """so100 leaves ``hal.sim`` null + has a ``sim:`` block → MujocoArmHAL."""
        from openral_hal._mujoco_arm import MujocoArmHAL

        hal = build_hal(_load("so100_follower"), mode="sim")
        assert isinstance(hal, MujocoArmHAL)

    def test_panda_mobile_explicit_sim_without_sim_block(self) -> None:
        """panda_mobile has no ``sim:`` block; the explicit entry is honoured."""
        from openral_hal.panda_mobile import PandaMobileHAL

        hal = build_hal(_load("panda_mobile"), mode="sim")
        assert isinstance(hal, PandaMobileHAL)

    def test_anvil_openarm_v2_derives_from_manifest(self) -> None:
        """The Anvil OpenARM 2.0 manifest has ``hal.sim: null`` → derived ``MujocoArmHAL``.

        Construction is lazy (the pinned MJCF clone happens at connect()),
        so this pins the manifest → HAL seam without any network access.
        """
        from openral_hal._mujoco_arm import MujocoArmHAL

        hal = build_hal(_load("anvil_openarm_v2"), mode="sim")
        assert type(hal) is MujocoArmHAL

    def test_anvil_openarm_v2_threads_manifest_defaults(self) -> None:
        """``hal.parameters.defaults`` reach the constructed HAL (ADR-0029).

        The manifest-driven node relies on build_hal threading these
        kwargs; a silently-dropped default would run the sim with gravity on.
        The manifest pins no ``settle_steps`` (issue #358): the twin derives one
        control period per action at connect, so the pin stays ``None`` here.
        """
        hal = build_hal(_load("anvil_openarm_v2"), mode="sim")
        assert hal._twin.settle_steps_pinned is None  # type: ignore[attr-defined] # reason: sim-only introspection
        assert hal._twin.gravity_enabled is False  # type: ignore[attr-defined] # reason: sim-only introspection


class TestUnknownDriverSettings:
    """A ``hal.parameters.defaults`` key that neither of the robot's HALs takes is refused."""

    @pytest.mark.parametrize("mode", ["sim", "real"])
    @pytest.mark.parametrize(
        "robot_id", ["so101_follower", "ur5e", "openarm", "galaxea_a1", "aloha_bimanual"]
    )
    def test_a_misspelled_key_is_named_with_the_closest_real_one(
        self, robot_id: str, mode: HalMode
    ) -> None:
        robot = _load(robot_id)
        robot.hal.parameters.defaults["staleness_limt_s"] = 0.2
        with pytest.raises(ROSConfigError) as refused:
            build_hal(robot, mode=mode)
        message = str(refused.value)
        assert robot.name in message
        assert "hal.parameters.defaults" in message
        assert "`staleness_limt_s`" in message
        assert "did you mean `staleness_limit_s`?" in message

    def test_a_key_like_no_other_is_answered_with_the_drivers_settings(self) -> None:
        robot = _load("so101_follower")
        robot.hal.parameters.defaults["made_up"] = 1
        with pytest.raises(ROSConfigError, match=r"calibrate_on_connect.*max_relative.*port"):
            refuse_unknown_hal_defaults(robot, mode="real")

    def test_a_composed_robot_takes_only_what_one_of_its_parts_takes(self) -> None:
        robot = _load("openamrobot_v2")
        robot.hal.parameters.defaults["left_can_interface"] = "can0"  # its OpenArm part's
        refuse_unknown_hal_defaults(robot, mode="real")
        robot.hal.parameters.defaults["left_can_interfce"] = "can0"
        with pytest.raises(ROSConfigError, match="did you mean `left_can_interface`"):
            refuse_unknown_hal_defaults(robot, mode="real")

    def test_a_real_driver_that_cannot_load_here_does_not_stop_the_simulation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Its vendor library is missing (``OSError``), and `deploy sim` never runs it."""
        (tmp_path / "openral_broken_driver.py").write_text(
            'import ctypes\nctypes.CDLL("libopenral_no_such_vendor.so")\n', encoding="utf-8"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        robot = _load("so101_follower")
        robot.hal.real = "openral_broken_driver:Hal"
        robot.hal.parameters.defaults["prot"] = "/dev/ttyACM0"
        with structlog.testing.capture_logs() as logs:
            refuse_unknown_hal_defaults(robot, mode="sim")
        [warned] = [line for line in logs if line["event"] == "hal.settings_not_checked"]
        assert "openral_broken_driver" in warned["reason"][0]
        assert "prot" in warned["settings"]
        # The mode that does run it names the driver and the reason.
        with pytest.raises(ROSConfigError, match=r"openral_broken_driver.*OSError.*no_such_vendor"):
            build_hal(robot, mode="real")

    @pytest.mark.parametrize("error", ["OSError", "ImportError"])
    def test_a_real_run_does_not_start_with_a_setting_nobody_could_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
    ) -> None:
        """The driver ran on ``/dev/ttyUSB0``: ``prot`` might have been the other driver's."""
        module = f"openral_no_load_{error.lower()}"
        (tmp_path / f"{module}.py").write_text(f"raise {error}('gone')\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        robot = _load("so101_follower")
        robot.hal.sim = f"{module}:Hal"
        build_hal(robot, mode="real")  # nothing is in doubt: the real driver takes every key
        robot.hal.parameters.defaults["prot"] = "/dev/ttyACM0"
        with pytest.raises(ROSConfigError, match=rf"`prot` \(did you mean `port`\?\).*{module}"):
            build_hal(robot, mode="real")

    def test_a_real_run_needs_each_part_of_the_robots_file_also_a_replaced_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The launch reads their classes (``hal_needs_whole_joint_rows``)."""
        (tmp_path / "openral_no_load_part.py").write_text("raise OSError('gone')\n", "utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        robot = _load("openamrobot_v2")
        own = cast("list[dict[str, object]]", robot.hal.parameters.defaults["parts"])
        parts = copy.deepcopy(own)
        own[0]["entry"] = "openral_no_load_part:Hal"
        with pytest.raises(ROSConfigError, match=r"defaults\.parts does not load.*no_load_part"):
            refuse_unknown_hal_defaults(robot, {"parts": parts}, mode="real")
        refuse_unknown_hal_defaults(robot, {"parts": parts}, mode="sim")

    def test_a_misspelled_node_parameter_gets_the_right_name(self) -> None:
        with pytest.raises(ROSConfigError, match=r"--hal holds .*mean `viewer_enabled`\?"):
            refuse_unknown_hal_defaults(
                _load("so101_follower"), {"viewer_enabeld": False}, mode="sim"
            )

    def test_the_node_parameters_are_those_the_node_declares(self) -> None:
        """A name missing here would refuse a good ``--hal``; one too many would hide a typo."""
        source = (REPO_ROOT / "python/hal/src/openral_hal/lifecycle.py").read_text("utf-8")
        declared = set()
        for call in ast.walk(ast.parse(source)):
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
                continue
            if call.func.attr == "declare_parameter":
                declared.add(ast.literal_eval(call.args[0]))
            elif call.func.attr == "declare_parameters" and isinstance(call.args[1], ast.List):
                pairs = [pair for pair in call.args[1].elts if isinstance(pair, ast.Tuple)]
                declared |= {ast.literal_eval(pair.elts[0]) for pair in pairs}
        to_the_driver = {"port", "robot_ip", "fci_ip", "id", "calibration_dir", "walking_enabled"}
        assert to_the_driver < declared
        assert declared - to_the_driver == HAL_NODE_PARAMETERS

    def test_a_hal_without_a_readable_signature_is_not_checked(self) -> None:
        with pytest.raises(ValueError, match="no signature"):
            inspect.signature(dict)
        assert _settings_of(dict) == (set(), True)

    @pytest.mark.parametrize(
        "robot_id", sorted(p.parent.name for p in (REPO_ROOT / "robots").glob("*/robot.yaml"))
    )
    def test_every_shipped_robot_holds_only_settings_a_hal_takes(self, robot_id: str) -> None:
        refuse_unknown_hal_defaults(_load(robot_id), mode="real")


class TestRealMode:
    """``mode="real"`` builds the real-hardware HAL and threads ``transport``."""

    def test_real_hal_with_description_arg(self) -> None:
        """ur5e's real HAL takes ``description`` positionally + ``robot_ip``."""
        from openral_hal.ur_real import UR5eRealHAL

        hal = build_hal(_load("ur5e"), mode="real", transport={"robot_ip": "192.168.1.10"})
        assert isinstance(hal, UR5eRealHAL)

    def test_real_hal_with_transport_kwargs(self) -> None:
        """so100's real HAL takes a serial ``port`` via transport."""
        from openral_hal.so100_follower import SO100FollowerHAL

        hal = build_hal(_load("so100_follower"), mode="real", transport={"port": "/dev/ttyUSB0"})
        assert isinstance(hal, SO100FollowerHAL)


class TestMissingMode:
    """A robot that lacks the requested mode raises ``ROSCapabilityMismatch``."""

    def test_sim_only_robot_has_no_real_hal(self) -> None:
        with pytest.raises(ROSCapabilityMismatch, match="rizon4"):
            build_hal(_load("rizon4"), mode="real")

    @pytest.mark.parametrize("robot_id", ["franka_panda", "sawyer"])
    def test_a_simulation_only_robot_is_refused_in_real_mode(self, robot_id: str) -> None:
        """Its adapter exists but was never run on an arm; every real path builds here."""
        with pytest.raises(ROSCapabilityMismatch, match="simulation only"):
            build_hal(_load(robot_id), mode="real", transport={"fci_ip": "172.16.0.2"})

    def test_real_only_robot_has_no_sim_hal(self) -> None:
        with pytest.raises(ROSCapabilityMismatch, match="sawyer"):
            build_hal(_load("sawyer"), mode="sim")


class TestBadEntrypoint:
    """A malformed or unresolvable entrypoint raises ``ROSConfigError``."""

    def test_unresolvable_module(self) -> None:
        desc = _load("ur5e").model_copy(
            update={"hal": HalEntrypoints(real="openral_hal.does_not_exist:Nope")}
        )
        with pytest.raises(ROSConfigError, match="does_not_exist"):
            build_hal(desc, mode="real")

    def test_malformed_entry_no_colon(self) -> None:
        # Refused when the manifest loads (check_code_ref), before any build_hal.
        with pytest.raises(ValidationError, match="malformed"):
            HalEntrypoints(real="openral_hal.ur_real.UR5eRealHAL")


class TestHalJointStatesTopic:
    """``hal_joint_states_topic`` — the Python nodes' JointState topic, derived from the HAL.

    A real ros2_control arm's ``/joint_states`` is the broadcaster's full-rate
    stream; the runtime reads the HAL's rate-limited ``~/joint_states`` instead.
    Every other HAL publishes ``/joint_states`` itself and keeps the default.
    """

    @pytest.mark.parametrize("robot_id", ["ur5e", "ur10e", "franka_panda", "sawyer", "openarm"])
    def test_real_ros2_control_arm_reads_the_hal_republish(self, robot_id: str) -> None:
        from openral_hal import hal_joint_states_topic

        node = f"openral_hal_{robot_id}"
        topic = hal_joint_states_topic(_load(robot_id), mode="real", hal_node_name=node)
        assert topic == f"/{node}/joint_states"

    @pytest.mark.parametrize("robot_id", ["so100_follower", "so101_follower", "aloha_bimanual"])
    def test_non_ros2_control_real_hal_keeps_the_default(self, robot_id: str) -> None:
        """Serial SO-100/101 and interbotix ALOHA publish /joint_states themselves."""
        from openral_hal import hal_joint_states_topic

        desc = _load(robot_id)
        assert hal_joint_states_topic(desc, mode="real", hal_node_name="n") is None

    def test_sim_mode_and_sim_only_robot_keep_the_default(self) -> None:
        from openral_hal import hal_joint_states_topic

        assert hal_joint_states_topic(_load("ur5e"), mode="sim", hal_node_name="n") is None
        assert hal_joint_states_topic(_load("pusht_2d"), mode="real", hal_node_name="n") is None

    def test_scene_override_wins(self) -> None:
        from openral_hal import hal_joint_states_topic

        desc = _load("so100_follower")
        got = hal_joint_states_topic(desc, mode="sim", hal_node_name="n", override="/x/js")
        assert got == "/x/js"

    def test_openarm_bench_needs_no_pin(self) -> None:
        """The bench scene dropped its hand-written pin; derivation yields the same topic."""
        from openral_core import DeployScene
        from openral_hal import hal_joint_states_topic

        scene = DeployScene.from_yaml(str(REPO_ROOT / "scenes" / "deploy" / "openarm_bench.yaml"))
        assert scene.runtime is not None
        assert scene.runtime.joint_states_topic is None
        assert scene.robot_id is not None
        topic = hal_joint_states_topic(
            _load(scene.robot_id),
            mode="real",
            hal_node_name=f"openral_hal_{scene.robot_id}",
            override=scene.runtime.joint_states_topic,
        )
        assert topic == "/openral_hal_openarm/joint_states"

# SPDX-License-Identifier: Apache-2.0
"""`real_bringup.launch.py` must agree with `OpenArmRealHAL`'s constants.

The launch file's CAN-interface and controller-name defaults are a hand-copied mirror of
`openral_hal.openarm_real`'s private constants (see that module's docstring: the launch file
is what starts the `ros2_control` graph those constants assume is already running). Nothing
else compares the two, so a rename on either side would silently desync — the launch file
would bring up controllers the HAL never talks to, or vice versa, and the arm would simply not
move. Same failure shape `tests/integration/test_openarm_bringup_agreement.py` guards one hop
further out (against `openarm_bringup`'s own controller config); this file guards the hop
between the HAL and the launch file that stands the controllers up.

Pure source-level check — no ROS install, no hardware, no `openarm_bringup` on the ament
prefix path required.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest
from openral_core.exceptions import ROSConfigError

_LAUNCH_PATH = (
    Path(__file__).resolve().parents[2]
    / "packages"
    / "openral_hal_openarm"
    / "launch"
    / "real_bringup.launch.py"
)

try:
    import launch  # noqa: F401
    import launch_ros  # noqa: F401
except ImportError:
    _LAUNCH_AVAILABLE = False
else:
    _LAUNCH_AVAILABLE = True

requires_launch = pytest.mark.skipif(
    not _LAUNCH_AVAILABLE,
    reason="`launch`/`launch_ros` not importable — source a ROS 2 environment",
)


def _launch_constants() -> dict[str, str]:
    """Read the launch file's module-level string constants without importing it.

    Importing would execute `from launch import LaunchDescription`, which needs a sourced
    ROS 2 install — and on a host without one, the package's own `launch/` directory is
    itself picked up as a namespace package named `launch`, so the import fails confusingly
    rather than skipping. Parsing keeps this drift guard running everywhere, including CI,
    which is the point of having it: a rename on either side must fail the build, not skip.
    """
    tree = ast.parse(_LAUNCH_PATH.read_text())
    return {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name) and isinstance(node.value.value, str)
    }


def _load_launch_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("openarm_real_bringup_launch", _LAUNCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_can_interface_defaults_match_the_hal() -> None:
    """A drifted default here silently points the bringup at the wrong CAN bus."""
    from openral_hal import openarm_real

    constants = _launch_constants()
    assert constants["_LEFT_CAN_INTERFACE"] == openarm_real._LEFT_CAN_INTERFACE
    assert constants["_RIGHT_CAN_INTERFACE"] == openarm_real._RIGHT_CAN_INTERFACE


def test_robot_controller_choice_yields_the_hal_s_controller_names() -> None:
    """Upstream's `robot_controller` arg picks a controller-name *pair*, not a literal name.

    `openarm.bimanual.launch.py` maps `robot_controller="joint_trajectory_controller"` to
    spawning `left_joint_trajectory_controller` / `right_joint_trajectory_controller` — the
    other legal value (`forward_position_controller`) takes `Float64MultiArray`, not the
    `JointTrajectory` messages `OpenArmRealHAL` publishes.
    """
    from openral_hal import openarm_real

    controller = _launch_constants()["_ROBOT_CONTROLLER"]
    assert controller == "joint_trajectory_controller"
    assert f"left_{controller}" == openarm_real._LEFT_ARM_CONTROLLER
    assert f"right_{controller}" == openarm_real._RIGHT_ARM_CONTROLLER


@requires_launch
def test_generates_a_launch_description_declaring_both_can_args() -> None:
    module = _load_launch_module()
    description = module.generate_launch_description()
    entities = description.entities
    arg_names = {e.name for e in entities if e.__class__.__name__ == "DeclareLaunchArgument"}
    assert arg_names == {"left_can_interface", "right_can_interface"}


@requires_launch
@pytest.mark.parametrize("built", ["patched", "unpatched", "missing"])
def test_refuses_a_plugin_that_moves_the_arms_on_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, built: str
) -> None:
    """The vendor plugin drives both arms to zero unless it was built with patches/0002.

    The library itself is read: with ``colcon build --symlink-install`` every installed text file
    is the source's, so it shows a patch that nobody compiled.
    """
    from launch import LaunchContext
    from launch.actions import OpaqueFunction

    index = tmp_path / "share/ament_index/resource_index/packages"
    index.mkdir(parents=True)
    (index / "openarm_hardware").touch()
    if built != "missing":
        log = "activated, holding its present pose" if built == "patched" else "activated"
        library = tmp_path / "lib/libopenarm_hardware.so"
        library.parent.mkdir()
        library.write_bytes(b"\x7fELF\0OpenArm V10 " + log.encode() + b"\0")
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path))
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")

    entities = _load_launch_module().generate_launch_description().entities
    gates = [e for e in entities if isinstance(e, OpaqueFunction)]
    # Both gates come before the vendor include, or the refusal would be too late.
    assert gates == entities[2:-1]
    if built == "patched":
        for gate in gates:
            gate.execute(LaunchContext())
    else:
        with pytest.raises(ROSConfigError, match="0002-openarm-hardware-hold-present-pose"):
            for gate in gates:
                gate.execute(LaunchContext())


def test_the_gate_looks_for_a_text_that_only_the_patched_plugin_has() -> None:
    patch = (
        _LAUNCH_PATH.parents[1]
        / "patches/0002-openarm-hardware-hold-present-pose-on-activate.patch"
    ).read_text()
    code = patch[patch.index("diff --git") :]
    text = _launch_constants()["_HOLDS_ITS_POSE"]
    assert [line[0] for line in code.splitlines() if text in line] == ["+"]

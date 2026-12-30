# SPDX-License-Identifier: Apache-2.0
"""The patched OpenArm plugin holds the present pose when it is activated.

Applies ``packages/openral_hal_openarm/patches/0002-…`` to the vendor source pinned in
``deps.repos``, builds the real ``openarm_hardware`` plugin and ``openarm_can`` with only the
SocketCAN socket replaced by a bus in memory (``openarm_hold/fake_can_bus.cpp``), and drives the
plugin through its ros2_control lifecycle. The unpatched plugin is built too, so the test also
shows what the patch prevents.

The vendor sources come from GitHub at the pinned commits, or from existing clones named by
``OPENRAL_OPENARM_ROS2_SRC`` / ``OPENRAL_OPENARM_CAN_SRC``. Skips without them, a compiler, or
ros2_control's ``hardware_interface``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PKG = _REPO_ROOT / "packages" / "openral_hal_openarm"
_PATCH = _PKG / "patches" / "0002-openarm-hardware-hold-present-pose-on-activate.patch"
_HARNESS = Path(__file__).parent / "openarm_hold"
_SOURCES = {"openarm_ros2": "OPENRAL_OPENARM_ROS2_SRC", "openarm_can": "OPENRAL_OPENARM_CAN_SRC"}


def _checkout(name: str, dest: Path) -> Path:
    """The pinned commit of one vendor repo, as a fresh checkout."""
    pin = yaml.safe_load((_PKG / "deps.repos").read_text())["repositories"][name]
    origin = os.environ.get(_SOURCES[name]) or pin["url"]
    git = ["git", "-C", str(dest)]
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    fetch = subprocess.run(
        [*git, "fetch", "-q", "--depth", "1", origin, pin["version"]],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    if fetch.returncode:
        pytest.skip(f"{name} source not reachable: {fetch.stderr.strip()[-200:]}")
    subprocess.run([*git, "checkout", "-q", "FETCH_HEAD"], check=True)
    return dest


@pytest.fixture(scope="module")
def vendor(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("openarm_vendor")
    upstream = _checkout("openarm_ros2", root / "upstream")
    patched = root / "patched"
    shutil.copytree(upstream, patched)
    subprocess.run(["git", "-C", str(patched), "apply", str(_PATCH)], check=True)
    return {
        "upstream": upstream,
        "patched": patched,
        "can": _checkout("openarm_can", root / "can"),
    }


@pytest.fixture(scope="module")
def binaries(vendor: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    prefixes = os.environ.get("AMENT_PREFIX_PATH", "").split(":")
    if not any((Path(p) / "share/hardware_interface/cmake").is_dir() for p in prefixes if p):
        pytest.skip("hardware_interface (ros2_control) is not on AMENT_PREFIX_PATH")
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")
    built = {}
    for name in ("upstream", "patched"):
        build = tmp_path_factory.mktemp(f"build_{name}")
        for command in (
            [
                *("cmake", "-S", str(_HARNESS), "-B", str(build)),
                f"-DOPENARM_ROS2={vendor[name]}",
                f"-DOPENARM_CAN={vendor['can']}",
                f"-DCMAKE_PREFIX_PATH={';'.join(p for p in prefixes if p)}",
            ],
            ["cmake", "--build", str(build), "-j2"],
        ):
            done = subprocess.run(command, capture_output=True, text=True, timeout=400, check=False)
            assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
        built[name] = build / "openarm_hold"
    return built


def _run(binary: Path, case: str, can_fd: str = "true") -> tuple[dict[str, float], str]:
    done = subprocess.run(
        [str(binary), case, can_fd], capture_output=True, text=True, timeout=60, check=True
    )
    pairs = (line.split() for line in done.stdout.splitlines())
    values = {p[0]: float(p[1]) for p in pairs if len(p) == 2 and p[1][0].isdigit()}
    return values, done.stdout + done.stderr


def test_the_patch_applies_to_the_pinned_vendor_source(vendor: dict[str, Path]) -> None:
    source = "openarm_hardware/src/openarm_simple_hardware.cpp"
    assert "return_to_zero" in (vendor["upstream"] / source).read_text()
    assert "return_to_zero" not in (vendor["patched"] / source).read_text()
    head = subprocess.run(
        ["git", "-C", str(vendor["upstream"]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert f"Base: enactic/openarm_ros2 @ {head}" in _PATCH.read_text()


def test_upstream_moves_the_arm_to_zero(binaries: dict[str, Path]) -> None:
    """What the patch prevents: joint 4 stands at 1.2 rad, and upstream drives it to 0."""
    values, _ = _run(binaries["upstream"], "hold")
    assert values["max_travel"] > 1.0


@pytest.mark.parametrize("can_fd", ["true", "false"])
@pytest.mark.parametrize("case", ["hold", "moved_by_hand"])
def test_activation_holds_the_present_pose(
    binaries: dict[str, Path], case: str, can_fd: str
) -> None:
    """Also after a deactivation during which someone moved the limp arm."""
    values, _ = _run(binaries["patched"], case, can_fd)
    assert values["activated"] == 1
    assert values["motors_enabled"] == 8
    assert values["mit_frames"] > 800
    assert values["max_travel"] < 0.002  # one encoder count is 0.0004 rad


@pytest.mark.parametrize("can_fd", ["true", "false"])
@pytest.mark.parametrize("case", ["never_answers", "went_silent"])
def test_a_joint_that_does_not_answer_stops_activation_before_any_enable(
    binaries: dict[str, Path], case: str, can_fd: str
) -> None:
    """``went_silent`` answered during configure, so the library still holds a position."""
    values, output = _run(binaries["patched"], case, can_fd)
    assert values["activated"] == 0
    assert values["enable_frames"] == 0
    assert values["mit_frames"] == 0
    assert "joint4: no position from its motor" in output


def test_a_motor_lost_right_after_enable_disables_all(binaries: dict[str, Path]) -> None:
    values, output = _run(binaries["patched"], "silent_after_enable")
    assert values["activated"] == 0
    assert values["enable_frames"] == 8
    assert values["motors_enabled"] == 0
    assert "Not every motor on openarm_left holds" in output
    assert "may keep its torque: cut motor power" in output  # it may not have heard the disable


def test_a_refused_activation_names_a_motor_that_still_has_torque(
    binaries: dict[str, Path],
) -> None:
    """It is left as it is: cutting it would drop an arm that nobody supports."""
    values, output = _run(binaries["patched"], "enabled_before")
    assert values["activated"] == 0
    assert values["enable_frames"] == 0
    assert values["motors_enabled"] == 1
    assert "joint3: its motor on openarm_left is still enabled from before" in output
    assert "This start enabled no motor on openarm_left. The other arm may be holding" in output


def test_a_motor_with_a_fault_is_refused_before_any_enable(binaries: dict[str, Path]) -> None:
    """Found only after enable, the way back disables all, also the joints that were holding."""
    values, output = _run(binaries["patched"], "fault_beside_enabled")
    assert values["activated"] == 0
    assert values["enable_frames"] == 0
    assert values["motors_enabled"] == 1
    assert "joint4: its motor on openarm_left answers with status D" in output
    assert "joint3: its motor on openarm_left is still enabled from before" in output


def test_a_motor_that_answers_without_torque_disables_all(binaries: dict[str, Path]) -> None:
    """Its joint would drop when the supports are lowered."""
    values, output = _run(binaries["patched"], "stays_disabled")
    assert values["activated"] == 0
    assert values["motors_enabled"] == 0
    assert "joint4: its motor on openarm_left answers with status 0" in output


def test_nothing_is_commanded_before_activation(binaries: dict[str, Path]) -> None:
    upstream, _ = _run(binaries["upstream"], "write_before_activate")
    patched, _ = _run(binaries["patched"], "write_before_activate")
    assert upstream["mit_before_enable"] > 0
    assert patched["mit_before_enable"] == 0

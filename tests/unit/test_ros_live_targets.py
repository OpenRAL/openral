"""Guard: every test that needs ROS 2 is listed in ros_live_tests.sh.

``scripts/ros_live_tests.sh`` is the ONLY runner of the ROS-gated tests (the
docker-build workflow execs it; test-selective has no rclpy, so they skip there).
A gated file missing from its lists therefore runs on NO CI surface. This test
makes that drift a unit-test failure instead of a silent coverage hole.

Run with:
    uv run pytest tests/unit/test_ros_live_targets.py -v
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.unit.conftest import _script_targets

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "ros_live_tests.sh"
_DOCKER_BUILD = _REPO_ROOT / ".github" / "workflows" / "docker-build.yml"
_DOCKERFILE = _REPO_ROOT / "docker" / "inference" / "Dockerfile.x86"
_DURATIONS = _REPO_ROOT / "scripts" / "ros_live_durations.txt"


#: How a test file says it needs ROS 2: each of these skips on the test-selective runner.
_ROS_GATE = re.compile(
    r"""OPENRAL_TEST_ROS_LIVE|ROS_DISTRO|_openral_pcl_registration|which\("ros2"\)"""
    r"""|ros_pkg_available\(|hardware_interface|\bsros2_env\b|(?:importorskip|find_spec)\(\s*"(?:rclpy|launch|launch_ros|\w+_msgs|\w+_interfaces)\b"""
)

#: ROS-gated files docker-build cannot run, and why. Not a place for a red test: fix it.
NOT_IN_THE_LIVE_SUITE = {
    "tests/unit/test_runs_off_the_robots_graph.py": (
        "needs no ROS, the unit jobs run it; it only switches the gate off for a child run"
    ),
    "packages/openral_hal_node/test/test_panda_mobile_sensor_bridge_regression.py": "robosuite",
    "packages/openral_rskill_ros/test/test_franka_scene_attach.launch.py": (
        "its process died mid-test in the image; passes on a dev host"
    ),
    "tests/integration/test_aloha_hal_xs_sdk_sim.py": "Interbotix's xs_sdk packages",
    "tests/integration/test_cumotion_moveit_franka.py": "an NVIDIA GPU and cuMotion",
    "tests/integration/test_real_hal_leaves_joint_states_alone.py": "two CAN links",
    "tests/integration/test_unitree_real_hal_ros2_control_live.py": (
        "isaac_ros_deploy, built from packages/openral_hal_unitree/deps.repos"
    ),
    "tests/sim/safety/test_kernel_fridge_layout_pin_start_state.py": "RoboCasa",
    "tests/sim/safety/test_kernel_galaxea_a1_finger_sweep.py": "the `lowering` group",
    "tests/sim/safety/test_kernel_panda_link5_link7.py": "robosuite",
    "tests/sim/test_openarm_hal_mujoco_depth_estimator.py": "a GPU and depth sidecar venvs",
    "tests/sim/test_panda_mobile_hal_robocasa_cameras.py": "RoboCasa",
    "tests/sim/test_panda_mobile_hal_robocasa_scene_inputs.py": "RoboCasa",
    "tests/unit/test_cli_deploy_sim.py": "OPENRAL_DEPLOY_SIM_SMOKE=1; the rest needs no ROS",
    "tests/unit/test_doctor.py": "nothing: it sets ROS_DISTRO itself",
    "tests/unit/test_gstreamer_perception_tee.py": "PyGObject, which left the open image",
    "tests/unit/test_lane_report.py": "nothing: it quotes a skip reason",
    "tests/unit/test_ros_live_targets.py": "nothing: it is this guard",
}


def test_every_ros_gated_test_is_in_the_suite_or_says_why_not() -> None:
    gated = {
        path.relative_to(_REPO_ROOT).as_posix()
        for pattern in ("tests/**/test_*.py", "packages/*/test/test_*.py", "python/*/tests/test_*")
        for path in _REPO_ROOT.glob(pattern)
        if "hil" not in path.parts and _ROS_GATE.search(path.read_text(encoding="utf-8"))
    }
    assert len(gated) > 200, "few ROS-gated tests found -- did a gate's spelling change?"
    targets = _script_targets(_SCRIPT)
    missing = gated - targets - set(NOT_IN_THE_LIVE_SUITE)
    assert not missing, f"these run on NO CI job; add them to {_SCRIPT.name}: {sorted(missing)}"
    assert not targets & set(NOT_IN_THE_LIVE_SUITE)
    stale = set(NOT_IN_THE_LIVE_SUITE) - gated
    assert not stale, f"no longer ROS-gated, or gone: {sorted(stale)}"


def _docker_build_on_push() -> tuple[dict[str, object], list[str]]:
    """docker-build.yml, and the paths whose change on master starts it."""
    workflow = yaml.safe_load(_DOCKER_BUILD.read_text(encoding="utf-8"))
    paths = workflow[True]["push"]["paths"]  # PyYAML parses the bare `on:` key as True
    return workflow, [p for p in paths if not p.startswith("!")]


def test_a_change_to_the_image_or_the_live_suite_starts_docker_build() -> None:
    """A path outside the filter merges without its only ROS run."""
    _, paths = _docker_build_on_push()
    copied = {
        source.rstrip("/")
        for line in re.findall(
            r"^COPY (?!--from)(.+)$", _DOCKERFILE.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
        for source in line.split()[:-1]
    }
    assert {"robots", "rskills", "scenes", "tools", "python", "uv.lock"} <= copied
    inputs = {f"{c}/x" if (_REPO_ROOT / c).is_dir() else c for c in copied}
    suite = {"conftest.py", "tests/conftest.py", "scripts/ros_live_tests.sh"}
    for path in sorted(inputs | suite | _script_targets(_SCRIPT)):
        assert any(fnmatch.fnmatch(path, glob) for glob in paths), (
            f"{path} is outside docker-build's paths filter"
        )


def test_a_push_to_master_does_not_cancel_the_run_before_it() -> None:
    """12 of 40 master runs were cancelled by the next merge, live-ROS failures included."""
    workflow, _ = _docker_build_on_push()
    concurrency = workflow["concurrency"]
    assert isinstance(concurrency, dict)
    assert concurrency["cancel-in-progress"] == "${{ github.ref != 'refs/heads/master' }}"


def test_every_kernel_launch_test_is_in_targets() -> None:
    """``colcon test`` runs only the gtests, so a launch test missing here runs nowhere."""
    launch = _REPO_ROOT / "cpp" / "openral_safety_kernel" / "test" / "launch"
    found = {p.relative_to(_REPO_ROOT).as_posix() for p in launch.glob("test_*.py")}
    assert found, "no kernel launch tests found: moved?"
    assert not found - _script_targets(_SCRIPT)


def test_targets_only_lists_files_that_exist() -> None:
    stale = {t for t in _script_targets(_SCRIPT) if not (_REPO_ROOT / t).exists()}
    assert not stale, f"TARGETS lists files that do not exist: {sorted(stale)}"


def _selection(shard: str | None) -> list[str]:
    """The files the script runs under ``OPENRAL_LIVE_SHARD=shard`` (unset for None).

    ``OPENRAL_LIVE_LIST=1`` prints the selection the script would hand to pytest and
    stops, through the same selection code a real run takes. The unit here is that
    selection: the tests themselves run in docker-build's live lane, so this is no
    substitute for running them (CLAUDE.md §1.11).
    """
    env = {k: v for k, v in os.environ.items() if k != "OPENRAL_LIVE_SHARD"}
    env["OPENRAL_LIVE_LIST"] = "1"
    if shard is not None:
        env["OPENRAL_LIVE_SHARD"] = shard
    done = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, check=True, timeout=30
    )
    return done.stdout.split()


def _durations() -> dict[str, int]:
    """``scripts/ros_live_durations.txt``: recorded wall seconds per isolated file."""
    rows = (line.split(maxsplit=1) for line in _DURATIONS.read_text(encoding="utf-8").splitlines())
    return {f.strip(): int(c) for c, f in (r for r in rows if r and r[0].isdigit())}


@pytest.mark.parametrize("shards", [1, 3, 4, 7])
def test_the_shards_run_every_target_exactly_once(shards: int) -> None:
    """docker-build runs I/K for every I: together, the unsharded run, nothing twice."""
    run = [t for i in range(1, shards + 1) for t in _selection(f"{i}/{shards}")]
    assert len(run) == len(set(run)), sorted({t for t in run if run.count(t) > 1})
    assert sorted(run) == sorted(_selection(None))
    assert set(run) == _script_targets(_SCRIPT)


def test_the_quiet_tail_is_every_target_with_a_wall_clock_test() -> None:
    marked = {
        t
        for t in _script_targets(_SCRIPT)
        if "pytest.mark.wall_clock" in (_REPO_ROOT / t).read_text(encoding="utf-8")
    }
    assert "tests/sim/safety/test_kernel_latency_soak.py" in marked
    assert sorted(_selection("quiet")) == sorted(marked)


def test_the_shards_split_the_recorded_isolated_time_evenly() -> None:
    """Longest first onto the least-loaded shard: within the longest file of even."""
    cost = _durations()
    loads = [sum(cost.get(t, 0) for t in _selection(f"{i}/4")) for i in range(1, 5)]
    assert max(loads) - min(loads) <= max(cost.values()), loads


@pytest.mark.parametrize("shard", ["0/4", "5/4", "4", "a/b", "1/0", "010/012", "08/10"])
def test_a_malformed_shard_is_refused(shard: str) -> None:
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _selection(shard)
    assert raised.value.returncode == 2

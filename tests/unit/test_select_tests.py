"""Tests for the selective-test tool (``tools/select_tests.py``).

CLAUDE.md §1.11 — these run against the *real* workspace: the real
``python/*/pyproject.toml`` dependency declarations, the real ``tests/`` tree,
and the real ``tools/test_selection.toml``. No fixtures invented, no graph
mocked; if the workspace layout changes in a way that breaks selection, these
fail.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Load tools/select_tests.py as a module (tools/ is not an installed package).
_spec = importlib.util.spec_from_file_location(
    "select_tests", REPO_ROOT / "tools" / "select_tests.py"
)
assert _spec is not None and _spec.loader is not None
select_tests = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = select_tests  # let Pydantic resolve forward refs
_spec.loader.exec_module(select_tests)

CONFIG = select_tests.load_config(REPO_ROOT / "tools" / "test_selection.toml")

# openral_state_adapter is a real leaf of the python/ workspace (depends only on
# openral_core; only the ROS runner imports it) — the "leaf change" fixture below.
_LEAF_PACKAGE_FILE = "python/state_adapter/src/openral_state_adapter/core.py"

# The path literals below make this file a test that "names" most changed paths.
_THIS_FILE = "tests/unit/test_select_tests.py"


def test_config_has_blast_radius_and_ignores() -> None:
    assert "pyproject.toml" in CONFIG.full_run_globs
    assert "uv.lock" in CONFIG.full_run_globs
    assert any(g.startswith("cpp/") for g in CONFIG.ignore_globs)


def test_dependency_graph_reflects_real_workspace() -> None:
    graph = select_tests.build_dependency_graph(REPO_ROOT)
    # hal really depends on core (python/hal/pyproject.toml declares openral-core).
    assert "openral_core" in graph["openral_hal"]
    # core is foundational and depends on no other openral package.
    assert graph["openral_core"] == set()


def test_transitive_dependents_includes_chain() -> None:
    graph = {
        "openral_core": set(),
        "openral_hal": {"openral_core"},
        "openral_runner": {"openral_hal"},
    }
    affected = select_tests.transitive_dependents(graph, {"openral_core"})
    assert affected == {"openral_core", "openral_hal", "openral_runner"}


def test_leaf_package_selects_its_tests_and_its_importers() -> None:
    result = select_tests.select(REPO_ROOT, [_LEAF_PACKAGE_FILE], CONFIG)
    assert not result.full_run
    assert "python/state_adapter/tests" in result.targets
    assert "tests/unit/test_manifest_registry_ids.py" in result.targets
    # The ROS runner imports it, which no pyproject declares.
    assert "openral_rskill_ros" in result.affected_packages
    assert "packages/openral_rskill_ros/test" in result.targets
    assert "openral_hal" not in result.affected_packages
    assert "tests/unit" not in result.targets


def test_core_change_forces_full_run() -> None:
    # core is depended on by every package: its selection is the whole suite,
    # which only the sharded full run can finish inside the CI time box.
    result = select_tests.select(REPO_ROOT, ["python/core/src/openral_core/schemas.py"], CONFIG)
    assert result.full_run
    assert result.full_run_reason is not None
    assert "python/core/src/**" in result.full_run_reason


def test_hal_change_fans_out_widely() -> None:
    result = select_tests.select(REPO_ROOT, ["python/hal/src/openral_hal/sim_attached.py"], CONFIG)
    assert not result.full_run
    # hal is depended on by the runtime / CLI / sim surface, so the affected set is broad.
    assert "openral_hal" in result.affected_packages
    assert "openral_cli" in result.affected_packages
    assert len(result.targets) > 50  # fans out across the top-level tests/ tree
    # every selected target carries a reason (CLAUDE.md §1.4).
    for tgt in result.targets:
        assert result.reasons[tgt]


def test_blast_radius_forces_full_run() -> None:
    result = select_tests.select(REPO_ROOT, ["pyproject.toml"], CONFIG)
    assert result.full_run
    assert result.full_run_reason is not None


def test_a_full_run_covers_every_test_in_the_repo() -> None:
    """A full run used to run ``tests/unit`` only: less than a wide selection."""
    result = select_tests.select(REPO_ROOT, ["uv.lock"], CONFIG)
    tracked = subprocess.run(
        ["git", "ls-files", "*/test_*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert len(tracked) > 900
    roots = tuple(f"{root}/" for root in result.targets)
    # cpp/**/test/launch runs under launch_testing, from test-ros2's ctest.
    missed = [p for p in tracked if not p.startswith((*roots, "cpp/"))]
    assert not missed
    for path in ("python/hal/tests/", "packages/openral_safety/test/", "tests/sim/"):
        assert path.startswith(roots)


def test_ci_runs_a_full_run_through_the_selected_targets() -> None:
    """One job runs both, so its command cannot fall behind the selector again."""
    jobs = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/test-selective.yml").read_text(encoding="utf-8")
    )["jobs"]
    assert set(jobs) == {"select", "core_selected", "select-and-test"}
    assert jobs["core_selected"]["if"] == "needs.select.outputs.any == 'true'"
    shards = [s for s in jobs["core_selected"]["strategy"]["matrix"]["shard"] if s != "isolated"]
    pick = next(s for s in jobs["core_selected"]["steps"] if s.get("id") == "shard")["run"]
    assert f"NR % {len(shards)} == k" in pick
    # 132 files in a shard took up to 12.3 of its 15 minutes: add shards before that returns.
    tracked = subprocess.run(
        ["git", "ls-files", "tests/*/test_*.py", "python/*/test_*.py", "packages/*/test_*.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert len(tracked) / len(shards) <= 100


def test_doc_only_change_selects_nothing() -> None:
    result = select_tests.select(REPO_ROOT, ["docs/architecture/repo-map.md"], CONFIG)
    assert not result.full_run
    assert set(result.targets) <= {_THIS_FILE}


def test_cpp_change_selects_only_the_tests_that_read_cpp() -> None:
    result = select_tests.select(REPO_ROOT, ["cpp/openral_safety_kernel/src/kernel.cpp"], CONFIG)
    assert not result.full_run
    # It compares the kernel's C++ defaults with their Python copies.
    assert "tests/unit/test_perception_caps_mirror.py" in result.targets
    assert len(result.targets) < 20


@pytest.mark.parametrize(
    "changed",
    [
        "deployments/new_cell.yaml",
        "brand_new_dir/model.bin",
        "packages/openral_new_pkg/package.xml",  # several [guards] match it; none observes it
    ],
)
def test_a_path_nothing_observes_forces_a_full_run(changed: str) -> None:
    config = CONFIG.model_copy(update={"extra_triggers": {}})
    named = select_tests.map_test_path_parts(REPO_ROOT)
    named.pop(_THIS_FILE)
    assert not select_tests.find_tests_naming_path(changed, named)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(select_tests, "map_test_path_parts", lambda _root: named)
        result = select_tests.select(REPO_ROOT, [changed], config)
    assert result.full_run
    assert result.full_run_reason == f"unattributed change: {changed}"
    assert result.requirement_targets, "lanes are expanded too (issue #163)"


@pytest.mark.parametrize(
    ("changed", "reader"),
    [
        # Imports of a ROS package from the shared tests/ tree.
        (
            "packages/openral_safety/openral_safety/envelope_loader.py",
            "tests/unit/test_envelope_loader.py",
        ),
        (
            "packages/world_state/openral_world_state_ros/lifecycle_node.py",
            "tests/integration/test_attachment_state_forwarded_at_once.py",
        ),
        # The IDL: text readers and importers of the generated module.
        ("packages/msgs/msg/SafetyStatus.msg", "tests/unit/test_safety_status_msg.py"),
        ("packages/msgs/msg/FailureTrigger.msg", "tests/unit/test_failure_bus_idl_mirror.py"),
        # A launch file, a C++-only package, a script, a Dockerfile, a benchmark suite,
        # a JSON fixture, a workflow: read by path, imported by nothing.
        (
            "packages/openral_rskill_ros/launch/deploy_e2e.launch.py",
            "tests/unit/test_deploy_e2e_kernel_link_names.py",
        ),
        ("scripts/ros_live_tests.sh", "tests/unit/test_ros_live_targets.py"),
        ("scripts/install.sh", "tests/unit/test_install_cli.py"),
        ("docker/inference/Dockerfile.x86", "tests/unit/test_installer_pins.py"),
        ("benchmarks/libero_spatial.yaml", "tests/unit/test_benchmark_schemas.py"),
        (".github/workflows/dco.yml", "tests/unit/test_lockstep_versions.py"),
        # A robot manifest reaches the kernel suites that load it, not only tests/unit.
        (
            "robots/panda_mobile/robot.yaml",
            "tests/sim/safety/test_kernel_graded_scaling_approach.py",
        ),
        ("robots/so101_follower/robot.yaml", "python/core/tests/test_asset_resolution.py"),
        ("scenes/deploy/g1_vln.yaml", "tests/unit/test_all_manifests_validate.py"),
        ("benchmarks/aloha.yaml", "tests/unit/test_cli_benchmark_run_dry_run.py"),
        # Rules over a whole tree: the file that breaks one is seldom one its test names.
        ("packages/openral_hal_node/package.xml", "tests/unit/test_ros_launch_dependencies.py"),
        (
            "packages/openral_foxglove_bringup/openral_foxglove_bringup/layout.py",
            "tests/unit/test_dds_scope_guard.py",
        ),
        ("python/hal/pyproject.toml", "tests/unit/test_installer_pins.py"),
        ("python/sim/src/openral_sim/policies/act.py", "tests/unit/test_wheel_self_contained.py"),
        ("cpp/opentelemetry_cpp_vendor/package.xml", "tests/unit/test_ros_launch_dependencies.py"),
        (
            "packages/openral_hal_unitree/config/h2/policies/agile_velocity.yaml",
            "tests/unit/test_real_hal_estop_fleet_conformance.py",
        ),
        # A README is inert unless a test reads it.
        ("python/core/README.md", "tests/unit/test_check_import_contract.py"),
        ("python/core/README.md", "tests/unit/test_git_source_pins.py"),
        ("tests/unit/test_a_new_ros_test.py", "tests/unit/test_ros_live_targets.py"),
    ],
)
def test_a_changed_path_selects_the_tests_that_read_it(changed: str, reader: str) -> None:
    result = select_tests.select(REPO_ROOT, [changed], CONFIG)
    assert not result.full_run, result.full_run_reason
    assert any(reader == tgt or reader.startswith(f"{tgt}/") for tgt in result.targets)


def test_every_configured_target_exists() -> None:
    """A renamed test would leave its trigger selecting nothing."""
    targets = {
        t for table in (CONFIG.extra_triggers, CONFIG.guards) for ts in table.values() for t in ts
    }
    assert not [target for target in sorted(targets) if not (REPO_ROOT / target).exists()]


def test_unattributed_python_source_forces_full_run() -> None:
    result = select_tests.select(REPO_ROOT, ["scripts/mystery_tool.py"], CONFIG)
    assert result.full_run
    assert "unattributed" in (result.full_run_reason or "")


def test_changed_test_file_is_selected_directly() -> None:
    result = select_tests.select(REPO_ROOT, ["tests/unit/test_select_tests.py"], CONFIG)
    assert "tests/unit/test_select_tests.py" in result.targets


def test_deleted_package_init_under_tests_selects_dir() -> None:
    # A diff lists deletions too. Removing python/observability/tests/__init__.py
    # must NOT become a pytest node id (the file is gone) — it selects the
    # package's tests dir, which observes the change and still exists.
    rel = "python/observability/tests/__init__.py"
    assert not (REPO_ROOT / rel).exists()
    result = select_tests.select(REPO_ROOT, [rel], CONFIG)
    assert not result.full_run
    assert rel not in result.targets
    assert "python/observability/tests" in result.targets


def test_deleted_test_file_is_not_emitted_as_target() -> None:
    # A removed test_*.py would otherwise be handed to pytest as a missing
    # path, aborting the whole session with "file or directory not found".
    rel = "tests/unit/test_does_not_exist_after_deletion.py"
    assert not (REPO_ROOT / rel).exists()
    result = select_tests.select(REPO_ROOT, [rel], CONFIG)
    assert not result.full_run
    assert rel not in result.targets
    assert all((REPO_ROOT / target).exists() for target in result.targets)


def test_ros_package_change_selects_its_test_dir() -> None:
    target = "packages/openral_hal_node"
    if not (REPO_ROOT / target / "test").is_dir():
        pytest.skip(f"{target}/test not present in this checkout")
    changed = f"{target}/openral_hal_node/lifecycle_node.py"
    result = select_tests.select(REPO_ROOT, [changed], CONFIG)
    assert f"{target}/test" in result.targets


def test_fixture_change_triggers_loader_test() -> None:
    result = select_tests.select(REPO_ROOT, ["scenes/kitchen/pick.yaml"], CONFIG)
    assert "tests/unit" in result.targets, "every loader of a scene is a unit test"


def test_aloha_sim_test_selects_sim_dependency_lane() -> None:
    target = "tests/sim/test_aloha_bimanual_act_aloha.py"
    result = select_tests.select(REPO_ROOT, [target], CONFIG)
    assert target in result.targets
    assert result.requirement_targets["sim"] == [target]


def test_aloha_rskill_change_selects_sim_lane() -> None:
    target = "tests/sim/test_aloha_bimanual_act_aloha.py"
    result = select_tests.select(REPO_ROOT, ["rskills/act-aloha/rskill.yaml"], CONFIG)
    assert "tests/unit" in result.targets
    assert target in result.targets
    assert target in result.requirement_targets["sim"]


def test_hyphenated_requirement_group_is_reported() -> None:
    target = "tests/unit/test_qwen_scene_vlm.py"
    result = select_tests.select(REPO_ROOT, [target], CONFIG)
    assert target in result.isolated_targets
    assert result.requirement_targets["qwen-vlm"] == [target]


def test_lowering_requirement_group_is_reported() -> None:
    target = "tests/unit/test_collision_cli.py"
    result = select_tests.select(REPO_ROOT, [target], CONFIG)
    assert target in result.targets
    assert result.requirement_targets["lowering"] == [target]


def test_sidecar_wire_requirement_group_is_reported() -> None:
    target = "tests/unit/test_isaac_sim_sidecar_wire.py"
    result = select_tests.select(REPO_ROOT, [target], CONFIG)
    assert target in result.targets
    assert result.requirement_targets["sidecar-wire"] == [target]


def test_dataset_requirement_group_is_reported() -> None:
    target = "tests/unit/test_cli_dataset_from_bag.py"
    result = select_tests.select(REPO_ROOT, [target], CONFIG)
    assert target in result.isolated_targets
    assert result.requirement_targets["dataset"] == [target]


# --- isolation of fork-in-threaded-process crashers (issue #24) ---------------

_FORK_TEST = "tests/unit/test_cli_dataset_from_bag.py"


def test_config_declares_fork_isolation_globs() -> None:
    # The real toml flags the lerobot dataset CLI tests that fork a pool.
    assert _FORK_TEST in CONFIG.isolate_globs
    assert "tests/unit/test_cli_replay_record_profile.py" in CONFIG.isolate_globs


def test_isolated_test_is_peeled_out_of_targets() -> None:
    # A hal change selects the broad CLI surface, which imports the fork tests.
    result = select_tests.select(REPO_ROOT, ["python/hal/src/openral_hal/sim_attached.py"], CONFIG)
    assert _FORK_TEST in result.isolated_targets
    # Critically, it must NOT also be a normal target — that is what folds it
    # into the broad partition and trips the teardown crash.
    assert _FORK_TEST not in result.targets
    # Every isolated target still carries a reason (CLAUDE.md §1.4).
    assert result.reasons[_FORK_TEST]


def test_directly_changed_fork_test_runs_isolated_only() -> None:
    # Editing the fork test itself selects it, but only in its own process.
    result = select_tests.select(REPO_ROOT, [_FORK_TEST], CONFIG)
    assert not result.full_run
    assert result.isolated_targets == [_FORK_TEST]
    assert _FORK_TEST not in result.targets


def test_full_run_still_reports_isolated_targets() -> None:
    # The full-suite invocation collects the fork tests too, so they must be
    # reported for separate execution even on a blast-radius change.
    result = select_tests.select(REPO_ROOT, ["pyproject.toml"], CONFIG)
    assert result.full_run
    assert _FORK_TEST in result.isolated_targets


def test_unrelated_change_does_not_isolate_fork_test() -> None:
    # A leaf change that never reaches the fork tests leaves them out entirely —
    # isolating un-selected tests would defeat selective execution.
    result = select_tests.select(REPO_ROOT, [_LEAF_PACKAGE_FILE], CONFIG)
    assert result.isolated_targets == []


# --- lane files reachable only inside a selected DIRECTORY target -------------
#
# `targets` mixes files with directories. A requirement glob names a file, and a
# directory string never fnmatches a file glob, so a lane-owned file that is only
# reachable via its containing directory used to silently lose its lane: still
# "selected", but run only in the cheap partition where it skips for want of the
# optional stack — selected, never executed, green.

_OPENARM_HAL_TEST = "python/hal/tests/test_sim_attached_openarm_action_dim.py"


def test_lane_file_inside_a_selected_directory_reaches_its_lane() -> None:
    # A python/hal change selects the whole `python/hal/tests` DIRECTORY. The
    # OpenArm file lives inside it and is not peeled into isolated_targets, so
    # only directory expansion can carry it into the robocasa lane.
    result = select_tests.select(REPO_ROOT, ["python/hal/src/openral_hal/openarm.py"], CONFIG)
    assert "python/hal/tests" in result.targets
    assert _OPENARM_HAL_TEST not in result.targets, "the directory target covers it"
    assert _OPENARM_HAL_TEST not in result.isolated_targets
    assert _OPENARM_HAL_TEST in result.requirement_targets["robocasa"]


def test_directory_expansion_does_not_invent_unselected_lane_files() -> None:
    # Expansion must stay inside the selected directories: a leaf change that
    # selects only python/state_adapter's own tests must not drag in another dir's lane
    # files. Widening here would defeat selective execution.
    result = select_tests.select(REPO_ROOT, [_LEAF_PACKAGE_FILE], CONFIG)
    assert _OPENARM_HAL_TEST not in result.requirement_targets.get("robocasa", [])


def test_openarm_manifest_change_reaches_the_robosuite_lane() -> None:
    # `robots/openarm/robot.yaml` is loaded for real by both OpenArm tests (the
    # composed MJCF's actuators and the HAL's action width are derived from it),
    # but a robots/** diff previously reached neither.
    result = select_tests.select(REPO_ROOT, ["robots/openarm/robot.yaml"], CONFIG)
    robocasa = result.requirement_targets["robocasa"]
    assert _OPENARM_HAL_TEST in robocasa
    assert "tests/sim/test_openarm_scene_pnp.py" in robocasa


def test_openarm_test_is_not_on_the_libero_lane() -> None:
    # LIBERO pins robosuite==1.4; the OpenArm scene needs >=1.5. A file on the
    # libero lane that needs 1.5 hits _assert_no_live_dependency_swap and fails
    # rather than runs — the regression this split exists to prevent.
    libero = CONFIG.requirement_globs["libero"]
    assert not any(fnmatch.fnmatch(_OPENARM_HAL_TEST, glob) for glob in libero), (
        "the OpenArm test must never land in the robosuite==1.4 lane"
    )
    assert any(
        fnmatch.fnmatch(_OPENARM_HAL_TEST, glob) for glob in CONFIG.requirement_globs["robocasa"]
    )


def test_unattributed_source_full_run_still_reports_isolated_targets() -> None:
    # Same contract as test_full_run_still_reports_isolated_targets: the
    # full-suite invocation collects the fork-crashers, so it must be told to
    # --ignore them and rerun each alone. Omitted, they ran inside the broad
    # `tests/unit/` process and reintroduced issue #24 — a non-zero exit after
    # an all-pass summary.
    result = select_tests.select(REPO_ROOT, ["scripts/mystery_tool.py"], CONFIG)
    assert result.full_run
    assert _FORK_TEST in result.isolated_targets


# --- issue #163: a blast-radius diff must run the lanes, not zero of them -----


def test_full_run_expands_every_opt_in_lane() -> None:
    """A blast-radius diff used to emit ``requirement_targets == {}``.

    The consequence was the exact inversion of the intent: the WIDEST diffs got
    the LEAST lane verification, and a red PR could be made green by also
    touching `pyproject.toml`. A root `pyproject.toml` / `uv.lock` change is a
    *dependency* change — precisely what the opt-in lanes exist to check.
    """
    result = select_tests.select(REPO_ROOT, ["pyproject.toml"], CONFIG)
    assert result.full_run
    assert result.requirement_targets, "a full run must select opt-in lanes (issue #163)"
    # Every lane with at least one existing target file is expanded.
    assert set(result.requirement_targets) == {
        lane
        for lane, globs in CONFIG.requirement_globs.items()
        if select_tests._targets_matching_globs(REPO_ROOT, globs)
    }


def test_unattributed_source_full_run_also_expands_lanes() -> None:
    # Same contract via the other full-run exit. An unattributed source file is
    # by definition the case where the blast radius cannot be bounded, so it
    # must get the widest verification, not the narrowest.
    result = select_tests.select(REPO_ROOT, ["some/unknown/module.py"], CONFIG)
    assert result.full_run
    assert result.requirement_targets
    # ...and it must still report the fork-isolated files (issue #24): omitted,
    # they ran inside the broad `tests/unit/` process and crashed at teardown.
    assert result.isolated_targets


def test_full_run_lane_targets_all_exist_on_disk() -> None:
    # A phantom target aborts the whole pytest session with "file or directory
    # not found", so a stale glob must never reach a lane invocation.
    result = select_tests.select(REPO_ROOT, ["uv.lock"], CONFIG)
    for lane, targets in result.requirement_targets.items():
        for target in targets:
            assert (REPO_ROOT / target).exists(), f"{lane} lane target missing: {target}"

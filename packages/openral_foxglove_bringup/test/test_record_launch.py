"""Hermetic guards for the opt-in MCAP recorder launch.

Does NOT spawn a ROS graph, mirroring ``test_foxglove_launch.py``.  The test
verifies three invariants:

1. ``record.launch.py`` builds a ``LaunchDescription`` containing an
   ``ExecuteProcess`` whose command is ``ros2 bag record -s mcap …``.
2. The recorded scope references the Bucket-1 patterns and does NOT include
   any forbidden topic literals.
3. The edited ``config/openral_layout.json`` is valid JSON whose
   ``/openral/…`` and navigation topics all belong to an expected-allowed set.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from openral_core import camera_topic

_PKG_DIR = Path(__file__).resolve().parent.parent
_LAUNCH_FILE = _PKG_DIR / "launch" / "record.launch.py"
_LAYOUT = _PKG_DIR / "config" / "openral_layout.json"

# ---------------------------------------------------------------------------
# Load topics.py by path (ament package not pip-installed under plain pytest).
# ---------------------------------------------------------------------------


def _load_topics() -> ModuleType:
    """Load ``topics.py`` by path so the test runs without the ament package installed."""
    spec = importlib.util.spec_from_file_location(
        "_fxbringup_topics_rec", _PKG_DIR / "openral_foxglove_bringup" / "topics.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_topics = _load_topics()
BUCKET1_TOPIC_WHITELIST: list[str] = _topics.BUCKET1_TOPIC_WHITELIST

# Topics that MUST NOT appear in the recorder's scope.  Their absence keeps
# the recorded MCAP free of safety/actuation data.
_FORBIDDEN_TOPIC_LITERALS = [
    "/openral/estop",
    "/openral/human_estop",
    "/openral/safe_action",
    "/openral/candidate_action",
    "/openral/failure/safety",
    "/openral/prompt_in/dashboard",
]

# Topics the shipped layout is allowed to reference, written out as literals
# rather than derived from ``BUCKET1_TOPIC_WHITELIST``. That redundancy is the
# point: a regex in ``topics.py`` that accidentally widens (say
# ``/openral/.*``) would still satisfy a derived check, but not this one.
# Keep in step with ``layout.build_layout`` — every camera slot in
# ``layout.DEFAULT_CAMERAS`` needs its image topic here.
_EXPECTED_ALLOWED: set[str] = {
    # Scene
    camera_topic("top"),
    camera_topic("wrist_left"),
    camera_topic("wrist_right"),
    "/map",
    "/octomap_point_cloud_centers",
    "/scan",
    "/odom",
    "/joint_states",
    "/robot_description",
    "/tf",
    "/tf_static",
    # Bucket-2 converter outputs
    "/openral/world_voxels_cloud",
    "/openral/viz/attachments",
    "/openral/viz/static_geometry",
    "/openral/world_cloud/self_filtered_rgb",
    "/openral/viz/collisions",
    # Telemetry mirrored from the OTel dashboard's cards
    "/openral/world_state_fast",
    "/openral/policy_state",
    "/openral/episode",
    "/openral/critic/score",
    "/openral/perception/objects",
    "/openral/attachment_state",
}


# ---------------------------------------------------------------------------
# Load record.launch.py by path (same pattern as topics.py above).
# ---------------------------------------------------------------------------


def _load_record_launch() -> ModuleType:
    """Import record.launch.py by path, injecting the bringup package shim."""
    # record.launch.py imports ``launch``, present only with ROS 2 sourced —
    # skip the launch-construction guards otherwise (CLAUDE.md §1.11).
    #
    # Guard on ``launch.actions``, not bare ``launch``: with no real ROS on
    # the path, a package's own unpackaged ``launch/`` dir (e.g.
    # ``openral_rskill_ros/launch``, no ``__init__.py``) can resolve as an
    # implicit namespace package, so a bare ``importorskip("launch")`` is
    # silently satisfied and fails later with ``ImportError: cannot import
    # name 'LaunchDescription' from 'launch' (unknown location)``. A
    # submodule the namespace shadow lacks is the reliable probe.
    pytest.importorskip("launch.actions")
    # Ensure topics.py is importable under the name the launch file imports.
    import sys
    import types

    bringup_pkg = sys.modules.get("openral_foxglove_bringup")
    if bringup_pkg is None:
        bringup_pkg = types.ModuleType("openral_foxglove_bringup")
        sys.modules["openral_foxglove_bringup"] = bringup_pkg
    bringup_pkg.topics = _topics  # type: ignore[attr-defined]
    # Expose the names the launch file does ``from openral_foxglove_bringup.topics import …``.
    topics_mod = types.ModuleType("openral_foxglove_bringup.topics")
    topics_mod.BUCKET1_TOPIC_WHITELIST = _topics.BUCKET1_TOPIC_WHITELIST  # type: ignore[attr-defined]
    topics_mod.READ_ONLY_CAPABILITIES = _topics.READ_ONLY_CAPABILITIES  # type: ignore[attr-defined]
    sys.modules["openral_foxglove_bringup.topics"] = topics_mod

    spec = importlib.util.spec_from_file_location("_record_launch", _LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_record_launch_has_execute_process() -> None:
    """``generate_launch_description()`` must contain an ``ExecuteProcess``."""
    launch_mod = _load_record_launch()
    ld = launch_mod.generate_launch_description()
    # Import lazily so the test file itself doesn't require ROS on the path
    # at collection time; the import is deferred to execution.
    from launch.actions import ExecuteProcess

    execute_actions = [a for a in ld.entities if isinstance(a, ExecuteProcess)]
    assert execute_actions, "No ExecuteProcess found in the launch description"


def test_each_recording_gets_its_own_directory_by_default() -> None:
    """``ros2 bag record --output`` refuses an existing directory: a fixed name records once."""
    ld = _load_record_launch().generate_launch_description()  # skips without ROS 2

    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument

    arg = next(
        a for a in ld.entities if isinstance(a, DeclareLaunchArgument) and a.name == "output_dir"
    )
    default = "".join(s.perform(LaunchContext()) for s in arg.default_value)
    assert re.fullmatch(r"openral_foxglove_mcap_\d{8}T\d{6}", default), default


def _flatten_cmd(ep: object) -> list[str]:
    """Flatten ``ExecuteProcess.cmd`` to literal string tokens.

    ``launch`` wraps each token in a ``list[Substitution]``.  ``TextSubstitution``
    items carry their literal text in ``.text``; ``LaunchConfiguration`` items are
    runtime-resolved and are skipped here (we only need to inspect literals).
    """
    from launch.substitutions import TextSubstitution

    tokens: list[str] = []
    for sublist in ep.cmd:  # type: ignore[attr-defined]  # reason: launch has no stubs; ep is an ExecuteProcess
        parts: list[str] = []
        for item in sublist:
            if isinstance(item, TextSubstitution):
                parts.append(item.text)
        if parts:
            tokens.append("".join(parts))
    return tokens


def test_record_command_is_ros2_bag_record_mcap() -> None:
    """The ``ExecuteProcess`` command must include ``ros2 bag record --storage mcap``."""
    launch_mod = _load_record_launch()
    ld = launch_mod.generate_launch_description()
    from launch.actions import ExecuteProcess

    ep: ExecuteProcess = next(a for a in ld.entities if isinstance(a, ExecuteProcess))
    cmd_tokens = _flatten_cmd(ep)

    assert "ros2" in cmd_tokens, f"'ros2' not in cmd: {cmd_tokens}"
    assert "bag" in cmd_tokens, f"'bag' not in cmd: {cmd_tokens}"
    assert "record" in cmd_tokens, f"'record' not in cmd: {cmd_tokens}"
    assert "mcap" in cmd_tokens, f"'mcap' not in cmd: {cmd_tokens}"
    assert any(t in cmd_tokens for t in ("-s", "--storage")), (
        f"Neither '-s' nor '--storage' found in cmd: {cmd_tokens}"
    )


@pytest.mark.parametrize("use_sim_time", ["true", "false"])
def test_use_sim_time_reaches_the_recorder(use_sim_time: str) -> None:
    """The one recorder that starts stamps the bag with /clock exactly when asked to."""
    ld = _load_record_launch().generate_launch_description()
    from launch import LaunchContext
    from launch.actions import ExecuteProcess

    context = LaunchContext()
    context.launch_configurations["use_sim_time"] = use_sim_time
    started = [
        _flatten_cmd(a)
        for a in ld.entities
        if isinstance(a, ExecuteProcess) and (a.condition is None or a.condition.evaluate(context))
    ]
    assert len(started) == 1
    assert ("--use-sim-time" in started[0]) is (use_sim_time == "true")


def test_record_scope_references_bucket1_patterns() -> None:
    """The regex alternation fed to --regex must contain the Bucket-1 patterns."""
    launch_mod = _load_record_launch()
    ld = launch_mod.generate_launch_description()
    from launch.actions import ExecuteProcess

    ep: ExecuteProcess = next(a for a in ld.entities if isinstance(a, ExecuteProcess))
    cmd_tokens = _flatten_cmd(ep)
    regex_idx = next((i for i, t in enumerate(cmd_tokens) if t in ("--regex", "-e")), None)
    assert regex_idx is not None, "--regex / -e flag not found in cmd"
    # The alternation string is the very next token after the flag.
    regex_value = cmd_tokens[regex_idx + 1]
    for pat in BUCKET1_TOPIC_WHITELIST:
        assert pat in regex_value, (
            f"Bucket-1 pattern {pat!r} not found in --regex value: {regex_value!r}"
        )


@pytest.mark.parametrize("topic", _FORBIDDEN_TOPIC_LITERALS)
def test_record_scope_excludes_forbidden_topics(topic: str) -> None:
    """No forbidden topic literal should be matched by any Bucket-1 pattern."""
    assert not any(re.fullmatch(pat, topic) for pat in BUCKET1_TOPIC_WHITELIST), (
        f"Forbidden topic {topic} is reachable through the Bucket-1 patterns"
    )


def test_layout_is_valid_json() -> None:
    """The layout file must parse as valid JSON."""
    layout = json.loads(_LAYOUT.read_text())
    assert isinstance(layout, dict)


def test_layout_bucket2_panel_present() -> None:
    """The layout must contain the Phase-3 Bucket-2 3D panel."""
    layout = json.loads(_LAYOUT.read_text())
    assert "3D!bucket2" in layout["configById"], (
        "Bucket-2 panel '3D!bucket2' not found in configById"
    )


def test_layout_bucket2_topics_referenced() -> None:
    """The Bucket-2 panel must reference the converter's voxel topic."""
    layout = json.loads(_LAYOUT.read_text())
    panel_topics: dict[str, Any] = layout["configById"]["3D!bucket2"]["topics"]
    assert "/openral/world_voxels_cloud" in panel_topics, (
        "/openral/world_voxels_cloud not in 3D!bucket2 topics"
    )


def test_layout_openral_topics_are_allowed() -> None:
    """Every /openral/… and known nav topic in the layout must be in the allowed set."""
    layout = json.loads(_LAYOUT.read_text())
    blob = json.dumps(layout)
    for topic in re.findall(r"/[\w/]+", blob):
        if topic.startswith("/openral") or topic in {"/map", "/joint_states", "/odom", "/scan"}:
            assert topic in _EXPECTED_ALLOWED, (
                f"layout references {topic!r} which is not in the expected-allowed set; "
                "add it to _EXPECTED_ALLOWED or ensure the coordinator whitelists it in topics.py"
            )

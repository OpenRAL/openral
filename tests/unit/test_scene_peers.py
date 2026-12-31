"""``ScenePeer``, the typed ``OPENRAL_SCENE_PEERS`` entry (openral#765)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from hypothesis import given
from hypothesis import strategies as st
from openral_cli.deploy_sim import resolve_launch_invocation
from openral_core import DeployScene, ScenePeer, SimScene
from openral_core.exceptions import ROSConfigError
from openral_core.scene_paths import (
    SCENE_PEERS_ENV,
    format_scene_peers,
    parse_scene_peers,
    require_peer_domains,
)
from pydantic import ValidationError

LAUNCH = (
    Path(__file__).resolve().parents[2] / "packages/openral_rskill_ros/launch/deploy_e2e.launch.py"
)


@pytest.fixture(autouse=True)
def _no_sros2(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell exporting SROS2 would refuse every peered deploy (#793); tests set it."""
    monkeypatch.delenv("ROS_SECURITY_ENABLE", raising=False)


_peers = st.builds(
    ScenePeer,
    name=st.from_regex(r"[a-z][a-z0-9]{0,23}", fullmatch=True),
    robot_id=st.text(min_size=1, max_size=20),
    domain=st.integers(0, 232),
)


def test_round_trip() -> None:
    peers = [ScenePeer(name="b", robot_id="openarm", domain=34)]
    assert parse_scene_peers(format_scene_peers(peers)) == peers


@given(st.lists(_peers, max_size=5))
def test_hypothesis_round_trip_and_schema(peers: list[ScenePeer]) -> None:
    assert parse_scene_peers(format_scene_peers(peers)) == peers
    for p in peers:
        assert ScenePeer.model_validate_json(p.model_dump_json()) == p
        jsonschema.validate(json.loads(p.model_dump_json()), ScenePeer.model_json_schema())


def test_empty() -> None:
    assert parse_scene_peers(None) == [] and parse_scene_peers("") == []


@pytest.mark.parametrize(
    "bad",
    [
        "{}",
        "not json",
        '[["b", 34, "/x"]]',
        '[{"name": "B", "robot_id": "x", "domain": 1}]',
        '[{"name": "b", "robot_id": "", "domain": 1}]',
        '[{"name": "b", "robot_id": "x", "domain": 233}]',
        '[{"name": "b", "robot_id": "x", "domain": 1, "extra": 0}]',
    ],
)
def test_bad_value_names_the_env(bad: str) -> None:
    with pytest.raises(ValueError, match="OPENRAL_SCENE_PEERS"):
        parse_scene_peers(bad)


def _launch_module() -> Any:
    for dep in ("launch", "launch_ros", "lifecycle_msgs", "openral_foxglove_bringup"):
        pytest.importorskip(dep, reason=f"{dep} is a module-level import of the launch file")
    spec = importlib.util.spec_from_file_location("deploy_e2e_launch_scene_peers", LAUNCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["deploy_e2e_launch_scene_peers"] = module
    spec.loader.exec_module(module)
    return module


def test_peer_params_keys() -> None:
    mod = _launch_module()
    p = mod._peer_params([ScenePeer(name="b", robot_id="openarm", domain=34)])
    assert p["peer_names"] == ["b"] and p["peer_domains"] == [34]
    assert p["peer_b.base_frame"] == "openarm_base"


def _tote(prim: str, robot: str | None) -> dict[str, object]:
    floor = {
        "shape": {"shape": "box", "half_extents_m": [0.1191, 0.1759, 0.0045]},
        "origin_xyz_rpy": [0.3737, -0.0059, -0.42105, 0.0, 0.0, 0.0],
    }
    return {"prim": prim, "link": "lift_carriage_link", "robot": robot, "collision": [floor]}


def test_a_peers_scene_carrier_is_in_its_peer_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """#793 item 2: a peer's tote is a link of the peer as its own kernel checks it, so it is
    swept into this robot's peer grid. This robot's own tote is not the peer's."""
    mod = _launch_module()
    monkeypatch.setenv("OPENRAL_SCENE_ROBOT", "a")  # this graph's robot, never the peer's
    peers = [ScenePeer(name="b", robot_id="openamrobot_v2", domain=34)]
    options = {"link_attachments": [_tote("Tote", "a"), _tote("ToteB", "b")]}
    bare = mod._peer_params(peers)
    carried = mod._peer_params(peers, options)
    names = list(carried["peer_b.collision_link_names"])
    assert "ToteB" in names and "Tote" not in names
    tote = names.index("ToteB")
    assert names[carried["peer_b.collision_parent"][tote]] == "lift_carriage_link"
    assert list(carried["peer_b.collision_box_link"]).count(tote) == 1
    # Only adds: every link and box the peer had is still there, unchanged.
    assert [n for n in names if n != "ToteB"] == list(bare["peer_b.collision_link_names"])

    def boxes(params: dict[str, Any]) -> list[tuple[Any, ...]]:
        link_names = params["peer_b.collision_link_names"]
        half = list(params["peer_b.collision_box_half_extents"])
        origin = list(params["peer_b.collision_box_origin_xyzrpy"])
        return [
            (link_names[link], *half[3 * i : 3 * i + 3], *origin[6 * i : 6 * i + 6])
            for i, link in enumerate(params["peer_b.collision_box_link"])
        ]

    added = [b for b in boxes(carried) if b not in boxes(bare)]
    assert [b for b in boxes(carried) if b[0] != "ToteB"] == boxes(bare)
    assert added == [("ToteB", 0.1191, 0.1759, 0.0045, 0.3737, -0.0059, -0.42105, 0.0, 0.0, 0.0)]
    # An entry naming no robot is this robot's: two robots never carry one prim.
    assert mod._peer_params(peers, {"link_attachments": [_tote("Bin", None)]}) == bare
    # A prim with no collision (the carried contents only) adds nothing.
    plain = {"link_attachments": [{"prim": "ToteB", "link": "lift_carriage_link", "robot": "b"}]}
    assert mod._peer_params(peers, plain) == bare


def test_a_peer_without_a_manifest_collision_model_gets_no_tote_only_grid() -> None:
    """WidowX's manifest has no collision geometry, so ``peer_voxels`` publishes nothing for
    it and the kernel refuses. A carrier must not turn that into a grid of the tote alone."""
    mod = _launch_module()
    peers = [ScenePeer(name="b", robot_id="widowx", domain=34)]
    bare = mod._peer_params(peers)
    assert "peer_b.collision_box_link" not in bare
    tote = {**_tote("ToteB", "b"), "link": "gripper_link"}
    assert mod._peer_params(peers, {"link_attachments": [tote]}) == bare
    # A bad entry is refused all the same: the peer having no model is no excuse to skip it.
    bad = {**_tote("ToteB", "b"), "link": "no_such_link"}
    with pytest.raises(ROSConfigError, match=r"peer 'b' \(robot_id 'widowx'\).*no_such_link"):
        mod._peer_params(peers, {"link_attachments": [bad]})


def test_a_bad_peer_carrier_names_the_peer() -> None:
    mod = _launch_module()
    peers = [ScenePeer(name="b", robot_id="openamrobot_v2", domain=34)]
    tote = {**_tote("ToteB", "b"), "link": "no_such_link"}
    with pytest.raises(
        ROSConfigError, match=r"peer 'b' \(robot_id 'openamrobot_v2'\).*no_such_link"
    ):
        mod._peer_params(peers, {"link_attachments": [tote]})


def test_peer_params_look_up_manifests_under_the_launch_repo_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A peer's manifest comes from the launch's resolved root, not this module's checkout."""
    mod = _launch_module()
    monkeypatch.delenv("OPENRAL_ROBOTS_DIR", raising=False)
    monkeypatch.setattr(mod, "_REPO_ROOT", tmp_path)  # a root with no robots/
    with pytest.raises(ROSConfigError, match=r"peer 'b'.*openarm"):
        mod._peer_params([ScenePeer(name="b", robot_id="openarm", domain=34)])


def test_peer_params_unknown_robot_id() -> None:
    mod = _launch_module()
    with pytest.raises(ROSConfigError, match=r"peer 'b'.*nosuchrobot"):
        mod._peer_params([ScenePeer(name="b", robot_id="nosuchrobot", domain=34)])


P = [
    ScenePeer(name="b", robot_id="openarm", domain=34),
    ScenePeer(name="c", robot_id="openarm", domain=38),
]


def test_no_peers_no_check() -> None:
    require_peer_domains([], None)


@pytest.mark.parametrize("own", [None, "", "  ", "34", "+34"])
def test_bad_own_domain(own: str | None) -> None:
    with pytest.raises(ROSConfigError, match="ROS_DOMAIN_ID"):
        require_peer_domains(P, own)


def test_peers_share_a_domain() -> None:
    with pytest.raises(ROSConfigError, match="34"):
        require_peer_domains([P[0], P[0].model_copy(update={"name": "d"})], "30")


def test_ok() -> None:
    require_peer_domains(P, "30")


def _resolve(**kw: Any) -> Any:
    repo = Path(__file__).resolve().parents[2]
    return resolve_launch_invocation(
        config=repo / "scenes/deploy/so101_box.yaml",
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        **kw,
    )


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_resolve_refuses_peers_without_an_exported_domain(
    monkeypatch: pytest.MonkeyPatch, hal_mode: str
) -> None:
    monkeypatch.setenv(SCENE_PEERS_ENV, format_scene_peers(P))
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    with pytest.raises(ROSConfigError, match="ROS_DOMAIN_ID"):
        _resolve(hal_mode=hal_mode)


def test_resolve_reports_malformed_peers_as_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SCENE_PEERS_ENV, "{}")
    with pytest.raises(ROSConfigError, match=SCENE_PEERS_ENV):
        _resolve()


def test_launch_refuses_peers_without_a_world_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _launch_module()
    monkeypatch.setenv(SCENE_PEERS_ENV, format_scene_peers(P))
    with pytest.raises(ROSConfigError, match="world"):
        mod._scene_peers(None, "sim")
    monkeypatch.delenv(SCENE_PEERS_ENV)
    assert mod._scene_peers(None, "sim") == []


@pytest.mark.parametrize("own", ["042", "0x22", " 34 "])
def test_own_domain_is_compared_as_ros_reads_it(own: str) -> None:
    with pytest.raises(ROSConfigError, match="34"):
        require_peer_domains(P, own)


def test_own_domain_must_be_an_integer() -> None:
    with pytest.raises(ROSConfigError, match="ROS_DOMAIN_ID"):
        require_peer_domains(P, "abc")


@pytest.mark.parametrize("own", ["-1", "233", "1000"])
def test_own_domain_must_be_in_range(own: str) -> None:
    with pytest.raises(ROSConfigError, match=r"ROS_DOMAIN_ID=.*outside 0-232"):
        require_peer_domains(P, own)


def test_duplicate_peer_name() -> None:
    twin = P[1].model_copy(update={"name": "b"})
    with pytest.raises(ROSConfigError, match="twice"):
        require_peer_domains([P[0], twin], "30")


@pytest.mark.parametrize("model", [DeployScene, SimScene])
def test_robots_key_points_to_deploy_fleet(model: type[DeployScene]) -> None:
    with pytest.raises(ValidationError, match="openral deploy fleet"):
        model.model_validate({"scene": {"id": "x", "backend": "isaacsim"}, "robots": []})


def test_a_direct_launch_without_a_deploy_config_still_checks_its_peers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Peers set, no ``deploy_config`` (so no world pose, ``_scene_peers(None)``): refuse."""
    mod = _launch_module()
    monkeypatch.setenv(SCENE_PEERS_ENV, format_scene_peers(P[:1]))
    monkeypatch.setenv("ROS_DOMAIN_ID", "30")
    with pytest.raises(ROSConfigError, match="no base_pose"):
        mod._scene_peers(None, "sim")
    monkeypatch.delenv("ROS_DOMAIN_ID")
    with pytest.raises(ROSConfigError, match="ROS_DOMAIN_ID"):
        mod._scene_peers(object(), "sim")  # a pose is there; the missing domain is what refuses


@pytest.mark.parametrize("hal_mode", ["sim", "real"])
def test_resolve_refuses_peers_under_sros2(monkeypatch: pytest.MonkeyPatch, hal_mode: str) -> None:
    """#793 item 3 (a): the keystore does not cover the peer domains, so fail closed."""
    monkeypatch.setenv(SCENE_PEERS_ENV, format_scene_peers(P))
    monkeypatch.setenv("ROS_DOMAIN_ID", "30")
    monkeypatch.setenv("ROS_SECURITY_ENABLE", "true")
    with pytest.raises(ROSConfigError, match="ROS_SECURITY_ENABLE=true"):
        _resolve(hal_mode=hal_mode)


def test_launch_refuses_peers_under_sros2(monkeypatch: pytest.MonkeyPatch) -> None:
    """A direct ``ros2 launch`` with peers under SROS2 refuses too; without peers it runs."""
    mod = _launch_module()
    monkeypatch.setenv(SCENE_PEERS_ENV, format_scene_peers(P))
    monkeypatch.setenv("ROS_DOMAIN_ID", "30")
    monkeypatch.setenv("ROS_SECURITY_ENABLE", "true")
    with pytest.raises(ROSConfigError, match="ROS_SECURITY_ENABLE=true"):
        mod._scene_peers(object(), "sim")
    monkeypatch.setenv("ROS_SECURITY_ENABLE", "false")
    assert mod._scene_peers(object(), "sim") == P
    monkeypatch.setenv("ROS_SECURITY_ENABLE", "true")
    monkeypatch.delenv(SCENE_PEERS_ENV)
    assert mod._scene_peers(object(), "sim") == []


def _resolve_config(config: Path) -> None:
    resolve_launch_invocation(
        config=config,
        robot_override=None,
        dashboard_port=4318,
        reset_to_pose_service=None,
        hal_mode="sim",
    )


def test_a_scene_error_names_the_field(tmp_path: Path) -> None:
    import yaml

    repo = Path(__file__).resolve().parents[2]
    raw = yaml.safe_load((repo / "scenes/deploy/so101_box.yaml").read_text())
    raw.setdefault("runtime", {})["reward_monitor_score_window_s"] = -1.0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ROSConfigError, match=r"runtime\.reward_monitor_score_window_s: "):
        _resolve_config(bad)
    robots = tmp_path / "robots.yaml"
    robots.write_text(yaml.safe_dump({"scene": {"id": "x", "backend": "isaacsim"}, "robots": []}))
    with pytest.raises(ROSConfigError, match="openral deploy fleet"):
        _resolve_config(robots)

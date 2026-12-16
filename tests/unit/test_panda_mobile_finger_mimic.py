"""panda_mobile's two fingers as rigid links, the OpenArm pattern (openral#861).

``panda_finger_pair`` is the leader (left) finger on the ``panda_gripper`` slide, whose
[0 closed, 1 open] channel maps to the 0.04 m slide by ``urdf_curve``;
``panda_finger_follower`` is the right finger, a ``mimic_joints`` row at ``-1 x`` that
slide (RoboCasa's PandaGripper drives the two finger joints with mirrored targets).
Each is one box + exact hull fitted by ``tools/generate_tight_geometry.py`` to the MJCF
finger and the URDF finger at once (``docs/reference/finger-mimic-geometry.md``), and so
is ``panda_hand``, the fixed attachment they ride (#864).
Real manifests, the real robosuite / URDF meshes and the real tracker (CLAUDE.md §1.11).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco", reason="needs mujoco for the MJCF finger meshes")
pytest.importorskip("trimesh")
pytest.importorskip("yourdfpy")
pytest.importorskip("robosuite")

from openral_core import RobotDescription  # noqa: E402
from openral_core.assets import AssetRefError, resolve_asset  # noqa: E402
from openral_core.kinematics import link_transform  # noqa: E402
from openral_safety.envelope_loader import (  # noqa: E402
    collision_params_from_description,
    with_joint_curves,
)
from openral_safety.urdf_lowering import _body_mesh  # noqa: E402
from openral_world_state.object_tracker.pinch import HandModel  # noqa: E402
from openral_world_state.object_tracker.session import TrackerSession  # noqa: E402

from tests.unit._collision_kernel_verdict import (  # noqa: E402
    kernel_link_gap,
    tight_escape_per_point_m,
)

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "tools"))
import generate_tight_geometry  # noqa: E402
from generate_tight_geometry import gripper_mesh_in_link_frame  # noqa: E402

_ROBOTS = ("panda_mobile", "panda_mobile_vslam")
_FINGERS = ("panda_finger_pair", "panda_finger_follower")
_HAND = "panda_hand"
_RIGID_TOLERANCE_M = 1e-6
_FK_TOLERANCE_M = 1e-3
_OPENINGS = 25


def _robot(name: str = "panda_mobile") -> RobotDescription:
    return RobotDescription.from_yaml(str(_REPO / "robots" / name / "robot.yaml"))


def _geom(robot: RobotDescription, link: str):  # type: ignore[no-untyped-def]  # reason: test helper
    pieces = [g for g in robot.collision_geometry if g.link_name == link]
    assert len(pieces) == 1 and pieces[0].tight_geometry is not None, f"{link}: one box + hull"
    return pieces[0]


@pytest.mark.parametrize("name", _ROBOTS)
@pytest.mark.parametrize("link", (*_FINGERS, _HAND))
def test_each_gripper_hull_holds_its_mjcf_and_urdf_part(name: str, link: str) -> None:
    robot = _robot(name)
    g = _geom(robot, link)
    mesh = gripper_mesh_in_link_frame(robot, link, _REPO / "robots" / name)
    t = np.eye(4)
    from openral_core.kinematics import transform_from_xyz_rpy

    t = transform_from_xyz_rpy(g.origin_xyz_rpy[:3], g.origin_xyz_rpy[3:])
    local = (np.asarray(mesh.vertices) - t[:3, 3]) @ t[:3, :3]
    escape = float(tight_escape_per_point_m(g, local).max())
    assert escape <= _RIGID_TOLERANCE_M, f"{link}: mesh escapes its hull by {escape:.2e} m"


@pytest.fixture(scope="module")
def omron() -> tuple[object, object]:
    robot = _robot()
    try:
        path = resolve_asset(robot.assets.mjcf, "mjcf")  # type: ignore[arg-type]  # reason: declared
    except AssetRefError as exc:
        pytest.skip(f"robosuite:PandaOmron unavailable here: {exc}")
    model = mujoco.MjModel.from_xml_path(str(path))
    return model, mujoco.MjData(model)


def _tf(data: object, body: int) -> np.ndarray:  # type: ignore[type-arg]  # reason: test helper
    t = np.eye(4)
    t[:3, :3] = data.xmat[body].reshape(3, 3)  # type: ignore[attr-defined]  # reason: MjData
    t[:3, 3] = data.xpos[body]  # type: ignore[attr-defined]  # reason: MjData
    return t


def test_the_kernel_places_both_fingers_where_robocasa_does_at_every_opening(
    omron: tuple[object, object],
) -> None:
    """Fraction ``f`` through the curve and the mimic row vs MuJoCo's mirrored finger joints."""
    model, data = omron
    robot = _robot()
    m = model
    jid = {
        n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"gripper0_right_finger_joint{n}")
        for n in (1, 2)
    }
    bodies = {
        "panda_finger_pair": mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_leftfinger"
        ),
        "panda_finger_follower": mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_rightfinger"
        ),
    }
    link7 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_link7")
    worst = 0.0
    for f in np.linspace(0.0, 1.0, _OPENINGS):
        mujoco.mj_resetData(m, data)
        data.qpos[m.jnt_qposadr[jid[1]]] = 0.04 * f  # type: ignore[attr-defined]  # reason: MjData
        data.qpos[m.jnt_qposadr[jid[2]]] = -0.04 * f  # type: ignore[attr-defined]  # reason: MjData
        mujoco.mj_kinematics(m, data)
        for link, body in bodies.items():
            mesh = _body_mesh(m, data, body)
            assert mesh is not None
            verts = np.asarray(mesh.vertices)
            kernel = link_transform(robot, "panda_link7", link, {"panda_gripper": float(f)})
            mjcf = np.linalg.inv(_tf(data, link7)) @ _tf(data, body)
            diff = (verts @ kernel[:3, :3].T + kernel[:3, 3]) - (
                verts @ mjcf[:3, :3].T + mjcf[:3, 3]
            )
            worst = max(worst, float(np.linalg.norm(diff, axis=1).max()))
    assert worst <= _FK_TOLERANCE_M, f"finger placement differs by {worst * 1e3:.3f} mm"


def test_the_open_jaw_leaves_the_space_between_the_fingers_free() -> None:
    robot = _robot()
    placed = {
        ln: link_transform(robot, "panda_link7", ln, {"panda_gripper": 1.0}) for ln in _FINGERS
    }
    mid = (placed[_FINGERS[0]][:3, 3] + placed[_FINGERS[1]][:3, 3]) / 2.0
    mid = mid + placed[_FINGERS[0]][:3, :3] @ np.array([0.0, 0.0, 0.045])  # at the pads
    clear = np.inf
    for ln in _FINGERS:
        g = _geom(robot, ln)
        from openral_core.kinematics import transform_from_xyz_rpy

        t = placed[ln] @ transform_from_xyz_rpy(g.origin_xyz_rpy[:3], g.origin_xyz_rpy[3:])
        clear = min(
            clear, float(tight_escape_per_point_m(g, ((mid - t[:3, 3]) @ t[:3, :3])[None])[0])
        )
    assert clear > 0.02, f"the open-jaw midpoint is {clear * 1e3:.1f} mm from solid"


@pytest.mark.parametrize("name", _ROBOTS)
def test_the_robocasa_joint_state_is_the_isaac_fraction_and_poses_the_fingers(
    name: str, omron: tuple[object, object]
) -> None:
    """#861: RoboCasa's /joint_states value for panda_gripper is the [0, 1] fraction Isaac
    reports (not finger_joint1's metres), and the kernel FK fed THAT value puts the left
    finger where robosuite does. Before the manifest's ``sim.grippers`` entry the HAL
    published metres, which the curve read as a 25x more closed jaw."""
    from openral_hal.sim_attached import SimAttachedHAL

    from tests.unit.fakes.fake_sim_env import FakeSimEnv

    model, data = omron
    m = model
    robot = _robot(name)
    hal = SimAttachedHAL(FakeSimEnv(action_dim=12, handles=(model, data)), robot)
    hal.connect()
    j1 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper0_right_finger_joint1")
    j2 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper0_right_finger_joint2")
    finger = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_leftfinger")
    link7 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot0_link7")
    for f in (0.0, 0.25, 0.6, 1.0):
        mujoco.mj_resetData(m, data)
        data.qpos[m.jnt_qposadr[j1]] = 0.04 * f  # type: ignore[attr-defined]  # reason: MjData
        data.qpos[m.jnt_qposadr[j2]] = -0.04 * f  # type: ignore[attr-defined]  # reason: MjData
        mujoco.mj_kinematics(m, data)
        state = hal.read_state()
        reported = state.position[state.name.index("panda_gripper")]
        assert reported == pytest.approx(f, abs=1e-9), f"finger qpos {0.04 * f} m"
        kernel = link_transform(
            robot, "panda_link7", "panda_finger_pair", {"panda_gripper": reported}
        )
        mjcf = np.linalg.inv(_tf(data, link7)) @ _tf(data, finger)
        assert np.allclose(kernel, mjcf, atol=1e-6), f"opening {f}"


@pytest.mark.parametrize("name", _ROBOTS)
def test_the_kernel_params_carry_the_mimic_and_the_curve_on_the_gripper_column(name: str) -> None:
    robot = _robot(name)
    params = with_joint_curves(collision_params_from_description(robot), robot)
    names = list(params["collision_link_names"])
    kinds = list(params["collision_joint_kind"])
    dofs = list(params["collision_dof_index"])
    lead, fol = names.index("panda_finger_pair"), names.index("panda_finger_follower")
    assert kinds[lead] == 2 and kinds[fol] == 4  # prismatic; mimic-prismatic
    assert dofs[fol] == dofs[lead] >= 0
    assert list(params["collision_mimic_multiplier"])[fol] == -1.0
    first = list(params["collision_curve_point_first"])
    pts = list(params["collision_curve_points"])
    assert pts[2 * first[lead] : 2 * first[lead] + 4] == [0.0, 0.0, 1.0, 0.04]


@pytest.mark.parametrize("name", _ROBOTS)
def test_grasp_contact_links_and_the_acm_exempt_only_the_jaw_pairs(name: str) -> None:
    robot = _robot(name)
    assert robot.grasp_contact_links() == _FINGERS
    pairs = {frozenset(p) for p in robot.allowed_collision_pairs}
    for ln in _FINGERS:
        exempt = {o for p in pairs if ln in p for o in p if o != ln}
        want = {"panda_finger_pair", "panda_link7"} if ln == _FINGERS[1] else {_FINGERS[1]}
        assert exempt == want | {_HAND}, (ln, exempt)
    # The hand: adjacent to link7, the fingers it carries, and MoveIt's "Never" rows.
    hand = {o for p in pairs if _HAND in p for o in p if o != _HAND}
    assert hand == {*_FINGERS, "panda_link7", "panda_link3", "panda_link4", "panda_link6"}


def test_the_checked_finger_pairs_trip_only_with_the_wrist_folded_onto_link5() -> None:
    """Leader vs link7 and both fingers vs link5/link6 stay CHECKED (MoveIt's SRDF exempts
    neither finger against link5). Over 500 seeded in-limit wrist poses with joint6 >= 0.2
    rad nothing trips; the trips are the wrist folded flat (joint6 ~ 0), where robosuite's
    own finger mesh is inside link5's (-29.4 / -26.0 mm by mj_geomDistance at the two
    poses below, measured 2026-12-16), a real self-collision the kernel must stop."""
    robot = _robot()
    margin = float(robot.safety.self_collision_margin_m or 0.0)
    joints = {j.name: j for j in robot.joints}
    pairs = [(f, other) for f in _FINGERS for other in ("panda_link5", "panda_link6")]
    pairs.append(("panda_finger_pair", "panda_link7"))
    geoms = {
        ln: [g for g in robot.collision_geometry if g.link_name == ln] for p in pairs for ln in p
    }

    def gap(q: dict[str, float], a: str, b: str) -> float:
        pose = {ln: link_transform(robot, "panda_link4", ln, q) for ln in (a, b)}
        return kernel_link_gap(geoms[a], pose[a], geoms[b], pose[b], margin)

    rng = np.random.default_rng(861)
    worst = np.inf
    for _ in range(500):
        q = {
            n: float(rng.uniform(*joints[n].position_limits))  # type: ignore[misc]  # reason: declared
            for n in ("panda_joint5", "panda_joint6", "panda_joint7", "panda_gripper")
        }
        q["panda_joint6"] = max(q["panda_joint6"], 0.2)
        worst = min(worst, *(gap(q, a, b) for a, b in pairs))
    assert worst > margin, f"a checked finger pair trips at {worst * 1e3:.1f} mm"
    folded = {
        "panda_finger_pair": {"panda_joint5": -0.35, "panda_joint6": -0.01, "panda_joint7": 2.32},
        "panda_finger_follower": {
            "panda_joint5": 1.6,
            "panda_joint6": -0.01,
            "panda_joint7": -0.89,
        },
    }
    for finger, q in folded.items():
        assert gap({**q, "panda_gripper": 0.9}, finger, "panda_link5") <= margin, finger


def test_the_tracker_models_the_panda_hand() -> None:
    """Before #861's finger geometry: "'panda_gripper': no pad carries collision geometry"."""
    robot = _robot()
    hand = HandModel(robot, "panda_gripper")
    slide = link_transform(robot, "panda_link7", "panda_finger_pair", {"panda_gripper": 0.0})
    assert abs(float(hand.axes[:, 0] @ slide[:3, 1])) > 0.999  # closes along the finger slide
    opened = hand.pinch_in_link(1.0).half[0] * 2.0
    # The 8 cm stroke plus both finger boxes (2 x 27 mm outer face): J_h spans whole pads.
    assert 0.08 < opened < 0.14, opened
    TrackerSession(robot, cell_m=0.02, grounding_wait_s=3.0, require_hands=True, derive_attach=True)


def test_the_hand_hull_holds_robocasas_hand_where_the_kernel_poses_it(
    omron: tuple[object, object],
) -> None:
    """#864: the hand was unmodelled, so the self-filter kept its depth points and their
    voxels stopped the open fingers at READY (Spark Isaac, HZ-0864-9: 16 false stops on
    panda_finger_pair, no PhysX contact). Independent of the generator: RoboCasa's own hand
    (collision + visual geoms), posed by MuJoCo, must lie inside the kernel's panda_hand
    hull posed by the manifest's FK, both from panda_link7."""
    model, data = omron
    robot = _robot()
    g = _geom(robot, _HAND)
    mujoco.mj_kinematics(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper0_right_right_gripper")
    l7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_link7")
    mesh = _body_mesh(model, data, body)
    assert mesh is not None
    in_l7 = np.linalg.inv(_tf(data, l7)) @ _tf(data, body)
    pts = np.asarray(mesh.vertices) @ in_l7[:3, :3].T + in_l7[:3, 3]
    from openral_core.kinematics import transform_from_xyz_rpy

    box = link_transform(robot, "panda_link7", _HAND, {}) @ transform_from_xyz_rpy(
        g.origin_xyz_rpy[:3], g.origin_xyz_rpy[3:]
    )
    local = (pts - box[:3, 3]) @ box[:3, :3]
    escape = float(tight_escape_per_point_m(g, local).max())
    assert escape <= _RIGID_TOLERANCE_M, f"RoboCasa's hand escapes the hull by {escape:.2e} m"
    # The hand frame is the URDF's (/tf), RoboCasa's mount 0.5 mm nearer the flange.
    mount = np.linalg.inv(_tf(data, l7)) @ _tf(
        data, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
    )
    kernel = link_transform(robot, "panda_link7", _HAND, {})
    assert np.linalg.norm(kernel[:3, 3] - mount[:3, 3]) < _FK_TOLERANCE_M


def test_a_gripper_link_whose_urdf_link_has_no_geometry_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CodeRabbit 4944312290: an empty URDF link (the Panda's panda_link8) must not
    silently drop the URDF half of the union fit."""
    monkeypatch.setitem(
        generate_tight_geometry.PANDA_GRIPPER_SOURCES, _HAND, (("right_gripper",), "panda_link8")
    )
    with pytest.raises(ValueError, match="no collision or visual geometry"):
        gripper_mesh_in_link_frame(_robot(), _HAND, _REPO / "robots" / "panda_mobile")


def test_emit_fits_only_the_gripper_links_the_manifest_declares() -> None:
    """CodeRabbit 4944312347: a panda manifest without the follower row (as before #861)
    fits the hand and the leader and skips the follower instead of failing."""
    robot = _robot()
    assert generate_tight_geometry.declared_gripper_links(robot) == [_HAND, *_FINGERS]
    legacy = robot.model_copy(update={"mimic_joints": []})
    assert generate_tight_geometry.declared_gripper_links(legacy) == [_HAND, _FINGERS[0]]


def test_the_sim_bridge_binds_the_hand_to_robocasas_hand_body(omron: tuple[object, object]) -> None:
    """The e-stop probe scope and the mesh-slop budget find panda_hand in RoboCasa's MJCF,
    where robosuite names its hand body ``gripper0_right_right_gripper`` (#864)."""
    from openral_hal.sim_sensor_bridge import kernel_checked_link_bodies

    model, _ = omron
    bodies = kernel_checked_link_bodies(model, _robot())
    hand = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bodies[_HAND])
    assert hand == "gripper0_right_right_gripper"


def test_the_hand_body_points_reach_the_slop_budget_in_the_link_frame(
    omron: tuple[object, object],
) -> None:
    """CodeRabbit 4945161348: RoboCasa's hand body is turned 90 degrees about z and mounted
    0.5 mm off the manifest's panda_hand frame, so the mesh-slop budget maps its points
    into the link frame (``welded_link_from_body``) before measuring the hand's corners.
    The static map equals the posed one: link7 -> body (MuJoCo) after link7 -> hand (FK)."""
    from openral_hal.sim_sensor_bridge import kernel_checked_link_bodies, welded_link_from_body

    model, data = omron
    robot = _robot()
    mujoco.mj_kinematics(model, data)
    bodies = kernel_checked_link_bodies(model, robot)
    got = welded_link_from_body(model, robot, bodies)[_HAND]
    l7 = bodies["panda_link7"]
    posed = np.linalg.inv(link_transform(robot, "panda_link7", _HAND, {})) @ (
        np.linalg.inv(_tf(data, l7)) @ _tf(data, bodies[_HAND])
    )
    assert np.allclose(got, posed, atol=1e-9)
    assert abs(got[0, 0]) < 0.5, "the body frame is turned against the link's"


def test_the_check_resamples_the_hand_hull_on_a_finer_grid_than_the_fit() -> None:
    """CodeRabbit 4945161366: under the shared sample cap a 320-vertex hull's grid collapses
    to 4 divisions whether 24 or 32 are asked for, so ``check`` re-measured the fitter's own
    points. Its own budget (``CHECK_MAX_SAMPLES``) gives the shipped hand hull a denser grid."""
    from openral_safety.tight_geometry import _facet_samples

    tight = _geom(_robot(), _HAND).tight_geometry
    assert tight is not None and tight.hull_vertices_m
    hull = np.asarray(tight.hull_vertices_m, dtype=float)
    fit = len(_facet_samples(hull, 24))
    check = len(_facet_samples(hull, 32, generate_tight_geometry.CHECK_MAX_SAMPLES))
    assert len(hull) == 320
    assert check > 2 * fit, (fit, check)

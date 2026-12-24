"""Build the OpenAMRobot 2.0 MuJoCo twin from its vendored URDF.

Upstream (``openAMRobot/openamr-upperbody-sw``) ships one combined URDF, plus
MoveIt and Gazebo configs, and no MJCF. ``robots/openamrobot_v2/openamrobot_v2.urdf``
is upstream's own expansion of it with OpenRAL's camera overlay
(``tools/openamrobot_v2_urdf.py``). This module turns it into an MJCF
once per URDF revision and caches the result under
``$OPENRAL_CACHE_DIR/openamrobot_v2/<sha>/``. Steps:

* resolve ``package://`` meshes via ``openral_core.assets.resolve_package_uri``
  (the pinned ``openarm_description`` / ``openamrobot_description`` clones). The
  OpenArm visual ``.dae`` meshes become their collision ``.stl`` twins, because
  MuJoCo reads no COLLADA.
* import the URDF with MuJoCo's native compiler, then free the base in the floor
  plane: ``base_x``/``base_y`` slides, a ``base_yaw`` hinge and a ``base_z`` slide on
  ``base_footprint``. None is actuated: the base moves on upstream's two drive wheels
  (``left/right_wheel_joint``, continuous), each with a ``<velocity>`` actuator, against
  a colliding floor, on four frictionless caster spheres (a swivel caster resists no
  direction). ``base_z`` lets gravity load the wheels; roll and pitch stay rigid.
* add one ``<position>`` actuator per manifest joint but the base, in manifest order. Arm and
  finger gains come from ``enactic/openarm_mujoco`` v2 (``openarm_bimanual.xml``
  @ 1daab06: DM8009 kp 230 kv 2.7, DM4340 kp 190 kv 2.2, DM4310 kp 30 kv 1.5,
  finger kp 30 kv 0.2; the twin's fingers run softer, kp 20 kv 0.4). Joint damping
  and frictionloss come from the URDF's
  ``<dynamics>`` (upstream's ``sim_dynamics:=on`` expansion) and armature from the
  vendored ``sim_dynamics_openarm_v2.yaml``. The lift takes that file's ``position_lifter`` kv and
  forcerange with a stiffer kp (see ``_LIFT_KP``). The wheel gain (``_WHEEL_KV``) is a
  velocity servo, not motor data. Gravity is on: everything that rides the lift
  carriage is gravity-compensated (``gravcomp``), as a real arm's controller does, so
  the OpenArm v2 gains hold the arms while the base and column load the wheels.
* add the mimic-finger equality, the wrist cameras on the URDF optical frames
  (OpenArm's wrist mount),
  and the floor. The head ZED is spliced by the generic camera rig
  from the manifest's ``sim_placement``, on ``openarm_left_base_link`` at the OpenArm
  shelf cell's head-camera pose. The URDF's ``head_camera_link`` (upstream's ZED body
  box) sits 2.5 mm behind that lens; the rig's camera is not a URDF frame.

Robot geoms collide with the world but not with each other (``contype`` 2 /
``conaffinity`` 1), as in the bare OpenArm twin. Self-collision is the safety
kernel's job, not the twin's.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from openral_core.assets import AssetFetchError
from openral_core.exceptions import ROSConfigError
from openral_core.pinned_clone import fetch_pinned_clone

from openral_hal import _openamrobot_platform_assets, _openarm_description_assets

if TYPE_CHECKING:
    import mujoco

__all__ = [
    "BASE_Z_JOINT",
    "OPENAMROBOT_V2_URDF",
    "UPSTREAM_URDF",
    "WHEEL_JOINTS",
    "compose_openamrobot_v2_grocery_store_mjcf",
    "compose_openamrobot_v2_walls_mjcf",
    "diff_drive_accel_limits",
    "ensure_openamrobot_v2_mjcf",
    "ensure_openamrobot_v2_upstream_mjcf",
]

#: The vendored, xacro-expanded URDF (repo checkout layout, as ``panda_mobile``).
OPENAMROBOT_V2_URDF: Path = (
    Path(__file__).resolve().parents[4] / "robots/openamrobot_v2/openamrobot_v2.urdf"
)
#: Upstream's own expansion, vendored unmodified (``tools/openamrobot_v2_urdf.py``).
UPSTREAM_URDF: Path = OPENAMROBOT_V2_URDF.with_name("upstream") / "combined_robot.urdf"
#: ``robots/openamrobot_v2_upstream``: upstream's robot as it ships, at the grocery scene's
#: pin (ros2_control blocks dropped, ``tools/openamrobot_v2_urdf.py``).
OPENAMROBOT_V2_UPSTREAM_URDF: Path = (
    OPENAMROBOT_V2_URDF.parents[1] / "openamrobot_v2_upstream/openamrobot_v2_upstream.urdf"
)
# (MJCF camera, URDF optical frame, vertical fovy deg). openamrobot_v2: OpenArm's wrist
# Arducams on OpenArm's mount (the head ZED comes from the manifest's camera rig).
_OPENRAL_CAMERAS: tuple[tuple[str, str, float], ...] = (
    ("wrist_left", "left_wrist_camera_optical_frame", 55.4),
    ("wrist_right", "right_wrist_camera_optical_frame", 55.4),
)
# openamrobot_v2_upstream: upstream's generator (upperbody-sw simulation/openamr_sim/mjcf.py)
# puts one camera on each optical frame, in this model order: the base Orbbec Gemini 336L at
# its datasheet's 68 deg vertical, and the head ZED Mini and the wrists, whose field of view
# upstream does not know, at MuJoCo's default 45 deg.
_UPSTREAM_CAMERAS: tuple[tuple[str, str, float], ...] = (
    ("base_camera", "base_camera_color_optical_frame", 68.0),
    ("head_camera", "head_camera_optical_frame", 45.0),
    ("left_wrist_camera", "left_wrist_camera_optical_frame", 45.0),
    ("right_wrist_camera", "right_wrist_camera_optical_frame", 45.0),
)
#: ``openamrobot_v2_upstream``'s start pose, its MJCF keyframe ``home`` (the manifest's
#: ``arms_down_pose``, ``keyframe_index: 0``): upstream's roadmap home (ARM_POSE of
#: docs.openamrobot.ai/assets/roadmap/robot.html), elbows bent over the base front and
#: 0.2 m clear of the totes. Every joint at 0 would put the fingers into the tote floors.
_UPSTREAM_HOME: tuple[tuple[str, float], ...] = tuple(
    (f"openarm_{side}_joint{i + 1}", v)
    for side, pose in (
        ("left", (0.25, -0.12, 0.0, 1.9, 0.0, -0.78, 0.0)),
        ("right", (-0.25, 0.12, 0.0, 1.9, 0.0, 0.78, 0.0)),
    )
    for i, v in enumerate(pose)
)

# Upstream's simulator joint dynamics (openamr-upperbody-sw
# config/sim_dynamics/openarm_v2.yaml, vendored unchanged). The URDF is expanded with
# sim_dynamics:=on, so each OpenArm joint's damping and friction arrive in its
# <dynamics> element; armature has no URDF element and is read from this file.
_SIM_DYNAMICS: Path = OPENAMROBOT_V2_URDF.with_name("sim_dynamics_openarm_v2.yaml")
# (kp, kv) position-actuator gains: openarm_mujoco v2 (openarm_bimanual.xml @ 1daab06,
# unchanged since 45d4c29). Upstream's profile carries no actuator gains.
_DM8009 = (230.0, 2.7)
_DM4340 = (190.0, 2.2)
_DM4310 = (30.0, 1.5)
# Fingers: softer and better damped than openarm_mujoco's kp 30 kv 0.2. With the soft
# finger contacts below, kp 20 kv 0.4 held and carried all six grocery classes
# (0.15-1 kg) through a 0.25 m lift and a +-0.4 rad shoulder swing; kp 30 did no better.
_FINGER = (20.0, 0.4)
# Finger collision: the OpenArm finger is a C-shaped claw, and MuJoCo collides a mesh as
# its convex hull, so one hull per finger turns the claw's inner face into a slanted
# wedge that squeezes a pinched object out (no grocery object held at any setting).
# enactic/openarm_mujoco splits each finger into four convex parts that keep the claw's
# shape; they are the twin's finger meshes cut up (bounding boxes agree within 0.1 mm).
_ENACTIC_SHA = "1daab06716b779376dbe7f01fb0548f8b539bb35"  # the sim_dynamics profile's source
_ENACTIC_URL = "https://github.com/enactic/openarm_mujoco.git"
_FINGER_PARTS = 4
# (twin finger body, Enactic part stem): ee_link1 is the inner finger, ee_link2 the outer.
_FINGER_LINKS = (("ee_link1", "finger_inner"), ("ee_link2", "finger_outer"))
# Grip contacts are soft and decide the finger-object pair (priority 2 beats the store
# objects' stiff priority 1): a 20 ms time constant and a 4 mm impedance ramp let the
# fingertip pad give a little, like rubber, so the squeeze spreads over several contacts
# instead of one stiff point. Friction 1.5 with torsional friction (condim 4) against a
# pinch spin. A scene that grasps also wants elliptic cones and impratio 10 on its
# option (the grocery scene sets them); the bare twin keeps pyramidal cones, which its
# wheel-drive tuning assumes.
_FINGER_CONTACT: dict[str, Any] = {
    "condim": 4,
    "priority": 2,
    "friction": [1.5, 0.01, 0.01],
    "solref": [0.02, 1.0],
    "solimp": [0.7, 0.95, 0.004, 0.5, 2.0],
}
_ARM_GAINS = (_DM8009, _DM8009, _DM4340, _DM4340, _DM4310, _DM4310, _DM4310)
#: The passive slide on ``base_footprint`` (after the manifest's planar ``base_joints``)
#: that lets gravity load the wheels.
BASE_Z_JOINT: str = "base_z"
#: Upstream's drive wheels (continuous joints on ``base_link``), left then right.
WHEEL_JOINTS: tuple[str, str] = ("left_wheel_joint", "right_wheel_joint")
# Wheel servo (MuJoCo intvelocity: a speed command integrated into a position target),
# N*m per rad and N*m per rad/s. Tuning values, not ZLAC8015D motor data.
_WHEEL_KP, _WHEEL_KV = 500.0, 50.0
# Bound on the integrated wheel angle MuJoCo requires; 1e6 rad is ~27 h at full speed.
_WHEEL_ACT_LIMIT_RAD = 1.0e6
# Caster spheres (the URDF's fixed `*_caster_link` / `*_wheel_link` pairs): MuJoCo has
# no swivel caster, so their contact is frictionless and they only carry load.
_CASTER_LINKS: tuple[str, ...] = (
    "fl_wheel_link",
    "fr_wheel_link",
    "bl_wheel_link",
    "br_wheel_link",
)
#: Every body on (or below) this link rides the lift and is gravity-compensated.
_GRAVCOMP_ROOT = "lift_carriage_link"
# openarm_mujoco's position_lifter kp (8000) sags 24 mm under the arms with
# gravity on; 1e5 holds within 2.3 mm (upstream's 8 Nov carriage masses). Its kv
# and forcerange are kept.
_LIFT_KP, _LIFT_KV, _LIFT_FORCE = 1.0e5, 4000.0, 3000.0


def diff_drive_accel_limits(urdf_path: Path = UPSTREAM_URDF) -> tuple[float, float]:
    """``(linear m/s^2, angular rad/s^2)`` of upstream's DiffDrive plugin (its ``max_*``).

    Upstream configures its Gazebo diff drive in the vendored, unmodified
    ``upstream/combined_robot.urdf``; the twin ramps a wheel command by these limits,
    as that controller does, so a step command does not spin the wheels.

    Raises:
        ROSConfigError: The file cannot be read or parsed, has no DiffDrive plugin, or the
            plugin lacks a limit.

    Example:
        >>> diff_drive_accel_limits()
        (0.5, 1.0)
    """
    try:
        root = ET.parse(urdf_path).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ROSConfigError(
            f"{urdf_path}: cannot read upstream's DiffDrive limits: {exc}"
        ) from exc
    for plugin in root.iter("plugin"):
        if plugin.get("name", "").endswith("DiffDrive"):
            try:
                return (
                    float(plugin.findtext("max_linear_acceleration", "")),
                    float(plugin.findtext("max_angular_acceleration", "")),
                )
            except ValueError as exc:
                raise ROSConfigError(f"{urdf_path}: DiffDrive acceleration limits: {exc}") from exc
    raise ROSConfigError(f"{urdf_path}: no DiffDrive plugin")


def _enactic_collision_dir() -> Path:
    """Enactic's OpenArm v2 collision meshes (``v2/assets/collision``), cloned on first use."""
    base = Path(os.environ.get("OPENRAL_CACHE_DIR") or Path.home() / ".cache" / "openral")
    repo = base / "openarm_mujoco" / _ENACTIC_SHA
    parts = Path("v2/assets/collision")

    def complete(clone: Path) -> bool:
        return all(
            (clone / parts / f"{stem}_part_{i:02d}{side}.stl").is_file()
            for _, stem in _FINGER_LINKS
            for i in range(_FINGER_PARTS)
            for side in ("", "_left")
        )

    if not complete(repo):
        try:
            fetch_pinned_clone(
                _ENACTIC_URL,
                _ENACTIC_SHA,
                repo,
                what="OpenArm v2 finger collision",
                keep_if=complete,
            )
        except ROSConfigError as exc:  # resolve_asset reports it as AssetFetchError
            raise ROSConfigError(
                f"{exc}. The OpenAMRobot 2.0 twin needs these meshes once: build it once with "
                f"network access, or copy {repo} from a host that has it."
            ) from AssetFetchError(str(exc))
    return repo / parts


def _split_finger_collision(spec: Any, alias_dir: Path) -> None:  # noqa: ANN401  # reason: mujoco.MjSpec
    """Replace each finger's one-hull collision geom with Enactic's four convex parts."""
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    parts = _enactic_collision_dir()
    for side, suffix in (("left", "_left"), ("right", "")):
        for link, stem in _FINGER_LINKS:
            body = spec.body(f"openarm_{side}_{link}")
            for geom in list(body.geoms):
                if geom.contype or geom.conaffinity:
                    spec.delete(geom)
            for i in range(_FINGER_PARTS):
                src = parts / f"{stem}_part_{i:02d}{suffix}.stl"
                if not src.is_file():
                    raise ROSConfigError(f"OpenArm finger collision part missing: {src}")
                alias = alias_dir / f"{side}_{src.name}"
                alias.symlink_to(src)
                mesh = f"openarm_{side}_{stem}_part_{i}"
                spec.add_mesh(name=mesh, file=str(alias))
                body.add_geom(
                    name=f"openarm_{side}_{link}_collision_{i}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=mesh,
                    contype=2,
                    conaffinity=1,
                    group=3,
                    density=0.0,  # the URDF inertial already carries the finger's mass
                    **_FINGER_CONTACT,
                )


def _actuated_joints() -> list[tuple[str, tuple[float, float]]]:
    """The MJCF joint each actuator drives, in ``robots/openamrobot_v2/robot.yaml`` order."""
    out: list[tuple[str, tuple[float, float]]] = []
    for side in ("left", "right"):
        out += [(f"openarm_{side}_joint{i + 1}", g) for i, g in enumerate(_ARM_GAINS)]
        out.append((f"openarm_{side}_finger_joint1", _FINGER))
    return out


def _mujoco_urdf(urdf_xml: str, alias_dir: Path) -> str:
    """``urdf_xml`` with every mesh made an absolute STL path MuJoCo can load.

    MuJoCo's URDF compiler names a mesh asset after its file and ignores ``scale``
    when it reuses one. The OpenArm macro draws the left arm from the same STLs as the
    right, mirrored with ``scale="1 -1 1"``, so both arms would get whichever mirror
    came first (the right arm's collision meshes ended up as the left's). Each
    distinct (file, scale) pair therefore gets its own file name: a symlink under
    ``alias_dir`` that lives with the cached MJCF.
    """
    from openral_core.assets import AssetRefError, resolve_package_uri  # noqa: PLC0415

    aliases: dict[tuple[str, str], str] = {}

    def _sub(match: re.Match[str]) -> str:
        uri, rest = match.group(1), match.group(2)
        if uri.endswith(".dae"):
            uri = uri.replace("/visual/", "/collision/")[: -len(".dae")] + ".stl"
        try:
            path = resolve_package_uri(uri)
        except AssetRefError as exc:
            raise ROSConfigError(f"openamrobot_v2 MJCF build: {exc}") from exc
        scale = re.search(r'scale="([^"]+)"', rest)
        key = (str(path), scale.group(1) if scale else "1 1 1")
        if key not in aliases:
            alias = alias_dir / f"{path.stem}_{len(aliases)}{path.suffix}"
            alias.symlink_to(path)
            aliases[key] = str(alias)
        return f'<mesh filename="{aliases[key]}"{rest}'

    xml = re.sub(r'<mesh filename="(package://[^"]+)"([^>]*>)', _sub, urdf_xml)
    compiler = (
        '<mujoco><compiler discardvisual="false" fusestatic="false" '
        'strippath="false" angle="radian"/></mujoco>'
    )
    return re.sub(r"(<robot\b[^>]*>)", r"\1" + compiler, xml, count=1)


def _set_home_key(spec: Any, home: tuple[tuple[str, float], ...]) -> None:  # noqa: ANN401  # reason: mujoco.MjSpec
    """Make ``home`` the spec's only keyframe: its ``qpos0`` with the ``home`` joints set.

    Rebuilt whole after every body is added: MuJoCo pads a short keyframe with zeros,
    which would teleport a free body (a store product) to the origin.
    """
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    for key in list(spec.keys):
        spec.delete(key)
    if not home:
        return
    model = spec.compile()
    qpos = model.qpos0.copy()
    for joint, value in home:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if jid < 0:  # -1 would index the last joint: a store body's free joint
            raise ROSConfigError(f"home keyframe joint {joint!r} is not in the model")
        qpos[model.jnt_qposadr[jid]] = value
    spec.add_key(name="home", qpos=qpos.tolist())


def _build(
    urdf_xml: str,
    alias_dir: Path,
    cameras: tuple[tuple[str, str, float], ...],
    home: tuple[tuple[str, float], ...] = (),
) -> str:
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    spec = mujoco.MjSpec.from_string(_mujoco_urdf(urdf_xml, alias_dir))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Room for a full-HD offscreen render (the default framebuffer is 640x480).
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080

    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:  # collision geom (visuals import as 0/0)
            geom.contype, geom.conaffinity = 2, 1
            # Group 3 is not rendered by default, so cameras and viewers draw the
            # visual meshes instead of the coarse collision shells drawn over them
            # (the chassis box hid the base meshes). Contacts and mj_ray (lidar,
            # depth ray-cast) ignore groups unless asked, so they still hit these.
            geom.group = 3

    _split_finger_collision(spec, alias_dir)

    base = spec.body("base_footprint")
    slide, hinge = mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE
    base_joints = [("base_x", slide, (1, 0, 0)), ("base_y", slide, (0, 1, 0))]
    base_joints += [("base_yaw", hinge, (0, 0, 1)), (BASE_Z_JOINT, slide, (0, 0, 1))]
    # base_footprint is the URDF root and the first body, so its joints lead qpos
    # (0..3) in this order, ahead of the wheels, lift_joint and the arms. Unactuated:
    # the wheels move the base, and these joints measure where it is.
    for name, jtype, axis in base_joints:
        base.add_joint(name=name, type=jtype, axis=axis)
    for link in _CASTER_LINKS:
        for geom in spec.body(link).geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = [0.0, 0.0, 0.0]

    def _gravcomp(body: object) -> None:
        body.gravcomp = 1.0  # type: ignore[attr-defined]  # reason: mujoco MjsBody
        for child in body.bodies:  # type: ignore[attr-defined]  # reason: mujoco MjsBody
            _gravcomp(child)

    _gravcomp(spec.body(_GRAVCOMP_ROOT))

    def _position(joint: str, kp: float, kv: float, force: float | None = None) -> None:
        act = spec.add_actuator(name=f"{joint}_ctrl", target=joint)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.set_to_position(kp=kp, kv=kv)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        if force is not None:
            act.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            act.forcerange = [-force, force]

    _position("lift_joint", _LIFT_KP, _LIFT_KV, _LIFT_FORCE)
    for joint_name, (kp, kv) in _actuated_joints():
        _position(joint_name, kp, kv)
    # Damping and frictionloss came in with the URDF's <dynamics>; armature has no URDF
    # element, so it is set here from upstream's profile (fingers included).
    profile = yaml.safe_load(_SIM_DYNAMICS.read_text())["joints"]
    for joint_name, entry in profile.items():
        spec.joint(joint_name).armature = float(entry["armature"]["value"])
    # Every position actuator clamps to its joint range.
    for act in spec.actuators:
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.inheritrange = 1.0
    # The wheels last (actuators 17, 18), after the manifest's position actuators.
    for wheel in WHEEL_JOINTS:
        act = spec.add_actuator(name=f"{wheel}_vel", target=wheel)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        # Integrated velocity: ctrl is a wheel speed, the actuator's activation integrates
        # it into a position target, and a PD servo tracks that. A zero speed then holds
        # the wheel where it is (a driver's brake), instead of letting the base creep.
        act.set_to_intvelocity(kp=_WHEEL_KP, kv=_WHEEL_KV)
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        act.actlimited = mujoco.mjtLimited.mjLIMITED_TRUE
        act.actrange = [-_WHEEL_ACT_LIMIT_RAD, _WHEEL_ACT_LIMIT_RAD]

    for side in ("left", "right"):
        spec.add_equality(
            name=f"openarm_{side}_finger_mimic",
            type=mujoco.mjtEq.mjEQ_JOINT,
            name1=f"openarm_{side}_finger_joint1",
            name2=f"openarm_{side}_finger_joint2",
            data=[0, 1, 0, 0, 0] + [0] * 6,
            solref=[0.005, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
        )

    # Optical frames are REP-103 (z forward, y down); a MuJoCo camera looks
    # down -z with +y up, so a half-turn about x maps one onto the other.
    for camera, frame_body, fovy in cameras:
        spec.body(frame_body).add_camera(name=camera, pos=[0, 0, 0], quat=[0, 1, 0, 0], fovy=fovy)

    # A 1 m checker so camera frames show the base moving.
    spec.add_texture(
        name="floor_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.42, 0.44, 0.47],
        rgb2=[0.55, 0.57, 0.6],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(name="floor_grid", texrepeat=[1, 1], texuniform=True)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_grid"
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        material="floor_grid",
        # Touches the robot's geoms (contype 2) only: world geoms (walls, the walls
        # scene's sinking boxes) pass through it, as before.
        contype=0,
        conaffinity=2,
    )
    spec.worldbody.add_light(
        pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    )
    _set_home_key(spec, home)
    spec.compile()
    return str(spec.to_xml())


def ensure_openamrobot_v2_upstream_mjcf() -> str:
    """Return the cached MJCF of upstream's own robot (``openarm:openamrobot_v2_upstream``).

    The same twin build as ``ensure_openamrobot_v2_mjcf`` from upstream's URDF, with
    upstream's four cameras (``base_camera``, ``head_camera``, ``left/right_wrist_camera``)
    and one keyframe, ``home`` (``_UPSTREAM_HOME``), which the twin starts in.

    Example:
        >>> import mujoco
        >>> m = mujoco.MjModel.from_xml_path(ensure_openamrobot_v2_upstream_mjcf())
        >>> [m.camera(i).name for i in range(m.ncam)]
        ['base_camera', 'head_camera', 'left_wrist_camera', 'right_wrist_camera']
        >>> m.nkey, m.key(0).name
        (1, 'home')
    """
    return ensure_openamrobot_v2_mjcf(
        OPENAMROBOT_V2_UPSTREAM_URDF, _UPSTREAM_CAMERAS, _UPSTREAM_HOME
    )


def ensure_openamrobot_v2_mjcf(
    urdf_path: Path = OPENAMROBOT_V2_URDF,
    cameras: tuple[tuple[str, str, float], ...] = _OPENRAL_CAMERAS,
    home: tuple[tuple[str, float], ...] = (),
) -> str:
    """Return the cached OpenAMRobot 2.0 MJCF path, building it on first use.

    The cache key hashes the URDF, this module's source, the three mesh-clone pins
    (openarm_description, openamr-platform-sw, openarm_mujoco) and ``cameras`` /
    ``home``, so an edited URDF or builder, or a bumped pin, never serves a stale twin. The
    entry (MJCF plus mesh aliases) is built in a staging dir and renamed into place,
    so concurrent workers never read a partial one.

    Raises:
        ROSConfigError: The URDF is missing, a mesh cannot be resolved, or
            MuJoCo rejects the model.

    Example:
        >>> ensure_openamrobot_v2_mjcf(Path("/nonexistent.urdf"))
        Traceback (most recent call last):
        ...
        openral_core.exceptions.ROSConfigError: openamrobot_v2 URDF not found: /nonexistent.urdf
    """
    if not urdf_path.is_file():
        raise ROSConfigError(f"openamrobot_v2 URDF not found: {urdf_path}")
    urdf_xml = urdf_path.read_text()
    # An edited builder or dynamics profile never serves a stale twin.
    builder = Path(__file__).read_bytes() + _SIM_DYNAMICS.read_bytes()
    # The mesh aliases point into the pinned clones: a bumped pin is a new entry.
    pins = (
        f"{_openarm_description_assets._PINNED_SHA}:{_openamrobot_platform_assets._PINNED_SHA}"
        f":{_ENACTIC_SHA}"
    )
    key = hashlib.sha256(
        builder + urdf_xml.encode() + pins.encode() + repr((cameras, home)).encode()
    ).hexdigest()[:16]
    base = Path(os.environ.get("OPENRAL_CACHE_DIR") or Path.home() / ".cache" / "openral")
    out = base / "openamrobot_v2" / key / "openamrobot_v2.xml"
    if out.is_file():
        return str(out)
    # Build in a private staging dir (the MJCF plus its mesh aliases), point the
    # MJCF at the final dir, then rename the dir into place whole: a concurrent
    # worker sees the finished entry or none, never a partial one.
    staging = out.parent.with_name(f".{key}.{uuid.uuid4().hex}")
    (staging / "meshes").mkdir(parents=True)
    try:
        xml = _build(urdf_xml, staging / "meshes", cameras, home)
        (staging / out.name).write_text(xml.replace(str(staging), str(out.parent)))
        try:
            staging.rename(out.parent)
        except OSError:
            if not out.is_file():  # not a concurrent winner: a real failure
                raise
    except ValueError as exc:  # mujoco's spec/compile errors
        raise ROSConfigError(f"openamrobot_v2 MJCF build failed: {exc}") from exc
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return str(out)


# (name, centre xy, half-extents xy): walls of a 20 m x 20 m room around the
# spawn pose, plus pillars that break its symmetry so scan matching has one fit.
_ROOM_WALLS: tuple[tuple[str, tuple[float, float], tuple[float, float]], ...] = (
    ("wall_east", (10.0, 0.0), (0.1, 10.1)),
    ("wall_west", (-10.0, 0.0), (0.1, 10.1)),
    ("wall_north", (0.0, 10.0), (10.1, 0.1)),
    ("wall_south", (0.0, -10.0), (10.1, 0.1)),
    ("pillar_a", (6.0, 3.0), (0.3, 0.3)),
    ("pillar_b", (-4.0, 6.5), (0.5, 0.25)),
    ("pillar_c", (3.0, -7.0), (0.25, 0.6)),
)
_WALL_HEIGHT_M = 1.5


# A transient box: 2 m tall on a vertical slide, pulled by a joint spring towards a
# rest 3 m below the floor through heavy damping (time constant damping / stiffness
# = 90 s), so it stands in the lidar plane while the graph comes up and leaves it
# ~80 s of sim time after connect: a costmap obstacle that disappears. A spring, not
# gravity: the box is gravity-compensated, so its fall stays the spring's.
_TRANSIENT_HALF = (0.1, 0.1, 1.0)
_TRANSIENT_REST_M, _TRANSIENT_STIFFNESS, _TRANSIENT_DAMPING = -3.0, 10.0, 900.0


def compose_openamrobot_v2_walls_mjcf(
    sinking_boxes: list[list[float]] | None = None,
) -> tuple[str, Path]:
    """The twin inside a 20 m walled room with three pillars (``composition`` hook).

    A ground-truth world for odometry, ``/scan`` and SLAM: every wall and pillar
    is at a known pose (``_ROOM_WALLS``), so a scan or a map can be checked against it.

    Args:
        sinking_boxes: ``[x, y]`` centres of 0.2 m x 0.2 m x 2 m boxes that start
            standing and sink through the floor, leaving the lidar plane ~80 s of
            sim time after connect: obstacles a costmap must clear.

    Returns:
        ``(xml, meshdir)``: the scene MJCF and the twin's mesh-alias dir.
    """
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    twin = Path(ensure_openamrobot_v2_mjcf())
    spec = mujoco.MjSpec.from_file(str(twin))
    for name, (x, y), (hx, hy) in _ROOM_WALLS:
        spec.worldbody.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, _WALL_HEIGHT_M / 2],
            size=[hx, hy, _WALL_HEIGHT_M / 2],
            rgba=[0.75, 0.62, 0.45, 1.0],
        )
    for i, (x, y) in enumerate(sinking_boxes or ()):
        body = spec.worldbody.add_body(
            name=f"sinking_box_{i}", pos=[x, y, _TRANSIENT_HALF[2]], gravcomp=1.0
        )
        body.add_joint(
            name=f"sinking_box_{i}_z",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            stiffness=[_TRANSIENT_STIFFNESS, 0.0, 0.0],
            springref=_TRANSIENT_REST_M,
            damping=[_TRANSIENT_DAMPING, 0.0, 0.0],
            range=[_TRANSIENT_REST_M, 0.0],
            limited=mujoco.mjtLimited.mjLIMITED_TRUE,
        )
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(_TRANSIENT_HALF),
            mass=1.0,
            rgba=[0.85, 0.25, 0.2, 1.0],
        )
    spec.compile()
    return str(spec.to_xml()), twin.parent / "meshes"


#: The grocery store, exported from upstream's ``store.py`` (see the file's ``source``).
GROCERY_STORE_LAYOUT: Path = (
    Path(__file__).resolve().parents[4] / "scenes/deploy/assets/grocery_store/layout.json"
)
# Store geoms touch the robot, each other and the twin's floor (contype 2 / conaffinity
# 1 robot, 0 / 2 floor); the static ones are world-body geoms, so they skip the floor.
_STORE_CONTACT = {"contype": 3, "conaffinity": 3}
# The tote and product are stiff: at MuJoCo's default (solref 0.02) the OpenArm fingers'
# squeeze (kp 30 then, one hull per finger) sank 26 mm into the 35 mm product and it
# never left the tote. 0.004 s is the stiffest MuJoCo honours at the twin's ~2 ms step
# (2 x timestep); priority 1
# makes these parameters the pair's against the store. Against the fingers the twin's
# soft finger contact (priority 2, ``_FINGER_CONTACT``) decides instead.
_OBJECT_CONTACT: dict[str, float | list[float]] = {
    "solref": [0.004, 1.0],
    "solimp": [0.95, 0.99, 0.001, 0.5, 2.0],
    "priority": 1,
}
_POSE_LEN = 7  # [x, y, z, qw, qx, qy, qz]
# Outside this range MuJoCo's own normalisation under- or overflows to a zero quaternion.
_QUAT_NORM_RANGE = (1e-9, 1e9)


def _check_pose(pose: list[float] | None) -> None:
    """Refuse a ``product_pose`` that is not 7 finite numbers with a usable quaternion."""
    if pose is None:
        return
    ok = isinstance(pose, list | tuple) and len(pose) == _POSE_LEN
    try:  # an int too large for a float overflows rather than failing isfinite
        ok = ok and all(isinstance(v, int | float) and math.isfinite(v) for v in pose)
        ok = ok and _QUAT_NORM_RANGE[0] <= math.hypot(*pose[3:]) <= _QUAT_NORM_RANGE[1]
    except OverflowError:
        ok = False
    if not ok:
        raise ROSConfigError(
            "product_pose needs [x, y, z, qw, qx, qy, qz], finite, with a quaternion of norm "
            f"1e-9 to 1e9, got {pose}"
        )


def _add_store_look(spec: mujoco.MjSpec, lights: list[dict[str, Any]]) -> None:
    """Upstream's <visual>, <statistic>, skybox, visual floor and lights (compose_mujoco.py)."""
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    world = spec.worldbody
    # Upstream's <visual>, <statistic>, skybox and visual floor (compose_mujoco.py), so
    # cameras see what the embodied-ai recordings saw.
    head = spec.visual.headlight
    head.ambient, head.diffuse, head.specular = [0.25] * 3, [0.35] * 3, [0.05] * 3
    spec.visual.quality.shadowsize, spec.visual.quality.offsamples = 2048, 4
    spec.visual.map.znear, spec.visual.map.zfar, spec.visual.map.shadowclip = 0.005, 8.0, 1.2
    spec.stat.extent, spec.stat.center = 8.0, [1.2, 0.0, 0.7]
    spec.add_texture(
        name="store_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.82, 0.85, 0.90],
        rgb2=[0.35, 0.38, 0.44],
        width=256,
        height=256,
    )
    spec.add_texture(
        name="store_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.46, 0.47, 0.48],
        rgb2=[0.43, 0.44, 0.45],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(
        name="store_floor", texrepeat=[100, 100], reflectance=0.12, specular=0.3
    )
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "store_floor_tex"
    world.add_geom(
        name="store_floor_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[50, 50, 0.001],
        pos=[1.4, 0, 0.001],
        material="store_floor",
        contype=0,
        conaffinity=0,
    )
    # Upstream's lights (compose_mujoco.py): only the first casts shadows.
    for k, light in enumerate(lights):
        world.add_light(
            name=f"store_light{k}",
            pos=light["pos"],
            dir=light["dir"],
            diffuse=[0.45, 0.45, 0.43],
            specular=[0.1, 0.1, 0.1],
            castshadow=k == 0,
            cutoff=70,
            exponent=2,
        )


def compose_openamrobot_v2_grocery_store_mjcf(
    product_pose: list[float] | None = None,
) -> tuple[str, Path]:
    """Upstream's robot at the pick station of its grocery store (``composition`` hook).

    The robot is ``openamrobot_v2_upstream`` (``ensure_openamrobot_v2_upstream_mjcf``):
    upstream's own URDF and cameras, as the embodied-ai recordings saw them.

    Four shelf rows of three 1.2 m units around two 1.5 m aisles, static filler
    products, a packing table, and on shelf R1's 0.82 m board in front of the robot a
    free tote holding the free ``target_product`` (0.035 x 0.035 x 0.14 m, 0.15 kg).
    The robot's ``base_footprint`` starts at the origin facing +x, upstream's pick
    station. The geometry is ``GROCERY_STORE_LAYOUT``, upstream ``openamr-upperbody-sw`` #169's
    ``store.py`` output; regenerate it as ``robots/openamrobot_v2_upstream/README.md``
    says.

    Args:
        product_pose: ``[x, y, z, qw, qx, qy, qz]`` world pose of ``target_product``,
            an embodied-ai scenario's ``object_pose``. ``None`` keeps the store's start.

    Returns:
        ``(xml, meshdir)``: the scene MJCF and the twin's mesh-alias dir.

    Raises:
        ROSConfigError: ``product_pose`` is not 7 finite numbers with a quaternion of
            norm 1e-9 to 1e9, or ``GROCERY_STORE_LAYOUT`` is missing (no repo checkout).

    Example:
        >>> compose_openamrobot_v2_grocery_store_mjcf(product_pose=[0.77, 0.08, 0.895, 0, 0, 0, 0])
        Traceback (most recent call last):
        ...
        openral_core.exceptions.ROSConfigError: product_pose needs [x, y, z, qw, qx, qy, qz], \
finite, with a quaternion of norm 1e-9 to 1e9, got [0.77, 0.08, 0.895, 0, 0, 0, 0]
    """
    _check_pose(product_pose)
    if not GROCERY_STORE_LAYOUT.is_file():
        raise ROSConfigError(f"grocery store layout not found: {GROCERY_STORE_LAYOUT}")
    import mujoco  # noqa: PLC0415  # reason: optional sim-only dep

    layout = json.loads(GROCERY_STORE_LAYOUT.read_text())
    twin = Path(ensure_openamrobot_v2_upstream_mjcf())
    spec = mujoco.MjSpec.from_file(str(twin))
    world = spec.worldbody

    def _geom(  # reason: e is a JSON layout entry (dict[str, Any])
        parent: mujoco.MjsBody, e: dict[str, Any], **kw: float | list[float]
    ) -> None:
        yaw = float(e.get("yaw", 0.0))
        if e.get("kind", "box") == "box":
            gtype, size = mujoco.mjtGeom.mjGEOM_BOX, [s / 2.0 for s in e["size"]]
        else:
            gtype = mujoco.mjtGeom.mjGEOM_CYLINDER
            size = [e["radius"], e["height"] / 2.0, 0.0]
        parent.add_geom(
            name=e["name"],
            type=gtype,
            size=size,
            pos=e["pos"],
            quat=[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)],
            rgba=e.get("rgba", [0.12, 0.38, 0.72, 1.0]),
            **kw,
        )

    # A pinch holds: with pyramidal cones and no noslip pass the hinged fingertips squeezed
    # the product forward out of the grip (it slid, the hulls crossed it by 33 mm for
    # ~40 ms, and it dropped); elliptic cones, impratio 10 and 5 noslip iterations hold it
    # (4 mm peak, 0.1 mm while held, lifted 45 mm by a scripted left-arm grasp).
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.noslip_iterations = 5
    _add_store_look(spec, layout["lights"])
    for e in layout["static"]:
        _geom(world, e, **_STORE_CONTACT)
    for e in layout["markings"]:  # floor tape, visual only
        _geom(world, e, contype=0, conaffinity=0)
    for name in ("tote", "product"):
        obj = layout[name]
        sx, sy, sz = obj["size"]
        mass = obj["mass"]
        body = world.add_body(name=obj["name"], pos=obj["pos"])
        if name == "product" and product_pose is not None:
            body.pos, body.quat = product_pose[:3], product_pose[3:]
        body.add_freejoint(name=f"{obj['name']}_free")
        # Upstream's inertial: the box inertia of the outer size, the tote's mass a third up.
        body.ipos = [0.0, 0.0, sz / 3.0] if name == "tote" else [0.0, 0.0, 0.0]
        body.mass = mass
        body.inertia = [
            mass * (sy * sy + sz * sz) / 12.0,
            mass * (sx * sx + sz * sz) / 12.0,
            mass * (sx * sx + sy * sy) / 12.0,
        ]
        body.explicitinertial = True
        friction = [obj["friction"], 0.005, 0.0001]
        if name == "tote":
            for part in obj["parts"]:
                _geom(
                    body,
                    {**part, "name": f"tote_{part['name']}"},
                    friction=friction,
                    **_STORE_CONTACT,
                    **_OBJECT_CONTACT,
                )
        else:
            # priority 1 (_OBJECT_CONTACT): the product's friction is the pair coefficient
            # against the tote (the fingers' priority 2 sets theirs); condim 4 adds
            # torsional friction against a spin.
            _geom(
                body,
                {**obj, "name": f"{obj['name']}_geom", "pos": [0.0, 0.0, 0.0]},
                friction=friction,
                condim=4,
                **_STORE_CONTACT,
                **_OBJECT_CONTACT,
            )
            body.add_site(name=f"{obj['name']}_site", size=[0.004, 0, 0], rgba=[1, 1, 1, 0])
    _set_home_key(spec, _UPSTREAM_HOME)  # the twin's, rebuilt over the store's bodies
    spec.compile()
    return str(spec.to_xml()), twin.parent / "meshes"

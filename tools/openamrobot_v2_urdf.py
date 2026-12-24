"""Build the two OpenAMRobot 2.0 URDFs from upstream's vendored expansions.

``openamrobot_v2_upstream`` is upstream's robot as upstream ships it, its expansion with
the ``<ros2_control>``/``<transmission>`` blocks dropped (see below), plus the two totes
of upstream's roadmap model (``TOTE``), one under each arm on a riser over the base. The rest of
this docstring is about ``openamrobot_v2``, upstream's URDF plus OpenRAL's camera overlay.

``robots/openamrobot_v2/upstream/combined_robot.urdf`` is upstream's own expansion of
``openamr-upperbody-sw`` ``combined_robot.xacro`` with its default arguments plus
``sim_dynamics:=on``, vendored byte-for-byte. OpenRAL changes exactly two things:

* the wrist cameras: upstream's are placeholders (marker boxes 5 cm beside the hand that
  never see the fingers); they go to OpenArm's wrist-camera mount, the view the OpenArm
  rSkills were trained on, and their marker boxes are dropped;
* the head camera: upstream's assembly moves rigidly onto the head ZED lens at the OpenArm
  shelf cell's pose (``robots/openamrobot_v2/README.md`` "Head camera").

It also drops upstream's ``<ros2_control>`` and ``<transmission>`` blocks:
controller_manager configuration OpenRAL never reads, whose ``<joint>`` entries would
otherwise look like URDF joints to a parser walking the whole tree. The ``<gazebo>``
blocks stay: their ``DiffDrive`` plugin is upstream's own declaration of the drive
wheels, track, radius and acceleration limits, which the simulators read.
Everything else, comments aside, is upstream's.

Usage::

    python tools/openamrobot_v2_urdf.py                # rewrite openamrobot_v2.urdf
    python tools/openamrobot_v2_urdf.py --check        # exit 1 if it is stale
    python tools/openamrobot_v2_urdf.py --expand UB PLATFORM OPENARM_DESC
        # re-vendor upstream/combined_robot.urdf from three checkouts (needs ROS 2 xacro)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

_DIR = Path(__file__).resolve().parents[1] / "robots" / "openamrobot_v2"
UPSTREAM_URDF: Path = _DIR / "upstream" / "combined_robot.urdf"
OVERLAID_URDF: Path = _DIR / "openamrobot_v2.urdf"
_UP_DIR = _DIR.with_name("openamrobot_v2_upstream")
#: Upstream at the grocery scene's pin (upperbody ea20059 + #169 + #109), and its strip.
UPSTREAM_ONLY_URDF: Path = _UP_DIR / "upstream" / "combined_robot.urdf"
STRIPPED_URDF: Path = _UP_DIR / "openamrobot_v2_upstream.urdf"

#: Every xacro argument at upstream's default except ``sim_dynamics`` (its MuJoCo output).
XACRO_ARGS: tuple[str, ...] = ("sim_dynamics:=on",)

# joint -> (parent link, xyz, rpy). OpenArm twin `camera_wrist_left/right` mount on
# `openarm_*_ee_base_link` (openarm_v20_bimanual.xml); the head lens pose 2.5 mm behind
# the lens with upstream's 30 deg pitch undone (README "Regenerating").
CAMERA_MOUNTS: dict[str, tuple[str | None, str, str]] = {
    "left_wrist_camera_joint": (
        "openarm_left_ee_base_link",
        "0.023 0.0182 -0.10236",
        "-2.100862 1.142449 -2.143093",
    ),
    "right_wrist_camera_joint": (
        "openarm_right_ee_base_link",
        "0.023 -0.0182 -0.10236",
        "2.10087 1.142449 2.143093",
    ),
    "head_camera_mount_joint": (None, "0.258568 0.027277 0.267553", "-0.028403 0.621812 -0.00224"),
    "head_camera_optical_joint": (None, "0.0025 0 0", "-1.5707963267948966 0 -1.5707963267948966"),
}
#: The totes on ``openamrobot_v2_upstream``, one under each arm beside the lift column:
#: upstream's roadmap model (docs.openamrobot.ai/assets/roadmap/robot.html, 2026-12-14:
#: ``wt = {L: .38, W: .228, H: .2, X0: 0, YIN: .058, WALL: .004}`` on its default 120 mm
#: riser), fitted to this URDF's base. Two changes: 10 cm walls where upstream draws
#: 20 cm (31 of 45 top-down grasp poses inside clear the walls at 10 cm, 11 at 20 cm), and
#: a 0.33 x 0.207 m footprint: the roadmap's 0.38 x 0.228 m sits on its newer, wider base
#: CAD, while this base's cover is flat only to x 0.33 and |y| 0.22 and bevels down to
#: 0.24 m at its edge, its front-outer corner chamfered away (README "Totes"). The riser
#: is upstream's: a 2 cm rail frame under the floor on four 2 cm legs, the inner pair on
#: the flat cover, the outer pair longer, down to the bevel. Values: outer x/y extent
#: (base_link frame), floor top z above base_link, floor and wall thickness, wall height
#: above the floor, rail/leg side, the cover's top z under the inner and outer legs
#: (above base_link; measured on the visual mesh by a downward ray).
TOTE: dict[str, float] = {
    "x_min": 0.0,
    "x_max": 0.33,
    "y_inner": 0.058,
    "y_outer": 0.265,
    "floor_z": 0.322,  # 0.42 m above the floor: base_link sits 0.098 m up
    "floor": 0.004,
    "wall": 0.004,
    "wall_height": 0.10,
    "rail": 0.02,
    "foot_inner_z": 0.197,  # flat cover top, 0.295 m above the floor
    "foot_outer_z": 0.164,  # the bevel at |y| 0.255, 0.262 m above the floor
}
#: Top-level elements that configure ros2_control, not the robot's kinematics.
NON_DESCRIPTION_TAGS: tuple[str, ...] = ("ros2_control", "transmission")
#: Links whose upstream placeholder visual/collision boxes are dropped.
MARKERLESS_LINKS: tuple[str, ...] = ("left_wrist_camera_link", "right_wrist_camera_link")


def strip(upstream_xml: str) -> str:
    """Return ``upstream_xml`` without comments and its ros2_control/transmission blocks.

    Example:
        >>> out = strip(UPSTREAM_ONLY_URDF.read_text())
        >>> "<ros2_control" in out, 'xyz="0.0218353 0.024136 -0.086895"' in out
        (False, True)
    """
    return _tostring(_stripped(upstream_xml))


def _stripped(upstream_xml: str) -> ET.Element:
    root = ET.fromstring(upstream_xml)
    for tag in NON_DESCRIPTION_TAGS:
        for el in root.findall(tag):
            root.remove(el)
    return root


def _tostring(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def _tote_boxes() -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """(name, size xyz, centre xyz) of each box of the left tote, in its link frame.

    The link frame is the floor's top centre; the right tote mirrors it in y.
    """
    t = TOTE
    lx, ly = t["x_max"] - t["x_min"], t["y_outer"] - t["y_inner"]
    w, h, f, r = t["wall"], t["wall_height"], t["floor"], t["rail"]
    rail_z = -f - r / 2
    boxes = [
        ("floor", (lx, ly, f), (0.0, 0.0, -f / 2)),
        ("wall_front", (w, ly, h), (lx / 2 - w / 2, 0.0, h / 2)),
        ("wall_back", (w, ly, h), (-lx / 2 + w / 2, 0.0, h / 2)),
        ("wall_outer", (lx - 2 * w, w, h), (0.0, ly / 2 - w / 2, h / 2)),
        ("wall_inner", (lx - 2 * w, w, h), (0.0, -ly / 2 + w / 2, h / 2)),
        ("rail_outer", (lx, r, r), (0.0, ly / 2 - r / 2, rail_z)),
        ("rail_inner", (lx, r, r), (0.0, -ly / 2 + r / 2, rail_z)),
        ("rail_front", (r, ly - 2 * r, r), (lx / 2 - r / 2, 0.0, rail_z)),
        ("rail_back", (r, ly - 2 * r, r), (-lx / 2 + r / 2, 0.0, rail_z)),
    ]
    for fx, fname in ((1, "front"), (-1, "back")):
        for sy, sname in ((1, "outer"), (-1, "inner")):
            leg_h = t["floor_z"] - f - r - t[f"foot_{sname}_z"]
            centre = (fx * (lx / 2 - r / 2), sy * (ly / 2 - r / 2), -f - r - leg_h / 2)
            boxes.append((f"leg_{fname}_{sname}", (r, r, leg_h), centre))
    return boxes


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{x:.6g}" for x in values)


def _add_totes(root: ET.Element) -> None:
    t = TOTE
    xc = (t["x_min"] + t["x_max"]) / 2
    yc = (t["y_inner"] + t["y_outer"]) / 2
    for side, sign in (("left", 1.0), ("right", -1.0)):
        link = ET.SubElement(root, "link", name=f"{side}_tote_link")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 -0.04", rpy="0 0 0")
        ET.SubElement(inertial, "mass", value="0.8")
        ET.SubElement(
            inertial, "inertia", ixx="0.005", ixy="0", ixz="0", iyy="0.005", iyz="0", izz="0.005"
        )
        for name, size, centre in _tote_boxes():
            pos = (centre[0], sign * centre[1], centre[2])
            for tag in ("visual", "collision"):
                el = ET.SubElement(link, tag, name=f"tote_{name}")
                ET.SubElement(el, "origin", xyz=_fmt(pos), rpy="0 0 0")
                ET.SubElement(ET.SubElement(el, "geometry"), "box", size=_fmt(size))
        joint = ET.SubElement(root, "joint", name=f"{side}_tote_joint", type="fixed")
        ET.SubElement(joint, "parent", link="base_link")
        ET.SubElement(joint, "child", link=f"{side}_tote_link")
        ET.SubElement(joint, "origin", xyz=_fmt((xc, sign * yc, t["floor_z"])), rpy="0 0 0")


def upstream_robot(upstream_xml: str) -> str:
    """Return ``openamrobot_v2_upstream``'s URDF: ``strip(upstream_xml)`` plus the totes.

    Example:
        >>> out = upstream_robot(UPSTREAM_ONLY_URDF.read_text())
        >>> '<joint name="left_tote_joint" type="fixed">' in out, "<ros2_control" in out
        (True, False)
    """
    root = _stripped(upstream_xml)
    _add_totes(root)
    return _tostring(root)


def overlay(upstream_xml: str) -> str:
    """Return ``upstream_xml`` with the camera overlay applied (comments, ros2_control dropped).

    Example:
        >>> out = overlay(UPSTREAM_URDF.read_text())
        >>> 'xyz="0.023 0.0182 -0.10236"' in out
        True
    """
    root = _stripped(upstream_xml)
    joints = {j.get("name"): j for j in root.findall("joint")}
    links = {link.get("name"): link for link in root.findall("link")}
    for name, (parent, xyz, rpy) in CAMERA_MOUNTS.items():
        joint = joints[name]
        if parent is not None:
            joint.find("parent").set("link", parent)  # type: ignore[union-attr]  # reason: URDF joints always carry <parent>
        origin = joint.find("origin")
        if origin is None:
            origin = ET.SubElement(joint, "origin")
        origin.set("xyz", xyz)
        origin.set("rpy", rpy)
    for name in MARKERLESS_LINKS:
        for tag in ("visual", "collision"):
            for el in links[name].findall(tag):
                links[name].remove(el)
    return _tostring(root)


def expand(upperbody: Path, platform: Path, openarm_description: Path) -> str:
    """Run upstream's ``combined_robot.xacro`` against three checkouts (needs ``xacro`` on PATH)."""
    pkgs = {
        "openarm_description": openarm_description,
        "openamrobot_description": platform / "ros2/src/openamrobot_description",
        "openamrobot_upperbody_description": upperbody
        / "ros2/src/openamrobot_upperbody_description",
        "openamrobot_upperbody_control": upperbody / "ros2/src/openamrobot_upperbody_control",
    }
    with tempfile.TemporaryDirectory() as prefix:
        index = Path(prefix) / "share/ament_index/resource_index/packages"
        index.mkdir(parents=True)
        for name, src in pkgs.items():
            (Path(prefix) / "share" / name).symlink_to(src.resolve())
            (index / name).touch()
        env = dict(
            os.environ, AMENT_PREFIX_PATH=f"{prefix}:{os.environ.get('AMENT_PREFIX_PATH', '')}"
        )
        # Relative to the prefix, so xacro's "autogenerated from" header names no local path.
        xacro = "share/openamrobot_upperbody_description/urdf/combined_robot.xacro"
        return subprocess.run(
            ["xacro", xacro, *XACRO_ARGS],
            cwd=prefix,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        ).stdout


def _replace(texts: dict[Path, str]) -> None:
    """Write every file beside its target, then rename them all into place.

    A failure or an interrupt on the way puts the vendored files back as they were.
    """
    staged = {p: p.with_name(f".{p.name}.tmp") for p in texts}
    before = {p: p.read_bytes() for p in texts if p.is_file()}
    try:
        for path, text in texts.items():
            staged[path].write_text(text)
        for path, tmp in staged.items():
            tmp.replace(path)
    except BaseException:
        for path, old in before.items():
            if path.read_bytes() != old:
                path.write_bytes(old)
        raise
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry: rewrite both URDFs (default), ``--check`` or ``--expand``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()  # --check never writes
    mode.add_argument("--check", action="store_true", help="exit 1 if either URDF is stale")
    mode.add_argument(
        "--expand", nargs=3, type=Path, metavar=("UPPERBODY", "PLATFORM", "OPENARM_DESC")
    )
    parser.add_argument(
        "--robot",
        choices=("openamrobot_v2", "openamrobot_v2_upstream"),
        default="openamrobot_v2",
        help="which robot --expand re-vendors (each has its own upstream pin)",
    )
    args = parser.parse_args(argv)
    if args.robot != "openamrobot_v2" and not args.expand:
        parser.error("--robot picks the URDF --expand re-vendors; without --expand both are built")
    builds = {
        "openamrobot_v2": (UPSTREAM_URDF, OVERLAID_URDF, overlay),
        "openamrobot_v2_upstream": (UPSTREAM_ONLY_URDF, STRIPPED_URDF, upstream_robot),
    }
    if args.expand:
        source, target, build = builds[args.robot]
        upstream = expand(*args.expand)
        # Build in memory first: an expansion the overlay cannot take (a renamed camera
        # joint) raises before either file is replaced.
        want = build(upstream)
        _replace({source: upstream, target: want})
        return 0
    stale = 0
    for source, target, build in builds.values():
        want = build(source.read_text())
        if not args.check:
            target.write_text(want)
        elif target.read_text() != want:
            print(f"{target} is stale: run python tools/openamrobot_v2_urdf.py", file=sys.stderr)
            stale = 1
    return stale


if __name__ == "__main__":
    sys.exit(main())

"""Build the two OpenAMRobot 2.0 URDFs from upstream's vendored expansions.

``openamrobot_v2_upstream`` is upstream's robot as upstream ships it, its expansion with
the ``<ros2_control>``/``<transmission>`` blocks dropped (see below), plus OpenRAL's two
side totes (``TOTE``): flat 2 cm-lipped trays beside the lift column for the arms to set
products on. The rest of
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
#: The side totes on ``openamrobot_v2_upstream`` (OpenRAL's addition, not upstream's), one
#: per side, fixed to ``base_link`` beside the lift column. Floor top 0.60 m above the
#: floor, inside 0.21 x 0.17 m, 2 cm walls 5 mm thick, on one 3 cm post from the base deck.
#: Sized by a top-down reach sweep of the arms at lift 0 (robots/openamrobot_v2_upstream
#: README "Side totes"). Values: outer x/y extent (base_link frame), floor top z above
#: base_link, floor and wall thickness, wall height, post side.
TOTE: dict[str, float] = {
    "x_min": -0.08,
    "x_max": 0.14,
    "y_inner": 0.05,
    "y_outer": 0.23,
    "floor_z": 0.502,  # 0.60 m above the floor: base_link sits 0.098 m up
    "floor": 0.01,
    "wall": 0.005,
    "wall_height": 0.02,
    "post": 0.03,
    "deck_z": 0.197,  # base deck top (0.295 m above the floor)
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
    w, h = t["wall"], t["wall_height"]
    post_h = t["floor_z"] - t["floor"] - t["deck_z"]
    return [
        ("floor", (lx, ly, t["floor"]), (0.0, 0.0, -t["floor"] / 2)),
        ("wall_front", (w, ly, h), (lx / 2 - w / 2, 0.0, h / 2)),
        ("wall_back", (w, ly, h), (-lx / 2 + w / 2, 0.0, h / 2)),
        ("wall_outer", (lx - 2 * w, w, h), (0.0, ly / 2 - w / 2, h / 2)),
        ("wall_inner", (lx - 2 * w, w, h), (0.0, -ly / 2 + w / 2, h / 2)),
        # Under the inner back corner: clear of the arms reaching in from the front.
        (
            "post",
            (t["post"], t["post"], post_h),
            (-lx / 2 + t["post"] / 2, -ly / 2 + t["post"] / 2, -t["floor"] - post_h / 2),
        ),
    ]


def _fmt(values: tuple[float, ...]) -> str:
    return " ".join(f"{x:.6g}" for x in values)


def _add_totes(root: ET.Element) -> None:
    t = TOTE
    xc = (t["x_min"] + t["x_max"]) / 2
    yc = (t["y_inner"] + t["y_outer"]) / 2
    for side, sign in (("left", 1.0), ("right", -1.0)):
        link = ET.SubElement(root, "link", name=f"{side}_tote_link")
        inertial = ET.SubElement(link, "inertial")
        ET.SubElement(inertial, "origin", xyz="0 0 -0.1", rpy="0 0 0")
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
        source.write_text(upstream)
        target.write_text(want)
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

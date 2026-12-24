"""openamrobot_v2.urdf is upstream's vendored expansion plus the camera overlay, nothing else."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "openamrobot_v2_urdf.py"
_spec = importlib.util.spec_from_file_location("openamrobot_v2_urdf", _TOOL)
assert _spec is not None and _spec.loader is not None
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def test_committed_urdf_is_the_overlay_of_the_vendored_upstream() -> None:
    assert tool.main(["--check"]) == 0


def test_overlay_touches_only_the_camera_joints_and_markers() -> None:
    up = ET.parse(tool.UPSTREAM_URDF).getroot()
    ours = ET.parse(tool.OVERLAID_URDF).getroot()
    touched = set(tool.CAMERA_MOUNTS) | set(tool.MARKERLESS_LINKS)

    def kept(root: ET.Element) -> list[str]:
        # In document order: unnamed elements (every <gazebo> block) each count.
        return [
            "".join(ET.tostring(el, encoding="unicode").split())
            for el in root
            if el.get("name") not in touched and el.tag not in tool.NON_DESCRIPTION_TAGS
        ]

    assert kept(up) == kept(ours)
    assert sum(1 for el in ours if el.tag == "gazebo") > 1  # the DiffDrive block is compared


def test_a_failed_re_vendor_changes_neither_file(tmp_path: Path) -> None:
    """The second text cannot be encoded: the first file is not replaced, nothing is left over."""
    source, target = tmp_path / "up.urdf", tmp_path / "ours.urdf"
    source.write_text("old source")
    target.write_text("old target")
    with pytest.raises(UnicodeEncodeError):
        tool._replace({source: "new source", target: "\ud800"})
    assert (source.read_text(), target.read_text()) == ("old source", "old target")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ours.urdf", "up.urdf"]
    # The second rename fails (a folder is in the way): the first is taken back.
    blocked = tmp_path / "blocked.urdf"
    blocked.mkdir()
    with pytest.raises(OSError):
        tool._replace({source: "new source", blocked: "new target"})
    assert source.read_text() == "old source"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blocked.urdf", "ours.urdf", "up.urdf"]
    tool._replace({source: "new source", target: "new target"})
    assert (source.read_text(), target.read_text()) == ("new source", "new target")

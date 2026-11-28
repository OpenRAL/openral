"""The Google robot (RT-1's Everyday Robot) URDF and meshes from SimplerEnv, at a pinned commit.

``robots/google_robot/robot.yaml`` is the robot SimplerEnv evaluates RT-1 / Octo / OpenVLA
on. Its URDF, ``google_robot_meta_sim_fix_fingertip.urdf``, lives in SimplerEnv's
``simpler-env/ManiSkill2_real2sim`` repository (the submodule SimplerEnv pins), under
``mani_skill2_real2sim/assets/descriptions/googlerobot_description/``. That repository is
Apache-2.0 (its ``LICENSE`` at the pinned commit is the Apache License 2.0 text); nothing is
vendored all the same: ``ensure_simpler_file`` downloads the URDF and the 34 meshes it names
at ``MANISKILL2_REAL2SIM_SHA``, each checked against its SHA-256 (``_pinned_files``), into
``$OPENRAL_CACHE_DIR/simpler/<sha>/``, keeping the repository's relative layout so the
URDF's relative mesh refs resolve.
"""

from __future__ import annotations

import os
from pathlib import Path

from openral_core.exceptions import ROSConfigError

from openral_hal._pinned_files import fetch_pinned_file

__all__ = ["MANISKILL2_REAL2SIM_SHA", "ensure_simpler_file"]

#: ``simpler-env/ManiSkill2_real2sim``: the submodule commit SimplerEnv ``52a5088`` pins.
MANISKILL2_REAL2SIM_SHA: str = "cd45dd27dc6bb26d048cb6570cdab4e3f935cc37"
_RAW = "https://raw.githubusercontent.com/simpler-env/ManiSkill2_real2sim"
_SUBDIR = "mani_skill2_real2sim/assets/descriptions/googlerobot_description"
_URDF = "google_robot_meta_sim_fix_fingertip.urdf"
# SHA-256 of the URDF and of every mesh it names, relative to ``_SUBDIR``.
_FILES: dict[str, str] = {
    "google_robot_meta_sim_fix_fingertip.urdf": (
        "e80eac082e870627344e05c61263b18f8a980c24b19b8c6c9fba795b68f965e0"
    ),
    "3obj/link_base.glb": "922dcf219018381dfe1afeb238a49135bbad0478230747e4f01d518a4eda7600",
    "3obj/link_bicep.3obj.obj": "c05ff716758d7961df3582900c799c35e3314a5911e93ceb899729621798a1ee",
    "3obj/link_elbow.3obj.obj": "52ae77af4144a78a41d0d4a197d5f9d21d95c606d2fc0a7e11c648cc865563cd",
    "3obj/link_finger_base_simplified.3obj.obj": (
        "1ba2d7710df21654b5db94c025a311994ea72c8297e227a607451a977dfc41f3"
    ),
    "3obj/link_finger_nail.3obj.obj": (
        "4e5152d947c9e0e2a28d7e8f1fc348a4b9e34585c2b6ca1eea731de872f36feb"
    ),
    "3obj/link_finger_tip_simplified.3obj.obj": (
        "c2998539fa6e32167c55c672692d98caddf55c4bf9c9e83771b5d51a72d08f12"
    ),
    "3obj/link_forearm.3obj.obj": (
        "1be7b9200631f5ab6b17f1a071de17e9f3a280491d832049d985d6c4c80187c8"
    ),
    "3obj/link_gripper.3obj.obj": (
        "50bbc7904e03bd5b09d9988d69ba3d6f9df256ef753156aa37d029bc01cb2040"
    ),
    "3obj/link_head_pan.3obj.obj": (
        "64af1477e65c30d4c8ab9cf82f4c0d5d4b3ae85b68cc4665b7de684ebad6383a"
    ),
    "3obj/link_head_tilt.3obj.obj": (
        "92e1e6ee0e2f648a59006f54cb777dc64660ce48c6a873f3682ae28fc3d8e189"
    ),
    "3obj/link_shoulder.3obj.obj": (
        "571fab77c96300db0568df0d40cbbab54d5f6fa15bca802c5e88a311f0669219"
    ),
    "3obj/link_torso.3obj.obj": "18a6625393734dc119074e11dc5c67edf028049f1f29189f57eb1ab599b7ea40",
    "3obj/link_wheel.3obj.obj": "cb7a4c554db06d3741ef5f233cf535674f876ddfda1da1df48c25873f2361e8e",
    "3obj/link_wrist.3obj.obj": "5db97cb22075951f626b174b371c8e27b61d92f3b84ccbbef7243771d5c6da5b",
    "coarse_meshes/link_base_0.glb": (
        "2ff7c2d354ca23d031c05f1ab106c64fabdcdcc21e46d92f550df31bc3e3339a"
    ),
    "coarse_meshes/link_base_1.glb": (
        "d8f4cf1e722b061a8cd0c9df1006e4b8486f50bc7b163da2a640387e9f745816"
    ),
    "coarse_meshes/link_base_2.glb": (
        "6081ef0a739f538ff8fdcc2b29e9c0324928ae7af56bb8db51fd709231998d5d"
    ),
    "coarse_meshes/link_base_3.glb": (
        "254d6300453b41cba7259307586ce55b8416a80861cea125d8baf700fc282243"
    ),
    "coarse_meshes/link_base_4.glb": (
        "594dcc696cb7e3c7e1b147c7b64e75cd0fc61106babe1cfb1e36d04c9c7f65a3"
    ),
    "coarse_meshes/link_base_5.glb": (
        "8de3d8d288c3f7adaf0cc39603d4a9ab7390c07cb5eae0cfe54fc1c5254aa7e7"
    ),
    "coarse_meshes/link_bicep_vhacd.obj": (
        "286a4cba33d69f8352e895c0bd2501b1f5d119ea9dc8cb12e37ecd15ad4364c6"
    ),
    "coarse_meshes/link_elbow_vhacd.obj": (
        "557cfc6780f5816a61f7e64adbb57eae9a612753368695bc6d90b0bc713787ac"
    ),
    "coarse_meshes/link_finger_base_boxified.obj": (
        "15e86ae266fad64055e0c8cb628f613cea65d17fd1bbfb006e9a3aa2d856e36e"
    ),
    "coarse_meshes/link_finger_nail.obj": (
        "93db10e8937d3261a8b547bec07804d903450e091c72b1a7b4fc48eee83dbb8a"
    ),
    "coarse_meshes/link_finger_tip_boxified.obj": (
        "91821edfc53fd2aa44255f8143fb7eb2fd1af12d89f3e5801548b781d70624de"
    ),
    "coarse_meshes/link_forearm_vhacd.obj": (
        "1d06877d686951eba3301ee2b4aace0b3023ac0060fe0a6fef67c4c8b5437294"
    ),
    "coarse_meshes/link_gripper_vhacd.obj": (
        "3bbe3e5f1c512ea137db775c874303fc25720fc4e8fa20a4d00024ec61698eb4"
    ),
    "coarse_meshes/link_head_pan_vhacd.obj": (
        "6607d30ed81e836b1c5e1249fb7f5779cd9b69c5f5a18250fee78b7d1b70e961"
    ),
    "coarse_meshes/link_head_tilt_vhacd.obj": (
        "8ef91f6f8e78e0341cd4d36c115ee918582f5495f8eef7d6a450bf21eeb728ab"
    ),
    "coarse_meshes/link_rear_wheel.glb": (
        "ee1ccae560d15ba40adcbf3d54620b3416f5d3c5adb77375b3dc63d10beed4d9"
    ),
    "coarse_meshes/link_shoulder_vhacd.obj": (
        "87c3c723424f333cf17b7279b6278a9acbc346b2110fdcea1237526790a3d0be"
    ),
    "coarse_meshes/link_torso_vhacd.obj": (
        "b75b4966e4fcbdc4eb00dbf4076f657bc82302a46a329bd4e85e7fb5a8f1fa39"
    ),
    "coarse_meshes/link_wheel_vhacd.obj": (
        "1f3bde56fe8b6f04123c2ccda8c5568c8a0955fc8e7b13716904bca4c0703db9"
    ),
    "coarse_meshes/link_wrist_vhacd.obj": (
        "701f71f75ac1d37da6ddf843ba357411f84ccb0fe0040aeabbb927dfdd7ffd10"
    ),
}


def ensure_simpler_file(name: str) -> Path:
    """Return SimplerEnv's URDF ``name`` with its meshes, fetching the pinned files if needed.

    Idempotent: verified cached files are reused without network access.

    Raises:
        ROSConfigError: ``name`` is no URDF this module fetches, a download fails, or a
            file fails SHA-256 verification.
    """
    if name != _URDF:
        raise ROSConfigError(f"simpler:{name}: the only SimplerEnv file OpenRAL fetches is {_URDF}")
    base = Path(os.environ.get("OPENRAL_CACHE_DIR") or Path.home() / ".cache" / "openral")
    root = base / "simpler" / MANISKILL2_REAL2SIM_SHA
    for rel, digest in _FILES.items():
        fetch_pinned_file(
            f"{_RAW}/{MANISKILL2_REAL2SIM_SHA}/{_SUBDIR}/{rel}",
            digest,
            root / rel,
            what=f"SimplerEnv asset {rel} (pin {MANISKILL2_REAL2SIM_SHA[:10]})",
            user_agent="OpenRAL-simpler-assets",
        )
    return root / name

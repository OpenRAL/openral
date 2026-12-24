r"""Isaac Sim scene adapter — drives an Isaac Lab env through an out-of-process sidecar.

NVIDIA Isaac Sim (Omniverse Kit + PhysX + RTX) ships per-interpreter wheels:
4.x→py3.10, 5.x→py3.11, 6.x→py3.12. The openral workspace pins
``>=3.12,<3.13``, and Isaac Sim's stack (its own torch / CUDA build, the
rigid ``SimulationApp``-before-``omni.*`` import order, a libgomp/OpenMP
``LD_PRELOAD`` clash with the VLA torch stack) makes an in-process load
impractical inside the 3.12 venv. So — like the RLDX-1 policy sidecar
(``openral_sim.policies.rldx``) — Isaac Lab runs in its own py3.11 venv,
reached over ZMQ REQ/REP framed by msgpack.

This module is the **openral side**: a thin ``SimRollout`` that marshals
``reset`` / ``step`` / ``render`` / ``close`` to the sidecar
(``tools/isaac_sidecar.py``) and unwraps the responses. The sidecar owns the
Omniverse app, the Franka manipulation env, PhysX stepping, and RTX camera
rendering.

Lifecycle (mirrors the RLDX adapter's auto-spawn block)
-------------------------------------------------------
* On build we ping the sidecar at ``host:port``.
* If the ping fails and ``auto_spawn`` is on (default; ``vla``-free scene path,
  toggle via ``OPENRAL_ISAAC_AUTO_SPAWN=0``), we ``Popen`` the launcher with the
  resolved scene config (task id, layout, obs size, instruction) and poll
  ``ping`` until it answers or ``boot_timeout_s`` elapses. First boot pays the
  tens-of-seconds Omniverse Kit start; ``boot_timeout_s`` defaults large.
* ``close`` terminates only a child we spawned ourselves; a pre-existing
  operator-launched sidecar is left running.

Sidecar python resolution
-------------------------
The launcher runs under the **isaac** interpreter, not this one. We resolve it
from ``OPENRAL_ISAAC_SIDECAR_PYTHON`` (absolute path to a pip venv's ``python``
or a binary install's ``python.sh``), else the opt-in auto-provisioned pip venv
(``~/.cache/openral/isaac-sidecar/.venv``), else a host-wide **binary install**
(``/opt/isaac-sim/python.sh``, NVIDIA's standalone package — any Isaac Sim
release whose Python the sidecar supports), and raise a typed ``ROSConfigError``
carrying the exact provisioning commands if none exists. A binary install's
Python lacks the sidecar's two wire deps (pyzmq, msgpack); they go into a
per-install user-cache dir (``--site-dir``), never into the install itself.

Scene category: **free-axis** (``fixed_robot=None``): any manifest robot with an
``assets.urdf`` is imported from its URDF (the one sidecar layout, ``manifest``).

Environment + placement
-----------------------
A deploy scene loads any Isaac stage around any manifest robot with three
fields — ``scene.assets_uri`` (the environment USD), ``robot_id``, and
``base_pose`` (the spawn; planar: x, y, z + a yaw-only quaternion)::

    robot_id: panda_mobile
    base_pose: {xyz: [-4.8, 0.0, 0.0], quat_xyzw: [0, 0, 0.7071068, 0.7071068], frame_id: world}
    scene:
      id: isaac_sim
      backend: isaacsim
      assets_uri: isaac:Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd

``assets_uri`` accepts a local path (``file://`` optional; a relative path
resolves beside the scene YAML first, then under the repo root and the working
directory), an ``http(s)://`` / ``omniverse://`` URL, or
``isaac:<path>`` under the sidecar's own Isaac asset root. NVIDIA's Isaac
environments are licensed for use inside Isaac Sim — they are referenced here,
never converted or vendored.

Licensing (CLAUDE.md §1.9, §3): Isaac Sim's Omniverse Kit
components are proprietary and **never vendored** — the sidecar venv is an
externally-provisioned dependency the user installs (and, by running the
launcher, accepts the NVIDIA Omniverse EULA via ``OMNI_KIT_ACCEPT_EULA=YES``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import structlog
from numpy.typing import NDArray
from openral_core import (
    GRIPPER_CONVENTION_ENDS,
    IntrinsicsPinhole,
    SensorSpec,
    TaskSpec,
    check_urdf_curve,
    collision_boxes_aabb,
    jaw_position_maps,
    scale_intrinsics_to,
    sim_scene_description,
)
from openral_core.exceptions import ROSConfigError
from openral_core.urdf_joints import (
    UrdfJoint,
    match_urdf_joint,
    parse_urdf_joints,
    urdf_subtree_links,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openral_sim._sidecar_common import ensure_pip_venv, run_cmd, sidecar_port_for_key
from openral_sim.registry import SCENES
from openral_sim.rollout import DEFAULT_SUCCESS_KEY
from openral_sim.sidecar import SidecarClient, SidecarSimRollout

if TYPE_CHECKING:
    from openral_core import Action, Pose6D, RobotDescription, SensorSpec, SimEnvironment

    from openral_sim.rollout import Observation


_log = structlog.get_logger(__name__)

_ISAAC_SCENE_ID = "isaac_sim"
_AUTO_SPAWN_ENV = "OPENRAL_ISAAC_AUTO_SPAWN"
#: Set by ``openral deploy fleet`` (OpenRAL Pro) for each robot graph of a scene with several
#: robots: the run directory where each robot leaves its sidecar entry
#: (``<robot>.json``, ``<robot>.spec.json``), and the port of the one sidecar the parent
#: starts from them. The robot is ``$OPENRAL_SCENE_ROBOT``. Unset: one robot, as before.
SHARED_SIDECAR_DIR_ENV = "OPENRAL_ISAAC_SHARED_DIR"
SHARED_SIDECAR_PORT_ENV = "OPENRAL_ISAAC_SHARED_PORT"
_SIDECAR_PYTHON_ENV = "OPENRAL_ISAAC_SIDECAR_PYTHON"
_SIDECAR_SCRIPT_ENV = "OPENRAL_ISAAC_SIDECAR_SCRIPT"
_AUTO_PROVISION_ENV = "OPENRAL_ISAAC_AUTO_PROVISION"
# The task `openral deploy sim` synthesises for a DeployScene (openral_hal.sim_bringup).
_DEPLOY_NOOP_SUFFIX = "/_hal_deploy_noop"

# Default sidecar venv location + the (pinned) Isaac install. Isaac Sim / Isaac
# Lab are ~50 GB, RTX-only, license-gated, and pulled from NVIDIA's own index —
# they are never vendored (CLAUDE.md §1.9). So unlike the LocateAnything / Qwen
# sidecars we do NOT auto-provision by default: provisioning runs only when the
# operator opts in with OPENRAL_ISAAC_AUTO_PROVISION=1 (a multi-GB download), and
# OPENRAL_ISAAC_SIDECAR_PYTHON always overrides. Pins mirror the manual recipe in
# the ROSConfigError hint below; bump both together.
_ISAAC_SIDECAR_HOME = Path.home() / ".cache" / "openral" / "isaac-sidecar"
_ISAAC_PYTHON = "3.11"
_ISAAC_DEPS = (
    "isaacsim==5.1.0.0",
    "isaacsim-core==5.1.0.0",
    "isaacsim-robot==5.1.0.0",
    "isaacsim-sensor==5.1.0.0",
    "isaacsim-robot-motion==5.1.0.0",
    "isaacsim-asset==5.1.0.0",
    "pyzmq",
    "msgpack",
)
# CUDA runtime floors, forced on top of the Isaac install (``--upgrade --no-deps``).
# The Kit extension ``omni.isaac.ml_archive`` prebundles a CUDA-12.8 libcusparse
# but NOT libnvJitLink, so nvJitLink resolves against the venv's copy — and
# torch 2.7's own ``nvidia-nvjitlink-cu12==12.6.85`` pin is too old for it
# (``undefined symbol: __nvJitLinkCreate_12_8``). The mismatch does not raise;
# extension startup fails and Kit sits there, so the client burns its whole boot
# timeout with no useful error (issue #89). Floors are declared here as
# ``dist -> minimum`` because both the pip spec above and the sidecar's boot
# probe (``--require-min``) are derived from them — one source of truth.
_ISAAC_CUDA_FLOORS = {
    "nvidia-nvjitlink-cu12": "12.8",
    "nvidia-cusparse-cu12": "12.5",
}
_ISAAC_CUDA_DEPS = tuple(f"{dist}>={floor},<13" for dist, floor in _ISAAC_CUDA_FLOORS.items())
# Host-wide Isaac Sim binary installs (NVIDIA's standalone package), probed after
# the pip venv. Each root ships ``python.sh`` (its bundled interpreter + env).
_BINARY_INSTALL_ROOTS = (Path("/opt/isaac-sim"), Path.home() / "isaacsim")
# The sidecar's wire deps, installed beside (not into) a binary install.
_BINARY_SITE_DEPS = ("pyzmq", "msgpack")
# Default ZMQ endpoint. Distinct port from the RLDX sidecar (5555-ish) so the
# two can coexist on one host.
_DEFAULT_HOST = "127.0.0.1"
# Per-scene default ports live in 20000–32767, clear of well-known ports and of Linux's
# default ephemeral range (32768–60999; the RLDX sidecar's 20000–39999 band is not, see
# ``policies.rldx._derive_sidecar_port``). One sidecar serves one scene,
# so two DIFFERENT scenes must NOT share a port: a lingering sidecar from scene A
# would otherwise be silently adopted by scene B (same host:port) and serve it
# the wrong layout. ``_scene_default_port`` derives a stable per-scene port so
# that never happens; an explicit ``backend_options.port`` still wins.
# Below Linux's default ephemeral floor (32768): above it any outgoing connection may hold
# the scene's port, and the sidecar dies at boot on EADDRINUSE (Spark restock R332,
# 2026-10-23: tcp://127.0.0.1:37806 already in use).
_SIDECAR_PORT_MIN = 20_000
_SIDECAR_PORT_MAX = 32_768


def _scene_default_port(task_id: str, robot_id: str, layout: str, world: str = "") -> int:
    """Deterministic per-scene ZMQ port, stable across processes.

    Mirrors ``policies.rldx._derive_sidecar_port`` (policy identity) for the
    scene-identity case. ``world`` keys the environment USD + spawn pose, so
    two deploy scenes that differ only in where the robot stands never share
    a sidecar (empty → the pre-environment key, so existing ports are
    unchanged). Any residual hash collision is caught loudly by the
    identity-checked ping handshake (``SidecarClient.expected_identity``),
    never served as wrong data. See ``sidecar_port_for_key`` for the shared
    derivation.
    """
    key = f"{task_id}|{robot_id}|{layout}" + (f"|{world}" if world else "")
    return sidecar_port_for_key(key, port_min=_SIDECAR_PORT_MIN, port_max=_SIDECAR_PORT_MAX)


# REQ recv timeout for a steady-state step (Omniverse PhysX + RTX render of one
# frame is far slower than MuJoCo — generous so a slow frame is not read as a
# dead sidecar).
_DEFAULT_TIMEOUT_MS = 120_000
_DEFAULT_BOOT_TIMEOUT_S = 900.0
#: ``step`` frame modes and the observation keys a ``"none"`` step omits; must match
#: ``FRAME_MODES`` / ``FRAME_KEYS`` in ``tools/_isaac_scene_base.py`` (Isaac interpreter).
FRAME_MODES = ("render", "fresh", "none")
_FRAME_KEYS = ("images", "image_time_ns", "depth_frames")
# Truncation cap when the scene comes from a taskless DeployScene (deploy sim).
_DEFAULT_MAX_STEPS = 1_000_000


# ── SimRollout adapter ────────────────────────────────────────────────────────


_PLANAR_TWIST_EPS = 1e-6


@dataclass(frozen=True)
class IsaacActionLayout:
    """The manifest scene's action vector, named.

    ``[one absolute target per non-base manifest joint, in manifest order
    (arm joints in rad, grippers in the manifest's own units), then vx, vy, wz
    when the robot has a planar base]``. A NaN target means HOLD the joint's
    current target — the scene never reads "0" as "leave it alone", since 0 is
    a legal joint target.

    Example:
        >>> layout = IsaacActionLayout(
        ...     joints=("j1", "grip"), roles=("arm", "gripper"), end_effectors=("hand",)
        ... )
        >>> layout.slots, layout.dim
        (('j1', 'grip'), 2)
    """

    joints: tuple[str, ...]
    roles: tuple[str, ...]
    end_effectors: tuple[str, ...] = ()
    # Per end effector: the gripper joints mounted on its ``parent_link`` (a chained finger
    # climbed to its mount, as ``gripper_hands``): one arm's hand of a multi-hand robot.
    hands: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # Per gripper joint: GRIPPER_POSITION command -> jaw position (#864); absent = as sent.
    to_position: tuple[tuple[str, Callable[[float], float]], ...] = field(
        default=(), compare=False, repr=False
    )

    @classmethod
    def from_description(cls, desc: RobotDescription) -> IsaacActionLayout:
        """THE slot layout — ``_build_robot_spec`` derives the sidecar's from it too.

        Every manifest joint, in manifest order (a slot row is zero-padded to
        all of them), with a role: ``fixed`` (no slot), ``base`` (a
        ``base_joints`` entry — twist-commanded, no slot), ``gripper`` (manifest
        role), else ``arm``.
        """
        base = set(desc.base_joints or [])

        def role(j: Any) -> str:
            if getattr(j.joint_type, "value", j.joint_type) == "fixed":
                return "fixed"
            if j.name in base:
                return "base"
            return "gripper" if j.role == "gripper" else "arm"

        grippers = [j for j in desc.joints if role(j) == "gripper"]
        parent_of = {j.child_link: j.parent_link for j in grippers}

        def mount(link: str) -> str:
            seen: set[str] = set()
            while link in parent_of and link not in seen:
                seen.add(link)
                link = parent_of[link]
            return link

        return cls(
            joints=tuple(j.name for j in desc.joints),
            roles=tuple(role(j) for j in desc.joints),
            end_effectors=tuple(e.name for e in desc.end_effectors),
            hands=tuple(
                (e.name, hand)
                for e in desc.end_effectors
                if (
                    hand := tuple(j.name for j in grippers if mount(j.parent_link) == e.parent_link)
                )
            ),
            # A gripper tied to no end effector has no map: placed as sent;
            # any other unit error refuses the layout (CodeRabbit 4945968611).
            to_position=tuple(jaw_position_maps(desc).items()),
        )

    @property
    def slots(self) -> tuple[str, ...]:
        """Manifest joints that own an action slot (arm + gripper joints)."""
        return tuple(
            n for n, r in zip(self.joints, self.roles, strict=True) if r in ("arm", "gripper")
        )

    @property
    def has_base(self) -> bool:
        """Whether the robot has a planar base (three twist slots at the end)."""
        return "base" in self.roles

    @property
    def dim(self) -> int:
        """Action vector width."""
        return len(self.slots) + (3 if self.has_base else 0)

    def grippers_for(self, ee_name: str | None) -> tuple[str, ...]:
        """The gripper joints a gripper action drives.

        ``ee_name`` naming a gripper joint selects it; an end effector with gripper joints
        mounted on its ``parent_link`` selects those (r1pro's ``left_gripper``: both
        fingers of the left hand); with exactly one gripper, any end-effector name (or
        none) selects that one (franka_panda's end-effector is ``panda_hand``, its gripper
        joint ``panda_gripper``).

        Example:
            >>> layout = IsaacActionLayout(
            ...     joints=("j1", "f1", "f2"),
            ...     roles=("arm", "gripper", "gripper"),
            ...     end_effectors=("hand",),
            ...     hands=(("hand", ("f1", "f2")),),
            ... )
            >>> layout.grippers_for("hand"), layout.grippers_for("f2")
            (('f1', 'f2'), ('f2',))
        """
        grippers = [n for n, r in zip(self.joints, self.roles, strict=True) if r == "gripper"]
        if ee_name in grippers:
            return (str(ee_name),)
        hand = dict(self.hands).get(str(ee_name))
        if hand:
            return hand
        if len(grippers) == 1 and (ee_name is None or ee_name in self.end_effectors):
            return (grippers[0],)
        raise ROSConfigError(
            f"gripper action names end-effector {ee_name!r}; this robot's grippers are "
            f"{grippers} (end-effectors {list(self.end_effectors)})."
        )


def pack_isaac_action(
    action: Action,
    layout: IsaacActionLayout,
    prev: NDArray[np.float32] | None,
    *,
    carry_twist: bool = False,
) -> NDArray[np.float32]:
    """One typed ``Action`` → the manifest scene's action vector (``IsaacActionLayout``).

    Addressed by name, never by position (ADR-0102): a JOINT_POSITION row writes
    the joints its ``joint_names`` list (the row zero-padded to full dof in
    manifest order), or — without names — a whole-vector row in manifest order
    (all joints, the non-base joints, or the arm joints alone); a
    GRIPPER_POSITION writes the gripper its ``ee_name`` resolves to (its command
    converted to the jaw position every gripper slot carries, ``to_position``); a
    BODY_TWIST writes ``(vx, vy, wz)``. Every other slot keeps ``prev`` (NaN =
    HOLD when nothing was commanded yet), except the twist, which starts at
    zero for every committed step — a velocity must not outlive the command
    that set it. ``carry_twist=True`` keeps ``prev``'s twist instead: ``prev``
    is then an earlier slot of the SAME step (a mobile-manipulation tick packs
    twist, arm and gripper slots into one vector). Base joints in a joint row
    are skipped: the kinematic base only takes a BODY_TWIST.

    Raises:
        ROSConfigError: an unsupported control mode, a missing payload, an
            unknown joint / end-effector, or a row whose width matches no form.

    Example:
        >>> from openral_core.schemas import Action, ControlMode
        >>> layout = IsaacActionLayout(
        ...     joints=("x", "y", "yaw", "j1", "j2", "grip"),
        ...     roles=("base", "base", "base", "arm", "arm", "gripper"),
        ... )
        >>> a = Action(control_mode=ControlMode.JOINT_POSITION, joint_targets=[[0.5, -1.0]])
        >>> pack_isaac_action(a, layout, None).tolist()
        [0.5, -1.0, nan, 0.0, 0.0, 0.0]
    """
    from openral_core.schemas import ControlMode

    slots = layout.slots
    index = {n: i for i, n in enumerate(slots)}
    out: NDArray[np.float32] = np.full(layout.dim, np.nan, dtype=np.float32)
    if prev is not None and prev.shape == out.shape:
        out = prev.astype(np.float32, copy=True)
    if layout.has_base and not carry_twist:
        out[-3:] = 0.0
    mode = action.control_mode
    if mode is ControlMode.BODY_TWIST:
        if not layout.has_base:
            raise ROSConfigError("BODY_TWIST on a robot without a planar base (base_joints).")
        if not action.body_twist:
            raise ROSConfigError("BODY_TWIST action with an empty body_twist.")
        vx, vy, vz, wx, wy, wz = (float(v) for v in action.body_twist[0])
        if max(abs(vz), abs(wx), abs(wy)) > _PLANAR_TWIST_EPS:
            raise ROSConfigError("BODY_TWIST with non-zero vz / wx / wy on a planar base.")
        out[-3:] = (vx, vy, wz)
        return out
    if mode is ControlMode.GRIPPER_POSITION:
        if not action.gripper:
            raise ROSConfigError("GRIPPER_POSITION action with an empty gripper payload.")
        # The slot is a jaw position; the command is converted here, once (#864).
        value = float(action.gripper[0])
        for joint in layout.grippers_for(action.ee_name):
            convert = dict(layout.to_position).get(joint)  # each finger in its own units
            out[index[joint]] = convert(value) if convert is not None else value
        return out
    if mode is not ControlMode.JOINT_POSITION:
        raise ROSConfigError(
            f"the Isaac manifest scene takes JOINT_POSITION / GRIPPER_POSITION / "
            f"BODY_TWIST, not {mode.value!r}."
        )
    if not action.joint_targets:
        raise ROSConfigError("JOINT_POSITION action with no joint_targets.")
    row = [float(v) for v in action.joint_targets[0]]
    if action.joint_names:
        names = list(action.joint_names)
        if len(row) != len(layout.joints):
            raise ROSConfigError(
                f"JOINT_POSITION slot row has {len(row)} values; a named slot row is "
                f"zero-padded to the robot's {len(layout.joints)} joints."
            )
        pairs = [(n, row[layout.joints.index(n)]) for n in names if n in layout.joints]
        unknown = [n for n in names if n not in layout.joints]
        if unknown:
            raise ROSConfigError(f"JOINT_POSITION names unknown joints {unknown}.")
    else:
        arm = [n for n, r in zip(layout.joints, layout.roles, strict=True) if r == "arm"]
        forms = {len(layout.joints): list(layout.joints), len(slots): list(slots)}
        forms.setdefault(len(arm), arm)
        if len(row) not in forms:
            raise ROSConfigError(
                f"JOINT_POSITION row has {len(row)} values; expected {sorted(forms)} "
                "(all joints / non-base joints / arm joints, manifest order)."
            )
        pairs = list(zip(forms[len(row)], row, strict=True))
    for name, value in pairs:
        if name in index:  # base joints carry no slot (velocity-commanded)
            out[index[name]] = value
    return out


@dataclass
class _IsaacSimSidecar(SidecarSimRollout):
    """``SimRollout`` that proxies an Isaac Lab env over the sidecar.

    Observations come back from the sidecar already in the eval-layer shape
    (``images`` dict of HWC uint8, ``state`` 1-D float32, ``task`` str); we only
    re-wrap into a plain dict and cache the last RGB frame for ``render``.

    Fields, ``reset``/``step``/``sim_time_ns``/``render``/``close`` live on
    ``SidecarSimRollout`` (shared verbatim with the RoboTwin adapter); only
    ``_wrap_obs`` and this docstring-carrying ``action_dim`` are Isaac-specific.
    """

    layout: IsaacActionLayout | None = None
    # One-shot frame mode for the next ``step`` (``set_frames_next_step``).
    _frames_next: str = "render"
    # One-shot: the next ``step`` is the HAL's hold step (``set_idle_next_step``).
    _idle_next: bool = False
    # The wrapped frame entries (``images`` / ``image_time_ns`` / ``depth_frames``) of the
    # last reply that carried frames, reused as the same objects by a ``frames="none"``
    # step (its reply carries none): consumers tell a new frame from a reused one by
    # identity (``SimAttachedHAL.read_depth_frames``, the sensor bridge).
    _wrapped_frames: dict[str, Any] = field(default_factory=dict)
    # ``backend_options.keep_alive``: ``close`` leaves the sidecar running for the
    # next run of the same scene to adopt (``launch_id`` identity) instead of ending it.
    keep_alive: bool = False
    # RGB camera -> the K the sidecar renders it with (``_rendered_rgb_intrinsics``).
    rendered_intrinsics: dict[str, IntrinsicsPinhole] = field(default_factory=dict)

    def camera_intrinsics(self) -> dict[str, IntrinsicsPinhole]:
        """Each RGB camera's rendered pinhole K at its render raster (the bridge's CameraInfo)."""
        return self.rendered_intrinsics

    def close(self) -> None:
        """End the sidecar, or with ``keep_alive`` leave it running for the next run.

        Kept alive, the next ``sim run`` of the same scene (same launch arguments and
        sidecar code: the ``launch_id`` in its ping) adopts it and skips Kit's boot; a
        run without ``keep_alive`` ends it when it closes. Logged either way.
        """
        if self._client.robot:
            # One robot of a shared sidecar (openral-pro#99): its `close` would end the
            # world for every robot. `openral deploy fleet` (OpenRAL Pro) owns the sidecar
            # and ends it.
            self._client.close()
            return
        if not self.keep_alive:
            super().close()
            return
        pid = self._client.detach()
        _log.info(
            "isaac_sidecar_kept_alive",
            port=self._client.port,
            pid=pid,
            stop="run once without keep_alive (sim run without --keep-sim-open), or kill the pid",
        )

    def set_frames_next_step(self, frames: str) -> None:
        """Choose what the NEXT ``step`` renders: ``"render"``, ``"fresh"`` or ``"none"``.

        One-shot: the step after it renders as usual unless asked again, so a caller
        that never calls this sees no change. ``"none"`` skips rendering (most of an
        Isaac step's cost) and the observation reuses the previous frames, which keep
        the ``image_time_ns`` of the state they show. ``"fresh"`` renders until the
        frames show this step's state (the RTX pipeline otherwise delivers them a few
        renders late). See ``tools/_isaac_scene_base.py``.

        Example:
            >>> from openral_sim.backends.isaac_sim import FRAME_MODES
            >>> FRAME_MODES
            ('render', 'fresh', 'none')
        """
        if frames not in FRAME_MODES:
            raise ROSConfigError(f"frames must be one of {FRAME_MODES}, got {frames!r}")
        self._frames_next = frames

    def refresh_frames(self) -> Observation:
        """Render the current state's frames without stepping physics; the new observation.

        The sidecar ``refresh_frames`` endpoint: renders until every timed camera's
        frame shows the current sim time (as a ``"fresh"`` step) and returns the full
        observation. For a waiter that holds the runner and so the stepping
        (``SimAttachedHAL.refresh_frames``).
        """
        reply = self._client.call("refresh_frames")
        return self._wrap_obs(self._client.require(reply, "observation"))

    def set_idle_next_step(self) -> None:
        """Mark the NEXT ``step`` as a hold step: the sidecar's lockstep never waits on it.

        One-shot, like ``set_frames_next_step``. A robot sending hold steps is not
        commanding, so the other robots of a shared sidecar never wait for it
        (``tools/isaac_sidecar.py`` ``_Lockstep``); with one robot it changes nothing.
        """
        self._idle_next = True

    def _step_options(self) -> dict[str, Any]:
        frames, self._frames_next = self._frames_next, "render"
        idle, self._idle_next = self._idle_next, False
        return ({} if frames == "render" else {"frames": frames}) | ({"idle": True} if idle else {})

    def _after_reset_reply(self, reply: dict[str, Any]) -> None:
        """Replace nominal ping cadence with the observed Isaac clock cadence."""
        # SimAttachedHAL resets before probing action_dim. Cache the ping first
        # so that later action_dim access cannot overwrite observed reset cadence.
        if self._action_dim is None:
            self._ping()
        dt = reply.get("sim_dt_per_tick_s")
        if (
            isinstance(dt, bool)
            or not isinstance(dt, (int, float))
            or not math.isfinite(float(dt))
            or float(dt) <= 0.0
        ):
            raise ROSConfigError(
                "Isaac sidecar reset reports no valid observed time base "
                "(sim_dt_per_tick_s); physics callback cadence is unavailable."
            )
        self._sim_dt_per_tick_s = float(dt)

    def pack_action(
        self,
        action: Action,
        prev: NDArray[np.float32] | None,
        *,
        carry_twist: bool = False,
    ) -> NDArray[np.float32]:
        """``SimAttachedHAL``'s packing hook: this env addresses its slots by name.

        See ``pack_isaac_action``. The HAL's default packer assumes the robosuite
        slot order (base first, one gripper last) and per-step deltas; this scene
        takes absolute targets in manifest order, base twist last, one slot per
        gripper — so the env, which knows its own layout, packs.
        """
        if self.layout is None:
            raise ROSConfigError("Isaac rollout built without an action layout.")
        return pack_isaac_action(action, self.layout, prev, carry_twist=carry_twist)

    def estop_hold_action(self, obs: dict[str, Any] | None) -> NDArray[np.float32] | None:
        """While this robot's e-stop is latched: its hold, in a shared world only; else ``None``.

        One robot of a shared sidecar (openral-pro#99) does not freeze the world when it
        stops stepping: the other robots step it, so its joint states would stop while its
        world moves on, and every peer's ``peer_voxels`` would refuse them as stale
        (ADR-0137). Stepped with the idle hold instead (every joint target kept, which is
        one control tick from where the arm already is; the base stopped), its observation
        stays current. Nothing is written to the targets, so carried objects stay carried.
        ``None`` (freeze: nothing steps the world but this robot) for a sidecar of its own.
        ``obs`` is unused; the hook takes it so a backend can hold from measured state.

        Example:
            >>> rollout.estop_hold_action(None)  # doctest: +SKIP
            array([nan, nan, ..., 0., 0., 0.], dtype=float32)
        """
        del obs
        if not self._client.robot:
            return None
        return self.idle_action()

    def idle_action(self) -> NDArray[np.float32]:
        """HOLD every joint target (NaN) and stop the base — never "drive to 0 rad"."""
        out = np.full(self.action_dim, np.nan, dtype=np.float32)
        if self.layout is not None and self.layout.has_base:
            out[-3:] = 0.0
        return out

    @property
    def action_dim(self) -> int:
        """Flat action width ``step`` accepts — queried from the sidecar ping.

        ``openral deploy sim`` wraps this rollout in ``SimAttachedHAL``, whose
        ``_probe_env_action_dim`` reads ``env.action_dim`` to size the HAL's
        action packing. The sidecar's ``ping`` reply already carries
        the scene's action width (``[arm, one slot per gripper, base twist]`` —
        11 for panda_mobile, 16 for OpenArm); we cache it on first access.
        """
        if self._action_dim is None:
            self._ping()
        assert self._action_dim is not None  # reason: set by _ping
        return self._action_dim

    @property
    def sim_dt_per_tick_s(self) -> float | None:
        """Seconds per ``step``; reset replaces nominal ping cadence with observed cadence.

        ``SimAttachedHAL.connect`` resets before validating this value. A reset
        without valid observed Isaac callback cadence fails closed.
        """
        if self._action_dim is None:
            self._ping()
        return self._sim_dt_per_tick_s

    def contact_ground_truth(self) -> dict[str, Any]:
        """PhysX robot-vs-world contacts of the last physics step, from the sidecar.

        The sidecar ``contacts`` endpoint (``IsaacManifestScene.contact_ground_truth``):
        ``robot_world_contacts`` (one record per robot-collider/other-collider pair:
        ``link``, ``other_prim``, ``min_separation_m`` (negative = penetration),
        ``contact_points``, ``impulse_ns``, both colliders' offsets), ``sim_time_ns``,
        ``self_contact_points``, ``nearest_robot_world_pairs`` (``None``, with
        ``nearest_unavailable_reason``) and ``contacts_caveat``. Diagnostics only:
        ``SimSensorBridge`` reads it on each kernel stop.
        """
        return self._client.call("contacts")

    def static_collider_boxes(self) -> dict[str, Any]:
        """Every static collider of the stage as an oriented box in the manifest ``base_frame``.

        The sidecar ``static_colliders`` endpoint (``IsaacManifestScene.static_collider_boxes``):
        ``{"frame": "base_frame", "boxes": [{"path", "collision_enabled", "center_m",
        "rotation" (3x3 rows), "half_extents_m"}]}`` — each a superset of its collider.
        ``tools/derive_scene_inputs.py`` turns them into a scene's declared static geometry.
        """
        return self._client.call("static_colliders")

    def hold_present_pose(self) -> None:
        """Hold the arms where they are and stop a wheel-driven base at once.

        The sidecar ``hold_present_pose`` endpoint
        (``IsaacManifestScene.hold_present_pose``): ``SimAttachedHAL.stop_stale_motion``
        calls it at an e-stop latch and its clear, as it does a MuJoCo twin's, so a target
        in flight is not reached after the clear and a rolling base does not coast on.
        """
        self._client.call("hold_present_pose")

    def scene_mesh(self, limit_bytes: int) -> dict[str, Any]:
        """The stage's static part as a GLB the console's Sim scene layer draws (platform#133).

        The sidecar ``scene_mesh`` endpoint (``IsaacManifestScene.scene_mesh``):
        ``{"glb": bytes, "triangles"}`` (odometry frame, Z-up), or ``{"note": reason}`` (an
        NVIDIA-asset stage, nothing static, or a GLB over ``limit_bytes``). The bytes come
        back in the reply, so a sidecar on another host works too.
        """
        return self._client.call("scene_mesh", {"limit_bytes": limit_bytes})

    def scene_ground_truth(self) -> dict[str, Any]:
        """The declared objects and the active prompt's destinations as base-frame boxes.

        The sidecar ``scene_ground_truth`` endpoint
        (``IsaacManifestScene.scene_ground_truth``): ``{"frame": "base_frame",
        "objects": {name: box}, "placements": [{"object", "target": box}]}``, each box
        ``{"center_m", "rotation" (3x3 rows), "half_extents_m"}``. Call ``set_task``
        first: the placements are the active prompt's.
        """
        return self._client.call("scene_ground_truth")

    def set_task(self, instruction: str) -> dict[str, Any]:
        """Make ``instruction`` the prompt the scene grades (``openral deploy sim``).

        Activates ``placement_success.tasks[instruction]`` and restarts its grading;
        a prompt without an entry (or ``""``) leaves no rubric active. Only a deploy
        sim sidecar switches -- a ``sim run`` one keeps the rubric it resolved at build.
        The reply: ``graded`` (a rubric is active), ``grade_scores`` (its grade -> score,
        with ``fail``; empty when ungraded) and ``prompts`` (every prompt the scene
        grades; empty outside deploy sim). Observability only: the sidecar never ends
        a deploy episode on the grade.
        """
        return self._client.call("set_task", {"instruction": instruction})

    def set_gravity_compensation(self, enabled: bool) -> dict[str, Any]:
        """Switch the arms' ``gravity_compensation`` feed-forward on or off at runtime.

        The sidecar ``set_gravity_compensation`` endpoint
        (``IsaacManifestScene.set_gravity_compensation``); ``SimAttachedHAL`` forwards the
        rSkill runner's ``/openral/sim/gravity_compensation`` here. The reply:
        ``enabled`` and ``joints`` (how many joints the scene compensates; 0 = none
        configured, the switch changes nothing).
        """
        return self._client.call("set_gravity_compensation", {"enabled": bool(enabled)})

    def set_object_position(self, name: str, xyz: tuple[float, float, float]) -> dict[str, Any]:
        """Teleport scene object ``name`` (``objects`` / ``stage_objects``) to world ``xyz``.

        The sidecar ``set_object_position`` endpoint: orientation kept, velocities
        zeroed; the next step simulates from there. For scripted scenarios (a test that
        places the task objects to check the grading); a policy rollout never calls it.
        The reply: ``position``, the object's world position after the move.
        """
        return self._client.call(
            "set_object_position", {"name": name, "xyz": [float(v) for v in xyz]}
        )

    def _ping(self) -> None:
        """One ping caches ``action_dim`` and the time base together."""
        reply = self._client.call("ping")
        self._action_dim = int(self._client.require(reply, "action_dim"))
        if "sim_dt_per_tick_s" not in reply:
            self._sim_dt_per_tick_s = None  # a sidecar predating the field: unchecked
            return
        dt = reply["sim_dt_per_tick_s"]
        if dt is None:
            # The field is there but the scene never resolved its time base: fail
            # closed rather than read it as an old sidecar and skip the HAL guard.
            raise ROSConfigError(
                "Isaac sidecar reports no time base (sim_dt_per_tick_s is None): its scene "
                "never called resolve_time_base, so one step's sim interval is unknown."
            )
        self._sim_dt_per_tick_s = float(dt)

    def _wrap_frames(self, raw: dict[str, Any]) -> dict[str, Any]:
        """The frame entries of a reply that carries frames, in eval-layer shape."""
        out: dict[str, Any] = {}
        images_raw = raw.get("images", {})
        images: dict[str, NDArray[np.uint8]] = {
            k: np.asarray(v, dtype=np.uint8) for k, v in images_raw.items()
        }
        if images:
            self._last_image = next(iter(images.values()))
        else:
            h = self.scene.observation_height
            w = self.scene.observation_width
            cam0 = self.scene.cameras[0] if self.scene.cameras else "camera1"
            images = {cam0: np.zeros((h, w, 3), dtype=np.uint8)}
        out["images"] = images
        # Sim time (ns, the sidecar's ``sim_time_ns`` domain) each camera's frame
        # shows, by obs key — the RTX pipeline delivers images a few steps behind the
        # state (issue #361), so they are NOT from this step's time.
        image_times = raw.get("image_time_ns")
        if isinstance(image_times, dict):
            out["image_time_ns"] = {str(k): int(v) for k, v in image_times.items()}
        # Registered colour + metric depth per depth camera (sidecar ``_depth_frames``):
        # the RGB-D streams a real driver publishes, for the vision attachment leg.
        # One contract for every backend (``openral_sim.depth_frames``).
        frames = raw.get("depth_frames")
        if isinstance(frames, dict):
            from openral_sim.depth_frames import depth_frame

            out["depth_frames"] = {
                str(k): depth_frame(v["depth"], v["rgb"], v["k"], v["optical_in_base"])
                for k, v in frames.items()
                if isinstance(v, dict)
            }
        return out

    def _wrap_obs(self, raw: dict[str, Any]) -> Observation:
        if "images" in raw or not self._wrapped_frames:
            self._wrapped_frames = self._wrap_frames(raw)
        # else a frames="none" step: the sidecar rendered nothing, the last frames stand.
        state = np.asarray(raw.get("state", []), dtype=np.float32).reshape(-1)
        obs: Observation = {
            **self._wrapped_frames,
            "state": state,
            "task": raw.get("task", self.task.instruction),
        }
        # Real robot joint angles (manifest order), when the sidecar provides
        # them — `openral deploy sim`'s SimAttachedHAL.read_state reads this for
        # a non-MuJoCo backend's /joint_states.
        joints = raw.get("joint_positions")
        if joints is not None:
            obs["joint_positions"] = np.asarray(joints, dtype=np.float32).reshape(-1)
        joint_vel = raw.get("joint_velocities")
        if joint_vel is not None:
            obs["joint_velocities"] = np.asarray(joint_vel, dtype=np.float32).reshape(-1)
        joint_eff = raw.get("joint_efforts")
        if joint_eff is not None:
            obs["joint_efforts"] = np.asarray(joint_eff, dtype=np.float32).reshape(-1)
        # Kinematic planar-base pose (x, y, yaw), when the manifest scene drives a
        # mobile base — the deploy-sim odom path reads this.
        base_pose = raw.get("base_pose")
        if base_pose is not None:
            obs["base_pose"] = np.asarray(base_pose, dtype=np.float32).reshape(-1)
        # The body twist (vx, vy, vz, wx, wy, wz) of a mobile base: the wheels' measured
        # speeds for a wheel-driven base, the twist its last step applied for a kinematic one
        # (its root is teleported: the command as executed, not a physical measurement).
        base_twist = raw.get("base_twist")
        if base_twist is not None:
            obs["base_twist"] = np.asarray(base_twist, dtype=np.float32).reshape(-1)
        # 2-D LaserScan range fan (base_link), when the manifest scene has a lidar
        # — SimSensorBridge publishes it as /scan.
        scan = raw.get("scan")
        if scan is not None:
            obs["scan"] = np.asarray(scan, dtype=np.float32).reshape(-1)
        return obs


# ── factory ───────────────────────────────────────────────────────────────────


def _provision_isaac_venv() -> Path:
    """Create the isaac sidecar venv from the pinned NVIDIA-index install.

    Opt-in (``OPENRAL_ISAAC_AUTO_PROVISION=1``) because it is a multi-GB,
    RTX-only, license-gated download from NVIDIA's index. Uses the shared
    ``ensure_pip_venv`` provisioning order so it reuses an existing venv +
    sentinel, matching the LocateAnything / Qwen sidecars. Returns the venv
    python (``<home>/.venv/bin/python``).
    """

    def _install(uv: str, py: Path) -> None:
        env = {**os.environ, "UV_HTTP_TIMEOUT": os.environ.get("UV_HTTP_TIMEOUT", "900")}
        run_cmd(
            "isaac-sidecar",
            [uv, "pip", "install", "--python", str(py), "pip", "setuptools<81"],
        )
        run_cmd(
            "isaac-sidecar",
            [
                str(py),
                "-m",
                "pip",
                "install",
                "--extra-index-url",
                "https://pypi.nvidia.com",
                *_ISAAC_DEPS,
            ],
            env=env,
        )
        run_cmd(
            "isaac-sidecar",
            [
                str(py),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--no-deps",
                *_ISAAC_CUDA_DEPS,
            ],
            env=env,
        )

    return ensure_pip_venv(
        label="isaac-sidecar",
        home=_ISAAC_SIDECAR_HOME,
        python=_ISAAC_PYTHON,
        install=_install,
        # Keyed on the pins so raising a floor (e.g. the nvJitLink one) repairs
        # an already-provisioned venv instead of being ignored forever.
        spec=(*_ISAAC_DEPS, *_ISAAC_CUDA_DEPS),
    )


def _find_sidecar_python() -> Path | None:
    """An Isaac interpreter that already exists — never provisions anything.

    ``OPENRAL_ISAAC_SIDECAR_PYTHON`` (when it is a file), the default pip venv,
    or a binary install's ``python.sh``; else ``None``. For availability checks
    (the sim-test gate) that must not trigger a multi-GB install.
    """
    override = os.environ.get(_SIDECAR_PYTHON_ENV)
    if override:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    default = _ISAAC_SIDECAR_HOME / ".venv" / "bin" / "python"
    if default.is_file():
        return default
    return next(
        (r / "python.sh" for r in _BINARY_INSTALL_ROOTS if (r / "python.sh").is_file()), None
    )


def _sidecar_python() -> Path:
    """Resolve the isaac sidecar venv interpreter, or raise with the install hint.

    Resolution order: ``OPENRAL_ISAAC_SIDECAR_PYTHON`` override → opt-in
    auto-provision (``OPENRAL_ISAAC_AUTO_PROVISION=1``) → an existing default
    venv → a typed error carrying the exact manual commands.

    Auto-provision is tried *before* the existing-venv shortcut so a venv built
    from superseded pins gets repaired: ``ensure_pip_venv`` reuses it when
    its sentinel still matches (cheap) and re-installs when it does not. The
    old order returned any existing venv untouched, which is why the stale
    nvJitLink of issue #89 survived every re-provision attempt.
    """
    override = os.environ.get(_SIDECAR_PYTHON_ENV)
    if override:
        p = Path(override).expanduser()
        if not p.is_file():
            raise ROSConfigError(f"{_SIDECAR_PYTHON_ENV}={override!r} is not a file.")
        return p
    if os.environ.get(_AUTO_PROVISION_ENV, "").strip() not in ("", "0", "false", "False"):
        return _provision_isaac_venv()
    default = _ISAAC_SIDECAR_HOME / ".venv" / "bin" / "python"
    if default.is_file():
        return default
    for root in _BINARY_INSTALL_ROOTS:
        if (root / "python.sh").is_file():
            print(f"[isaac-sidecar] using the Isaac Sim binary install at {root}", flush=True)
            return root / "python.sh"
    raise ROSConfigError(
        "Isaac Sim sidecar venv not found. It is an externally-provisioned "
        "dependency (NVIDIA Isaac Sim / Isaac Lab, separate license, RTX GPU). "
        "No binary install found either "
        f"({', '.join(str(r) for r in _BINARY_INSTALL_ROOTS)}). Set "
        f"{_AUTO_PROVISION_ENV}=1 to auto-provision it (a multi-GB download), or "
        f"provision it manually and point {_SIDECAR_PYTHON_ENV} at its py3.11 python:\n"
        "  uv venv --python 3.11 ~/.cache/openral/isaac-sidecar/.venv\n"
        "  ~/.cache/openral/isaac-sidecar/.venv/bin/python -m pip install \\\n"
        "    --extra-index-url https://pypi.nvidia.com \\\n"
        "    isaacsim==5.1.0.0 isaacsim-core==5.1.0.0 isaacsim-robot==5.1.0.0 \\\n"
        "    isaacsim-sensor==5.1.0.0 isaacsim-robot-motion==5.1.0.0 \\\n"
        "    isaacsim-asset==5.1.0.0 pyzmq msgpack 'nvidia-nvjitlink-cu12>=12.8,<13'"
    )


def _is_binary_install(py: Path) -> bool:
    """True when ``py`` is a binary install's ``python.sh``, not a pip venv's python.

    The two need different handling: a pip venv carries the CUDA ``nvidia-*``
    wheels the ``--require-min`` floors check, and the wire deps; a binary install
    bundles its own CUDA runtime and needs the wire deps beside it
    (``_binary_site_dir``).
    """
    return py.name == "python.sh"


def _binary_site_dir(py: Path) -> Path:
    """Install the sidecar's wire deps for a binary install; return the dir.

    ``pip install --target`` with the install's own interpreter (ABI-matched),
    into a user-cache dir keyed on the install path + its ``VERSION`` — never into
    the (often root-owned, shared) install itself. Idempotent via a sentinel.
    """
    import hashlib

    version_file = py.parent / "VERSION"
    version = version_file.read_text().strip() if version_file.is_file() else "unknown"
    key = hashlib.sha256(f"{py}|{version}".encode()).hexdigest()[:12]
    site = _ISAAC_SIDECAR_HOME / "binary-site" / key
    sentinel = site / ".deps-installed"
    if not sentinel.is_file():
        run_cmd(
            "isaac-sidecar",
            [str(py), "-m", "pip", "install", "--target", str(site), *_BINARY_SITE_DEPS],
        )
        sentinel.write_text(f"{py}\n{version}\n")
    return site


def _locate_sidecar_script() -> Path:
    """Find ``tools/isaac_sidecar.py`` (env override, else walk up from here)."""
    override = os.environ.get(_SIDECAR_SCRIPT_ENV)
    if override:
        p = Path(override).expanduser().resolve()
        if not p.is_file():
            raise ROSConfigError(f"{_SIDECAR_SCRIPT_ENV}={override!r} is not a file.")
        return p
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "tools" / "isaac_sidecar.py"
        if candidate.is_file():
            return candidate
    raise ROSConfigError(
        f"Could not locate tools/isaac_sidecar.py upwards from {here}. Set "
        f"{_SIDECAR_SCRIPT_ENV} to its absolute path."
    )


# ── backend options ──


class IsaacObjectPoseNoise(BaseModel):
    """Per-reset planar jitter of a scene object around its declared pose.

    Each reset draws ``x``/``y``/``yaw`` offsets from zero-mean normals truncated at
    ``clip_sigma`` (redrawn, not clamped), from the episode seed: a seed reproduces
    its layout, a new seed gives a new one. ``z``, ``roll`` and ``pitch`` stay as
    declared, so an object resting on a support keeps resting on it. A draw is
    rejected while the object's footprint (its USD bounds) overlaps an object
    already placed, or leaves ``keep_inside_xy`` (world ``[[x_min, y_min], [x_max,
    y_max]]``, e.g. a tote's floor); after ``max_tries`` rejections the object keeps
    its declared pose and the sidecar logs it.

    ``yaw_offsets_deg`` adds a discrete yaw choice on top: each draw picks one offset
    uniformly, then adds the yaw noise, so ``(0, 90)`` with a 3 deg sigma gives a box
    either square or quarter-turned, never in between (a box set down in either of
    two orientations).

    Example:
        >>> IsaacObjectPoseNoise(xy_sigma_m=(0.01, 0.008), yaw_sigma_deg=5.0).clip_sigma
        2.0
        >>> IsaacObjectPoseNoise(yaw_sigma_deg=3.0, yaw_offsets_deg=(0.0, 90.0)).yaw_offsets_deg
        (0.0, 90.0)
    """

    model_config = ConfigDict(extra="forbid")

    xy_sigma_m: tuple[float, float] = (0.0, 0.0)
    yaw_sigma_deg: float = Field(default=0.0, ge=0.0, le=180.0)
    yaw_offsets_deg: tuple[float, ...] = Field(default=(0.0,), min_length=1)
    clip_sigma: float = Field(default=2.0, gt=0.0, le=5.0)
    keep_inside_xy: tuple[tuple[float, float], tuple[float, float]] | None = None
    max_tries: int = Field(default=100, ge=1, le=10000)

    @model_validator(mode="after")
    def _valid(self) -> IsaacObjectPoseNoise:
        if min(self.xy_sigma_m) < 0.0:
            raise ValueError(f"pose_noise.xy_sigma_m must be >= 0, got {self.xy_sigma_m}")
        box = self.keep_inside_xy
        if box is not None and not (box[0][0] < box[1][0] and box[0][1] < box[1][1]):
            raise ValueError(
                f"pose_noise.keep_inside_xy must be [[x_min, y_min], [x_max, y_max]]: {box}"
            )
        return self

    @field_validator("yaw_offsets_deg")
    @classmethod
    def _offsets_finite(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if not all(math.isfinite(o) for o in v):
            raise ValueError(f"yaw_offsets_deg must be finite degrees: {v}")
        return v


class IsaacSceneObject(BaseModel):
    """One extra USD object placed in the ``isaac_sim`` manifest scene.

    ``usd`` takes the same forms as ``scene.assets_uri`` (local path, URL,
    ``isaac:<path>``). ``dynamic`` objects are graspable rigid bodies (a rigid
    body + convex-hull colliders are added when the asset has none); static ones
    are fixed props. ``roll``/``pitch``/``yaw`` are radians about world x/y/z in the
    URDF ``rpy`` order (``Rz·Ry·Rx``): an asset authored lying down stands upright
    with a quarter-turn roll or pitch. ``pose_noise`` (``IsaacObjectPoseNoise``)
    jitters the planar pose at every reset; without it the pose is the same every
    episode.

    Example:
        >>> IsaacSceneObject(
        ...     usd="isaac:Isaac/Props/YCB/Axis_Aligned_Physics/003_cracker_box.usd",
        ...     name="cracker_box",
        ...     xyz=(-0.4, 5.0, 0.35),
        ...     dynamic=True,
        ... ).dynamic
        True
    """

    model_config = ConfigDict(extra="forbid")

    usd: str
    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    xyz: tuple[float, float, float]
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    dynamic: bool
    pose_noise: IsaacObjectPoseNoise | None = None


class IsaacStageObject(BaseModel):
    """A rigid body that already exists inside the environment USD, graded where it lies.

    ``prim`` is its path below the environment's default prim (the stage is referenced
    at ``/World/environment``), e.g. ``Orange001/Orange001`` for the USD's
    ``/Root/Orange001/Orange001``. The prim must carry a rigid body; the scene
    registers it with the World, so each reset returns it to its authored pose, and it
    is a scene object like ``objects`` for ``placement_success`` and step ``info``.

    Example:
        >>> IsaacStageObject(name="plate", prim="Plate/Plate").prim
        'Plate/Plate'
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    prim: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*$")


class IsaacLinkAttachment(BaseModel):
    """A prim of the environment USD carried rigidly by a robot link, e.g. a tote on a mobile base.

    ``prim`` is its path below the environment's default prim, as for ``IsaacStageObject``.
    The scene makes it a kinematic rigid body and keeps it at the pose it has, relative to
    URDF ``link``, when the robot stands at its spawn with its joints at the import pose:
    author it in the stage where it should ride. It follows every base move and joint
    motion of ``link`` (a lift), and what rests on it rides along by friction.

    ``carries`` names scene objects (``objects``) the attachment holds rigidly while the
    robot drives: each one inside the prim's bounds at reset, or when a base twist is
    commanded, is made kinematic at its offset in the prim; the first command to the arms
    (a starting-pose ramp, a policy) releases them, dynamic again and at rest. Cartons
    in a tote then ride the drive instead of sliding with every acceleration.

    Example:
        >>> IsaacLinkAttachment(prim="Tote", link="lift_carriage_link").link
        'lift_carriage_link'
    """

    model_config = ConfigDict(extra="forbid")

    prim: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*(/[A-Za-z_][A-Za-z0-9_]*)*$")
    link: str = Field(min_length=1)
    carries: list[str] = Field(default_factory=list)
    #: In a scene of several robots (``openral deploy fleet``), the robot that carries it
    #: (each robot its own tote): required there, as two robots cannot carry one prim.
    #: ``None``: the robot's, in a one-robot scene.
    robot: str | None = None
    #: The prim's collision primitives in ``link``'s frame (``LinkCollisionGeometry``
    #: entries without ``link_name``). Set, the prim is a rigid link of the robot for the
    #: kernel and the octomap self-filter (``openral_core.sim_scene_description``), so it
    #: leaves no trail in the world map while it rides the robot. When all are boxes, the
    #: sidecar refuses a prim whose bounds centre is over ``_ATTACHMENT_POSE_TOLERANCE_M``
    #: (``tools/isaac_manifest_scene.py``) from theirs (a spawn moved without it, #834).
    collision: list[dict[str, Any]] = Field(default_factory=list)
    #: Set with ``collision``: the carried objects sit in the prim's bounding box raised by
    #: this much, and the octomap self-filter drops that box's points while the base drives
    #: (``openral_core.link_attachment_contents``). ``None``: the contents are mapped always.
    contents_above_m: float | None = Field(default=None, ge=0.0)


class IsaacDomeLight(BaseModel):
    """A dome light for an environment USD that ships no lights (``dome_light``).

    Example:
        >>> IsaacDomeLight(intensity=3000.0, color=(0.75, 0.75, 0.75)).intensity
        3000.0
    """

    model_config = ConfigDict(extra="forbid")

    intensity: float = Field(gt=0.0)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)

    @field_validator("color")
    @classmethod
    def _unit_rgb(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        if not all(0.0 <= c <= 1.0 for c in v):
            raise ValueError(f"dome_light.color must be RGB in [0, 1]: {v}")
        return v


class IsaacPhysxScene(BaseModel):
    """PhysX scene contact settings a training sim set away from Isaac's defaults.

    LeIsaac's SO-101 tasks: ``friction_correlation_distance`` 0.00625 m (default
    0.025) and ``bounce_threshold`` 0.01 m/s (default 0.2), which change how a
    dropped or nudged sphere rolls and bounces. ``None`` keeps Isaac's default.

    Example:
        >>> IsaacPhysxScene(bounce_threshold=0.01).friction_correlation_distance is None
        True
    """

    model_config = ConfigDict(extra="forbid")

    friction_correlation_distance: float | None = Field(default=None, gt=0.0)
    bounce_threshold: float | None = Field(default=None, ge=0.0)


class IsaacLinkBox(BaseModel):
    """One box collider replacing a robot link's own colliders (``link_box_colliders``).

    ``xyz`` is the box centre and ``half_extents`` its half sizes, both in the link's frame
    (m). For a link whose imported collider is wrong for grasping: the URDF converter
    wraps each instanced finger mesh in one convex hull, so a thin finger's pad face is
    not where the hull's face is and an object is pinched on the hull's edge.

    Example:
        >>> IsaacLinkBox(xyz=(0.0, 0.0, 0.054), half_extents=(0.001, 0.009, 0.034)).xyz[2]
        0.054
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    xyz: tuple[float, float, float]
    half_extents: tuple[float, float, float]

    @field_validator("half_extents")
    @classmethod
    def _positive(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if min(value) <= 0.0:
            raise ValueError(f"half_extents must be > 0, got {value}")
        return value


class IsaacEnvironmentArchive(BaseModel):
    """A pinned zip holding the environment USD (``environment_archive``).

    Downloaded once from ``url`` into the openral cache, checked against ``sha256``
    and extracted; ``usd`` is the environment's path inside the archive. Replaces
    ``scene.assets_uri`` for a stage that is only published as an archive.

    Example:
        >>> IsaacEnvironmentArchive(
        ...     url="https://example.org/kitchen.zip", sha256="0" * 64, usd="kitchen/scene.usd"
        ... ).usd
        'kitchen/scene.usd'
    """

    model_config = ConfigDict(extra="forbid")

    url: str = Field(pattern=r"^https://\S+\.zip$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    usd: str = Field(pattern=r"^[^/\\][^\\]*\.(usd|usda|usdc|usdz)$")

    @field_validator("usd")
    @classmethod
    def _inside(cls, v: str) -> str:
        if ".." in Path(v).parts:
            raise ValueError(f"environment_archive.usd must stay inside the archive: {v!r}")
        return v


class IsaacCameraMount(BaseModel):
    """Where one manifest camera sits on the robot in the ``isaac_sim`` scene.

    Without a mount a camera gets the scene's generic base-relative viewpoint; with
    one it is a child of the named URDF ``link`` (``None``: the robot root) at
    ``xyz``, oriented by ``quat_wxyz`` (in Isaac's ``axes`` convention: ``world`` =
    x forward / z up, ``usd`` = -z forward / y up, ``ros`` = z forward / y down) or
    aimed at ``look_at`` (a point in the same link frame). So it rides the link:
    a wrist camera follows the wrist. A scene entry overrides the mount
    ``default_camera_mounts`` derives from the robot manifest (and its unit's
    calibration); a scene needs one only for a camera the manifest cannot place.

    Example:
        >>> IsaacCameraMount(link="openarm_base", xyz=(0, 0, 0.2), look_at=(0.4, 0, -0.5)).axes
        'world'
    """

    model_config = ConfigDict(extra="forbid")

    link: str | None = None
    xyz: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float] | None = None
    look_at: tuple[float, float, float] | None = None
    axes: Literal["world", "usd", "ros"] = "world"
    # Horizontal field of view; None: from the sensor's manifest intrinsics.
    hfov_deg: float | None = Field(default=None, gt=0.0, lt=180.0)

    @model_validator(mode="after")
    def _one_orientation(self) -> IsaacCameraMount:
        """Exactly one of ``quat_wxyz`` / ``look_at``; ``look_at`` aims world axes."""
        if (self.quat_wxyz is None) == (self.look_at is None):
            raise ValueError("camera mount: give exactly one of quat_wxyz or look_at")
        if self.look_at is not None and self.axes != "world":
            raise ValueError("camera mount: look_at aims the camera's x axis (axes: world)")
        return self


_WB_GAIN_MIN, _WB_GAIN_MAX = 0.25, 4.0
_RENDER_HEIGHT_RANGE_PX = (16, 4096)


_LUT_SIZE = 256


class IsaacCameraImagePost(BaseModel):
    """Per-camera RGB post-process in the ``isaac_sim`` scene (``camera_image_post``).

    ``blur_sigma_px`` overrides the scene-wide ``image_blur_sigma_px`` for this camera.
    ``auto_exposure_target`` (mean BT.601 luma, 0-255) emulates a camera's auto exposure:
    the frame is re-exposed in scene-linear light (inverse of the RTX ACES tonemap that
    ``exposure_ev`` selects) toward the target, settling with ``auto_exposure_tau_s`` of
    sim time and converged at each reset. ``white_balance_rgb`` are scene-linear channel
    gains. Both need ``exposure_ev`` set (the only tonemap whose inverse is known).
    ``color_lut_rgb`` is a per-channel 8-bit tone curve applied to the final frame.

    Example:
        >>> IsaacCameraImagePost(blur_sigma_px=1.5, auto_exposure_target=107).auto_exposure_tau_s
        0.3
    """

    model_config = ConfigDict(extra="forbid")

    blur_sigma_px: float | None = Field(default=None, ge=0.0, le=5.0)
    auto_exposure_target: float | None = Field(default=None, gt=0.0, lt=255.0)
    auto_exposure_tau_s: float = Field(default=0.3, gt=0.0)
    white_balance_rgb: tuple[float, float, float] = Field(default=(1.0, 1.0, 1.0))
    # Per-channel 8-bit tone curve (R, G, B; 256 entries each) applied last, after blur and
    # relighting: e.g. a histogram match of the rendered frames onto the real camera's.
    color_lut_rgb: tuple[list[int], list[int], list[int]] | None = None

    @model_validator(mode="after")
    def _gains_positive(self) -> IsaacCameraImagePost:
        if not all(_WB_GAIN_MIN <= g <= _WB_GAIN_MAX for g in self.white_balance_rgb):
            raise ValueError("camera_image_post: white_balance_rgb gains must be in [0.25, 4]")
        if self.color_lut_rgb is not None and not all(
            len(ch) == _LUT_SIZE and all(0 <= v < _LUT_SIZE for v in ch)
            for ch in self.color_lut_rgb
        ):
            raise ValueError("camera_image_post: color_lut_rgb needs 3 x 256 values in [0, 255]")
        return self

    @property
    def relights(self) -> bool:
        """Whether this camera is re-exposed (auto exposure or a non-unit white balance)."""
        return self.auto_exposure_target is not None or self.white_balance_rgb != (1.0, 1.0, 1.0)


class IsaacPlacementRegion(BaseModel):
    """A box a placed object's centre must rest inside (``placement_success``).

    World frame, unless ``relative_to`` names a scene object (``objects`` or
    ``stage_objects``): the box is then in that object's frame at each graded step,
    centred on it and on the world axes turned by its declared yaw at its declared pose,
    so a region on a plate follows the plate and turns and tilts with it.

    Example:
        >>> IsaacPlacementRegion(min_xyz=(0.1, 0.2, 0.4), max_xyz=(0.5, 0.35, 0.55)).max_xyz
        (0.5, 0.35, 0.55)
        >>> IsaacPlacementRegion(
        ...     min_xyz=(-0.1, -0.1, -0.07), max_xyz=(0.1, 0.1, 0.07), relative_to="plate"
        ... ).relative_to
        'plate'
    """

    model_config = ConfigDict(extra="forbid")

    min_xyz: tuple[float, float, float]
    max_xyz: tuple[float, float, float]
    relative_to: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> IsaacPlacementRegion:
        if not all(lo < hi for lo, hi in zip(self.min_xyz, self.max_xyz, strict=True)):
            raise ValueError(
                f"placement region needs min < max on every axis: {self.min_xyz} / {self.max_xyz}"
            )
        return self


class IsaacPlacement(BaseModel):
    """One object a prompt asks to place: the scene object, its target region, its neighbours.

    ``target`` and ``adjacent`` name ``IsaacPlacementSuccess.regions``; ``adjacent`` are
    the regions that count as "the one next to it" (e.g. the neighbouring shelf slots).
    ``also_targets`` are regions that count as the target too, any of them: the same slot
    on another shelf of an aisle, where the prompt names the slot and the robot's dock picks
    the shelf. ``target`` stays the primary region (the ground truth's and the tracker's).
    ``label`` is the open-vocabulary detector label the object tracker queries (issue
    #418); unset, it is derived from ``object`` (``orange_1`` → ``orange``), which only
    works for a name that is a class. Set it for a prim name that is not one
    (``stock_object``, ``carton_b``). Grading never reads it.
    ``any_of`` are other scene objects that fill the slot as well as ``object`` does (a tote
    of interchangeable cartons, where the policy picks whichever it reaches): the placement
    grades the best of them, less those a peer robot's link attachments carry (that robot's
    own copies) and those already scoring when the goal started (an earlier goal's; the same
    prompt dispatched again is a retry and keeps that snapshot). Empty: only ``object``
    counts, exactly as without ``any_of``. A name sits in one placement of a task.
    ``context`` are the detector labels of what stands beside the object and the hand may
    brush on the way in (a tote's other cartons): queried as ``CONTEXT`` (count ``all``),
    so the tracked neighbours explain their own cells to the kernel. Never targets; never
    graded.
    """

    model_config = ConfigDict(extra="forbid")

    object: str
    target: str
    any_of: list[str] = Field(default_factory=list)
    also_targets: list[str] = Field(default_factory=list)
    adjacent: list[str] = Field(default_factory=list)
    label: str | None = Field(default=None, min_length=1)
    context: list[str] = Field(default_factory=list)


class IsaacPlacementGrade(BaseModel):
    """One level of a placement rubric (``IsaacPlacementSuccess.grades``).

    A resting object earns this grade when its centre is inside the placement's
    ``region`` (``target``, or any ``adjacent`` box) and, if ``requires_upright``, its
    declared up axis is within ``upright_tol_deg`` of world up. Levels are tried in
    the rubric's order; the first match wins.

    Example:
        >>> IsaacPlacementGrade(name="semi", score=0.25, region="adjacent").requires_upright
        False
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)
    region: Literal["target", "adjacent"]
    requires_upright: bool = False


#: The default rubric: full credit upright in the target, half fallen in the target, a
#: quarter anywhere in a neighbouring region. ``fail`` (0.0) is implicit.
DEFAULT_PLACEMENT_GRADES: tuple[IsaacPlacementGrade, ...] = (
    IsaacPlacementGrade(name="complete", score=1.0, region="target", requires_upright=True),
    IsaacPlacementGrade(name="partial", score=0.5, region="target"),
    IsaacPlacementGrade(name="semi", score=0.25, region="adjacent"),
)


class IsaacSomePlaced(BaseModel):
    """The episode grade when some, not all, placements rest at the success grade.

    ``IsaacPlacementSuccess.some_placed``: a task placing several objects (three oranges on a
    plate) earns ``name`` / ``score`` once at least one, but not every, placement reaches
    the rubric's success grade, where the worst placement's grade would score lower. Never
    a per-placement level.

    Example:
        >>> IsaacSomePlaced(name="partial", score=0.5).score
        0.5
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    score: float = Field(gt=0.0, lt=1.0)


class IsaacPlacementSuccess(BaseModel):
    """Graded task success for placement prompts (``IsaacSimOptions.placement_success``).

    ``tasks`` maps a prompt -- the scene's ``task.instruction``, verbatim -- to the
    objects it asks to place. Each object is graded once it rests: over the last
    ``settle_s`` of sim time it stays within ``rest_speed_m_s * settle_s`` and
    ``rest_turn_deg_s * settle_s`` of where it started (the rates averaged over the window,
    so contact jitter does not count as motion; a moving object is ``fail``). The rubric is
    the scene's ``grades`` (``IsaacPlacementGrade``, best first, first match wins; ``fail``
    scores 0 when none matches); the default is ``DEFAULT_PLACEMENT_GRADES``: ``complete``
    1.0 (in the target, upright -- its declared up axis within ``upright_tol_deg`` of world up),
    ``partial`` 0.5 (in the target, fallen), ``semi`` 0.25 (in an adjacent region).

    The episode's grade is its worst placement's, or ``some_placed`` (when set) once at
    least one but not every placement rests at the success grade. The first grade (score 1.0) is the
    success grade: the scene terminates the episode with ``info[success_key]`` true and
    reward 1.0 once every placement reaches it; otherwise the last step's reward is the
    grade's score, so the episode's ``total_reward`` carries the partial credit. Every
    step's ``info["placement_grade"]`` is the current grade, ``info["placement_score"]``
    its score.

    Example:
        >>> box = IsaacPlacementRegion
        >>> ps = IsaacPlacementSuccess(
        ...     regions={
        ...         "bin_1": box(min_xyz=(0, 0.0, 0.4), max_xyz=(0.5, 0.2, 0.55)),
        ...         "bin_2": box(min_xyz=(0, 0.2, 0.4), max_xyz=(0.5, 0.4, 0.55)),
        ...     },
        ...     tasks={
        ...         "put the box in bin 2": [
        ...             IsaacPlacement(object="box", target="bin_2", adjacent=["bin_1"])
        ...         ]
        ...     },
        ... )
        >>> ps.settle_s, ps.upright_tol_deg
        (1.0, 20.0)
    """

    model_config = ConfigDict(extra="forbid")

    regions: dict[str, IsaacPlacementRegion]
    tasks: dict[str, list[IsaacPlacement]] = Field(min_length=1)
    grades: list[IsaacPlacementGrade] = Field(
        default_factory=lambda: list(DEFAULT_PLACEMENT_GRADES), min_length=1
    )
    upright_tol_deg: float = Field(default=20.0, gt=0.0, lt=90.0)
    settle_s: float = Field(default=1.0, ge=0.0)
    rest_speed_m_s: float = Field(default=0.02, gt=0.0)
    rest_turn_deg_s: float = Field(default=10.0, gt=0.0)
    # An object touching any robot body is not placed (its rest window restarts): without
    # it, a gripper holding the object still inside the target for settle_s passes.
    require_released: bool = False
    some_placed: IsaacSomePlaced | None = None

    @model_validator(mode="after")
    def _rubric_is_well_formed(self) -> IsaacPlacementSuccess:
        """Grade names unique and not ``fail``; the first grade, and only it, scores 1.0."""
        names = [g.name for g in self.grades]
        if len(set(names)) != len(names) or "fail" in names:
            raise ValueError(
                f"placement_success.grades needs unique names other than 'fail': {names}"
            )
        if self.grades[0].score != 1.0:
            raise ValueError(
                f"placement_success.grades[0] ({self.grades[0].name!r}) is the success grade "
                f"and must score 1.0, not {self.grades[0].score}"
            )
        # Only the success grade may score 1.0: a later full-credit level would tie it in
        # worst_grade and end the episode as a success short of the success grade.
        full = [g.name for g in self.grades[1:] if g.score >= 1.0]
        if full:
            raise ValueError(
                f"placement_success.grades {full} score 1.0; only the success grade "
                f"({self.grades[0].name!r}) may"
            )
        if self.some_placed is not None and self.some_placed.name in {*names, "fail"}:
            raise ValueError(
                f"placement_success.some_placed.name {self.some_placed.name!r} is a rubric "
                "grade or 'fail'; it is an episode grade of its own"
            )
        return self

    @model_validator(mode="after")
    def _regions_known(self) -> IsaacPlacementSuccess:
        for prompt, placements in self.tasks.items():
            if not placements:
                raise ValueError(f"placement_success.tasks[{prompt!r}] places no object")
            # One object fills one placement: a name in two placements' pools (`object`,
            # `any_of`) would let one orange count for "two oranges on the plate".
            objects = [name for p in placements for name in (p.object, *p.any_of)]
            if len(set(objects)) != len(objects):
                raise ValueError(
                    f"placement_success.tasks[{prompt!r}] places an object twice: {objects}"
                )
            for p in placements:
                unknown = sorted({p.target, *p.also_targets, *p.adjacent} - set(self.regions))
                if unknown:
                    raise ValueError(
                        f"placement_success.tasks[{prompt!r}]: {p.object!r} names unknown "
                        f"regions {unknown}; regions: {sorted(self.regions)}"
                    )
        return self

    def placements_for(self, prompt: str) -> list[tuple[str, str | None]]:
        """``(object, destination object)`` per placement ``prompt`` asks for (issue #418).

        The object is its ``label`` when the placement sets one, else its scene name. The
        destination is the target region's ``relative_to`` (``None`` for a fixed
        world-frame region such as a shelf slot). An unknown prompt places nothing.

        Example:
            >>> ps = IsaacPlacementSuccess(
            ...     regions={
            ...         "on_plate": IsaacPlacementRegion(
            ...             min_xyz=(-0.1, -0.1, -0.1), max_xyz=(0.1, 0.1, 0.1), relative_to="plate"
            ...         )
            ...     },
            ...     tasks={"pick it": [IsaacPlacement(object="orange_1", target="on_plate")]},
            ... )
            >>> ps.placements_for("pick it"), ps.placements_for("dance")
            ([('orange_1', 'plate')], [])
        """
        return [
            (p.label or p.object, self.regions[p.target].relative_to)
            for p in self.tasks.get(prompt, [])
        ]


# A gravity feed-forward past 2x the model's gravity torque is a typo, not a calibration.
_MAX_GRAVITY_FF_SCALE = 2.0


class IsaacSimOptions(BaseModel):
    """``scene.backend_options`` for the ``isaac_sim`` scene (validated at load).

    Example:
        >>> IsaacSimOptions().headless
        True
    """

    model_config = ConfigDict(extra="forbid")

    # The one sidecar layout; kept as a field so existing YAMLs that spell it
    # out still validate.
    layout: str = Field(default="manifest", pattern=r"^manifest$")
    headless: bool = True
    host: str = _DEFAULT_HOST
    port: int | None = Field(default=None, ge=1, le=65535)
    boot_timeout_s: float = Field(default=_DEFAULT_BOOT_TIMEOUT_S, gt=0)
    timeout_ms: int = Field(default=_DEFAULT_TIMEOUT_MS, gt=0)
    objects: list[IsaacSceneObject] = Field(default_factory=list)
    # Rigid bodies the environment USD already holds (IsaacStageObject), graded in place.
    stage_objects: list[IsaacStageObject] = Field(default_factory=list)
    # Environment prims carried by a robot link (IsaacLinkAttachment), e.g. a tote on the base.
    link_attachments: list[IsaacLinkAttachment] = Field(default_factory=list)
    # The environment USD from a pinned archive instead of scene.assets_uri.
    environment_archive: IsaacEnvironmentArchive | None = None
    # Environment-USD load fixes for stages authored for older Isaac releases (both opt-in,
    # both logged): strip UsdPhysics.CollisionAPI from Xform prims (Isaac 6.1 PhysX rejects
    # a collider that is no geometry, "Supplied PxGeometry is not valid"), and add a dome
    # light to a stage that ships none (it would render black).
    strip_xform_colliders: bool = False
    dome_light: IsaacDomeLight | None = None
    # PhysX scene contact settings (IsaacPhysxScene), authored on the World's physics scene.
    physx_scene: IsaacPhysxScene | None = None
    # Collider approximation per robot link: URDF link-name regex (fullmatch) -> PhysX
    # mesh approximation. The URDF converter wraps each collision mesh in one convex hull;
    # an SO-101 finger hull is 2.3-2.6x its mesh and pinches an orange off-centre, where
    # LeIsaac's robot USD uses convexDecomposition.
    collision_approximation: dict[
        str, Literal["convexHull", "convexDecomposition", "boundingCube", "boundingSphere", "sdf"]
    ] = Field(default_factory=dict)
    # Robot link name -> the single box collider that replaces the link's own colliders
    # (IsaacLinkBox, link frame); the link's visual meshes are untouched.
    link_box_colliders: dict[str, IsaacLinkBox] = Field(default_factory=dict)
    # Per-sensor camera mount overrides (manifest sensor name -> mount); see
    # IsaacCameraMount and default_camera_mounts.
    camera_mounts: dict[str, IsaacCameraMount] = Field(default_factory=dict)
    # Simulation-only image models, e.g. a raw training stream alongside rectified depth.
    camera_intrinsics: dict[str, IntrinsicsPinhole] = Field(default_factory=dict)
    # Depth cameras this scene simulates for the robot, appended to its manifest sensors
    # (openral_core.sim_scene_description: depth + intrinsics, no deploy_binding, no
    # manifest name), e.g. a world-collision depth view for an RGB-only arm. Mounted by
    # camera_mounts like any manifest camera.
    sim_sensors: list[SensorSpec] = Field(default_factory=list)
    # USD assets do not carry these process-level RTX settings.
    translucent_materials: bool = False
    # Raw carb render settings (path under /rtx/ or /rtx-transient/ -> value), applied after
    # the presets above and so winning over them. E.g. {"/rtx/post/aa/op": 2}: FXAA instead
    # of DLSS, whose upscaler smears a 640x480 camera's fine texture (the Metal pen-holder
    # desk).
    rtx_settings: dict[str, bool | int | float | str] = Field(default_factory=dict)
    exposure_ev: float | None = Field(default=None, ge=-10.0, le=10.0)
    # Gaussian sigma (px) applied to every RGB frame after rendering: RTX output is
    # sharper than a real camera's compressed stream (OpenArm pick-and-place: ~0.9 px). 0 = off.
    image_blur_sigma_px: float = Field(default=0.0, ge=0.0, le=5.0)
    # Per-camera overrides (RGB sensor name -> IsaacCameraImagePost): a camera whose real
    # counterpart differs from the scene-wide look (OpenArm pick-and-place: the Arducam wrists run
    # auto exposure / white balance and are softer than the top ZED).
    camera_image_post: dict[str, IsaacCameraImagePost] = Field(default_factory=dict)
    # Robot visual material name pattern (fnmatch) -> diffuse RGB in [0, 1], applied after
    # the URDF import: upstream meshes carry their own colours (OpenArm's "matte_black"
    # renders mid-grey). Simulation appearance only; collision/physics untouched.
    robot_material_colors: dict[str, tuple[float, float, float]] = Field(default_factory=dict)
    # Control rate (Hz) of this scene's env.step, overriding the robot's
    # action_spec.control_freq_hz (logged as isaac_control_rate_overridden). For a
    # checkpoint trained in a simulator that stepped at another rate than the real
    # robot: LeIsaac records and evaluates one action per 1/60 s physics step
    # (decimation 1), not per 1/30 s. Physics substeps still follow this rate.
    # None = the robot's own rate.
    control_freq_hz: float | None = Field(default=None, gt=0.0)
    # Leave the sidecar running when the rollout closes, so the next run of this scene
    # adopts it instead of booting Kit again (`openral sim run --keep-sim-open`).
    keep_alive: bool = False
    # Speed knobs (sim cost, not the scene's look). Physics substeps are no knob: the
    # scene derives them from the control rate (one step = one tick, #355).
    # Camera (RGB or depth) sensor name -> render raster height (px). The width, focal
    # lengths and principal point scale with it (same field of view and lens), and so does
    # an RGB blur sigma: a policy that resizes to 224 px needs no larger render. A depth
    # camera renders at its manifest raster unless named here (#418 restock: head_zed
    # at 1920x1080 cost 3.3x the 512 px tick; the scene asks 540).
    camera_render_height: dict[str, int] = Field(default_factory=dict)
    # False: no depth camera in the scene (no depth render, no point clouds), e.g. when
    # the world-collision check that consumes them is off.
    depth_cameras: bool = True
    # Joint drive gains: URDF joint-name regex -> (stiffness Nm/rad, damping Nm*s/rad), in
    # pattern order, later matches winning. Unmatched joints keep the sidecar's stiff
    # defaults (1000 / 100). Set them to the real motors' PD gains: a position-only MIT/PD
    # loop rests (gravity torque / kp) below its command, as a real arm without gravity
    # feed-forward does. A controller that adds one is matched with `gravity_compensation`.
    joint_drive_gains: dict[str, tuple[float, float]] = Field(default_factory=dict)
    # Drive force caps: URDF joint-name regex (fullmatch) -> max effort (N*m angular, N
    # linear), overriding the URDF limit. For a task whose training sim gripped softer
    # than the motor can (LeIsaac: the SO-101 jaw at object mass / 0.15).
    joint_effort_limits: dict[str, float] = Field(default_factory=dict)
    # Gravity feed-forward: URDF joint-name regex (fullmatch) -> scale k, in pattern order,
    # later matches winning (as `joint_drive_gains`); a pattern matching no joint fails the
    # boot. Each physics step adds k x the joint's gravity torque at the current pose (PhysX
    # generalized gravity forces), clipped to its drive's effort cap, to its drive, as a real
    # MIT/PD controller's gravity feed-forward does: with it the arm holds its command
    # instead of resting gravity torque / stiffness below it. Pair it with that controller's
    # kp/kd in `joint_drive_gains`. Unmatched joints: none.
    gravity_compensation: dict[str, float] = Field(default_factory=dict)
    # Manifest gripper joint -> calibration curve [(manifest value, URDF finger value), ...],
    # piecewise linear, applied to commands (manifest -> finger) and joint states (finger ->
    # manifest). For a jaw whose reading is not its URDF finger angle: OpenArm's real jaw
    # reads 0.28 rad on a 6 cm carton where the URDF finger touches it at 0.69, while the
    # open end must stay where the sim's approach works. Each entry replaces that joint's
    # manifest `JointSpec.urdf_curve` for this twin; unlisted grippers keep the manifest's
    # (none = linear). `openral_core.sim_scene_description` applies the same override, so
    # the kernel, the self-filter and /tf pose the finger the sim drives (issue #533).
    gripper_joint_curve: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)
    # Fingers that share one motor (OpenArm's jaw): no finger may close more than this many
    # radians past its partner's mirrored position, so the pair stops together on the
    # object instead of one finger pinning it against the other. None = independent drives.
    gripper_finger_coupling_rad: float | None = Field(default=None, gt=0.0, le=1.0)
    # What a gripper's mimic followers are driven toward: "target" = the URDF <mimic> of
    # the COMMANDED leader (each follower on its own drive), "measured" = the <mimic> of
    # the MEASURED leader, re-set before every physics substep, so a linkage the URDF tree
    # cuts open (the Robotiq 2F-85's four-bar) moves as one body and stops with its leader
    # under contact. Spark gripper probe (2026-10-21, R21 replay with contacts): follower
    # error vs mimic(measured leader) p95 17.1 -> 0.75 deg, max 22.7 -> 4.8 deg with the
    # followers on the leader's gains (`joint_drive_gains`).
    gripper_followers_track: Literal["target", "measured"] = "target"
    # Graded task success for placement prompts (IsaacPlacementSuccess): the scene's
    # instruction must have an entry. None = a bring-up scene with no task reward.
    placement_success: IsaacPlacementSuccess | None = None

    @field_validator("joint_drive_gains")
    @classmethod
    def _drive_gains_valid(
        cls, value: dict[str, tuple[float, float]]
    ) -> dict[str, tuple[float, float]]:
        for pattern, (stiffness, damping) in value.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"joint_drive_gains[{pattern!r}] is not a regex: {exc}") from exc
            if stiffness < 0 or damping < 0:
                raise ValueError(f"joint_drive_gains[{pattern!r}] must be >= 0")
        return value

    @field_validator("rtx_settings")
    @classmethod
    def _rtx_setting_paths(
        cls, value: dict[str, bool | int | float | str]
    ) -> dict[str, bool | int | float | str]:
        # Render settings only: a /physics/ or /app/ path here would override typed options
        # (physx_scene, ...) without being reviewed as the physics change it is.
        bad = [k for k in value if not k.startswith(("/rtx/", "/rtx-transient/"))]
        if bad:
            raise ValueError(
                f"rtx_settings keys are carb setting paths under /rtx/ or /rtx-transient/: {bad}"
            )
        return value

    @field_validator("collision_approximation")
    @classmethod
    def _approximation_patterns_valid(cls, value: dict[str, str]) -> dict[str, str]:
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"collision_approximation[{pattern!r}] is not a regex: {exc}"
                ) from exc
        return value

    @field_validator("joint_effort_limits")
    @classmethod
    def _effort_limits_valid(cls, value: dict[str, float]) -> dict[str, float]:
        for pattern, cap in value.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"joint_effort_limits[{pattern!r}] is not a regex: {exc}") from exc
            if not cap > 0:
                raise ValueError(f"joint_effort_limits[{pattern!r}] must be > 0")
        return value

    @field_validator("gravity_compensation")
    @classmethod
    def _gravity_compensation_valid(cls, value: dict[str, float]) -> dict[str, float]:
        for pattern, k in value.items():
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"gravity_compensation[{pattern!r}] is not a regex: {exc}"
                ) from exc
            if not 0.0 <= k <= _MAX_GRAVITY_FF_SCALE:
                raise ValueError(
                    f"gravity_compensation[{pattern!r}] must be in [0, {_MAX_GRAVITY_FF_SCALE:g}]"
                )
        return value

    @field_validator("gripper_joint_curve")
    @classmethod
    def _gripper_curve_valid(
        cls, value: dict[str, list[tuple[float, float]]]
    ) -> dict[str, list[tuple[float, float]]]:
        for name, points in value.items():
            # The manifest field's rule (`JointSpec.urdf_curve`), in any point order.
            check_urdf_curve(sorted(points), f"gripper_joint_curve[{name!r}]")
        return value

    # The pose each reset starts the robot in: manifest joint name -> value in the
    # unit the HAL reports and commands it in (rad; a gripper in its end effector's
    # command_convention). Unnamed joints start at the URDF's zero. Teleported, not
    # driven: the scene's opening state, like a stage's prop placements.
    initial_joint_positions: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _object_names_are_free(self) -> IsaacSimOptions:
        """Reject duplicate or reserved object names at load, not mid-boot.

        Names key ``/World/objects/<name>`` and the World's registry, which
        already holds the scene's own ``robot`` / ``obstacle_<i>``.
        """
        names = [o.name for o in self.objects] + [o.name for o in self.stage_objects]
        dupes = sorted({n for n in names if names.count(n) > 1})
        reserved = [n for n in names if n == "robot" or re.fullmatch(r"obstacle_\d+", n)]
        if dupes or reserved:
            raise ValueError(
                f"objects: duplicate names {dupes} / reserved names {reserved} "
                "(the scene registers 'robot' and 'obstacle_<i>' itself)."
            )
        return self

    @model_validator(mode="after")
    def _attachments_are_distinct(self) -> IsaacSimOptions:
        """Each link attachment is its own prim: not twice, not nested, not also graded.

        A stage object is reset to its authored pose by ``world.reset()``, which would fight
        the kinematic attachment; a prim inside another attachment would move twice.
        """
        prims = [a.prim for a in self.link_attachments]
        dupes = sorted({p for p in prims if prims.count(p) > 1})
        nested = sorted({p for p in prims for q in prims if p != q and p.startswith(f"{q}/")})
        graded = sorted(
            {
                o.prim
                for o in self.stage_objects
                for p in prims
                if o.prim == p or o.prim.startswith(f"{p}/") or p.startswith(f"{o.prim}/")
            }
        )
        if dupes or nested or graded:
            raise ValueError(
                f"link_attachments: repeated prims {dupes}, prims inside another attachment "
                f"{nested}, prims overlapping a stage object {graded}."
            )
        movable = {o.name for o in self.objects if o.dynamic}
        carried = [n for a in self.link_attachments for n in a.carries]
        unknown = sorted(set(carried) - movable)
        twice = sorted({n for n in carried if carried.count(n) > 1})
        if unknown or twice:
            raise ValueError(
                f"link_attachments carries: {unknown} are not dynamic scene objects, "
                f"{twice} are carried twice."
            )
        return self

    @model_validator(mode="after")
    def _placements_name_scene_objects(self) -> IsaacSimOptions:
        """Every ``placement_success`` object must be a dynamic object of this scene.

        A stage object is a rigid body by definition. A region ``relative_to`` must name
        a scene object, and not the object placed in it (it would always be inside).
        """
        if self.placement_success is None:
            return self
        dynamic = {o.name: o.dynamic for o in self.objects}
        dynamic |= {o.name: True for o in self.stage_objects}
        regions = self.placement_success.regions
        unknown_refs = sorted(
            {r.relative_to for r in regions.values() if r.relative_to} - set(dynamic)
        )
        if unknown_refs:
            raise ValueError(
                f"placement_success regions are relative_to {unknown_refs}, which are not "
                f"scene objects: {sorted(dynamic)}"
            )
        for ps in self.placement_success.tasks.values():
            for p in ps:
                for name in (p.object, *p.any_of):
                    if any(
                        regions[r].relative_to == name
                        for r in (p.target, *p.also_targets, *p.adjacent)
                    ):
                        raise ValueError(
                            f"placement_success places {name!r} in a region relative_to itself"
                        )
        placed = {
            name
            for ps in self.placement_success.tasks.values()
            for p in ps
            for name in (p.object, *p.any_of)
        }
        unknown = sorted(placed - set(dynamic))
        if unknown:
            raise ValueError(
                f"placement_success places {unknown}, which are not scene objects: "
                f"{sorted(dynamic)}"
            )
        static = sorted(name for name in placed if not dynamic[name])
        if static:
            raise ValueError(
                f"placement_success places {static}, which are static (dynamic: false): a "
                "fixed object resting in its target would grade itself"
            )
        return self

    @model_validator(mode="after")
    def _followers_track_excludes_coupling(self) -> IsaacSimOptions:
        """``measured`` re-targets the fingers from the uncoupled command every substep."""
        if self.gripper_followers_track == "measured" and self.gripper_finger_coupling_rad:
            raise ValueError(
                "gripper_followers_track 'measured' re-targets the fingers every substep and "
                "overrides gripper_finger_coupling_rad; set only one"
            )
        return self

    @model_validator(mode="after")
    def _render_heights_are_sane(self) -> IsaacSimOptions:
        lo, hi = _RENDER_HEIGHT_RANGE_PX
        bad = {k: v for k, v in self.camera_render_height.items() if not lo <= v <= hi}
        if bad:
            raise ValueError(f"camera_render_height must be {lo}..{hi} px: {bad}")
        return self

    @model_validator(mode="after")
    def _relight_needs_known_tonemap(self) -> IsaacSimOptions:
        relit = sorted(n for n, p in self.camera_image_post.items() if p.relights)
        if relit and self.exposure_ev is None:
            raise ValueError(
                f"camera_image_post{relit}: auto exposure / white balance need exposure_ev "
                "(they invert its ACES tonemap)"
            )
        return self

    @model_validator(mode="after")
    def _colors_in_unit_range(self) -> IsaacSimOptions:
        for pattern, rgb in self.robot_material_colors.items():
            if not all(0.0 <= c <= 1.0 for c in rgb):
                raise ValueError(f"robot_material_colors[{pattern!r}] must be RGB in [0, 1]")
        return self


# ── environment + spawn (manifest layout) ──

_USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
# Forwarded verbatim: the sidecar (Kit's omni.client) resolves these itself.
_REMOTE_USD_PREFIXES = ("isaac:", "http://", "https://", "omniverse://")
# |sin(roll/2)|, |sin(pitch/2)| above this reads as a tilted placement.
_PLANAR_QUAT_TOL = 1e-4


def _resolve_environment_usd(assets_uri: str | None, field: str = "scene.assets_uri") -> str | None:
    """Validate ``scene.assets_uri`` (or an object's ``usd``) as a USD for the sidecar.

    Remote forms (``isaac:``, ``http(s)://``, ``omniverse://``) pass through; a
    local path (optionally ``file://``) must exist — a typo fails here, not
    minutes into a Kit boot. A relative path resolves against the repository
    root first (the directory holding ``scenes/``, as the scene YAML itself is
    resolved — the HAL node's working directory is arbitrary), then the
    working directory.

    Example:
        >>> _resolve_environment_usd("isaac:Isaac/Environments/Simple_Warehouse/warehouse.usd")
        'isaac:Isaac/Environments/Simple_Warehouse/warehouse.usd'
        >>> _resolve_environment_usd(None) is None
        True
    """
    if not assets_uri:
        return None
    if not assets_uri.lower().endswith(_USD_SUFFIXES):
        raise ROSConfigError(
            f"{field} {assets_uri!r} is not a USD file ({', '.join(_USD_SUFFIXES)})."
        )
    if assets_uri.startswith(_REMOTE_USD_PREFIXES):
        return assets_uri
    raw = Path(assets_uri.removeprefix("file://")).expanduser()
    candidates = [raw] if raw.is_absolute() else [*(_repo_roots()), Path.cwd()]
    tried = [(c / raw if not raw.is_absolute() else raw).resolve() for c in candidates]
    path = next((t for t in tried if t.is_file()), None)
    if path is None:
        raise ROSConfigError(
            f"{field} {assets_uri!r}: no such file (tried {', '.join(map(str, tried))})."
        )
    return str(path)


def _repo_roots() -> list[Path]:
    """The checkout this module lives in (the ancestor holding ``scenes/``), if any."""
    return [p for p in Path(__file__).resolve().parents if (p / "scenes").is_dir()][:1]


def _spawn_pose(base_pose: Pose6D | None) -> tuple[float, float, float, float]:
    """``base_pose`` → the sidecar's planar ``(x, y, z, yaw)`` placement.

    The manifest scene places (and, for a mobile base, drives) the robot on the
    floor plane, so the orientation must be a pure yaw; a roll/pitch is rejected
    rather than silently dropped.

    Example:
        >>> from openral_core import Pose6D
        >>> p = Pose6D(xyz=(1.0, 2.0, 0.0), quat_xyzw=(0.0, 0.0, 0.0, 1.0), frame_id="world")
        >>> _spawn_pose(p)
        (1.0, 2.0, 0.0, 0.0)
    """
    if base_pose is None:
        return (0.0, 0.0, 0.0, 0.0)
    qx, qy, qz, qw = base_pose.quat_xyzw
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm == 0.0:
        raise ROSConfigError("base_pose.quat_xyzw is the zero quaternion.")
    if abs(qx) / norm > _PLANAR_QUAT_TOL or abs(qy) / norm > _PLANAR_QUAT_TOL:
        raise ROSConfigError(
            f"base_pose.quat_xyzw {base_pose.quat_xyzw} tilts the robot; the isaac_sim "
            "scene places robots upright on the floor, so only a yaw (rotation about z) "
            "is supported."
        )
    x, y, z = (float(v) for v in base_pose.xyz)
    return (x, y, z, 2.0 * math.atan2(qz, qw))


def _world_key(
    environment_usd: str | None, base_pose: Pose6D | None, objects_json: str = ""
) -> str:
    """The environment + spawn + objects part of a scene's sidecar identity.

    Empty when none is set, so a scene without them keeps its pre-existing
    port; otherwise two scenes differing only in stage, spawn or objects get
    distinct sidecars (``_scene_default_port``).
    """
    if environment_usd is None and base_pose is None and not objects_json:
        return ""
    key = f"{environment_usd or ''}|{list(_spawn_pose(base_pose))}"
    return key + (f"|{objects_json}" if objects_json else "")


def _camera_mounts_json(mounts: dict[str, IsaacCameraMount]) -> str:
    """The mounts as stable JSON (``""`` when none): part of the sidecar identity."""
    return json.dumps({k: m.model_dump() for k, m in sorted(mounts.items())}) if mounts else ""


def _objects_json(objects: list[IsaacSceneObject]) -> str:
    """The validated objects as the sidecar's ``--objects-json`` (USDs resolved)."""
    return json.dumps(
        [
            {
                **o.model_dump(),
                "usd": _resolve_environment_usd(o.usd, field=f"objects[{o.name}].usd"),
            }
            for o in objects
        ]
    )


# ── robot-spec marshalling (robot-agnostic manifest scene) ──


def _sensor_dict(sensor: SensorSpec) -> dict[str, Any]:
    """Serialize one ``SensorSpec`` to the plain-JSON shape the sidecar reads.

    The Isaac sidecar runs py3.11 and cannot import ``openral_core``, so each
    sensor crosses the venv boundary as a dict of primitives — only the fields
    the URDF-driven scene needs to attach a camera / depth / lidar.
    """
    intr = sensor.intrinsics
    return {
        "name": sensor.name,
        "modality": getattr(sensor.modality, "value", str(sensor.modality)),
        "frame_id": sensor.frame_id,
        "parent_frame": sensor.parent_frame,
        "vla_feature_key": sensor.vla_feature_key,
        "intrinsics": (
            None
            if intr is None
            else {
                "width": intr.width,
                "height": intr.height,
                "fx": intr.fx,
                "fy": intr.fy,
                "cx": intr.cx,
                "cy": intr.cy,
                "distortion_model": intr.distortion_model,
                "distortion_coeffs": intr.distortion_coeffs,
            }
        ),
        "range_min_m": sensor.range_min_m,
        "range_max_m": sensor.range_max_m,
        "n_channels": sensor.n_channels,
        # The lidar fan is cast from parent_frame composed with this mount.
        "static_transform_xyz_rpy": (
            list(sensor.static_transform_xyz_rpy)
            if sensor.static_transform_xyz_rpy is not None
            else None
        ),
    }


# The URDF joint matcher lives in openral_core (MoveIt's config needs it too).
_UrdfJoint = UrdfJoint
_parse_urdf_joints = parse_urdf_joints
_urdf_subtree_links = urdf_subtree_links
_match_urdf_joint = match_urdf_joint


_LIMIT_EPS = 1e-6


def _gripper_spec(
    j: Any,
    leader: _UrdfJoint,
    urdf: dict[str, _UrdfJoint],
    *,
    passthrough: bool,
    command_convention: str | None = None,
) -> dict[str, Any]:
    """Open/closed targets (URDF units) + mimic followers for one manifest gripper.

    The manifest's gripper unit is declared, not guessed
    (``SimDescription.grippers[].write_mode``):

    * ``passthrough`` — ``position_limits`` are physical joint values (OpenArm's
      jaw, 0..0.785 rad) on the URDF joint's own axis, written unchanged:
      closed/open are the manifest ends nearer/farther from zero. A manifest
      range outside the URDF limits is a ``ROSConfigError``: it means the two
      disagree on the axis, and negating to fit would drive the jaw the wrong
      way (an inverted OpenArm left jaw swings its fingers through each other).
    * ``normalised`` (the default, or no declaration) — ``[0 = closed, 1 =
      open]`` is a fraction of the URDF's full travel: closed is the zero pose
      (clamped into the limits), open the limit farther from it (SO-100's jaw:
      0 → 2.0 rad; the Panda's fingers: 0 → 0.04 m).

    The manifest's own closed/open ends map ``/joint_states`` back, and the action
    slot carries the same jaw position (``command_closed`` / ``command_open`` are the
    manifest ends, #864): a command in the end effector's ``command_convention`` was
    converted once before it reached the slot (``pack_isaac_action``). The convention is
    still checked: ``width_meters`` has no mapping onto the joint, and ``raw_joint_rad``
    needs a passthrough joint; either is a ``ROSConfigError``.
    """
    if leader.lower is None or leader.upper is None:
        raise ROSConfigError(f"URDF gripper joint {leader.name!r} has no <limit>.")
    lo, hi = float(leader.lower), float(leader.upper)
    m_lo, m_hi = j.position_limits if j.position_limits is not None else (0.0, 1.0)
    m_closed, m_open = sorted((float(m_lo), float(m_hi)), key=abs)
    calibration = getattr(j, "closure_calibration", None)
    if calibration is not None and abs(float(calibration.closed_position) - m_closed) > _LIMIT_EPS:
        # The closed end is read as the manifest end nearer zero; a calibration that
        # names the other end would drive the jaw open on a close (#864 review).
        raise ROSConfigError(
            f"gripper {j.name!r}: closure_calibration.closed_position "
            f"{calibration.closed_position} is not the manifest end nearer zero ({m_closed})."
        )

    def inside(v: float) -> bool:
        return lo - _LIMIT_EPS <= v <= hi + _LIMIT_EPS

    if passthrough:
        if not (inside(m_open) and inside(m_closed)):
            raise ROSConfigError(
                f"passthrough gripper {j.name!r}: manifest range ({m_lo}, {m_hi}) lies "
                f"outside URDF joint {leader.name!r} limits ({lo}, {hi}); the manifest and "
                "the URDF disagree on the jaw's axis."
            )
        closed, opened = m_closed, m_open
    else:
        closed = min(max(0.0, lo), hi)
        opened = hi if abs(hi - closed) >= abs(lo - closed) else lo
    if (
        command_convention is None
        or command_convention in GRIPPER_CONVENTION_ENDS
        or (command_convention == "raw_joint_rad" and passthrough)
    ):
        # The slot is a jaw position: the manifest ends map onto the URDF targets.
        cmd_closed, cmd_open = m_closed, m_open
    else:
        raise ROSConfigError(
            f"gripper {j.name!r}: command_convention {command_convention!r} has no mapping "
            f"onto its {'passthrough' if passthrough else 'normalised'} joint in the Isaac "
            f"scene (raw_joint_rad needs write_mode: passthrough)."
        )
    followers = [
        {"dof": u.name, "multiplier": u.mimic[1], "offset": u.mimic[2]}
        for u in urdf.values()
        if u.mimic is not None and u.mimic[0] == leader.name
    ]
    if leader.mimic is not None and leader.mimic[1] != 0.0:
        # The driven joint is itself the URDF's mimic of another (the Metal's joint8 =
        # -joint7): invert the relation, so the URDF's own leader (and its other mimics)
        # follow it instead of standing undriven once the sidecar strips <mimic>.
        src, m, o = leader.mimic
        followers.append({"dof": src, "multiplier": 1.0 / m, "offset": -o / m})
        followers += [
            {"dof": u.name, "multiplier": u.mimic[1] / m, "offset": u.mimic[2] - u.mimic[1] * o / m}
            for u in urdf.values()
            if u.mimic is not None and u.mimic[0] == src and u.name != leader.name
        ]
    spec: dict[str, Any] = {
        "name": j.name,
        "leader": leader.name,
        "closed": closed,
        "open": opened,
        "manifest_closed": m_closed,
        "manifest_open": m_open,
        "command_closed": cmd_closed,
        "command_open": cmd_open,
        "followers": followers,
    }
    if j.urdf_curve:
        # The manifest's calibration curve (`JointSpec.urdf_curve`), the one the kernel,
        # the self-filter and /tf pose the finger with; a scene may replace it
        # (`_curve_gripper_specs`).
        spec["curve"] = [[float(x), float(u)] for x, u in j.urdf_curve]
    return spec


def _fetch_public_package(pkg: str) -> Path | None:
    """The root of a known public ``pkg`` (``openral_hal.ros_package_overlay``), else ``None``."""
    # Lazy: openral_hal's package import pulls torch/lerobot.
    from openral_hal.ros_package_overlay import PUBLIC_ROS_PACKAGES, fetch_public_package

    if pkg not in PUBLIC_ROS_PACKAGES:
        return None
    # A fallback, said out loud (CLAUDE.md §1.4): the first use clones a pinned
    # public repo into the openral cache.
    print(
        f"[isaac-sim] package://{pkg}/ is on no AMENT_PREFIX_PATH entry and not "
        "beside the URDF; using its pinned public clone.",
        flush=True,
    )
    return fetch_public_package(pkg)


def _ros_package_paths(urdf_path: Path) -> list[dict[str, str]]:
    """Resolve every ``package://<pkg>/`` root a URDF references.

    The standard ROS 2 lookup first (``<AMENT_PREFIX_PATH entry>/share/<pkg>``),
    so a URDF whose meshes live in a sourced workspace imports without copying
    them; else an ancestor directory of the URDF named ``<pkg>`` (a standalone
    description repo, e.g. the ``robot_descriptions`` cache); else a known
    public package fetched into the openral cache
    (``openral_hal.ros_package_overlay.PUBLIC_ROS_PACKAGES`` — e.g. Enactic's
    ``openarm_description``).

    Raises:
        ROSConfigError: a referenced package is found neither way.
    """
    import re

    pkgs = sorted(set(re.findall(r"package://([^/\"']+)/", urdf_path.read_text())))
    prefixes = [p for p in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep) if p]
    out: list[dict[str, str]] = []
    for pkg in pkgs:
        candidates = [Path(p) / "share" / pkg for p in prefixes]
        candidates += [a for a in urdf_path.parents if a.name == pkg]
        share = next((c for c in candidates if c.is_dir()), None) or _fetch_public_package(pkg)
        if share is None:
            raise ROSConfigError(
                f"URDF {urdf_path} references package://{pkg}/, found on no "
                f"AMENT_PREFIX_PATH entry (share/{pkg}), as an ancestor directory, nor "
                "among the known public packages; source the ROS workspace that provides it."
            )
        out.append({"name": pkg, "path": str(share)})
    return out


def _isaac_importable_urdf(urdf_path: Path) -> Path:
    """``urdf_path``, or a copy of it whose ``rd:<module>:<relpath>`` meshes are absolute.

    Isaac's URDF importer knows absolute, relative and ``package://`` mesh refs;
    a vendored URDF's ``rd:`` refs (``openral_core.assets.expand_rd_mesh_refs``)
    would import as missing meshes. The copy lives in a content-addressed dir of
    the per-user openral cache, so its relative refs are made absolute too. A URDF
    without ``rd:`` refs is returned as is.

    Raises:
        ROSConfigError: an ``rd:`` mesh does not resolve.
    """
    from openral_core.assets import AssetRefError, expand_rd_mesh_refs

    text = urdf_path.read_text(encoding="utf-8")
    if 'filename="rd:' not in text:
        return urdf_path
    try:
        text = expand_rd_mesh_refs(text)
    except AssetRefError as exc:
        raise ROSConfigError(f"URDF {urdf_path}: {exc}") from exc
    base = urdf_path.parent

    def absolute(m: re.Match[str]) -> str:
        ref = m.group(1)
        if ref.startswith(("package://", "file://", "/")):
            return m.group(0)
        return f'filename="{os.path.normpath(base / ref)}"'

    text = re.sub(r'filename="([^"]+)"', absolute, text)
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    # The per-user openral cache, not the shared temp dir: another local user could
    # pre-plant this predictable path there with a URDF or a symlink of their own.
    out = _openral_cache_dir() / "isaac-urdf" / digest / urdf_path.name
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out)  # atomic: concurrent scenes share the dir
    return out


def _root_to_base(desc: RobotDescription) -> NDArray[np.float64]:
    """4x4 pose of the manifest ``base_frame`` in the URDF root frame.

    Identity unless the manifest's URDF declares ``base_to_root_xyz_rpy`` (the
    ``base_frame`` -> URDF-root transform), which is inverted here: OpenArm's
    ``openarm_base`` is no URDF link but sits 0.698 m above the URDF root ``world``.

    Example:
        >>> from openral_sim.registry import ROBOTS
        >>> _root_to_base(ROBOTS.get("openarm")())[:3, 3].round(3).tolist()
        [0.0, 0.0, 0.698]
    """
    urdf = getattr(desc.assets, "urdf", None) if desc.assets is not None else None
    xyzrpy = getattr(urdf, "base_to_root_xyz_rpy", None)
    if xyzrpy is None:
        return np.eye(4)
    x, y, z, roll, pitch, yaw = (float(v) for v in xyzrpy)
    cr, sr, cp, sp, cy, sy = (
        math.cos(roll),
        math.sin(roll),
        math.cos(pitch),
        math.sin(pitch),
        math.cos(yaw),
        math.sin(yaw),
    )
    base_to_root = np.eye(4)
    base_to_root[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    base_to_root[:3, 3] = (x, y, z)
    return np.asarray(np.linalg.inv(base_to_root), dtype=np.float64)


def _build_robot_spec(
    desc: RobotDescription,
    robot_id: str,
    *,
    control_freq_hz: float | None = None,
    manifest_dir: Path | None = None,
) -> dict[str, Any]:
    """Marshal a ``RobotDescription`` to the JSON isaac robot spec.

    Resolves the manifest ``assets.urdf.ref`` to an on-disk file, maps every
    actuated manifest joint onto its URDF joint (``_match_urdf_joint`` — manifest
    names, URDF names and MuJoCo ``sim_joint_name`` all differ across robots),
    and carries the action contract, one entry per gripper (open/closed targets
    + mimic followers, ``_gripper_spec``), the ``package://`` roots the URDF
    needs, and the sensors. The planar base joints (``base_joints``) are not URDF
    DOFs; the sidecar drives the base kinematically.

    Action layout (``IsaacActionLayout``): ``[one absolute target per non-base
    joint in manifest order — grippers in their end effector's command_convention —
    then the base twist (vx, vy, wz) when mobile]``; NaN holds a joint.
    """
    from openral_core.assets import AssetRefError, resolve_asset

    if desc.assets.urdf is None:
        raise ROSConfigError(
            f"robot {robot_id!r} has no assets.urdf; the Isaac manifest scene "
            "(--layout manifest) imports the robot from its URDF."
        )
    # ``file:`` URDFs (the vendored arms) resolve against the robot's manifest dir:
    # the caller's (the manifest it already resolved), else looked up here; absolute
    # either way, so any cwd works. ``rd:`` refs ignore it.
    if manifest_dir is None:
        from openral_sim.policies.robots import resolve_robot_manifest

        manifest_dir = resolve_robot_manifest(robot_id).parent
    try:
        urdf_path = resolve_asset(desc.assets.urdf.ref, "urdf", manifest_dir=manifest_dir)
    except AssetRefError as exc:
        raise ROSConfigError(
            f"could not resolve assets.urdf.ref {desc.assets.urdf.ref!r} for {robot_id!r}: {exc}"
        ) from exc
    if urdf_path is None or not urdf_path.is_file():
        raise ROSConfigError(
            f"assets.urdf.ref {desc.assets.urdf.ref!r} for {robot_id!r} did not resolve to a file."
        )
    urdf_path = urdf_path.resolve()
    urdf = _parse_urdf_joints(urdf_path)
    # One derivation of the slot layout (roles + order), shared with the HAL's
    # packer (IsaacActionLayout.from_description) so the two cannot drift.
    layout = IsaacActionLayout.from_description(desc)
    passthrough = {
        g.joint
        for g in ((desc.sim.grippers if desc.sim else None) or [])
        if getattr(g.write_mode, "value", g.write_mode) == "passthrough"
    }
    # The encoding each gripper joint's commands arrive in: its end effector's.
    # A robot with no gripper joint (galaxea_a1: its fingers are fixed in the URDF) has none.
    conventions: dict[str, str] = {}
    for ee in desc.end_effectors:
        if ee.command_convention is not None and "gripper" in layout.roles:
            for joint in layout.grippers_for(ee.name):
                conventions[joint] = ee.command_convention
    by_name = {j.name: j for j in desc.joints}
    claimed: set[str] = set()
    entries: list[dict[str, Any]] = []
    grippers: list[dict[str, Any]] = []
    for name, role in zip(layout.joints, layout.roles, strict=True):
        j = by_name[name]
        urdf_name = None
        if role in ("arm", "gripper"):
            urdf_name = _match_urdf_joint(j, urdf, claimed)
            claimed.add(urdf_name)
            if role == "gripper":
                grippers.append(
                    _gripper_spec(
                        j,
                        urdf[urdf_name],
                        urdf,
                        passthrough=name in passthrough,
                        command_convention=conventions.get(name),
                    )
                )
        entries.append(
            {
                "name": name,
                "role": role,
                "joint_type": getattr(j.joint_type, "value", str(j.joint_type)),
                "urdf_name": urdf_name,
            }
        )
    has_base = layout.has_base
    if control_freq_hz is not None and control_freq_hz != desc.control_rate_hz:
        # A scene override (IsaacSimOptions.control_freq_hz) — explicit, never silent.
        _log.warning(
            "isaac_control_rate_overridden",
            robot=robot_id,
            manifest_hz=desc.control_rate_hz,
            scene_hz=control_freq_hz,
            hint=(
                "one env.step spans 1/scene_hz of sim time; deploy sim runs the robot at "
                "scene_hz too (openral_core.sim_scene_description)"
            ),
        )
    control_freq_hz = control_freq_hz or desc.control_rate_hz
    if control_freq_hz is None:
        raise ROSConfigError(
            f"robot {robot_id!r} declares no action_spec.control_freq_hz; the Isaac scene "
            "derives its physics substeps from it so one env.step is one control period "
            "(issue #355). Add `action_spec: {control_freq_hz: <Hz>}` to the manifest."
        )

    return {
        "robot_id": robot_id,
        "urdf_path": str(_isaac_importable_urdf(urdf_path)),
        "ros_package_paths": _ros_package_paths(urdf_path),
        "base_frame": desc.base_frame,
        "root_to_base": _root_to_base(desc).tolist(),
        # The base's Nav2 footprint (base_frame xy): the sidecar's robot-vs-robot overlap check.
        "footprint_polygon": [list(v) for v in desc.footprint_polygon or []] or None,
        # The arm is always pinned to its (possibly moving) root: a fixed arm is
        # pinned to the world; a mobile base teleports that pinned root each step
        # (kinematic base). Either way fix_base=True keeps the arm from falling.
        "fix_base": True,
        "joints": entries,
        "grippers": grippers,
        "base_joints": desc.base_joints,
        "base_kinematics": desc.base_kinematics,
        "action": {
            # IsaacActionLayout: absolute targets per arm/gripper joint in
            # manifest order (NaN = hold), then the base twist.
            "dim": layout.dim,
            "control_mode": "joint_position",
            "has_base": has_base,
            # The runner's tick: the scene runs physics_substeps = physics_hz /
            # control_freq_hz per step and integrates the base by 1 / control_freq_hz.
            "control_freq_hz": control_freq_hz,
        },
        "sensors": [_sensor_dict(s) for s in desc.sensors],
    }


def _quat_wxyz_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF/REP-103 fixed-axis roll-pitch-yaw (``Rz Ry Rx``) as a ``wxyz`` quaternion.

    Example:
        >>> [round(v, 6) for v in _quat_wxyz_from_rpy(0.0, 0.0, math.pi / 2)]
        [0.707107, 0.0, 0.0, 0.707107]
    """
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _mjcf_camera_mounts(
    desc: RobotDescription, manifest_dir: Path, mountable: set[str], calibrated: set[str]
) -> dict[str, IsaacCameraMount]:
    """Mounts of the manifest cameras the robot's own MJCF places, by camera name.

    A camera found in ``desc.assets.mjcf`` (under ``sim_camera_name``, else its
    ``name``) on a body the sidecar can mount on rides it at the MJCF's compiled
    ``cam_pos`` / ``cam_quat`` — MuJoCo cameras look down ``-z`` with ``+y`` up, i.e.
    ``axes: usd`` — with the MJCF's vertical ``fovy`` at the sensor's raster aspect,
    as the MuJoCo twin renders it; a sensor in ``calibrated`` (measured intrinsics: the
    manifest's ``intrinsics_calibrated``, a unit overlay's or the scene's) keeps its
    measured field of view instead. Empty without an MJCF, or when it does not resolve
    on this host (logged).
    """
    if not desc.assets.mjcf:
        return {}
    import mujoco  # type: ignore[import-not-found,import-untyped,unused-ignore]  # reason: optional sim dep
    from openral_core.assets import AssetRefError, resolve_asset

    try:
        mjcf = resolve_asset(desc.assets.mjcf, "mjcf", manifest_dir=manifest_dir)
    except AssetRefError as exc:
        # An MJCF behind an optional sim dep (panda_mobile's `robosuite:` needs
        # robosuite >= 1.5) places no camera here; the other mount sources still do.
        _log.warning("isaac.mjcf_camera_mounts.unresolved", mjcf=desc.assets.mjcf, error=str(exc))
        return {}
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    out: dict[str, IsaacCameraMount] = {}
    for s in desc.sensors:
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, s.sim_camera_name or s.name)
        if cam < 0:
            continue
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.cam_bodyid[cam]))
        if body not in mountable:
            continue
        k = s.intrinsics
        hfov = (
            None
            if k is None or s.name in calibrated
            else math.degrees(
                2.0
                * math.atan(math.tan(math.radians(model.cam_fovy[cam]) / 2.0) * k.width / k.height)
            )
        )
        out[s.name] = IsaacCameraMount(
            link=body,
            xyz=tuple(float(v) for v in model.cam_pos[cam]),
            quat_wxyz=tuple(float(v) for v in model.cam_quat[cam]),
            axes="usd",
            hfov_deg=hfov,
        )
    return out


def default_camera_mounts(
    desc: RobotDescription,
    manifest_dir: Path,
    mountable: set[str],
    calibrated: set[str] | None = None,
) -> dict[str, IsaacCameraMount]:
    """Each manifest camera's Isaac mount, from the manifest (unit calibration applied).

    In order: a sensor that ``shares_mount_with`` another takes that sensor's mount;
    one with ``parent_frame`` + ``static_transform_xyz_rpy`` rides ``parent_frame`` at
    that transform (its ``frame_id`` is a REP-103 body frame, x forward / z up =
    ``axes: world``, or an ``*_optical_frame``, z forward = ``axes: ros``); else the
    robot's MJCF camera of that name (``_mjcf_camera_mounts``, which also takes its
    field of view unless the sensor is in ``calibrated``), else its ``sim_placement``
    (the camera the MuJoCo twin splices onto that body; the Metal's wrist cameras).
    ``mountable`` is what the
    sidecar can mount on (URDF links and the ``base_frame``). Otherwise the field of
    view is left to the sensor's intrinsics. A camera none of these places gets the scene's
    generic viewpoint (announced by ``_write_robot_spec``).

    Example:
        >>> from openral_core import RobotDescription
        >>> desc = RobotDescription.from_yaml("robots/openarm/robot.yaml")
        >>> m = default_camera_mounts(
        ...     desc.model_copy(update={"assets": desc.assets.model_copy(update={"mjcf": None})}),
        ...     Path("robots/openarm"),
        ...     {"openarm_base"},
        ... )
        >>> (m["top"] == m["head_zed"], m["head_zed"].link, m["head_zed"].xyz)
        (True, 'openarm_base', (0.06597, -0.004548, 0.094539))
    """
    out = _mjcf_camera_mounts(desc, manifest_dir, mountable, calibrated or set())
    from openral_core.geometry import look_at_quat_wxyz

    for s in desc.sensors:
        tf = s.static_transform_xyz_rpy
        if s.parent_frame is None or tf is None or s.parent_frame not in mountable:
            continue
        out[s.name] = IsaacCameraMount(
            link=s.parent_frame,
            xyz=(float(tf[0]), float(tf[1]), float(tf[2])),
            quat_wxyz=_quat_wxyz_from_rpy(tf[3], tf[4], tf[5]),
            axes="ros" if s.frame_id.endswith("_optical_frame") else "world",
        )
    # Last resort, after every mount the manifest states outright.
    for s in desc.sensors:
        sp = s.sim_placement
        if sp is None or s.name in out or s.shares_mount_with or sp.parent_body not in mountable:
            continue
        # The MuJoCo twin's splice of this camera (openral_hal._camera_rig): -z looks at
        # target, +y toward `up` = `axes: usd`, in the parent body's frame.
        out[s.name] = IsaacCameraMount(
            link=sp.parent_body,
            xyz=sp.pos,
            quat_wxyz=look_at_quat_wxyz(sp.pos, sp.target, up=sp.up),
            axes="usd",
        )
    for s in desc.sensors:
        if s.shares_mount_with in out:
            out[s.name] = out[s.shares_mount_with]
    return out


def _curve_gripper_specs(
    spec: dict[str, Any], gripper_joint_curve: dict[str, list[tuple[float, float]]]
) -> None:
    """Attach each named gripper's calibration curve to its spec (``gripper_joint_curve``).

    The sidecar then maps commands manifest -> URDF and joint states URDF -> manifest
    through the curve instead of the linear closed/open ends.

    Raises:
        ROSConfigError: A name that is not one of the robot's grippers.

    Example:
        >>> spec = {"grippers": [{"name": "left_gripper", "closed": 0.0, "open": 0.785}]}
        >>> _curve_gripper_specs(spec, {"left_gripper": [(0.0, 0.0), (0.785, 0.785)]})
        >>> spec["grippers"][0]["curve"]
        [[0.0, 0.0], [0.785, 0.785]]
    """
    by_name = {g["name"]: g for g in spec.get("grippers", [])}
    unknown = sorted(set(gripper_joint_curve) - set(by_name))
    if unknown:
        raise ROSConfigError(
            f"gripper_joint_curve names no gripper joint: {unknown} (grippers: {sorted(by_name)})"
        )
    for name, points in gripper_joint_curve.items():
        by_name[name]["curve"] = [[float(m), float(u)] for m, u in sorted(points)]


def _camera_image_post_spec(
    desc: RobotDescription, camera_image_post: dict[str, IsaacCameraImagePost]
) -> dict[str, Any]:
    """Serialise ``camera_image_post`` for the sidecar, refusing names that are not RGB sensors."""
    rgb_sensors = {s.name for s in desc.sensors if s.modality == "rgb"}
    unknown = sorted(set(camera_image_post) - rgb_sensors)
    if unknown:
        raise ROSConfigError(f"camera_image_post must name RGB sensors; invalid: {unknown}")
    return {k: v.model_dump(mode="json") for k, v in camera_image_post.items()}


def _camera_render_scale(
    desc: RobotDescription, camera_render_height: dict[str, int]
) -> dict[str, float]:
    """``camera_render_height`` as per-camera scale factors on the manifest raster.

    Refuses names that are not RGB or depth sensors with intrinsics (nothing to scale).
    """
    cams = {
        s.name: s
        for s in desc.sensors
        if s.modality in ("rgb", "depth") and s.intrinsics is not None
    }
    unknown = sorted(set(camera_render_height) - set(cams))
    if unknown:
        raise ROSConfigError(
            "camera_render_height must name RGB or depth sensors with intrinsics; "
            f"invalid: {unknown}"
        )
    return {
        name: h / cams[name].intrinsics.height  # type: ignore[union-attr] # reason: filtered above
        for name, h in camera_render_height.items()
    }


def _render_desc(
    desc: RobotDescription, camera_render_height: dict[str, int], depth_cameras: bool
) -> tuple[RobotDescription, dict[str, float]]:
    """The description the sidecar renders: scaled RGB rasters, depth sensors kept or dropped."""
    scale = _camera_render_scale(desc, camera_render_height)
    sensors = []
    for sensor in desc.sensors:
        if sensor.modality == "depth" and not depth_cameras:
            continue
        k = sensor.intrinsics
        f = scale.get(sensor.name)
        if f is not None and k is not None:
            _log.info(
                "isaac.camera_render_override",
                camera=sensor.name,
                modality=sensor.modality,
                manifest=f"{k.width}x{k.height}",
                render=f"{round(k.width * f)}x{round(k.height * f)}",
            )
        sensors.append(
            sensor.model_copy(
                update={
                    "intrinsics": scale_intrinsics_to(k, round(k.width * f), round(k.height * f))
                }
            )
            if f is not None and k is not None
            else sensor
        )
    return desc.model_copy(update={"sensors": sensors}), scale


def _placement_success_spec(
    placement_success: IsaacPlacementSuccess | None, instruction: str
) -> dict[str, Any] | None:
    """The sidecar's grading spec for this scene's prompt, regions resolved to boxes.

    Raises ``ROSConfigError`` when ``placement_success`` has no entry for the scene's
    ``task.instruction`` -- a scene that would never grade its own prompt is a config error.

    Example:
        >>> box = IsaacPlacementRegion(min_xyz=(0, 0, 0), max_xyz=(1, 1, 1))
        >>> ps = IsaacPlacementSuccess(
        ...     regions={"a": box}, tasks={"put it in a": [IsaacPlacement(object="o", target="a")]}
        ... )
        >>> _placement_success_spec(ps, "put it in a")["placements"][0]["target"]
        {'min': [0.0, 0.0, 0.0], 'max': [1.0, 1.0, 1.0]}
        >>> [g["name"] for g in _placement_success_spec(ps, "put it in a")["grades"]]
        ['complete', 'partial', 'semi']
        >>> _placement_success_spec(None, "anything") is None
        True
    """
    if placement_success is None:
        return None
    placements = placement_success.tasks.get(instruction)
    if placements is None:
        raise ROSConfigError(
            f"placement_success has no entry for the scene's instruction {instruction!r}; "
            f"it grades: {sorted(placement_success.tasks)}"
        )
    return _resolve_placement_rubric(placement_success, placements)


def _placement_success_robot_spec(
    placement_success: IsaacPlacementSuccess | None, task: TaskSpec
) -> dict[str, Any]:
    """The robot spec's grading fields: the active rubric and, under deploy sim, every rubric.

    ``openral sim run`` resolves the scene's own ``task.instruction`` at build
    (``_placement_success_spec``, a ``ROSConfigError`` when it has no entry). ``openral
    deploy sim`` builds a task-less ``<scene>/_hal_deploy_noop`` env (empty instruction):
    no rubric is active at boot, ``placement_success_by_prompt`` carries one per prompt,
    and the sidecar's ``set_task`` activates the dispatched goal's prompt.

    Example:
        >>> box = IsaacPlacementRegion(min_xyz=(0, 0, 0), max_xyz=(1, 1, 1))
        >>> ps = IsaacPlacementSuccess(
        ...     regions={"a": box}, tasks={"put it in a": [IsaacPlacement(object="o", target="a")]}
        ... )
        >>> deploy = TaskSpec(id="isaac_sim/_hal_deploy_noop", scene_id="isaac_sim")
        >>> spec = _placement_success_robot_spec(ps, deploy)
        >>> spec["placement_success"], sorted(spec["placement_success_by_prompt"])
        (None, ['put it in a'])
        >>> run = TaskSpec(id="isaac_sim/a", scene_id="isaac_sim", instruction="put it in a")
        >>> _placement_success_robot_spec(ps, run)["placement_success_by_prompt"] is None
        True
    """
    if placement_success is not None and task.id.endswith(_DEPLOY_NOOP_SUFFIX):
        return {
            "placement_success": None,
            "placement_success_by_prompt": {
                prompt: _resolve_placement_rubric(placement_success, placements)
                for prompt, placements in sorted(placement_success.tasks.items())
            },
        }
    return {
        "placement_success": _placement_success_spec(placement_success, task.instruction),
        "placement_success_by_prompt": None,
    }


def _resolve_placement_rubric(
    placement_success: IsaacPlacementSuccess, placements: list[IsaacPlacement]
) -> dict[str, Any]:
    """One prompt's placements with regions resolved to boxes, plus the shared rubric."""

    def box(name: str) -> dict[str, Any]:
        r = placement_success.regions[name]
        out: dict[str, Any] = {
            "min": [float(v) for v in r.min_xyz],
            "max": [float(v) for v in r.max_xyz],
        }
        if r.relative_to:
            out["relative_to"] = r.relative_to
        return out

    return {
        "placements": [
            {
                "object": p.object,
                "any_of": list(p.any_of),
                "target": box(p.target),
                "also_targets": [box(t) for t in p.also_targets],
                "adjacent": [box(a) for a in p.adjacent],
            }
            for p in placements
        ],
        "grades": [g.model_dump() for g in placement_success.grades],
        "upright_tol_deg": placement_success.upright_tol_deg,
        "settle_s": placement_success.settle_s,
        "rest_speed_m_s": placement_success.rest_speed_m_s,
        "rest_turn_deg_s": placement_success.rest_turn_deg_s,
        "require_released": placement_success.require_released,
        "some_placed": (
            placement_success.some_placed.model_dump()
            if placement_success.some_placed is not None
            else None
        ),
    }


def _with_sim_sensors(desc: RobotDescription, backend_options: dict[str, Any]) -> RobotDescription:
    """``desc`` plus the scene's simulated sensors (``backend_options.sim_sensors``).

    Validated and merged by ``openral_core.sim_scene_description``, exactly as the deploy
    graph sees them. The scene's ``control_freq_hz`` is not applied here:
    ``_build_robot_spec`` applies and logs it (``isaac_control_rate_overridden``).
    """
    sensors = sim_scene_description(desc, backend_options).sensors
    added = [s.name for s in sensors[len(desc.sensors) :]]
    if not added:
        return desc
    print(f"[isaac-sim] simulated sensors: {added}", flush=True)
    return desc.model_copy(update={"sensors": sensors})


def _write_robot_spec(  # noqa: PLR0915  # reason: one linear spec build, field by field
    env_cfg: SimEnvironment,
    camera_mounts: dict[str, IsaacCameraMount] | None = None,
    initial_joint_positions: dict[str, float] | None = None,
    camera_intrinsics: dict[str, IntrinsicsPinhole] | None = None,
    translucent_materials: bool = False,
    exposure_ev: float | None = None,
    image_blur_sigma_px: float = 0.0,
    robot_material_colors: dict[str, tuple[float, float, float]] | None = None,
    camera_image_post: dict[str, IsaacCameraImagePost] | None = None,
    camera_render_height: dict[str, int] | None = None,
    depth_cameras: bool = True,
    joint_drive_gains: dict[str, tuple[float, float]] | None = None,
    gripper_joint_curve: dict[str, list[tuple[float, float]]] | None = None,
    gripper_finger_coupling_rad: float | None = None,
    placement_success: dict[str, Any] | None = None,
    gripper_followers_track: str = "target",
    environment_spec: dict[str, Any] | None = None,
    control_freq_hz: float | None = None,
    gravity_compensation: dict[str, float] | None = None,
) -> tuple[str, RobotDescription]:
    """Build the robot spec for ``env_cfg.robot_id`` and write it to a temp JSON.

    ``environment_spec`` (``_environment_spec``) carries the environment-USD load
    options into the spec. Returns the temp file path passed to the sidecar via
    ``--robot-spec`` (the caller unlinks it after connecting) and the robot's
    description.
    """
    from openral_sim.registry import ROBOTS

    robot_id = env_cfg.robot_id or "franka_panda"
    try:
        # Plus the scene's simulated sensors, which the camera mounts below may name.
        desc = _with_sim_sensors(ROBOTS.get(robot_id)(), env_cfg.scene.backend_options)
    except KeyError as exc:
        raise ROSConfigError(
            f"unknown robot_id {robot_id!r} for the Isaac manifest scene; "
            "expected a robots/<id>/robot.yaml manifest."
        ) from exc
    # The robot unit this host simulates ($OPENRAL_ROBOT_UNIT, else the scene's
    # `robot_unit`): its calibrated mounts and intrinsics, as the launch's TF and kernel
    # see them. Passing no scene unit here ran `sim run` without them unless the env var
    # was set (Spark restock: 4 always-failing tasks, 0/4 -> 3/4 complete with the unit).
    from openral_core import apply_sensor_overlays, resolve_sensor_overlays

    from openral_sim.policies.robots import resolve_robot_manifest

    manifest = resolve_robot_manifest(robot_id)
    overlays = resolve_sensor_overlays(manifest, env_cfg.robot_unit, required=False)
    if overlays:
        desc = desc.model_copy(update={"sensors": apply_sensor_overlays(desc.sensors, overlays)})
        print(
            f"[isaac-sim] robot unit overlays: {', '.join(o.name for o in overlays)}",
            flush=True,
        )
    if camera_intrinsics:
        rgb_names = {s.name for s in desc.sensors if s.modality == "rgb"}
        unknown = sorted(set(camera_intrinsics) - rgb_names)
        if unknown:
            raise ROSConfigError(f"camera_intrinsics must name RGB sensors; invalid: {unknown}")
        for name, k in camera_intrinsics.items():
            if min(k.width, k.height, k.fx, k.fy) <= 0 or not all(
                math.isfinite(v) for v in (k.fx, k.fy, k.cx, k.cy, *k.distortion_coeffs)
            ):
                raise ROSConfigError(f"camera_intrinsics[{name!r}]: invalid raster or projection")
        desc = desc.model_copy(
            update={
                "sensors": [
                    s.model_copy(update={"intrinsics": camera_intrinsics[s.name]})
                    if s.name in camera_intrinsics
                    else s
                    for s in desc.sensors
                ]
            }
        )
    render_desc, render_scale = _render_desc(desc, camera_render_height or {}, depth_cameras)
    spec = _build_robot_spec(
        render_desc, robot_id, control_freq_hz=control_freq_hz, manifest_dir=manifest.parent
    )
    spec.update(
        camera_render_scale=render_scale,
        translucent_materials=translucent_materials,
        exposure_ev=exposure_ev,
        image_blur_sigma_px=image_blur_sigma_px,
        camera_image_post=_camera_image_post_spec(desc, camera_image_post or {}),
        # The graded placements (`_placement_success_robot_spec`): the active rubric
        # and, under deploy sim, one per prompt for the sidecar's `set_task`.
        **(placement_success or {"placement_success": None}),
        **(environment_spec or {}),
    )
    spec["robot_material_colors"] = {k: list(v) for k, v in (robot_material_colors or {}).items()}
    spec["joint_drive_gains"] = {k: list(v) for k, v in (joint_drive_gains or {}).items()}
    spec["gravity_compensation"] = dict(gravity_compensation or {})
    # The scene's curves replace the manifest's (`_gripper_spec`) for this twin, as
    # `sim_scene_description` does for the kernel, the self-filter and /tf (issue #533).
    _curve_gripper_specs(spec, gripper_joint_curve or {})
    spec["gripper_finger_coupling_rad"] = gripper_finger_coupling_rad
    spec["gripper_followers_track"] = gripper_followers_track
    cameras = {s.name for s in desc.sensors if s.modality in ("rgb", "depth")}
    # What the sidecar can mount on: a URDF link, or the base_frame (placed by its
    # manifest offset when it is none).
    urdf_links = set(re.findall(r'<link\s+name="([^"]+)"', Path(spec["urdf_path"]).read_text()))
    # A link attachment rides a real URDF link: refused here, before a minutes-long Kit boot.
    unknown = sorted({a["link"] for a in spec.get("link_attachments") or []} - urdf_links)
    if unknown:
        raise ROSConfigError(
            f"link_attachments name links {unknown} that {desc.name!r}'s URDF does not have"
        )
    urdf_links.add(desc.base_frame)
    camera_mounts = {
        **{
            k: v
            for k, v in default_camera_mounts(
                desc,
                manifest.parent,
                urdf_links,
                {o.name for o in overlays if o.intrinsics is not None}
                | {s.name for s in desc.sensors if s.intrinsics_calibrated}
                | set(camera_intrinsics or {}),
            ).items()
            if k in cameras
        },
        **(camera_mounts or {}),
    }
    # A robot-framed camera with no mount renders a generic base-relative viewpoint,
    # not its frame's view (on Spark an unmounted wrist_right came out all-black).
    # Say so (CLAUDE.md §1.4).
    unmounted = sorted(
        s.name
        for s in desc.sensors
        if s.name in cameras and s.frame_id != "world" and s.name not in (camera_mounts or {})
    )
    if unmounted:
        print(
            f"[isaac-sim] cameras {unmounted} have no mount (none in the manifest, its MJCF "
            "or backend_options.camera_mounts): each renders a generic base-relative "
            "viewpoint, not the view from its frame_id.",
            flush=True,
        )
    if camera_mounts:
        unknown = sorted(set(camera_mounts) - cameras)
        if unknown:
            raise ROSConfigError(
                f"backend_options.camera_mounts names {unknown}, which are not "
                f"{robot_id!r} camera sensors (have {sorted(cameras)})."
            )
        spec["camera_mounts"] = {k: m.model_dump() for k, m in camera_mounts.items()}
    if initial_joint_positions:
        limits = {
            j.name: j.position_limits or (-math.inf, math.inf)
            for j in desc.joints
            if j.name not in set(desc.base_joints or [])
        }
        bad = sorted(
            f"{name}={value}"
            for name, value in initial_joint_positions.items()
            if name not in limits or not (limits[name][0] <= value <= limits[name][1])
        )
        if bad:
            raise ROSConfigError(
                f"backend_options.initial_joint_positions {bad}: each must name a non-base "
                f"{robot_id!r} joint and lie within its position_limits."
            )
        spec["initial_joint_positions"] = dict(initial_joint_positions)
    fd, path = tempfile.mkstemp(prefix=f"isaac_robot_spec_{robot_id}_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(spec, fh)
    return path, desc


def _environment_spec(opts: IsaacSimOptions) -> dict[str, Any]:
    """The robot spec's environment-USD load fields (``stage_objects`` and the fixes).

    Also the scene-wide asset fixes the sidecar applies at boot: ``link_box_colliders``
    and the raw ``rtx_settings``.

    Example:
        >>> sorted(_environment_spec(IsaacSimOptions()))  # doctest: +NORMALIZE_WHITESPACE
        ['collision_approximation', 'dome_light', 'joint_effort_limits', 'link_attachments',
         'link_box_colliders', 'physx_scene', 'rtx_settings', 'stage_objects',
         'strip_xform_colliders']
    """
    spec = opts.model_dump(
        mode="json",
        include={
            "stage_objects",
            "link_attachments",
            "strip_xform_colliders",
            "dome_light",
            "joint_effort_limits",
            "physx_scene",
            "collision_approximation",
            "link_box_colliders",
            "rtx_settings",
        },
    )
    for attachment in spec["link_attachments"]:
        attachment.pop("robot", None)  # which robot carries it is decided here, not by the sidecar
        attachment.pop("contents_above_m", None)
        # The carrier's kernel/self-filter geometry: openral_core.sim_scene_description's.
        # The sidecar gets only its box centre, to check the prim is authored there (#834).
        aabb = collision_boxes_aabb(attachment.pop("collision", None))
        if aabb is not None:
            attachment["collision_center"] = [(a + b) / 2 for a, b in zip(*aabb, strict=True)]
    return spec


# ponytail: a flat ratio cap; LeIsaac's kitchen zip expands 1.5x, a zip bomb 1000x+.
# Add a byte budget if a legitimate archive ever needs more than 100x.
_ARCHIVE_MAX_EXPANSION = 100
# Absolute ceiling on the expanded bytes: a large pinned zip under the ratio cap
# (1 GiB declaring 90 GiB) must not fill the simulator host's disk either.
_ARCHIVE_MAX_EXPANDED_BYTES = 32 << 30


def _openral_cache_dir() -> Path:
    """The per-user openral cache (``$OPENRAL_CACHE_DIR``, else ``~/.cache/openral``)."""
    return Path(os.environ.get("OPENRAL_CACHE_DIR") or Path.home() / ".cache" / "openral")


def _environment_cache_root() -> Path:
    """Where pinned environment archives are extracted (``$OPENRAL_CACHE_DIR`` honoured)."""
    return _openral_cache_dir() / "isaac-environments"


def fetch_environment_archive(archive: IsaacEnvironmentArchive) -> str:
    """The local environment USD of a pinned archive, downloading it on first use.

    Extracted under ``<cache>/isaac-environments/<sha256[:16]>/``; a completed
    extraction is marked and reused. The download is announced (CLAUDE.md §1.4) and
    its sha256 checked before anything is extracted. Download and extraction go to
    private siblings of that directory, which is swapped in only once the USD is
    found and the marker written, under a lock file (``<sha256[:16]>.lock``), so a
    crash leaves no partial tree behind the marker and a concurrent fetch never
    removes another's tree or extraction in progress.

    Raises:
        ROSConfigError: the download fails, its digest differs, or the archive has no
            ``archive.usd``.
    """
    import fcntl
    import shutil
    import urllib.request
    import zipfile

    root = _environment_cache_root() / archive.sha256[:16]

    def done(d: Path) -> bool:
        m = d / ".extracted"
        return (
            m.is_file() and m.read_text().strip() == archive.sha256 and (d / archive.usd).is_file()
        )

    if done(root):
        return str(root / archive.usd)
    print(f"[isaac-sim] fetching pinned environment archive {archive.url} -> {root}", flush=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{root.name}.", suffix=".tmp", dir=root.parent))
    part = staging.with_name(staging.name + ".zip.part")
    try:
        digest = hashlib.sha256()
        try:
            with urllib.request.urlopen(archive.url, timeout=60) as resp, part.open("wb") as fh:
                while chunk := resp.read(1 << 20):
                    digest.update(chunk)
                    fh.write(chunk)
        except OSError as exc:
            raise ROSConfigError(
                f"environment_archive {archive.url}: download failed: {exc}"
            ) from exc
        if digest.hexdigest() != archive.sha256:
            raise ROSConfigError(
                f"environment_archive {archive.url}: sha256 {digest.hexdigest()} differs from "
                f"the pinned {archive.sha256}."
            )
        with zipfile.ZipFile(part) as zf:
            # zipfile writes no more than each member's declared size, so the sum
            # bounds the extraction; refuse a zip bomb before writing anything.
            expanded = sum(info.file_size for info in zf.infolist())
            if expanded > _ARCHIVE_MAX_EXPANSION * part.stat().st_size:
                raise ROSConfigError(
                    f"environment_archive {archive.url} expands to {expanded} bytes, over "
                    f"{_ARCHIVE_MAX_EXPANSION}x its download; refusing a likely zip bomb."
                )
            if expanded > _ARCHIVE_MAX_EXPANDED_BYTES:
                raise ROSConfigError(
                    f"environment_archive {archive.url} expands to {expanded} bytes, over the "
                    f"{_ARCHIVE_MAX_EXPANDED_BYTES}-byte extraction ceiling."
                )
            zf.extractall(staging)  # zipfile drops absolute and ".." member paths
        if not (staging / archive.usd).is_file():
            raise ROSConfigError(
                f"environment_archive {archive.url} has no {archive.usd!r} "
                f"(top level: {sorted(p.name for p in staging.iterdir())})."
            )
        (staging / ".extracted").write_text(archive.sha256)
        # The swap is serialised on a lock file; extractions stay in private dirs.
        with (root.parent / f"{root.name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not done(root):  # else a concurrent fetch won; ours is discarded below
                if root.exists():  # a crashed pre-staging run's partial tree
                    old = Path(
                        tempfile.mkdtemp(prefix=f"{root.name}.", suffix=".old", dir=root.parent)
                    )
                    os.replace(root, old / "tree")
                    shutil.rmtree(old, ignore_errors=True)
                os.replace(staging, root)
    finally:
        part.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    return str(root / archive.usd)


def provision_isaac_sim() -> None:
    """Build the Isaac sidecar venv — the slow half of a first run.

    ``_sidecar_python`` auto-provisions a multi-GB, RTX-only, license-gated
    install from NVIDIA's index when ``OPENRAL_ISAAC_AUTO_PROVISION=1``, and
    otherwise raises with the manual recipe. Either way that belongs in front
    of ``ros2 launch`` rather than inside the HAL's ``on_configure``, which
    ``tools/lifecycle_autostart.py`` bounds at 300 s: the download cannot
    finish inside the deadline, and the refusal error is far more legible on
    a terminal than as a lifecycle timeout.

    Idempotent — an existing venv short-circuits on its sentinel, so a warm
    host pays one ``is_file()``. ``_build_isaac_sim_scene`` resolves the
    same interpreter again on the build path.

    Raises:
        ROSConfigError: When the venv is absent and auto-provisioning is off,
            or when the NVIDIA-index install fails.
    """
    from openral_sim._deps import ensure_backend_deps

    ensure_backend_deps("isaac_client")
    py = _sidecar_python()
    if _is_binary_install(py):
        _binary_site_dir(py)


def _placement(
    env_cfg: SimEnvironment, opts: IsaacSimOptions
) -> tuple[str, str | None, tuple[float, float, float, float], str, str]:
    """``(layout, environment_usd, spawn, objects_json, world_key)`` for a scene.

    The environment is ``scene.assets_uri`` or, exclusively, the USD inside
    ``backend_options.environment_archive`` (fetched into the cache on first use).
    """
    if opts.environment_archive is not None:
        if env_cfg.scene.assets_uri:
            raise ROSConfigError(
                "scene.assets_uri and backend_options.environment_archive both name the "
                "environment USD; give one."
            )
        environment_usd: str | None = fetch_environment_archive(opts.environment_archive)
    else:
        environment_usd = _resolve_environment_usd(env_cfg.scene.assets_uri)
    spawn = _spawn_pose(env_cfg.base_pose)
    objects_json = _objects_json(opts.objects) if opts.objects else ""
    layout = opts.layout
    mounts = _camera_mounts_json(opts.camera_mounts)
    initial = (
        json.dumps(dict(sorted(opts.initial_joint_positions.items())))
        if opts.initial_joint_positions
        else ""
    )
    image_settings = opts.model_dump(
        mode="json",
        include={
            "camera_intrinsics",
            "translucent_materials",
            "rtx_settings",
            "exposure_ev",
            "image_blur_sigma_px",
            "camera_image_post",
            "robot_material_colors",
            "camera_render_height",
            "depth_cameras",
            "joint_drive_gains",
            "joint_effort_limits",
            "gravity_compensation",
            "physx_scene",
            "collision_approximation",
            "link_box_colliders",
            "gripper_joint_curve",
            "gripper_finger_coupling_rad",
            "gripper_followers_track",
            "placement_success",
            "stage_objects",
            "link_attachments",
            "strip_xform_colliders",
            "dome_light",
        },
        exclude_defaults=True,
    )
    image_key = json.dumps(image_settings, sort_keys=True) if image_settings else ""
    world = _world_key(
        environment_usd, env_cfg.base_pose, objects_json + mounts + initial + image_key
    )
    return layout, environment_usd, spawn, objects_json, world


@SCENES.register(
    _ISAAC_SCENE_ID,
    fixed_robot=None,
    provision=provision_isaac_sim,
    sim_clock=True,
    base_pose=True,
    # obs["state"] is the manifest joint vector (arm rad, normalized grippers) and the
    # action the absolute manifest targets: `sim run` applies the deploy codec itself.
    robot_unit_io=True,
    options_model=IsaacSimOptions,
)
def _build_isaac_sim_scene(env_cfg: SimEnvironment) -> _IsaacSimSidecar:  # noqa: PLR0915  # reason: one linear sidecar launch, one robot or a shared one
    """Build an Isaac Lab scene behind the out-of-process sidecar.

    Lazy-imports pyzmq/msgpack (the openral-side wire) via the ``isaac_client``
    install plan, resolves the sidecar interpreter + script, and connects (auto-
    spawning the Isaac Lab process on first use).
    """
    from openral_sim._deps import ensure_backend_deps

    ensure_backend_deps("isaac_client")
    try:
        import msgpack  # type: ignore[import-not-found,import-untyped,unused-ignore]  # noqa: F401  reason: opt-in isaacsim group
        import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # noqa: F401  reason: opt-in isaacsim group
    except ImportError as exc:  # pragma: no cover — runtime-error path
        raise ROSConfigError(
            "isaac_sim backend needs pyzmq + msgpack on the openral venv: "
            "uv sync --all-packages --group isaacsim --inexact"
        ) from exc

    opts = SCENES.validate_options(env_cfg.scene.id, env_cfg.scene.backend_options)
    if not isinstance(opts, IsaacSimOptions):  # pragma: no cover — registry invariant
        raise ROSConfigError("isaac_sim backend options did not validate to IsaacSimOptions")
    host = opts.host
    timeout_ms = opts.timeout_ms
    boot_timeout_s = opts.boot_timeout_s
    layout, environment_usd, spawn, objects_json, world = _placement(env_cfg, opts)
    spawn_args = [f"{v:.9f}" for v in spawn]
    # Default to a per-scene port (no cross-scene sidecar reuse); an explicit
    # ``port`` in backend_options still wins.
    robot_id = env_cfg.robot_id or "franka_panda"
    port = opts.port or _scene_default_port(env_cfg.task.id, robot_id, layout, world)
    headless = opts.headless
    auto_spawn = os.environ.get(_AUTO_SPAWN_ENV, "1") != "0"
    shared_dir = os.environ.get(SHARED_SIDECAR_DIR_ENV)
    shared_robot, port, opts = _shared_sidecar_setup(opts) if shared_dir else ("", port, opts)

    sidecar_python = _sidecar_python()
    launch_argv = [
        str(sidecar_python),
        str(_locate_sidecar_script()),
        "--task",
        env_cfg.task.id,
        "--robot",
        env_cfg.robot_id or "franka_panda",
        "--instruction",
        env_cfg.task.instruction,
        "--layout",
        layout,
        "--obs-height",
        str(env_cfg.scene.observation_height),
        "--obs-width",
        str(env_cfg.scene.observation_width),
        "--max-steps",
        # A DeployScene (openral deploy sim) has no task, so build_sim_env_from_yaml
        # synthesises a noop task whose max_steps is None — fall back to a large
        # cap so the continuously-driven deploy env never truncates mid-run.
        str(env_cfg.task.max_steps if env_cfg.task.max_steps is not None else _DEFAULT_MAX_STEPS),
        "--success-key",
        env_cfg.task.success_key or DEFAULT_SUCCESS_KEY,
        "--host",
        host,
        "--port",
        str(port),
    ]
    # Boot probe: the sidecar verifies these floors before Kit starts, so a venv
    # provisioned before a pin correction (or by hand from the recipe in
    # _sidecar_python's error) reports the actual versions in a second instead of
    # loading a CUDA library too old for Isaac's own prebundled one and hanging
    # for the whole boot_timeout_s (issue #89).
    # The floors guard the pip venv's own nvidia-* wheels; a binary install
    # bundles its CUDA runtime instead and gets its wire deps via --site-dir.
    if _is_binary_install(sidecar_python):
        launch_argv += ["--site-dir", str(_binary_site_dir(sidecar_python))]
    else:
        for dist, floor in _ISAAC_CUDA_FLOORS.items():
            launch_argv += ["--require-min", f"{dist}>={floor}"]
    if headless:
        launch_argv.append("--headless")

    # The scene imports the manifest robot's URDF. Marshal the RobotDescription
    # to a temp JSON the sidecar reads (it cannot import openral_core) and pass
    # it via --robot-spec.
    robot_spec_path, desc = _write_robot_spec(
        env_cfg,
        opts.camera_mounts,
        opts.initial_joint_positions,
        opts.camera_intrinsics,
        opts.translucent_materials,
        opts.exposure_ev,
        opts.image_blur_sigma_px,
        opts.robot_material_colors,
        opts.camera_image_post,
        opts.camera_render_height,
        opts.depth_cameras,
        opts.joint_drive_gains,
        opts.gripper_joint_curve,
        opts.gripper_finger_coupling_rad,
        placement_success=_placement_success_robot_spec(opts.placement_success, env_cfg.task),
        gripper_followers_track=opts.gripper_followers_track,
        environment_spec=_environment_spec(opts),
        control_freq_hz=opts.control_freq_hz,
        gravity_compensation=opts.gravity_compensation,
    )
    robot_spec_bytes = Path(robot_spec_path).read_bytes()
    robot_spec_hash = hashlib.sha256(robot_spec_bytes).hexdigest()
    if environment_usd is not None:
        launch_argv += ["--environment-usd", environment_usd]
    if shared_dir:
        # One robot of a shared sidecar: leave this robot's entry for `openral deploy fleet`
        # (OpenRAL Pro), which starts the one sidecar once every robot has, and connect to it below.
        return _join_shared_sidecar(
            env_cfg,
            opts,
            launch_argv,
            Path(shared_dir),
            shared_robot,
            robot_spec_bytes,
            spawn=[float(v) for v in spawn_args],
            environment_usd=environment_usd,
            objects_json=objects_json,
            desc=desc,
            robot_spec_path=robot_spec_path,
            host=host,
            port=port,
            timeout_ms=timeout_ms,
        )
    if env_cfg.base_pose is not None:
        # Fixed-point, never repr(): argparse reads "-1e-05" as an option flag
        # (Python <= 3.13), so a tiny negative coordinate or yaw broke the boot.
        launch_argv += ["--spawn-pose", *spawn_args]
    if objects_json:
        launch_argv += ["--objects-json", objects_json]
    launch_id = _launch_id(launch_argv, robot_spec_hash)
    launch_argv += ["--robot-spec", robot_spec_path, "--launch-id", launch_id]

    client = SidecarClient(
        name="isaac",
        host=host,
        port=port,
        timeout_ms=timeout_ms,
        boot_timeout_s=boot_timeout_s,
        launch_argv=launch_argv,
        auto_spawn=auto_spawn,
        # Reject (loudly) an already-running sidecar on this port that serves a
        # different scene, instead of silently adopting its wrong layout.
        keep_alive=opts.keep_alive,
        # A kept-alive sidecar outlives this run: it must not hold our stdout open.
        log_path=(
            Path.home() / ".cache" / "openral" / "isaac-sidecar" / f"sidecar-{port}.log"
            if opts.keep_alive
            else None
        ),
        expected_identity={
            "task": env_cfg.task.id,
            "layout": layout,
            "environment": environment_usd or "",
            # What the sidecar parses back from --spawn-pose, exactly.
            "spawn": [float(v) for v in spawn_args],
            "robot": robot_id,
            "objects": objects_json,
            "robot_spec_hash": robot_spec_hash,
            "launch_id": launch_id,
        },
    )
    try:
        # Parsed before connecting, inside the finally: a malformed spec raises with no
        # sidecar started, and the finally still unlinks the temp spec.
        rendered_intrinsics = _rendered_rgb_intrinsics(json.loads(robot_spec_bytes))
        client.connect()
        if client.call("ping").get("robot_spec_hash") != robot_spec_hash:
            client.close()
            raise ROSConfigError(
                "Isaac sidecar cannot confirm the resolved robot/camera/render spec; "
                "restart it with the matching sidecar code before using this scene."
            )
    finally:
        # The sidecar reads the spec once at boot (before it answers ping), so by
        # the time connect() returns or fails the temp file is consumed — unlink
        # it here rather than leaking it past process exit.
        with contextlib.suppress(OSError):
            os.unlink(robot_spec_path)
    return _IsaacSimSidecar(
        scene=env_cfg.scene,
        task=env_cfg.task,
        _client=client,
        layout=IsaacActionLayout.from_description(desc),
        keep_alive=opts.keep_alive,
        rendered_intrinsics=rendered_intrinsics,
    )


def _shared_sidecar_setup(opts: IsaacSimOptions) -> tuple[str, int, IsaacSimOptions]:
    """A shared run's robot, the shared sidecar's port, and ``opts`` with only its own totes."""
    from openral_core.scene_paths import SCENE_ROBOT_ENV

    robot = os.environ.get(SCENE_ROBOT_ENV, "")
    if not robot or not os.environ.get(SHARED_SIDECAR_PORT_ENV):
        raise ROSConfigError(
            f"${SHARED_SIDECAR_DIR_ENV} needs ${SCENE_ROBOT_ENV} and "
            f"${SHARED_SIDECAR_PORT_ENV}; `openral deploy fleet` (OpenRAL Pro) sets all three."
        )
    # Each robot carries only its own tote: one prim on two robots' links would be posed by both.
    unassigned = [a.prim for a in opts.link_attachments if a.robot is None]
    if unassigned:
        raise ROSConfigError(
            f"link_attachments {unassigned} name no robot: in a scene with several robots, "
            "each attachment names the robot that carries it (`robot:`)."
        )
    mine = [a for a in opts.link_attachments if a.robot == robot]
    return (
        robot,
        int(os.environ[SHARED_SIDECAR_PORT_ENV]),
        opts.model_copy(update={"link_attachments": mine}),
    )


def shared_launch_id(shared_dir: Path) -> str:
    """The launch id of the shared sidecar of the run whose directory is ``shared_dir``.

    ``openral deploy fleet`` (OpenRAL Pro) starts the sidecar with it, and each robot graph
    requires it in ``ping``: the run directory is unique per run, so a sidecar of another run
    on the port is refused even when it serves the same robots.

    Example:
        >>> shared_launch_id(Path("/tmp/openral-robots-aisle-x1y2"))
        'shared-openral-robots-aisle-x1y2'
    """
    return f"shared-{shared_dir.name}"


#: How long a robot graph waits for `openral deploy fleet` (OpenRAL Pro) to start the shared
#: sidecar: every robot's graph must reach this point, then Kit boots.
_SHARED_BOOT_TIMEOUT_S = 900.0


def _join_shared_sidecar(
    env_cfg: SimEnvironment,
    opts: IsaacSimOptions,
    launch_argv: list[str],
    shared_dir: Path,
    robot: str,
    robot_spec_bytes: bytes,
    *,
    spawn: list[float],
    environment_usd: str | None,
    objects_json: str,
    desc: RobotDescription,
    robot_spec_path: str,
    host: str,
    port: int,
    timeout_ms: int,
) -> _IsaacSimSidecar:
    """Leave ``robot``'s sidecar entry in ``shared_dir`` and connect to the shared sidecar.

    The entry (``<robot>.json``: the launch arguments, spawn, environment and objects;
    ``<robot>.spec.json``: its robot spec) is what ``openral deploy fleet`` (OpenRAL Pro)
    builds the one ``--robots`` sidecar from. Written atomically: the
    parent starts the sidecar as soon as every robot's entry is there. The client then
    waits for that sidecar and checks it serves this robot with this robot's spec.
    """
    spec_path = shared_dir / f"{robot}.spec.json"
    spec_path.write_bytes(robot_spec_bytes)
    with contextlib.suppress(OSError):
        os.unlink(robot_spec_path)
    entry = {
        "name": robot,
        "robot_spec": str(spec_path),
        "spawn_pose": spawn,
        "launch_argv": launch_argv,
        "environment_usd": environment_usd,
        "objects_json": objects_json,
    }
    tmp = shared_dir / f".{robot}.json.tmp"
    tmp.write_text(json.dumps(entry), encoding="utf-8")
    tmp.replace(shared_dir / f"{robot}.json")
    client = SidecarClient(
        name="isaac",
        host=host,
        port=port,
        timeout_ms=timeout_ms,
        boot_timeout_s=opts.boot_timeout_s,
        launch_argv=launch_argv,
        auto_spawn=False,
        robot=robot,
    )
    deadline = time.monotonic() + _SHARED_BOOT_TIMEOUT_S
    while True:
        try:
            client.connect()
            break
        except ROSConfigError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2.0)
    spec_hash = hashlib.sha256(robot_spec_bytes).hexdigest()
    ping = client.call("ping")
    if ping.get("launch_id") != shared_launch_id(shared_dir):
        client.close()
        raise ROSConfigError(
            f"the Isaac sidecar on port {port} is not this run's shared sidecar (launch id "
            f"{ping.get('launch_id')!r}, expected {shared_launch_id(shared_dir)!r})."
        )
    served = {r.get("name"): r for r in ping.get("robots") or []}
    if served.get(robot, {}).get("robot_spec_hash") != spec_hash:
        client.close()
        raise ROSConfigError(
            f"the shared Isaac sidecar on port {port} does not serve robot {robot!r} with "
            f"this robot's spec (it serves {sorted(served)}): another scene's sidecar?"
        )
    return _IsaacSimSidecar(
        scene=env_cfg.scene,
        task=env_cfg.task,
        _client=client,
        layout=IsaacActionLayout.from_description(desc),
        keep_alive=False,
        rendered_intrinsics=_rendered_rgb_intrinsics(json.loads(robot_spec_bytes)),
    )


def _rendered_rgb_intrinsics(spec: dict[str, Any]) -> dict[str, IntrinsicsPinhole]:
    """Each RGB camera's K as the sidecar renders it, from the robot spec it boots with.

    ``isaac_manifest_scene._configure_rgb_projection`` applies the spec sensor's
    intrinsics (manifest, unit overlay, ``camera_intrinsics`` override and
    ``camera_render_height`` scaling already folded in) scaled per axis to the render
    raster. A camera whose mount sets ``hfov_deg`` renders an ideal pinhole from that field
    of view instead, so it is left out (no K is claimed for it).

    Example:
        >>> k = {"width": 448, "height": 224, "fx": 312.4, "fy": 310.7, "cx": 195.2, "cy": 112.4}
        >>> spec = {
        ...     "sensors": [
        ...         {"name": "top", "modality": "rgb", "intrinsics": k},
        ...         {"name": "side", "modality": "rgb", "intrinsics": k},
        ...         {"name": "head_zed", "modality": "depth", "intrinsics": k},
        ...     ],
        ...     "camera_mounts": {"side": {"hfov_deg": 70.0}},
        ... }
        >>> {n: (v.height, v.fx) for n, v in _rendered_rgb_intrinsics(spec).items()}
        {'top': (224, 312.4)}
    """
    hfov = {n for n, m in (spec.get("camera_mounts") or {}).items() if (m or {}).get("hfov_deg")}
    return {
        s["name"]: IntrinsicsPinhole(**s["intrinsics"])
        for s in spec.get("sensors", [])
        if s.get("modality") == "rgb" and s.get("intrinsics") and s["name"] not in hfov
    }


#: Sidecar source files whose content is part of ``_launch_id`` (beside the script).
_SIDECAR_SOURCES = ("isaac_sidecar.py", "_isaac_scene_base.py", "isaac_manifest_scene.py")


def _launch_id(launch_argv: list[str], robot_spec_hash: str) -> str:
    """Identity of a sidecar launch: its arguments and the sidecar code it runs.

    A kept-alive sidecar (``keep_alive``) is adopted only by a run whose launch would
    be identical (instruction, observation size, step budget, interpreter, script
    path, the robot spec by content, not its temp path) and whose checkout carries
    the same sidecar sources, so a run never steps a scene built from other code.

    Example:
        >>> a = _launch_id(["/py", "/nonexistent/isaac_sidecar.py", "--task", "t"], "h")
        >>> a == _launch_id(["/py", "/nonexistent/isaac_sidecar.py", "--task", "t"], "h")
        True
        >>> a == _launch_id(["/py", "/nonexistent/isaac_sidecar.py", "--task", "u"], "h")
        False
    """
    digest = hashlib.sha256()
    digest.update(json.dumps([launch_argv, robot_spec_hash]).encode("utf-8"))
    tools = Path(launch_argv[1]).parent
    for name in _SIDECAR_SOURCES:
        with contextlib.suppress(OSError):
            digest.update(name.encode("utf-8") + (tools / name).read_bytes())
    return digest.hexdigest()

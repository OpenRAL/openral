"""Built-in sim backends for eval — registered at import time.

Mirrors ``openral_sim.policies`` but for the scene half of the
``(robot × scene × task × VLA)`` quad. To add a new sim backend, drop a
module here and register a factory in ``openral_sim.SCENES``.

Factories lazily import heavy backends (robosuite, libero, metaworld, mujoco,
…) so installing ``openral-sim`` never pulls those transitively.

Two scene categories
---------------------
A scene is one of two kinds, set by the ``fixed_robot=`` argument to
``@SCENES.register`` (one id or a ``frozenset`` of ids) — the runtime source
of truth. ``SCENES.resolve_robot(id, requested)`` is the ONE binding rule
``sim run`` / ``benchmark`` / ``deploy sim`` / the sim HAL all apply:

A family registers ONCE under its id prefix (``robocasa``, ``robocasa/gr1``);
every ``<prefix>/<task>`` scene id resolves to it, so a new task is YAML.

* **Multi-robot (free-axis)** — registered WITHOUT ``fixed_robot``. The robot
  is a flag: it comes from the YAML ``robot_id`` (or ``--robot``) and the scene
  composes around whatever compatible robot is named (the base MJCF resolved
  from that robot's manifest ``assets.mjcf``). **New robot-flexible scenes
  belong here.** Today: ``tabletop_push`` (the greenfield robot-agnostic native
  scene — composes its table/cube/goal world onto any position-controlled arm
  via MjSpec), ``isaac_sim`` (Isaac Lab env behind an out-of-process py3.11
  sidecar).
* **Fixed** — registered WITH ``fixed_robot`` (the robot(s) the backend can
  build). The robot is baked into the scene (its own MJCF / a benchmark world);
  a ``--robot`` / ``robot_id`` outside the set raises ``ROSConfigError``, and an
  omitted one takes the default. Today: ``libero`` (franka), ``metaworld``
  (sawyer), ``robocasa`` (panda_mobile | panda_mobile_vslam), ``robocasa/gr1``
  (gr1), ``maniskill3`` (franka_panda — every in-tree ``robot_uids`` agent),
  ``simpler_env`` (widowx — the only MS3-registered bridge robot),
  ``openarm_tabletop_pnp`` (openarm), ``metal_pick_place`` (makermods_metal —
  the calibrated MakerMods rig), ``metal_pen_holder`` (makermods_metal_station —
  the measured two-arm station), ``grocery_pick_lift`` (openamrobot_v2_upstream — upstream's
  grocery store composed around upstream's robot), ``aloha``, ``pusht``, ``so101_box`` (so101 — the
  box/tube task is coupled to the so_arm101 MJCF schema),
  ``rlbench`` (franka_panda — CoppeliaSim/PyRep tasks behind an out-of-process
  py3.10 sidecar), ``robotwin`` (aloha_agilex — the RoboTwin 2.0
  SAPIEN dual-arm benchmark behind a py3.12 sidecar), ``vlabench``
  (franka_panda — native in-process on lerobot's VLABenchEnv), ``behavior``
  (r1pro — the BEHAVIOR-1K 2026 OmniGibson evaluator behind an
  out-of-process sidecar in the official BEHAVIOR Python environment).

Declaring out-of-tree provisioning
----------------------------------
A backend whose first run does something genuinely slow before it can build —
clone a repo, pull a multi-GB asset bundle, construct a sidecar venv, or
refuse with an "install it yourself" recipe — MUST also pass ``provision=``
to ``@SCENES.register``. Without it, that work lands inside the HAL's
``on_configure`` (bounded at 300 s by ``tools/lifecycle_autostart.py``, 120 s
by the nav2 palette re-seed helper): on a fresh machine both time out, the
HAL never reaches ACTIVE, and the reasoner silently loses skills. With it,
``openral deploy sim`` runs the hook in front of ``ros2 launch``, where the
download is ordinary foreground work and the license prompt has a real TTY.

The hook must be idempotent and must be the same callable the factory itself
invokes, so the preflight and the build cannot drift — see
``robocasa.provision_robocasa`` (deps + assets) and
``isaac_sim.provision_isaac_sim`` (deps + sidecar venv) for the two shapes.
Backends whose only setup is a ``uv sync`` dependency group (LIBERO, MetaWorld,
ManiSkill3, gym-aloha, gym-pusht, the native MuJoCo scenes) leave it unset.
"""

from __future__ import annotations


def _register_backends() -> None:
    """Import side-effect modules that register scene factories.

    Each module's ``@SCENES.register`` declares its category via ``fixed_robot``
    (free-axis when absent; fixed when set) — see the
    module docstring above for the taxonomy + current membership.
    """
    from openral_sim.backends import (
        aloha,
        behavior,
        grocery_pick_lift,
        isaac_sim,
        libero,
        maniskill3,
        metal_pen_holder,
        metal_pick_place,
        metaworld,
        openarm_robosuite,
        pusht,
        rlbench,
        robocasa,
        robotwin,
        simpler_env,
        so101_box,
        tabletop_push,
        vlabench,
    )


_register_backends()

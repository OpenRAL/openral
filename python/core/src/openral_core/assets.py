"""The single resolver for robot description assets (URDF / MJCF / SRDF).

One grammar replaces ``resolve_urdf_path``, ``resolve_mjcf_uri``, the
plain-path SRDF handling, and ``openral_safety.urdf_lowering._load_urdf_model``.

Grammar (``resolve_asset(ref, kind)``):

* ``rd:<module>`` — import ``robot_descriptions.<module>`` and read its
  ``URDF_PATH`` / ``MJCF_PATH`` / ``SRDF_PATH`` for the requested ``kind``.
  Cache-misses download on first use (with a structlog progress line).
* ``file:<relpath>`` — resolved against the manifest dir, then the repo root.
* ``gym_aloha:<scene>`` · ``openarm:<variant>`` —
  robot-specific MJCF loaders (sim-only optional deps, lazy-imported).
* ``unitree:<model>`` — official Unitree description files fetched at a pinned
  commit with per-file SHA-256 (``h2``: URDF from ``unitree_ros``, MJCF from
  ``unitree_mujoco``), for robots in neither menagerie nor robot_descriptions.
* ``makermods:<variant>`` — the MakerMods Metal arm URDF / MJCF, derived from
  a pinned clone of the unlicensed upstream description (nothing vendored).
* ``galaxea:a1`` — the Galaxea A1 URDF + meshes from Galaxea's unlicensed
  public description repo at a pinned commit with per-file SHA-256 (nothing
  vendored), its ``package://mobiman`` mesh refs made relative; the ``mjcf``
  kind is the twin model derived from it (sliding fingers, position actuators).
* ``robotwin:aloha_agilex`` — the URDF RoboTwin 2.0 loads for its aloha-agilex
  embodiment and its meshes, range-read out of the MIT ``embodiments.zip``
  (Hugging Face dataset) at a pinned revision with per-file SHA-256; as an
  ``mjcf``, the MuJoCo twin derived from that URDF (front arms actuated).
* ``robosuite:<robot>`` — a robosuite (>= 1.5, MIT) robot with its default base
  and grippers, composed into one MJCF as robosuite does at runtime
  (``panda_mobile`` is ``PandaOmron``) (MJCF only).
* ``behavior:r1pro`` — the BEHAVIOR-1K Galaxea R1 Pro URDF (MIT Hugging Face
  dataset at a pinned revision), with absolute mesh paths and the collision
  meshes upstream does not ship dropped; as an MJCF, the deploy-sim twin built
  from it (visual meshes as convex collision, planar base, position actuators).
* ``simpler:<file>`` — a robot description file of SimplerEnv's Apache-2.0
  ``simpler-env/ManiSkill2_real2sim`` repository at a pinned commit with its
  meshes and per-file SHA-256 (``google_robot``: the Google robot URDF
  ``google_robot_meta_sim_fix_fingertip.urdf``) (URDF only).
* ``ros2://robot_description`` — dynamic-detection marker (URDF only); not a
  file, returned as ``None`` for the launch to subscribe at runtime.

``resolve_package_uri`` is the companion for one ROS ``package://<pkg>/<path>``
mesh reference inside a vendored URDF, for the description packages OpenRAL
fetches itself as pinned clones (``openral_hal.ros_package_overlay``).
``expand_rd_mesh_refs`` turns a vendored URDF's ``rd:<module>:<relpath>`` mesh
refs into absolute paths for a consumer that does not know the scheme (the
Isaac URDF importer, and the deploy launch's viewer description).
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

import structlog

_log = structlog.get_logger(__name__)

__all__ = [
    "AssetFetchError",
    "AssetKind",
    "AssetRefError",
    "expand_rd_mesh_refs",
    "resolve_asset",
    "resolve_package_uri",
]

AssetKind = Literal["urdf", "mjcf", "srdf"]

# This file lives at python/core/src/openral_core/assets.py; parents[4] is the
# repo root (the dir containing robots/, python/, docs/). Verified in tests.
_REPO_ROOT = Path(__file__).resolve().parents[4]
_ROS2_DYNAMIC = "ros2://robot_description"
_RD_ATTR = {"urdf": "URDF_PATH", "mjcf": "MJCF_PATH", "srdf": "SRDF_PATH"}


class AssetRefError(ValueError):
    """A description-asset reference is malformed or cannot be resolved."""


class AssetFetchError(AssetRefError):
    """A well-formed reference whose pinned upstream could not be fetched on this host.

    The one resolution failure an offline host can legitimately skip on; every
    other ``AssetRefError`` is a broken reference.
    """


def resolve_asset(ref: str, kind: AssetKind, *, manifest_dir: Path | None = None) -> Path | None:
    """Resolve an asset reference to a concrete file path.

    Args:
        ref: The asset reference (e.g. ``rd:panda_description``,
            ``file:robot.srdf``, ``ros2://robot_description``).
        kind: Which asset the reference must yield (``urdf`` / ``mjcf`` /
            ``srdf``).
        manifest_dir: Directory the manifest was loaded from; ``file:``
            references resolve against it first.

    Returns:
        The resolved file path, or ``None`` only for the
        ``ros2://robot_description`` dynamic marker (URDF supplied at runtime
        over a topic, not a file).

    Raises:
        AssetRefError: For every other unresolvable or malformed reference.

    Example:
        >>> resolve_asset("ros2://robot_description", "urdf") is None
        True
    """
    if ref == _ROS2_DYNAMIC:
        if kind != "urdf":
            raise AssetRefError(f"{_ROS2_DYNAMIC!r} is only valid for urdf, not {kind}")
        return None
    if ref.startswith("file:"):
        return _resolve_file(ref[len("file:") :], manifest_dir)
    for prefix, resolver in _SCHEME_RESOLVERS:
        if ref.startswith(prefix):
            return resolver(ref[len(prefix) :], kind)
    raise AssetRefError(
        f"unrecognized asset ref {ref!r}; expected one of: rd:<module>, "
        f"file:<relpath>, gym_aloha:<scene>, openarm:<variant>, "
        f"unitree:<model>, makermods:<variant>, galaxea:<model>, robotwin:<model>, "
        f"robosuite:<robot>, behavior:<model>, simpler:<file>, {_ROS2_DYNAMIC}"
    )


def resolve_package_uri(uri: str) -> Path:
    """Resolve a ROS ``package://<pkg>/<relpath>`` mesh URI to a file on disk.

    Only for the description packages OpenRAL fetches itself as pinned clones
    (the keys of ``openral_hal.ros_package_overlay.PUBLIC_ROS_PACKAGES``); a
    sourced ROS workspace is not consulted, so the answer is the same on every
    host. Lazy import, as ``_resolve_openarm``: the fetchers stay off the
    import path for robots that never need them.

    Args:
        uri: The ``package://`` reference as the URDF spells it.

    Returns:
        The file inside the pinned clone.

    Raises:
        AssetFetchError: The pinned clone could not be fetched (the cause is the
            fetcher's ``ROSConfigError``).
        AssetRefError: A malformed URI, a package OpenRAL does not fetch, or a
            path that is not a file in the clone.

    Example:
        >>> try:
        ...     resolve_package_uri("file:///tmp/not_a_package.stl")
        ... except AssetRefError as exc:
        ...     print(type(exc).__name__)
        AssetRefError
    """
    from openral_core.exceptions import ROSConfigError

    prefix = "package://"
    if not uri.startswith(prefix):
        raise AssetRefError(f"not a package:// URI: {uri!r}")
    pkg, _, rel = uri[len(prefix) :].partition("/")
    if not pkg or not rel:
        raise AssetRefError(f"malformed package URI {uri!r}; expected package://<pkg>/<relpath>")
    try:
        from openral_hal.ros_package_overlay import PUBLIC_ROS_PACKAGES, fetch_public_package
    except ImportError as exc:
        raise AssetRefError(
            f"{uri!r}: resolving package:// refs needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        root = fetch_public_package(pkg)
    except ROSConfigError as exc:
        raise AssetFetchError(f"{uri!r}: fetching package {pkg!r} failed: {exc}") from exc
    if root is None:
        raise AssetRefError(
            f"{uri!r}: package {pkg!r} is not one OpenRAL fetches "
            f"(known: {sorted(PUBLIC_ROS_PACKAGES)})"
        )
    path = root / rel
    if not path.is_file():
        raise AssetRefError(f"{uri!r}: {path!s} is not a file in the pinned {pkg!r} clone")
    return path


_RD_MESH_REF = re.compile(r'filename="rd:([^:"]+):([^"]+)"')


@contextlib.contextmanager
def _git_local_only() -> Iterator[None]:
    """Let git use only local transports meanwhile (``GIT_ALLOW_PROTOCOL=file``).

    A ``robot_descriptions`` import then reads a clone already in its cache and fails
    at once, instead of cloning or fetching over the network, when there is none.
    """
    previous = os.environ.get("GIT_ALLOW_PROTOCOL")
    os.environ["GIT_ALLOW_PROTOCOL"] = "file"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("GIT_ALLOW_PROTOCOL", None)
        else:
            os.environ["GIT_ALLOW_PROTOCOL"] = previous


def expand_rd_mesh_refs(urdf_xml: str, *, cached_only: bool = False) -> str:
    """``urdf_xml`` with every ``filename="rd:<module>:<relpath>"`` made an absolute path.

    Vendored URDFs (``openral robot vendor-urdf``) name their meshes
    ``rd:<robot_descriptions module>:<path relative to the upstream repository>``
    so the committed file holds no host path; the collision lowering expands
    them itself. Importing the module clones its pinned upstream into the
    ``robot_descriptions`` cache on first use. Every other ref is left alone.

    Args:
        urdf_xml: The URDF text.
        cached_only: Never clone or fetch: a module whose pinned clone is not
            already in the ``robot_descriptions`` cache raises ``AssetFetchError``
            at once (``GIT_ALLOW_PROTOCOL=file`` while importing). For a caller with
            no time budget for a network clone (the deploy launch).

    Raises:
        AssetFetchError: The module's pinned clone could not be fetched (or, with
            ``cached_only``, is not cached).
        AssetRefError: ``robot_descriptions`` is not installed, or a ref names
            no file in the clone.

    Example:
        >>> expand_rd_mesh_refs('<mesh filename="package://p/m.stl"/>')
        '<mesh filename="package://p/m.stl"/>'
    """

    def expand(match: re.Match[str]) -> str:
        module, rel = match.group(1), match.group(2)
        try:
            with _git_local_only() if cached_only else contextlib.nullcontext():
                mod = importlib.import_module(f"robot_descriptions.{module}")
        except ImportError as exc:
            raise AssetRefError(f"rd:{module}:{rel}: {type(exc).__name__}: {exc}") from exc
        except Exception as exc:  # reason: a clone failure surfaces as many types (git, OSError)
            raise AssetFetchError(f"rd:{module}:{rel}: fetching the clone failed: {exc}") from exc
        path = Path(str(mod.REPOSITORY_PATH)) / rel
        if not path.is_file():
            raise AssetRefError(f"rd:{module}:{rel}: {path!s} is not a file in the pinned clone")
        return f'filename="{path}"'

    return _RD_MESH_REF.sub(expand, urdf_xml)


def _resolve_rd(module: str, kind: AssetKind) -> Path:
    """Resolve ``rd:<module>`` via the upstream ``robot_descriptions`` package."""
    _log.info("assets.resolve_rd", module=module, kind=kind, note="downloads on first use")
    try:
        mod = importlib.import_module(f"robot_descriptions.{module}")
    except ImportError as exc:
        raise AssetRefError(
            f"could not import robot_descriptions.{module}: {type(exc).__name__}: {exc}. "
            "Install the sim extras with: just sync --all-packages --group sim"
        ) from exc
    attr = _RD_ATTR[kind]
    if not hasattr(mod, attr):
        if kind == "urdf" and hasattr(mod, "XACRO_PATH"):
            raise AssetRefError(
                f"robot_descriptions.{module} ships only XACRO_PATH (no URDF_PATH). "
                "OpenRAL never expands xacro at runtime — vendor a pre-expanded URDF "
                "with `openral robot vendor-urdf <id>` and point assets.urdf.ref at "
                "file:<id>.urdf."
            )
        raise AssetRefError(f"robot_descriptions.{module} has no {attr}")
    path = Path(str(getattr(mod, attr)))
    if not path.is_file():
        raise AssetRefError(
            f"robot_descriptions.{module}.{attr} is {path!s} but that file does not exist"
        )
    return path


def _resolve_file(relpath: str, manifest_dir: Path | None) -> Path:
    """Resolve ``file:<relpath>`` against the manifest dir, then the repo root."""
    candidates = []
    if manifest_dir is not None:
        candidates.append(manifest_dir / relpath)
    candidates.append(_REPO_ROOT / relpath)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise AssetRefError(f"file:{relpath} not found; tried: {tried}")


def _resolve_gym_aloha(scene: str, kind: AssetKind) -> Path:
    """Resolve ``gym_aloha:<scene>`` to its packaged MJCF (mjcf only)."""
    if kind != "mjcf":
        raise AssetRefError(f"gym_aloha:{scene} is mjcf-only, not {kind}")
    try:
        import gym_aloha  # reason: optional sim-only dep
    except ImportError as exc:
        raise AssetRefError(
            "gym_aloha is not installed. Install the sim extras with: "
            "just sync --all-packages --group sim"
        ) from exc
    path = Path(gym_aloha.__file__).parent / "assets" / f"{scene}.xml"
    if not path.is_file():
        raise AssetRefError(
            f"gym_aloha is installed but the scene MJCF is missing at {path!s}. "
            "Re-install gym-aloha or fix the scene id."
        )
    return path


def _resolve_openarm(variant: str, kind: AssetKind) -> Path:
    """Resolve ``openarm:<variant>`` to a vendored OpenArm MJCF (mjcf only).

    Variants (lazy imports keep the fetchers off the path for robots
    that don't need them):

    * ``bimanual`` — the Enactic OpenArm v2 bimanual MJCF, out-pinned
      past the ``robot_descriptions`` commit by
      ``openral_hal._openarm_v2_assets.ensure_openarm_v2_mjcf``.
    * ``anvil_v2_bimanual`` — the Anvil OpenARM 2.0 bimanual MJCF (v2 plus
      Anvil's J1/J6 range deltas and the wrist support bracket), fetched by
      ``openral_hal._anvil_openarm_v2_assets.ensure_anvil_openarm_v2_mjcf``.
    * ``openamrobot_v2`` — the OpenAMRobot 2.0 twin (base + lift + two OpenArm v2
      arms), built from the vendored URDF by
      ``openral_hal._openamrobot_v2_assets.ensure_openamrobot_v2_mjcf``.
    * ``openamrobot_v2_upstream`` — the same twin built from upstream's URDF and
      cameras, unmodified, by ``ensure_openamrobot_v2_upstream_mjcf``.
    """
    if kind != "mjcf":
        raise AssetRefError(f"openarm:{variant} is mjcf-only, not {kind}")
    if variant == "bimanual":
        from openral_hal._openarm_v2_assets import ensure_openarm_v2_mjcf

        return Path(ensure_openarm_v2_mjcf())
    if variant == "anvil_v2_bimanual":
        from openral_hal._anvil_openarm_v2_assets import ensure_anvil_openarm_v2_mjcf

        return Path(ensure_anvil_openarm_v2_mjcf())
    if variant in ("openamrobot_v2", "openamrobot_v2_upstream"):
        from openral_hal._openamrobot_v2_assets import (
            ensure_openamrobot_v2_mjcf,
            ensure_openamrobot_v2_upstream_mjcf,
        )

        from openral_core.exceptions import ROSConfigError

        build = (
            ensure_openamrobot_v2_mjcf
            if variant == "openamrobot_v2"
            else ensure_openamrobot_v2_upstream_mjcf
        )
        try:
            return Path(build())
        except ROSConfigError as exc:  # a mesh fetch, missing URDF or MuJoCo compile error
            # A mesh clone that could not be fetched stays a fetch failure (offline hosts
            # skip on it); anything else is a broken asset.
            if isinstance(exc.__cause__, AssetFetchError):
                raise AssetFetchError(f"openarm:{variant}: {exc}") from exc
            raise AssetRefError(f"openarm:{variant}: {exc}") from exc
        except (ImportError, OSError) as exc:  # no mujoco, or the cache dir is not writable
            raise AssetRefError(f"openarm:{variant}: {exc}") from exc
    raise AssetRefError(
        f"unknown openarm variant {variant!r}; expected 'bimanual', 'anvil_v2_bimanual', "
        "'openamrobot_v2' or 'openamrobot_v2_upstream'"
    )


def _resolve_unitree(model: str, kind: AssetKind) -> Path:
    """Resolve ``unitree:<model>`` to a pinned official Unitree URDF / MJCF.

    Models (lazy import keeps the fetcher off the path for other robots):

    * ``h2`` — ``urdf``: ``unitree_ros`` ``H2.urdf``; ``mjcf``: ``unitree_mujoco``
      ``h2_mujoco.xml``; each fetched beside its meshes by
      ``openral_hal._unitree_h2_assets`` (pinned SHA + per-file SHA-256).

    Raises:
        AssetFetchError: The pinned files could not be downloaded (network
            unavailable) — callers and tests may treat this as a missing
            dependency.
        AssetRefError: An unknown model, a kind the model does not ship, a
            downloaded file that failed SHA-256 verification, or a local cache
            error — integrity / configuration failures, never skippable.
    """
    from openral_core.exceptions import ROSConfigError

    if model != "h2":
        raise AssetRefError(f"unknown unitree model {model!r}; expected 'h2'")
    if kind == "srdf":
        raise AssetRefError("unitree:h2 ships a urdf and an mjcf, not an srdf")
    try:
        from openral_hal._pinned_files import is_download_failure
        from openral_hal._unitree_h2_assets import ensure_h2_mjcf, ensure_h2_urdf
    except ImportError as exc:
        raise AssetRefError(
            f"unitree:{model} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        return ensure_h2_urdf() if kind == "urdf" else ensure_h2_mjcf()
    except ROSConfigError as exc:
        if is_download_failure(exc):
            raise AssetFetchError(f"unitree:{model} ({kind}): {exc}") from exc
        raise AssetRefError(f"unitree:{model} ({kind}): {exc}") from exc


def _resolve_makermods(variant: str, kind: AssetKind) -> Path:
    """Resolve ``makermods:<variant>`` to a derived MakerMods Metal URDF or MJCF.

    Variants: ``metal`` (one arm, root ``base_link``) and ``metal_station``
    (two ``left_`` / ``right_`` arms on ``station_base``); each yields a URDF
    or an MJCF, derived by ``openral_hal._makermods_metal_assets`` from a
    pinned clone of ``makermods-robotics/metal-python-ros``. A failed clone is
    an ``AssetFetchError`` (an offline host may skip on it); a missing
    ``openral_hal`` or ``mujoco``, a derive failure (including an ``OSError``
    writing the derived files into the cache), or an unknown variant / kind is
    an ``AssetRefError``.
    """
    from openral_core.exceptions import ROSConfigError

    if kind == "srdf":
        raise AssetRefError(f"makermods:{variant} has no srdf (urdf / mjcf only)")
    try:
        from openral_hal import _makermods_metal_assets as metal
    except ImportError as exc:
        raise AssetRefError(
            f"makermods:{variant} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    loaders = {
        ("metal", "urdf"): metal.ensure_metal_urdf,
        ("metal", "mjcf"): metal.ensure_metal_mjcf,
        ("metal_station", "urdf"): metal.ensure_metal_station_urdf,
        ("metal_station", "mjcf"): metal.ensure_metal_station_mjcf,
    }
    loader = loaders.get((variant, kind))
    if loader is None:
        raise AssetRefError(
            f"unknown makermods variant {variant!r}; expected 'metal' or 'metal_station'"
        )
    # Only the pinned clone is a fetch (an offline host may skip on it); a
    # missing ``mujoco`` or an upstream tree that no longer matches the derive
    # step is a broken reference and must fail, not skip.
    try:
        metal.fetch_metal_clone()
    except ROSConfigError as exc:
        raise AssetFetchError(f"makermods:{variant} ({kind}): {exc}") from exc
    # ``OSError``: the derive step writes into the cache (mkdir / mkstemp /
    # rename); an unwritable cache is a broken reference, not a skip.
    try:
        return loader()
    except (ROSConfigError, OSError) as exc:
        raise AssetRefError(f"makermods:{variant} ({kind}): {exc}") from exc


def _resolve_galaxea(model: str, kind: AssetKind) -> Path:
    """Resolve ``galaxea:a1`` to the pinned Galaxea A1 URDF, or the MJCF derived from it.

    A failed download is an ``AssetFetchError``; a digest mismatch, an unknown
    model or kind, or a missing ``openral_hal`` is an ``AssetRefError``.
    """
    from openral_core.exceptions import ROSConfigError

    if model != "a1" or kind not in ("urdf", "mjcf"):
        raise AssetRefError(f"galaxea:{model} ({kind}): only galaxea:a1 as a urdf or mjcf exists")
    try:
        from openral_hal._galaxea_a1_assets import ensure_a1_mjcf, ensure_a1_urdf
        from openral_hal._pinned_files import is_download_failure
    except ImportError as exc:
        raise AssetRefError(
            f"galaxea:{model} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        return ensure_a1_urdf() if kind == "urdf" else ensure_a1_mjcf()
    except ROSConfigError as exc:
        if is_download_failure(exc):
            raise AssetFetchError(f"galaxea:{model} ({kind}): {exc}") from exc
        raise AssetRefError(f"galaxea:{model} ({kind}): {exc}") from exc
    except OSError as exc:  # writing the derived URDF: a local cache error, not a fetch
        raise AssetRefError(f"galaxea:{model} ({kind}): {exc}") from exc


def _resolve_robotwin(model: str, kind: AssetKind) -> Path:
    """Resolve ``robotwin:aloha_agilex`` to RoboTwin's pinned URDF or its MuJoCo twin.

    A failed download is an ``AssetFetchError``; a digest mismatch, an unknown
    model or kind, a failed MJCF derive, or a missing ``openral_hal`` is an
    ``AssetRefError``.
    """
    from openral_core.exceptions import ROSConfigError

    if model != "aloha_agilex" or kind == "srdf":
        raise AssetRefError(
            f"robotwin:{model} ({kind}): only robotwin:aloha_agilex as a urdf or mjcf exists"
        )
    if importlib.util.find_spec("huggingface_hub") is None:
        raise AssetRefError(f"robotwin:{model} needs huggingface_hub")
    try:
        from openral_hal import _robotwin_aloha_agilex_assets as robotwin
    except ImportError as exc:
        raise AssetRefError(
            f"robotwin:{model} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        robotwin.fetch_aloha_agilex_files()
    except ROSConfigError as exc:
        raise AssetFetchError(f"robotwin:{model} ({kind}): {exc}") from exc
    except OSError as exc:  # writing into the cache: a local error, not an unreachable upstream
        raise AssetRefError(f"robotwin:{model} ({kind}): {exc}") from exc
    try:
        if kind == "mjcf":
            return robotwin.ensure_aloha_agilex_mjcf()
        return robotwin.ensure_aloha_agilex_urdf()
    except (ROSConfigError, OSError) as exc:
        raise AssetRefError(f"robotwin:{model} ({kind}): {exc}") from exc


def _resolve_robosuite(robot: str, kind: AssetKind) -> Path:
    """Resolve ``robosuite:<robot>`` to that robosuite robot composed into one MJCF.

    Every failure (wrong kind, robosuite < 1.5 or absent, unknown robot) is an
    ``AssetRefError``: robosuite is an optional sim dependency, not a download.
    """
    from openral_core.exceptions import ROSConfigError

    if kind != "mjcf":
        raise AssetRefError(f"robosuite:{robot} is an mjcf, not a {kind}")
    try:
        from openral_hal._robosuite_assets import compose_robot_mjcf
    except ImportError as exc:
        raise AssetRefError(
            f"robosuite:{robot} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        return compose_robot_mjcf(robot)
    except (ROSConfigError, OSError) as exc:  # OSError: writing the composed MJCF
        raise AssetRefError(f"robosuite:{robot} ({kind}): {exc}") from exc


def _resolve_behavior(model: str, kind: AssetKind) -> Path:
    """Resolve ``behavior:r1pro`` to the derived BEHAVIOR-1K R1 Pro URDF or its MJCF twin.

    A failed download is an ``AssetFetchError`` (an offline host may skip on
    it); an unknown model or kind, or a missing ``openral_hal`` /
    ``huggingface_hub``, is an ``AssetRefError``.
    """
    from openral_core.exceptions import ROSConfigError

    if model != "r1pro" or kind not in ("urdf", "mjcf"):
        raise AssetRefError(
            f"behavior:{model} ({kind}): only behavior:r1pro as a urdf or mjcf exists"
        )
    if importlib.util.find_spec("huggingface_hub") is None:
        raise AssetRefError(f"behavior:{model} needs huggingface_hub")
    try:
        from openral_hal._behavior_r1pro_assets import ensure_r1pro_mjcf, ensure_r1pro_urdf
    except ImportError as exc:
        raise AssetRefError(
            f"behavior:{model} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        urdf = ensure_r1pro_urdf()
    except ROSConfigError as exc:
        raise AssetFetchError(f"behavior:{model} ({kind}): {exc}") from exc
    except OSError as exc:  # writing the derived URDF: a local cache error, not a fetch
        raise AssetRefError(f"behavior:{model} ({kind}): {exc}") from exc
    if kind == "urdf":
        return urdf
    try:
        return ensure_r1pro_mjcf()  # the URDF is cached now: a failure is the build's
    except (ROSConfigError, OSError) as exc:
        raise AssetRefError(f"behavior:{model} ({kind}): {exc}") from exc


def _resolve_simpler(name: str, kind: AssetKind) -> Path:
    """Resolve ``simpler:<file>`` to a pinned SimplerEnv robot description (URDF only).

    The files come from ``simpler-env/ManiSkill2_real2sim`` (the submodule SimplerEnv
    pins), licensed Apache-2.0 (the ``LICENSE`` at the pinned commit), fetched by
    ``openral_hal._simpler_assets``. A failed download is an ``AssetFetchError``; an
    unknown file, another kind, a digest mismatch or a missing ``openral_hal`` is an
    ``AssetRefError``.
    """
    from openral_core.exceptions import ROSConfigError

    if kind != "urdf":
        raise AssetRefError(f"simpler:{name} is a urdf, not a {kind}")
    try:
        from openral_hal._pinned_files import is_download_failure
        from openral_hal._simpler_assets import ensure_simpler_file
    except ImportError as exc:
        raise AssetRefError(
            f"simpler:{name} needs openral_hal ({type(exc).__name__}: {exc})"
        ) from exc
    try:
        return ensure_simpler_file(name)
    except ROSConfigError as exc:
        if is_download_failure(exc):
            raise AssetFetchError(f"simpler:{name}: {exc}") from exc
        raise AssetRefError(f"simpler:{name}: {exc}") from exc


# ``<scheme>:`` → resolver for every scheme but ``file:`` (which also takes the
# manifest dir). Keep in lock-step with ``openral_core.schemas._ASSET_SCHEMES``.
_SCHEME_RESOLVERS: tuple[tuple[str, Callable[[str, AssetKind], Path]], ...] = (
    ("rd:", _resolve_rd),
    ("gym_aloha:", _resolve_gym_aloha),
    ("openarm:", _resolve_openarm),
    ("unitree:", _resolve_unitree),
    ("makermods:", _resolve_makermods),
    ("galaxea:", _resolve_galaxea),
    ("robotwin:", _resolve_robotwin),
    ("robosuite:", _resolve_robosuite),
    ("behavior:", _resolve_behavior),
    ("simpler:", _resolve_simpler),
)

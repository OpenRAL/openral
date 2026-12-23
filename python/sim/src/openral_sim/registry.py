"""Registries that map ID strings to backend factories.

Three registries:
    * ``SCENES``   — ``scene_id`` -> ``SimRollout`` factory.
    * ``POLICIES`` — ``vla_id``   -> ``PolicyAdapter`` factory.
    * ``ROBOTS``   — ``robot_id`` -> ``RobotDescription`` factory.

The factory functions are kept thin so the registry stays serialisation-friendly
(IDs are plain strings inside YAML configs).  Heavy backend imports happen inside
the factory bodies, NOT at registry-decoration time, so installing
``openral-sim`` never pulls LIBERO / MetaWorld / torch transitively.

Example::

    from openral_sim.registry import SCENES


    @SCENES.register("my_scene")
    def _build(env_cfg):
        from my_scene_pkg import MySim  # imported lazily

        return MySim(env_cfg)
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from importlib.metadata import EntryPoint, entry_points
from types import FrameType
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import structlog
from openral_core.exceptions import ROSConfigError, ROSSafetyViolation
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from openral_core import RobotDescription

    from openral_sim.policy import PolicyAdapter
    from openral_sim.rollout import SimRollout


_log = structlog.get_logger(__name__)

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., object])

#: How long a lookup waits for another thread's plugin import before it is refused.
_PLUGIN_WAIT_S = 120.0


def _importing_module() -> str | None:
    """The module whose body is running in this thread, or ``None``."""
    frame: FrameType | None = sys._getframe(1)
    while frame is not None and frame.f_code.co_name != "<module>":
        frame = frame.f_back
    return None if frame is None else frame.f_globals.get("__name__")


def _waits_for_this_thread(thread_id: int) -> bool:
    """Whether that thread is stopped at a module this thread is importing.

    Read from the import system's own frame (``_ModuleLock.acquire``). A Python that names
    it otherwise gives ``False``, and the caller waits its full time.
    """
    frame = sys._current_frames().get(thread_id)
    if frame is None or frame.f_globals.get("__name__") != "importlib._bootstrap":
        return False
    lock = frame.f_locals.get("self") if frame.f_code.co_name == "acquire" else None
    return getattr(lock, "owner", None) == threading.get_ident()


def _imported_modules(name: str, packages: frozenset[str]) -> set[str]:
    """``name`` and what it imports when it is loaded, directly or not, within ``packages``.

    Read from the source: a module that was already loaded leaves no other trace of who
    imported it. An import inside a function does not count. ``packages`` (top-level names)
    keeps the walk out of large third-party libraries.
    """
    found: set[str] = set()
    todo = [name]
    while todo:
        module = sys.modules.get(current := todo.pop())
        if module is None or current in found or current.partition(".")[0] not in packages:
            continue
        found.add(current)
        todo.append(current.rpartition(".")[0])  # importing a module runs its package first
        try:
            nodes: list[ast.AST] = [ast.parse(inspect.getsource(module))]
        except (OSError, TypeError, SyntaxError):  # an empty file, or no Python source
            continue
        while nodes:
            node = nodes.pop()
            if isinstance(node, ast.Import):
                todo += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = importlib.util.resolve_name(
                        "." * node.level + base, module.__package__ or ""
                    )
                todo += [base, *(f"{base}.{alias.name}" for alias in node.names)]
            elif not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
                nodes += ast.iter_child_nodes(node)
    return found


class _Registry(Generic[T]):
    """Tiny ID → factory map with friendly errors.

    The registry stores plain callables; the type variable ``T`` describes the
    object the callable returns, not the callable itself, so users get the
    expected type from ``get`` (``mypy --strict`` happy).

    Attributes:
        kind: Human-readable label used in error messages (``"scene"``, …).
    """

    def __init__(self, kind: str, *, entry_point_group: str | None = None) -> None:
        self._kind = kind
        # Installed packages (OpenRAL Pro) register more ids here; each entry
        # point names a module whose ``@register`` decorators run on import.
        self._entry_point_group = entry_point_group
        # The group's entry points still to import; ``None`` until the first lookup.
        self._pending_plugins: list[EntryPoint] | None = None
        # Entry-point name -> why its module did not load. Kept for the process: a
        # broken plugin is imported and logged once, and every later lookup reads this.
        self._failed_plugins: dict[str, str] = {}
        # Held while plugins are imported: another thread's lookup waits. Re-entrant,
        # because a plugin may look ids up while it is imported.
        self._plugin_lock = threading.RLock()
        # Entry points whose import is running, outermost first.
        self._importing: list[str] = []
        # Ids registered during a plugin import that has not succeeded: a lookup of one
        # goes through ``_load_plugins`` like an unknown id.
        self._unsettled: set[str] = set()
        # Id -> the module whose body registered it.
        self._registered_by: dict[str, str | None] = {}
        # The thread that holds ``_plugin_lock``.
        self._plugin_thread = 0
        # Modules of the entry points that loaded.
        self._loaded_plugins: list[str] = []
        # Id -> its entries, taken out because the plugin that imported their module failed.
        # They come back if a plugin that loads imports that module too.
        self._parked: dict[str, list[tuple[dict[str, Any], Any]]] = {}  # reason: as _tables
        self._items: dict[str, Callable[..., T]] = {}
        self._fixed_robots: dict[str, frozenset[str]] = {}
        self._provisioners: dict[str, Callable[[], None]] = {}
        self._options_models: dict[str, type[BaseModel]] = {}
        self._meta: dict[str, dict[str, object]] = {}

    @property
    def kind(self) -> str:
        return self._kind

    def register(
        self,
        name: str,
        *,
        fixed_robot: str | frozenset[str] | None = None,
        provision: Callable[[], None] | None = None,
        options_model: type[BaseModel] | None = None,
        **meta: object,
    ) -> Callable[[Callable[..., T]], Callable[..., T]]:
        """Decorator to register a factory under ``name``.

        Args:
            name: Stable string ID used in YAML configs. Ids are
                ``/``-namespaced: registering a family prefix (``robocasa``)
                makes every ``robocasa/<task>`` id resolve to it, so a new
                task is YAML, not a registration (longest prefix wins).
            fixed_robot: Only meaningful on the ``SCENES`` registry. The
                robot id(s) the backend's physics can actually instantiate
                (LIBERO always builds Franka, RoboCasa kitchens build
                ``panda_mobile`` or its VSLAM variant, …). ``resolve_robot``
                enforces it at every entry point (``sim run``, ``benchmark``,
                ``deploy sim``, the sim HAL) with a typed ``ROSConfigError``
                instead of silently running a different robot. Leave ``None``
                for free-axis scenes (``mock``, ``tabletop_push``, ``isaac_sim``).
            provision: Only meaningful on the ``SCENES`` registry. Declares
                the scene's out-of-tree provisioning step — the multi-GB
                asset download, fork clone, or sidecar-venv build that the
                factory would otherwise trigger on its first call. Callers
                that can afford to do slow work up front (``openral deploy
                sim`` before ``ros2 launch``) run it via ``provision``
                so it does not land inside the HAL's ``on_configure``, a
                callback ``tools/lifecycle_autostart.py`` bounds at 300 s.
                Must be idempotent — the factory calls the same helpers
                again and they short-circuit on their own sentinels. Leave
                ``None`` for backends whose only setup is a pip install.
            options_model: Only meaningful on the ``SCENES`` registry. The
                Pydantic model that validates this backend's
                ``SceneSpec.backend_options`` — owned by the backend, not by
                ``openral_core`` (the core field stays an opaque dict).
                ``validate_options`` runs it at load time so a bad key fails
                before any env is built. Leave ``None`` for backends that read
                their options ad hoc.
            **meta: Static facts about the entry, read back via ``meta``.
                On ``SCENES``, ``sim_clock`` (the env reports sim time) and
                ``gripper_convention`` (the ``GripperConvention`` the env's
                gripper consumes, which replaces the robot end effectors' own
                in that scene) and ``gripper_sign_only`` (the env's gripper takes
                only the command's sign and drives the jaw to that end:
                robosuite's ``PandaGripper``, so +0.5 closes fully). On ``POLICIES``
                these are the family's dependency facts
                (``install_groups``, ``required_imports``, optional
                ``install_note``) consumed by ``openral_sim.policy_deps``, so
                they live next to the factory instead of in parallel dicts.

        Returns:
            A decorator that records the factory and returns it unchanged.

        Raises:
            ROSConfigError: If ``name`` is already registered.
        """

        def _decorator(fn: Callable[..., T]) -> Callable[..., T]:
            if name in self._items:
                raise ROSConfigError(
                    f"{self._kind} id {name!r} is already registered to "
                    f"{self._items[name].__module__}.{self._items[name].__qualname__}"
                )
            if self._importing:
                self._unsettled.add(name)
            self._registered_by[name] = _importing_module()
            if fixed_robot is not None:
                self._fixed_robots[name] = (
                    frozenset({fixed_robot}) if isinstance(fixed_robot, str) else fixed_robot
                )
            if provision is not None:
                self._provisioners[name] = provision
            if options_model is not None:
                self._options_models[name] = options_model
            self._meta[name] = dict(meta)
            self._items[name] = fn  # last: another thread may look it up from here on
            return fn

        return _decorator

    def _key(self, name: str) -> str | None:
        """Resolve ``name`` to its registered key: exact, else longest ``/``-prefix.

        ``robocasa/gr1/PnPCupToDrawerClose`` -> ``robocasa/gr1`` ->
        ``robocasa``: a backend family registers once and the task stays
        data in the id. ``None`` when no prefix is registered. Once an
        installed plugin failed to load, or while one is being imported, only an
        exact id resolves: a plugin module may register any id, so falling back
        to the built-in family could run the wrong model.
        """
        if self._entry_point_group is not None and (
            name not in self._items or name in self._unsettled
        ):
            # Discover installed ids first, so an exact id registered there wins over a
            # built-in family prefix (``openvla/wam`` must not resolve to ``openvla``).
            self._load_plugins(self._entry_point_group)
        key = name
        family_ok = not self._failed_plugins and not self._importing
        while key not in self._items and family_ok and "/" in key:
            key = key.rsplit("/", 1)[0]
        return key if key in self._items else None

    def _load_plugins(self, group: str) -> None:
        """Import each installed plugin of ``group`` once and remember those that fail.

        A second thread waits here until the first one is done.

        Raises:
            ROSSafetyViolation: Raised by a plugin's import. That plugin and the ones
                after it stay pending, so the next lookup meets the violation again.
            ROSConfigError: Another thread was still importing after ``_PLUGIN_WAIT_S``, or
                waits for a module this thread is importing, so neither would finish.
        """
        deadline = time.monotonic() + _PLUGIN_WAIT_S
        while not self._plugin_lock.acquire(timeout=min(0.2, _PLUGIN_WAIT_S)):
            if _waits_for_this_thread(self._plugin_thread):
                raise ROSConfigError(
                    f"the installed {self._kind} plugins {list(self._importing)} are being "
                    "imported by another thread, which waits for a module this thread is "
                    "importing; do not look an id up while that module is imported"
                )
            if time.monotonic() >= deadline:
                raise ROSConfigError(
                    f"the installed {self._kind} plugins {list(self._importing)} were still "
                    f"being imported by another thread after {_PLUGIN_WAIT_S:g} s; look the id "
                    "up again once they are loaded"
                )
        self._plugin_thread = threading.get_ident()
        try:
            self._import_pending(group)
        finally:
            self._plugin_lock.release()

    def _import_pending(self, group: str) -> None:
        """The body of ``_load_plugins``, with the lock held."""
        if self._pending_plugins is None:
            self._pending_plugins = list(entry_points(group=group))
        while self._pending_plugins:
            # Taken off the list first: a plugin that looks an id up while it is
            # imported must not start its own import again.
            ep = self._pending_plugins.pop(0)
            before = set(self._items)
            self._importing.append(ep.name)
            try:
                ep.load()
                self._loaded_plugins.append(ep.module)
            except (ROSSafetyViolation, KeyboardInterrupt, SystemExit):
                self._forget_failed(ep, set(self._items) - before)
                self._pending_plugins.insert(0, ep)
                raise
            except Exception as exc:  # reason: one broken plugin must not hide the others
                self._forget_failed(ep, set(self._items) - before)
                reason = f"{type(exc).__name__}: {exc}"
                self._failed_plugins[ep.name] = reason
                _log.error(
                    "registry.plugin_unusable",
                    kind=self._kind,
                    entry_point=ep.name,
                    module=ep.value,
                    error=reason,
                )
            finally:
                self._importing.pop()
            self._restore_parked()
            if not self._importing:
                self._unsettled.clear()

    def _tables(self) -> tuple[dict[str, Any], ...]:  # reason: they differ in value type
        return (
            self._items,
            self._registered_by,
            self._fixed_robots,
            self._provisioners,
            self._options_models,
            self._meta,
        )

    def _forget_failed(self, ep: EntryPoint, new: set[str]) -> None:
        """Take out the ids in ``new``, which appeared while ``ep`` was imported and failed.

        A module that finished stays in ``sys.modules`` and is never run again, so its ids
        are kept aside for another plugin that needs it. OpenRAL's own modules and other
        threads are not the plugin's: their ids stay.
        """
        for name in new:
            module = self._registered_by[name]
            if module is None or module.partition(".")[0] == __name__.partition(".")[0]:
                continue
            entries = [(table, table.pop(name)) for table in self._tables() if name in table]
            if module != ep.module and module in sys.modules:
                self._parked[name] = entries

    def _restore_parked(self) -> None:
        """Put back the parked ids whose module a plugin that did load imports."""
        if not self._parked:
            return
        owners = {
            name: next(value for table, value in entries if table is self._registered_by)
            for name, entries in self._parked.items()
        }
        packages = frozenset(m.partition(".")[0] for m in [*owners.values(), *self._loaded_plugins])
        used: set[str] = set()
        for plugin in self._loaded_plugins:
            used |= _imported_modules(plugin, packages)
        for name, module in owners.items():
            if module in used:
                entries = self._parked.pop(name)
                if name not in self._items:
                    for table, value in reversed(entries):  # ``_items`` last, as ``register``
                        table[name] = value

    def plugin_error(self, name: str) -> str | None:
        """Why ``name`` may be missing: the installed plugins that are not loaded, or ``None``.

        ``None`` when ``name`` resolves, or when every installed plugin loaded (then the
        id is simply unknown).

        Example:
            >>> from openral_sim import POLICIES
            >>> POLICIES.plugin_error("zero") is None
            True
        """
        if self._key(name) is not None:
            return None
        errors = [
            f"installed plugin {plugin!r} did not load ({reason})"
            for plugin, reason in sorted(self._failed_plugins.items())
        ]
        errors += [f"installed plugin {plugin!r} is being imported" for plugin in self._importing]
        return "; ".join(errors) or None

    def allowed_robots(self, name: str) -> frozenset[str] | None:
        """Return the robot ids the scene can instantiate, or ``None`` if free-axis.

        Returns ``None`` for unregistered ``name`` as well — callers that
        care about "does this scene exist" should use ``get``.
        """
        key = self._key(name)
        return None if key is None else self._fixed_robots.get(key)

    def fixed_robot(self, name: str) -> str | None:
        """Return the scene's default robot id, or ``None`` if free-axis.

        The default is what ``resolve_robot(name, None)`` picks: the only
        allowed robot, or the lexicographically first of several.
        """
        allowed = self.allowed_robots(name)
        return None if allowed is None else sorted(allowed)[0]

    def resolve_robot(self, name: str, requested: str | None) -> str:
        """Bind a robot to scene ``name`` — the one rule every entry point uses.

        Args:
            name: Scene id.
            requested: Robot id from ``--robot`` / the YAML's ``robot_id``,
                or ``None`` to take the scene's default.

        Returns:
            ``requested`` when the scene allows it (free-axis scenes allow
            any), else the scene's default robot when ``requested`` is None.

        Raises:
            ROSConfigError: ``requested`` is not among the scene's allowed
                robots, or the scene is free-axis and nothing was requested.

        Example:
            >>> from openral_sim import SCENES
            >>> SCENES.resolve_robot("robocasa/PickPlaceCounterToSink", None)
            'panda_mobile'
        """
        allowed = self.allowed_robots(name)
        if allowed is None:
            if requested is None:
                raise ROSConfigError(
                    f"{self._kind} {name!r} does not fix a robot; set `robot_id:` in "
                    "the YAML or pass --robot <robot_id>."
                )
            return requested
        if requested is None:
            return sorted(allowed)[0]
        if requested not in allowed:
            raise ROSConfigError(
                f"{self._kind} {name!r} can only instantiate {sorted(allowed)}; "
                f"robot {requested!r} is not one of them."
            )
        return requested

    def provision(self, name: str) -> Callable[[], None] | None:
        """Return the scene's pre-launch provisioner, or ``None``.

        ``None`` means "nothing slow to do ahead of time" — either the
        backend needs no out-of-tree assets, or ``name`` is not registered
        at all. Both are a no-op for the caller, so this deliberately does
        not raise on an unknown id the way ``get`` does: a preflight is
        advisory and the scene resolver owns reporting a bad scene id.
        """
        key = self._key(name)
        return None if key is None else self._provisioners.get(key)

    def validate_options(self, name: str, raw: Mapping[str, object]) -> BaseModel | None:
        """Validate ``raw`` backend options against the backend's declared model.

        Like ``provision``, an unknown ``name`` is not an error here (the
        scene resolver owns that): it returns ``None``, as does a backend
        registered without an ``options_model``.

        Args:
            name: Scene id; ``/``-prefix lookup applies, so
                ``robocasa/<Task>`` uses ``robocasa``'s model.
            raw: The YAML ``scene.backend_options`` mapping.

        Returns:
            The validated model instance, or ``None`` when no model is declared.

        Raises:
            ROSConfigError: ``raw`` fails the model; the message names the
                scene id and the offending field(s).

        Example:
            >>> from openral_sim import SCENES
            >>> SCENES.validate_options("libero_spatial", {}) is None
            True
        """
        key = self._key(name)
        model = None if key is None else self._options_models.get(key)
        if model is None:
            return None
        try:
            return model.model_validate(dict(raw))
        except ValidationError as exc:
            raise ROSConfigError(
                f"{self._kind} {name!r}: scene.backend_options failed "
                f"{model.__name__} validation: {exc}"
            ) from exc

    def meta(self, name: str) -> dict[str, object]:
        """Return the static facts registered with ``name`` (``{}`` if unknown).

        Like ``fixed_robot``, an unknown ``name`` is not an error here —
        callers that must know whether the id exists use ``get`` / ``in``.
        """
        key = self._key(name)
        return {} if key is None else self._meta.get(key, {})

    def get(self, name: str) -> Callable[..., T]:
        """Look up a factory by ID.

        Raises:
            ROSConfigError: If ``name`` is unknown — the message lists the
                ids that ARE registered to make typos easy to fix, and any
                installed plugin that failed to load, with its error.
        """
        key = self._key(name)
        if key is None:
            known = sorted(self._items)
            error = self.plugin_error(name)
            raise ROSConfigError(
                f"unknown {self._kind} id {name!r}; registered ids: "
                f"{known if known else '<none>'}" + (f"; {error}" if error else "")
            )
        return self._items[key]

    def names(self) -> list[str]:
        """Return the sorted list of registered IDs."""
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self._key(name) is not None

    def __iter__(self) -> Iterator[str]:
        """Iterate over registered IDs, so ``sorted(REGISTRY)`` works in error messages."""
        return iter(self._items)


SCENES: _Registry[SimRollout] = _Registry("scene")
POLICIES: _Registry[PolicyAdapter] = _Registry("policy", entry_point_group="openral.policies")
ROBOTS: _Registry[RobotDescription] = _Registry("robot")

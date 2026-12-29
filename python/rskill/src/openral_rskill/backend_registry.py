"""Runtime-backend + policy-attach-hook registry (OpenRAL Pro extraction seam).

OpenRAL Pro ships proprietary inference backends — the TensorRT
engine runtime and the NVMM zero-copy consumers — as a separate, privately
distributed package (``openral-pro-trt``) rather than in-tree. This module is
the seam that lets those packages plug into the open ``openral-rskill`` /
``openral-runner`` stack without either side importing the other directly:

- ``resolve_runtime_backend`` — name → ``Runtime``
  implementation class. Built-in backends (``pytorch``, ``onnx``, ``null``)
  resolve from an in-tree dict; anything else is looked up via the
  ``openral.runtime_backends`` entry-point group, so a privately installed
  package (e.g. ``openral-pro-trt`` registering ``tensorrt``) is discovered
  automatically. A backend that is neither built-in nor installed raises a
  typed ``ROSConfigError`` naming the package to
  install (CLAUDE.md §1.4 — explicit, no silent fallback).
- ``maybe_attach_pro_hooks`` — generic "does OpenRAL Pro want to swap this
  policy's inference path" lookup via the ``openral.policy_attach_hooks``
  entry-point group. Absent hook (open-source-only install) is a no-op with a
  debug log; an attached hook logs at info level. The ``openral_sim.policies``
  adapters carry no per-policy ``try: from openral_rskill.smolvla_trt import ...``
  / ``act_trt`` imports.
- ``resolve_pro_module`` — logical name → privately installed helper module,
  via the ``openral.pro_modules`` entry-point group (e.g. ``nvbufsurface``,
  ``act_nvmm``). The open tree never names a private module path: the
  ``tools/check_no_pro_imports.py`` lint refuses any ``openral_pro*`` import.

A plugin that is installed but fails to import is imported and logged once per
process; every later lookup gives the remembered error (``_load_plugin``). An error with a
true ``temporary`` attribute is the plugin's answer for now (no network yet), not a broken
install: the first lookup after ``_ASK_AGAIN_S`` asks the plugin again.
"""

from __future__ import annotations

import time
from importlib import import_module
from importlib.metadata import EntryPoint, entry_points
from types import ModuleType
from typing import TYPE_CHECKING, Any

import structlog
from openral_core.exceptions import ROSConfigError, ROSRuntimeError, ROSSafetyViolation

if TYPE_CHECKING:
    from openral_rskill.runtime import Runtime

__all__ = [
    "is_temporary",
    "load_pro_module",
    "maybe_attach_pro_hooks",
    "require_pro_module",
    "resolve_pro_module",
    "resolve_runtime_backend",
]

log = structlog.get_logger(__name__)

_RUNTIME_BACKENDS_GROUP = "openral.runtime_backends"
_POLICY_ATTACH_HOOKS_GROUP = "openral.policy_attach_hooks"
_PRO_MODULES_GROUP = "openral.pro_modules"

# Built-in backends, resolved lazily by module path: `openral_rskill.__init__`
# imports this module eagerly, and `runtime_pytorch` imports torch at module
# top — an eager class reference here would drag torch into every
# `import openral_cli.main` (test_bh_cli_import_is_light guards this).
_BUILTIN_RUNTIME_BACKENDS: dict[str, str] = {
    "pytorch": "openral_rskill.runtime_pytorch:PyTorchRuntime",
    "onnx": "openral_rskill.runtime_onnx:ONNXRuntime",
    "null": "openral_rskill.runtime:NullRuntime",
}

# (group, name, value) of each plugin that did not load -> its error. Like
# ``sys.modules`` for successes: a process imports a plugin once, so a broken one does
# not cost an import and an error line per call (or per camera frame).
_failed_plugins: dict[tuple[str, str, str], Exception] = {}

# How long a temporary failure is remembered: asking may take a network timeout, and a
# lookup can come with every load or camera. ``openral_sim.registry`` has the same.
_ASK_AGAIN_S = 60.0
# When each temporary failure of ``_failed_plugins`` came, by ``time.monotonic``.
_failed_at: dict[tuple[str, str, str], float] = {}


def is_temporary(error: BaseException) -> bool:
    """Whether a plugin that failed with ``error`` says that asking it again may succeed.

    Example:
        >>> is_temporary(ImportError("no libfoo"))
        False
    """
    return bool(getattr(error, "temporary", False))


def _load_plugin(ep: EntryPoint, *, event: str) -> Any:  # noqa: ANN401  # reason: whatever the entry point names
    """Load ``ep``; on failure log ``event`` once and raise the same error every time.

    Raises:
        ROSSafetyViolation: Raised by the plugin; never remembered, so never softened.
        ROSConfigError: An ``openral.pro_modules`` entry that is not a module.
        Exception: Whatever the plugin's import raised.
    """
    key = (ep.group, ep.name, ep.value)
    known = _failed_plugins.get(key)
    if known is not None and not (
        is_temporary(known) and time.monotonic() - _failed_at[key] >= _ASK_AGAIN_S
    ):
        raise known.with_traceback(None)
    try:
        loaded = ep.load()
        if ep.group == _PRO_MODULES_GROUP and not isinstance(loaded, ModuleType):
            raise ROSConfigError(
                f"resolve_pro_module: entry point {ep.name!r} in {_PRO_MODULES_GROUP!r} "
                f"resolves to {type(loaded).__name__}, not a module ({ep.value!r})."
            )
    except ROSSafetyViolation:
        raise
    except Exception as exc:  # reason: re-raised; recorded so the next lookup is cheap and quiet
        _failed_at[key] = time.monotonic()  # first: another thread may see the error at once
        _failed_plugins[key] = exc
        if known is None or str(known) != str(exc):  # a temporary one is met again and again
            error = f"{type(exc).__name__}: {exc}"
            log.error(event, name=ep.name, entry_point=ep.value, error=error)
        raise
    _failed_plugins.pop(key, None)
    return loaded


def resolve_runtime_backend(kind: str) -> type[Runtime]:
    """Resolve an inference-runtime backend class by name.

    Checks the built-in backends first (``pytorch``, ``onnx``, ``null``),
    then the ``openral.runtime_backends`` entry-point group for privately
    installed backends (e.g. ``openral-pro-trt`` registering ``tensorrt``).

    Args:
        kind: Backend name, e.g. ``"pytorch"``, ``"onnx"``, ``"null"``, or
            ``"tensorrt"`` (only resolvable with ``openral-pro-trt``
            installed).

    Returns:
        The ``Runtime``-conforming class
        (not an instance — callers construct it themselves, e.g.
        ``resolve_runtime_backend("pytorch")(device="cuda:0")``).

    Raises:
        ROSConfigError: *kind* is neither a built-in backend nor a
            registered entry point. Names the private package to install.

    Example:
        >>> from openral_rskill.runtime import NullRuntime
        >>> resolve_runtime_backend("null") is NullRuntime
        True
        >>> resolve_runtime_backend("does-not-exist")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        openral_core.exceptions.ROSConfigError: ...
    """
    builtin = _BUILTIN_RUNTIME_BACKENDS.get(kind)
    if builtin is not None:
        module_path, _, attr = builtin.partition(":")
        loaded_builtin: type[Runtime] = getattr(import_module(module_path), attr)
        return loaded_builtin

    for ep in entry_points(group=_RUNTIME_BACKENDS_GROUP):
        if ep.name == kind:
            loaded: type[Runtime] = _load_plugin(ep, event="runtime_backend.load_failed")
            log.debug("runtime_backend.resolved", kind=kind, entry_point=ep.value)
            return loaded

    raise ROSConfigError(
        f"resolve_runtime_backend: unknown runtime backend {kind!r}. Built-in "
        f"backends are {sorted(_BUILTIN_RUNTIME_BACKENDS)!r}; 'tensorrt' and "
        "other proprietary backends require the private openral-pro-trt "
        "package, which registers itself via the "
        f"{_RUNTIME_BACKENDS_GROUP!r} entry-point group."
    )


def maybe_attach_pro_hooks(policy_name: str, skill: Any, **kwargs: Any) -> bool:  # noqa: ANN401  # reason: forwarded verbatim to whatever hook is registered
    """Look up and invoke an OpenRAL Pro policy-attach hook, if installed.

    The ``openral_sim.policies`` adapters (``smolvla``, ``act``) call this
    instead of a per-policy ``try: from openral_rskill.<x>_trt import
    maybe_attach_<x>_trt_from_env``. A hook
    registered under the ``openral.policy_attach_hooks`` entry-point group
    (name = *policy_name*, e.g. ``"smolvla"`` or ``"act"``) is loaded and
    called as ``hook(skill, **kwargs)``; its truthy/falsy return says whether
    it swapped the policy's inference path.

    No hook installed (open-source-only install, i.e. no ``openral-pro-trt``)
    is expected and explicit: a debug log, and ``False`` — the caller falls
    through to its own eager/host path. This is not a silent skip (CLAUDE.md
    §1.4): the debug log records that the lookup happened and found nothing.

    A hook that is installed but fails to import (a missing native library, a
    refused licence check) is logged as ``pro_hooks.load_failed`` at error level, once,
    and counts as absent: the hook only makes an open policy faster. Each policy load
    that takes the open path for that reason warns ``pro_hooks.fallback``. An error
    raised *by* a loaded hook still propagates.

    Args:
        policy_name: Entry-point name to look up, e.g. ``"smolvla"``,
            ``"act"``.
        skill: The policy/skill object the hook may mutate in place (e.g. a
            ``SmolVLAPolicy`` or ``ACTPolicy`` instance).
        **kwargs: Forwarded verbatim to the hook (e.g. ``repo_id``,
            its pinned ``revision`` or ``None``, ``device``, ``n_cameras``, ``onnx_uri``).
            Hooks take ``**kwargs``, so open may add one.

    Returns:
        ``True`` if a hook was found and reported attaching; ``False``
        otherwise (no hook installed, the hook failed to import, or it
        declined — e.g. env var not set).

    Example:
        A policy with no hook registered under it takes the absent branch on
        every host. (The example deliberately does *not* use ``"smolvla"``:
        on a box with ``openral-pro-trt`` installed that name resolves to a
        real hook, and calling it without the ``repo_id`` every real caller
        passes raised a ``TypeError`` from the doctest — the same
        environment-dependence that made ``mypy --strict`` fail on dev boxes
        with the pro tier present.)

        >>> from openral_rskill.runtime import NullRuntime
        >>> maybe_attach_pro_hooks("_policy_with_no_hook", NullRuntime())
        False
    """
    for ep in entry_points(group=_POLICY_ATTACH_HOOKS_GROUP):
        if ep.name == policy_name:
            try:
                hook = _load_plugin(ep, event="pro_hooks.load_failed")
            except ROSSafetyViolation:
                raise
            except Exception as exc:  # reason: a broken plugin must not take down an open policy
                log.warning(
                    "pro_hooks.fallback",
                    policy=policy_name,
                    entry_point=ep.value,
                    error=f"{type(exc).__name__}: {exc}",
                    fallback="open runtime",
                )
                return False
            attached = bool(hook(skill, **kwargs))
            if attached:
                log.info("pro_hooks.attached", policy=policy_name, entry_point=ep.value)
            else:
                log.debug("pro_hooks.declined", policy=policy_name, entry_point=ep.value)
            return attached

    log.debug("pro_hooks.absent", policy=policy_name, reason="openral-pro-trt not installed")
    return False


def resolve_pro_module(name: str) -> ModuleType | None:
    """Resolve an OpenRAL Pro helper module by logical name, if installed.

    Looks *name* up in the ``openral.pro_modules`` entry-point group, whose
    entries point at whole modules (e.g. ``nvbufsurface =
    openral_pro_trt.nvbufsurface``). Open code calls this instead of importing
    a private module path, so the open tree names no ``openral_pro*`` module.

    Args:
        name: Logical module name, e.g. ``"nvbufsurface"``, ``"act_nvmm"``.

    Returns:
        The loaded module, or ``None`` when no such entry point is installed
        (open-source-only install) — logged at debug level, never a silent
        skip (CLAUDE.md §1.4). The caller decides whether absence is a
        fallback or an error.

    Raises:
        ImportError: The entry point exists but its module failed to import
            (e.g. ``tensorrt`` missing on this host). Propagated unchanged so
            callers keep their existing ``except ImportError`` handling.
        ROSConfigError: The entry point resolves to something other than a
            module — a mis-registered plugin.

    Example:
        >>> resolve_pro_module("_module_with_no_entry_point") is None
        True
    """
    for ep in entry_points(group=_PRO_MODULES_GROUP):
        if ep.name == name:
            loaded: ModuleType = _load_plugin(ep, event="pro_module.unusable")
            log.debug("pro_module.resolved", name=name, entry_point=ep.value)
            return loaded

    log.debug("pro_module.absent", name=name, reason="openral-pro-trt not installed")
    return None


def load_pro_module(name: str) -> tuple[ModuleType | None, str]:
    """Resolve an OpenRAL Pro module, treating a broken one as not available.

    For callers whose open path works without Pro. An installed module can fail to
    import for reasons open cannot fix (a missing native library, a refused licence
    check); that must not take down a feature that never needed it. The failure is
    logged as ``pro_module.unusable`` at error level, once per process, never swallowed
    (CLAUDE.md §1.4); later calls return the same reason.

    Args:
        name: Logical module name, as for :func:`resolve_pro_module`.

    Returns:
        ``(module, "")``, or ``(None, reason)`` where ``reason`` says whether the
        module is not installed or why it did not load.

    Example:
        >>> load_pro_module("_module_with_no_entry_point")
        (None, 'not installed')
    """
    try:
        module = resolve_pro_module(name)
    except ROSSafetyViolation:
        raise
    except Exception as exc:  # reason: whatever a private import raises, open features stay up
        return None, f"installed but unusable ({type(exc).__name__}: {exc})"
    return module, "" if module is not None else "not installed"


def require_pro_module(name: str, *, what: str) -> ModuleType:
    """Resolve an OpenRAL Pro module that ``what`` cannot run without.

    Args:
        name: Logical module name, as for :func:`resolve_pro_module`.
        what: What needs the module, for the error.

    Raises:
        ROSRuntimeError: The module is not installed, or is installed but does not
            load; the message says which, with the import error.

    Example:
        >>> require_pro_module("_no_such_entry", what="demo")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        openral_core.exceptions.ROSRuntimeError: ...
    """
    module, reason = load_pro_module(name)
    if module is None:
        raise ROSRuntimeError(f"{what} needs the openral-pro-trt {name!r} module, {reason}.")
    return module

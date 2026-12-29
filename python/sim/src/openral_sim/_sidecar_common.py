"""Shared scaffolding for the out-of-process VLA sidecars.

Two policy families run their ~3B checkpoints out-of-process in an isolated
Python 3.10 venv, because their upstream packages pin Python 3.10 + flash-attn
+ CUDA — incompatible with the 3.12-only workspace (CLAUDE.md §3):

* ``rldx``  — RLWRLD RLDX-1 (a GR00T-N1.5 finetune; the ``rldx`` package),
* ``gr00t`` — NVIDIA Isaac GR00T (the ``gr00t`` package).

They are **siblings**, not a class hierarchy: neither package depends on the
other. They share (a) the ZMQ + msgpack wire on the openral side — RLDX-1 keeps
GR00T's ``PolicyServer`` contract, so one ``_Gr00tFamilySidecarAdapter`` drives
both — and (b) ~70% of the boot scaffolding: clone, venv, install, env
isolation, exec. That scaffolding lives here; each ``tools/<family>_sidecar.py``
supplies only the per-family pieces (repo URL, dependency install, server
wrapper).

The ``tools/<family>_sidecar.py`` boot helpers import this module — they run
under the openral interpreter (which has ``openral_sim`` installed) to bootstrap
the sidecar, *then* ``exec`` into the isolated 3.10 venv. The isolation
(``make_isolated_env``) only applies to that exec'd child.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import ipaddress
import json
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from openral_core import gpu
from openral_core.exceptions import ROSConfigError
from openral_core.pinned_clone import clone_changes, clone_head, fetch_pinned_clone

_Num = TypeVar("_Num", int, float)


def opt_num(
    opts: dict[str, object], key: str, default: _Num, cast: Callable[[int | float | str], _Num]
) -> _Num:
    """Coerce a ``backend_options`` value (typed ``object``) via ``cast``, else default.

    Returns ``default`` for a missing key, a ``bool`` (an ``int`` subclass we do
    not want silently accepted), a non-scalar type, OR an unparseable scalar
    (e.g. ``port: "auto"`` → ``ValueError`` → ``default``) — never raises.
    """
    value = opts.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return default
    try:
        return cast(value)
    except (ValueError, TypeError):
        return default


def sidecar_options_key(key: str, options: Mapping[str, Any] | None) -> str:
    """``key`` for ``sidecar_port_for_key`` with every option a sidecar was started with.

    Example:
        >>> sidecar_options_key("scene|robot", {"max_steps": 9})
        'scene|robot|{"max_steps": 9}'
        >>> sidecar_options_key("scene|robot", {})
        'scene|robot'
    """
    return f"{key}|{json.dumps(options, sort_keys=True)}" if options else key


def sidecar_port_for_key(
    key: str,
    *,
    port_min: int = 20_000,
    port_max: int = 40_000,
    algorithm: str = "sha256",
) -> int:
    """Deterministic default ZMQ port in ``[port_min, port_max)`` derived from ``key``.

    One sidecar serves one scene/checkpoint, so ``key`` is whatever identifies
    "the same sidecar" for the caller (task + robot + layout, model +
    embodiment, …); distinct identities land on distinct ports and an explicit
    operator-supplied port always wins. A ``hashlib`` digest, not the builtin
    per-process-salted ``hash``, so the spawn process and a later client agree.
    ``algorithm="sha1"`` reproduces the ``rldx`` policy's original derivation so
    an already-running sidecar's port does not shift.
    """
    digest = hashlib.new(algorithm, key.encode("utf-8")).digest()
    return port_min + (int.from_bytes(digest[:4], "big") % (port_max - port_min))


# Where each booted sidecar records *what* it is serving, so the openral-side
# adapter can refuse to silently reuse a sidecar that belongs to a different
# checkpoint / family (the "always RLDX" cross-process-sharing bug — two
# sidecars defaulting to the same port made any second eval bind to whatever
# model was already loaded). Keyed by port because a sidecar is local and the
# port is its unique bind; the adapter connects to 127.0.0.1 while the wrapper
# binds 0.0.0.0, so host is deliberately not part of the key.
_SIDECAR_REGISTRY_DIR = Path.home() / ".cache" / "openral" / "sidecars"


def sidecar_identity_path(port: int) -> Path:
    """Return the on-disk identity record path for a sidecar bound to ``port``."""
    return _SIDECAR_REGISTRY_DIR / f"port-{port}.json"


def _proc_net_address(address: str) -> str:
    """An IP address as ``/proc/net/tcp`` and ``tcp6`` write it: 32-bit words in host order."""
    packed = ipaddress.ip_address(address).packed
    return "".join(f"{word:08X}" for word in struct.unpack(f"={len(packed) // 4}I", packed))


#: What a server that answers on 127.0.0.1 may have bound, the most specific first: that one
#: gets the connection. ZMQ connects to ``localhost`` over IPv4, so ``::1`` is not one of them.
_LOOPBACK_BINDS = tuple(
    map(_proc_net_address, ("127.0.0.1", "::ffff:127.0.0.1", "0.0.0.0", "::ffff:0.0.0.0", "::"))
)


def listening_socket(port: int) -> str | None:
    """The inode of the TCP socket that answers on ``127.0.0.1:port``.

    ``None``: none, or not readable. Another server may have the same port on another address
    of this machine (``127.0.0.2``): it is not the one a client on this host talks to. The
    inode stays the same as long as the same server has the port.
    """
    found: dict[str, str] = {}
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError):
            for line in Path(table).read_text().splitlines()[1:]:
                fields = line.split()
                address, _, bound = fields[1].rpartition(":")
                if fields[3] == "0A" and int(bound, 16) == port:
                    found.setdefault(address, fields[9])
    return next((found[address] for address in _LOOPBACK_BINDS if address in found), None)


def socket_owners(inode: str) -> set[int]:
    """The processes that hold the socket; empty when they are another user's or container's."""
    owners = set()
    for fd in Path("/proc").glob("[0-9]*/fd/*"):
        with contextlib.suppress(OSError):  # it ended meanwhile, or is not ours to read
            if str(fd.readlink()) == f"socket:[{inode}]":
                owners.add(int(fd.parts[2]))
    return owners


#: The variable in which a server that ``run_sidecar`` starts carries its identity record.
_SIDECAR_RECORD_ENV = "OPENRAL_SIDECAR_RECORD"


def write_sidecar_identity(
    *, port: int, family: str, model: str, embodiment_tag: str, quantization: str
) -> str:
    """Record which checkpoint a sidecar is about to serve on ``port``.

    Written by ``run_sidecar`` just before it execs the server (whether
    the boot was auto-spawned by the adapter or launched by hand by an
    operator), so *every* sidecar this repo starts is identifiable. The
    adapter reads it back via ``read_sidecar_identity`` before reusing a
    pre-existing sidecar. Returns the record as it was written.
    """
    _SIDECAR_REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "port": port,
        "family": family,
        "model": model,
        "embodiment_tag": embodiment_tag,
        "quantization": quantization,
        "pid": os.getpid(),
    }
    record = json.dumps(payload)
    sidecar_identity_path(port).write_text(record, encoding="utf-8")
    return record


def read_sidecar_identity(port: int) -> dict[str, str] | None:
    """Return the recorded identity for the sidecar on ``port``, or ``None``.

    ``None`` means no record exists — e.g. a sidecar booted before this
    control landed, or by some path other than ``run_sidecar``. Callers
    treat that as "unverifiable" rather than "mismatched".
    """
    path = sidecar_identity_path(port)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    return _parsed_record(raw)


def read_process_identity(pid: int) -> dict[str, str] | None:
    """The record that ``run_sidecar`` gave a server that runs, or ``None``.

    ``None``: something else started it, or it is another user's process.
    """
    with contextlib.suppress(OSError):
        for entry in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
            name, _, value = entry.partition(b"=")
            if name == _SIDECAR_RECORD_ENV.encode():
                return _parsed_record(value.decode("utf-8", "replace"))
    return None


def _parsed_record(raw: str) -> dict[str, str] | None:
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(loaded, dict):
        return None
    return {str(k): str(v) for k, v in loaded.items()}


def run_cmd(
    label: str, cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None
) -> None:
    """Run ``cmd`` (echoed with a ``[label]`` prefix) and raise on non-zero exit."""
    print(f"[{label}] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ensure_uv() -> str:
    """Return the path to ``uv`` or exit with an install hint."""
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit(
            "uv not found on PATH. Install it: "
            "https://docs.astral.sh/uv/getting-started/installation/"
        )
    return uv


def ensure_source(label: str, work: Path, repo_url: str, sha: str, *, clean: bool = False) -> Path:
    """Fetch ``repo_url`` at exactly commit ``sha`` into ``<work>/source``; return it.

    Third-party sidecar sources are executed on the host (their install scripts,
    their server code), so the commit is pinned, never the default branch's
    moving ``HEAD``. Fails closed (``SystemExit``) on a ``sha`` that is not a full
    40-hex commit id, on a failed fetch, and when ``require_pinned_head(..., clean=clean)``
    refuses the checkout after the fetch or on reuse of anything already at
    ``<work>/source`` (delete it to re-fetch after a pin bump).
    """
    source = work / "source"
    # Anything already there is verified, never fetched over: a tree without .git is
    # refused with the delete hint.
    if source.exists(follow_symlinks=False) and not (source.is_dir() and not any(source.iterdir())):
        print(f"[{label}] reusing existing checkout at {source}", flush=True)
    else:
        print(f"[{label}] fetching {repo_url} at {sha} into {source}", flush=True)
        try:
            fetch_pinned_clone(repo_url, sha, source, what=label)
        except ROSConfigError as exc:
            raise SystemExit(f"[{label}] {exc}") from exc
    require_pinned_head(label, source, sha, clean=clean)
    return source


def require_pinned_head(label: str, source: Path, sha: str, *, clean: bool = False) -> None:
    """Fail closed (``SystemExit``) unless the git checkout ``source`` is at commit ``sha``.

    The check every reuse of a pinned third-party checkout goes through, also after
    it was moved out of ``ensure_source``'s ``<work>/source``. A directory without
    its own ``.git`` fails (an enclosing repository's ``HEAD`` is never read), and so
    does a ``git`` that cannot answer, with git's own reason (e.g. dubious ownership).
    ``clean=True`` also refuses local changes to tracked files, for a checkout that
    is never patched after the fetch (untracked byproducts such as ``__pycache__``
    are not changes).
    """
    hint = f"Delete {source} to re-fetch the pinned commit."
    changed = ""
    if not (source / ".git").exists():
        head = "no git checkout"
    else:
        try:
            head = clone_head(source)
            if clean:
                changed = clone_changes(source)
        except (OSError, ROSConfigError) as exc:
            raise SystemExit(f"[{label}] {exc}. Refusing to run it. {hint}") from exc
    if head != sha:
        raise SystemExit(
            f"[{label}] {source} is at {head}, not the pinned {sha}: refusing to run it. {hint}"
        )
    if changed:
        raise SystemExit(
            f"[{label}] {source} has local changes to tracked files at the pinned {sha} "
            f"(`git -C {source} status` lists them): refusing to run it. {hint}"
        )


# Environment a sidecar child inherits. Third-party (often trust_remote_code)
# sidecars must never see the operator's credentials: everything not matched
# here is dropped, and names that look like a credential are dropped even when
# a prefix matches (OPENRAL_REASONER_API_KEY is an OPENRAL_* var).
_SIDECAR_ENV_NAMES = frozenset(
    {
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ",
        "TMPDIR", "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "LD_LIBRARY_PATH",
        "MUJOCO_GL", "PYOPENGL_PLATFORM", "EGL_PLATFORM", "MAX_JOBS", "CC", "CXX",
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
        "GIT_SSL_CAINFO", "NO_COLOR", "FORCE_COLOR", "PRIVACY_CONSENT",
        # aarch64 hosts preload libgomp etc. for the sidecar's own torch.
        "LD_PRELOAD",
        "http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "ACCEPT_EULA", "TOKENIZERS_PARALLELISM", "EXP_PATH", "COPPELIASIM_ROOT",
        "QWEN25_PATH", "QWEN3VL_PATH",
        # Gated / private weight downloads (the token also sits in ~/.cache/huggingface
        # for a same-user process, so stripping it would buy nothing).
        "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
    }
)  # fmt: skip
_SIDECAR_ENV_PREFIXES = (
    "LC_", "XDG_", "CUDA_", "NVIDIA_", "HF_", "HUGGINGFACE_", "PYTHON", "PYTORCH_",
    "TORCH", "TRITON_", "NCCL_", "ROS_", "AMENT_", "COLCON_", "OPENRAL_", "UV_",
    "OMNI_", "ISAAC", "CARB_", "KIT_", "VK_", "MESA_", "QT_", "__GLX_", "__NV_", "__EGL_",
    # DDS vendor config (a sim sidecar stays on the graph's transport / domain).
    "RMW_", "RCUTILS_", "CYCLONEDDS_", "FASTDDS_", "FASTRTPS_", "ZENOH_",
    # CPU threading and the simulators' own settings.
    "OMP_", "KMP_", "MKL_", "OPENBLAS_", "MUJOCO_", "LIBERO_", "ROBOSUITE_",
    "ROBOCASA_", "MS_", "SAPIEN_", "VLABENCH_", "OMNIGIBSON_", "GIBSON_", "PIP_",
    # vLLM serving knobs (the Cosmos 3 reasoner sidecar).
    "VLLM_", "FLASHINFER_",
    # Per-family server overrides (RLDX_ATTN_IMPL) and model-loader / GL knobs.
    "RLDX_", "TRANSFORMERS_", "LIBGL_", "__GL_", "JAX_", "XLA_",
)  # fmt: skip
# A credential marker is a whole ``_``-separated word, so OPENRAL_REASONER_MAX_TOKENS
# (a budget, not a secret) is not caught by TOKEN. A bare KEY counts
# (OPENRAL_ACTOR_KEY is the compliance log's HMAC key).
_CREDENTIAL_NAME = re.compile(
    r"(?:^|_)(?:API_?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIALS?)(?:_|$)"
)


# A URL carrying userinfo (``https://user:pass@index.example/simple``): a private
# package index's credentials ride in UV_INDEX_URL / PIP_INDEX_URL / *_PROXY values.
_URL_USERINFO = re.compile(r"://[^/\s@]+@")

_HF_TOKEN_NAMES = frozenset({"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})


def sidecar_env(
    environ: Mapping[str, str], *, extra: Iterable[str] = (), hf_token: bool = True
) -> dict[str, str]:
    """Return the allowlisted subset of ``environ`` a sidecar child may inherit.

    Keeps the runtime basics (``PATH``, ``HOME``, locale, ``CUDA_*`` / ``NVIDIA_*``,
    ``HF_*`` caches, ``PYTHON*``, ``ROS_*``, ``OPENRAL_*``, ``UV_*``, …) and drops
    everything else, so ``*_API_KEY`` / ``ANTHROPIC_*`` / ``OPENAI_*`` and other
    operator secrets never reach a remote-code process. A name with a credential
    word (``API_KEY``, ``SECRET``, ``TOKEN``, … as a whole ``_``-separated word) is
    dropped even when a prefix matches, and so is any value holding a URL with
    credentials in it (a private index in ``UV_INDEX_URL``). ``HF_TOKEN`` is the one
    deliberate exception (gated weight downloads), and ``hf_token=False`` drops it too
    for a sidecar whose weights are public.
    ``extra`` names further variables a particular sidecar needs.

    Example:
        >>> env = sidecar_env({"PATH": "/bin", "OPENRAL_REASONER_API_KEY": "sk", "X": "1"})
        >>> env
        {'PATH': '/bin'}
    """
    wanted = _SIDECAR_ENV_NAMES.union(extra)
    if not hf_token:
        wanted -= _HF_TOKEN_NAMES

    def allowed(name: str) -> bool:
        if name in wanted:
            return True
        upper = name.upper()
        if _CREDENTIAL_NAME.search(upper):
            return False
        return name.startswith(_SIDECAR_ENV_PREFIXES)

    return {k: v for k, v in environ.items() if allowed(k) and not _URL_USERINFO.search(v)}


def scrub_environ(*, hf_token: bool = True) -> None:
    """Restrict this process's ``os.environ`` to the ``sidecar_env`` allowlist, in place.

    A ``tools/<name>_sidecar.py`` boot helper calls it first thing, so the venv
    installs it runs (third-party build code) and the server it ``exec``s inherit
    no operator credentials, however the helper was launched (auto-spawned by an
    adapter or by hand).
    """
    kept = sidecar_env(os.environ, hf_token=hf_token)
    os.environ.clear()
    os.environ.update(kept)


def spec_marker(spec: Sequence[str] | None) -> str:
    """Sentinel content identifying the dependency ``spec`` a venv was built from.

    A digest — not the spec itself — so a lockfile's whole text can be keyed on
    without writing it into the venv. ``None`` keeps the historical opaque
    ``ok`` marker, for callers whose install recipe has no stable spec to hash.
    """
    if spec is None:
        return "ok\n"
    digest = hashlib.sha256()
    for part in spec:
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return f"{digest.hexdigest()}\n"


def venv_matches_spec(
    venv: Path, spec: Sequence[str] | None, sentinel_name: str = ".deps-installed"
) -> bool:
    """Whether ``venv``'s sentinel says it was provisioned from exactly ``spec``.

    The check ``ensure_pip_venv`` runs before reusing a venv, shared so a caller
    that only *resolves* an existing venv (no provisioning) applies the same rule.
    """
    sentinel = venv / sentinel_name
    return sentinel.is_file() and sentinel.read_text(encoding="utf-8") == spec_marker(spec)


def ensure_pip_venv(
    *,
    label: str,
    home: Path,
    python: str,
    install: Callable[[str, Path], None],
    override: str | None = None,
    override_env: str | None = None,
    sentinel_name: str = ".deps-installed",
    spec: Sequence[str] | None = None,
) -> Path:
    """Create, reuse, or repair a ``<home>/.venv`` on ``python``, populated by ``install``.

    Returns the venv's ``python``. Shared provisioning order for the
    *pip-installable* sidecars (LocateAnything
    detector, Qwen scene-VLM, Isaac auto-provision) — distinct from
    ``run_sidecar``, which clones + execs a 3.10 policy venv:

    1. An explicit ``override`` venv path (e.g. a ``--venv`` CLI arg) or the
       ``override_env`` environment variable points at an existing venv to reuse
       verbatim — the operator-provided escape hatch. Raises ``SystemExit`` if
       that path has no ``bin/python``.
    2. An already-provisioned ``<home>/.venv`` whose sentinel matches ``spec``
       is reused as-is.
    3. Otherwise ``uv venv --python <python>`` creates it (when absent) and
       ``install`` runs; the sentinel is written only on success, so an
       interrupted install is retried rather than silently treated as done.

    ``spec`` is the dependency spec ``install`` will apply — the pinned
    requirement strings, or a lockfile's text. It is hashed into the sentinel
    (``spec_marker``) so that **correcting a pin repairs existing venvs**:
    a sentinel written from a different spec (or from the pre-digest ``ok``
    marker) no longer counts as provisioned, and ``install`` re-runs. Without
    it a venv is frozen at whatever it first resolved, with no supported way to
    pick up a dependency fix short of deleting it — which is how an Isaac venv
    kept an ``nvidia-nvjitlink-cu12`` too old for its own prebundled cusparse
    long after the pin was raised (issue #89). Pass ``None`` only when the
    caller has no stable spec (e.g. an injected custom ``install``).

    ``install`` receives ``(uv_path, venv_python)`` and is responsible for the
    actual ``uv pip install`` (typically ``--require-hashes -r <lockfile>``).
    """
    resolved = override or (os.environ.get(override_env) if override_env else None)
    if resolved:
        py = Path(resolved).expanduser() / "bin" / "python"
        if not py.exists():
            raise SystemExit(
                f"{override_env or 'override'} points at {resolved!r} but {py} does not exist"
            )
        print(f"[{label}] reusing operator-provided venv at {resolved}", flush=True)
        return py
    uv = ensure_uv()
    venv = home / ".venv"
    py = venv / "bin" / "python"
    sentinel = venv / sentinel_name
    marker = spec_marker(spec)
    if py.exists():
        if venv_matches_spec(venv, spec, sentinel_name):
            print(f"[{label}] reusing venv at {venv}", flush=True)
            return py
        why = "incomplete" if not sentinel.exists() else "stale (dependency spec changed)"
        print(f"[{label}] repairing {why} venv at {venv}", flush=True)
        install(uv, py)
        sentinel.write_text(marker)
        return py
    home.mkdir(parents=True, exist_ok=True)
    run_cmd(label, [uv, "venv", str(venv), "--python", python])
    install(uv, py)
    sentinel.write_text(marker)
    return py


def make_isolated_env(venv: Path) -> dict[str, str]:
    """Build the environment for the sidecar interpreter.

    Drops the workspace ``PYTHONPATH`` / ``PYTHONHOME`` (their 3.12 wheels would
    shadow the 3.10 venv and crash ``import transformers`` on a regex ABI
    mismatch), keeps only the ``sidecar_env`` allowlist (no operator
    credentials reach the remote-code server), points at the venv, and
    disables torch.compile / inductor (which stalls post-load on small GPUs).
    The caller follows with ``exec_server``.

    Also defaults the CUDA caching-allocator to ``expandable_segments:True``.
    On an 8 GB-class GPU the sidecar's 3B checkpoint load (NF4 quant peak via
    bitsandbytes) co-exists with the main process's sim render context (LIBERO
    robosuite EGL / Isaac RTX); without expandable segments the allocator
    reserves over-large contiguous blocks and the load is OOM-killed mid-shard
    (observed as ``rldx_sidecar_died_during_boot returncode=-9`` in
    ``openral benchmark run`` — the suite path doesn't export the var the way
    the ``benchmark scene`` smoke wrapper did). Set here so every sidecar boot
    gets it regardless of how ``openral`` was launched; an explicit caller value
    wins, and a Jetson gets none (``default_expandable_segments``).

    Finally, points ``TRITON_PTXAS_PATH`` at a pip-installed CUDA ``ptxas``
    (``venv_ptxas``) when the venv ships one. Triton bundles its own ``ptxas``,
    and triton 3.5.1's is CUDA 12.8, whose newest target is ``sm_120``. On a
    GB10 (``sm_121``) or Jetson Thor (``sm_110``) that makes *every* Triton
    kernel fail to compile — even a three-line ``tl.store`` — with::

        ptxas fatal: Value 'sm_121a' is not defined for option 'gpu-name'
        ptxas fatal: Value 'sm_110a' is not defined for option 'gpu-name'

    A sidecar that installs ``nvidia-cuda-nvcc`` 13.x gets a ``ptxas`` that
    knows both, and this redirects Triton onto it. Deliberately resolved from
    inside the venv rather than from ``/usr/local/cuda``: the host toolkit may
    be absent or a different version, and the venv is the thing we pin. A
    no-op wherever that wheel isn't installed (all x86_64 sidecars today), so
    it cannot perturb the validated x86_64 path.
    """
    env = sidecar_env(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = f"{venv / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    env.setdefault("TORCH_COMPILE_DISABLE", "1")
    env.setdefault("TORCHINDUCTOR_DISABLE", "1")
    default_expandable_segments(env, var=alloc_conf_var(venv_torch_version(venv)))
    ptxas = venv_ptxas(venv)
    if ptxas is not None:
        env.setdefault("TRITON_PTXAS_PATH", str(ptxas))
    return env


def alloc_conf_var(torch_version: str | None) -> str:
    """Return the allocator-config env var name that ``torch_version`` reads.

    torch renamed ``PYTORCH_CUDA_ALLOC_CONF`` to ``PYTORCH_ALLOC_CONF`` in 2.9;
    the old spelling still works there but logs a deprecation warning on every
    process start. Setting *both* — the repo's previous approach — is safe but
    guarantees that warning forever, so pick the one the target torch actually
    wants. Sidecars deliberately span a wide torch range (LingBot ``--variant
    v1`` is held at 2.7.1 by ``lerobot==0.4.2``, upstream-locked sidecars bring
    their own; every other pin this repo owns is 2.9.1), which is why this is a lookup
    rather than a constant.

    ``None`` (torch not installed, or an unparseable version) falls back to the
    old spelling: it is understood by every torch that has ever read either
    name, so the worst case is the warning we are trying to remove, never a lost
    allocator setting.
    """
    if torch_version is None:
        return "PYTORCH_CUDA_ALLOC_CONF"
    try:
        major, minor = (int(part) for part in torch_version.split(".")[:2])
    except ValueError:
        return "PYTORCH_CUDA_ALLOC_CONF"
    return "PYTORCH_ALLOC_CONF" if (major, minor) >= (2, 9) else "PYTORCH_CUDA_ALLOC_CONF"


def installed_alloc_conf_var() -> str:
    """``alloc_conf_var`` for the torch installed in *this* interpreter.

    For in-process policies (MolmoAct2, OpenVLA, the reward monitors), which set
    the allocator config on themselves rather than on a child. Read from
    metadata rather than ``torch.__version__`` so importing this module never
    drags torch in.
    """
    try:
        return alloc_conf_var(importlib.metadata.version("torch"))
    except importlib.metadata.PackageNotFoundError:
        return alloc_conf_var(None)


def default_expandable_segments(
    env: MutableMapping[str, str] | None = None, *, var: str | None = None
) -> None:
    """Default a CUDA allocator config to expandable segments, except on Jetson.

    The one place OpenRAL turns ``expandable_segments:True`` on. ``env`` is the
    environment to edit: ``None`` means this process, which must call before its
    first CUDA allocation; a mapping means a child's environment. ``var`` is the
    allocator variable the target torch reads. It defaults to the one for the
    torch installed here; a child on another venv's torch passes
    ``alloc_conf_var(venv_torch_version(venv))``. An operator-set value is kept.

    Skipped on a Tegra host: torch's expandable path queries NVML GPU-fabric
    info, which the Jetson iGPU cannot answer (lab AGX Orin, torch 2.13+cu130,
    2026-09-22: ``Expected NVML_SUCCESS == ... nvmlDeviceGetGpuFabricInfoV_``),
    and unified memory leaves no fragmentation headroom to recover anyway.

    Example:
        >>> env: dict[str, str] = {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"}
        >>> default_expandable_segments(env, var="PYTORCH_ALLOC_CONF")
        >>> env["PYTORCH_ALLOC_CONF"]
        'max_split_size_mb:128'
    """
    if gpu.is_tegra_host():
        return
    target = os.environ if env is None else env
    target.setdefault(var or installed_alloc_conf_var(), "expandable_segments:True")


def venv_torch_version(venv: Path) -> str | None:
    """Return the torch version installed in ``venv``, or ``None`` if absent.

    Read from the ``.dist-info`` directory name rather than by importing torch:
    this runs in the *parent* interpreter, which generally cannot import the
    sidecar's torch at all (different Python minor, different ABI), and importing
    it would cost seconds even where it could.
    """
    for lib in sorted(venv.glob("lib/python3.*/site-packages")):
        for dist in lib.glob("torch-*.dist-info"):
            version = dist.name.removeprefix("torch-").removesuffix(".dist-info")
            # Strip any local version tag (`2.9.1+cu128` → `2.9.1`).
            return version.split("+", 1)[0]
    return None


def torch_backend(machine: str | None = None) -> str:
    """Return the ``uv pip install --torch-backend`` value for a sidecar venv.

    ``cu130`` on aarch64, ``cu128`` everywhere else. Jetson Thor is ``sm_110``,
    and the ``cu128`` wheels carry neither ``sm_110`` SASS nor a ``compute_*``
    entry to JIT from, so every CUDA op fails there ("no kernel image is
    available"); ``cu130`` carries ``sm_110`` and still runs GB10 (``sm_121``).
    x86_64 keeps ``cu128``, the stack every sidecar was validated on. Mirrors
    the root ``pyproject.toml`` aarch64 routing; see
    ``docs/reference/aarch64-support.md``.

    Args:
        machine: ``platform.machine()``-style arch string; ``None`` reads this host's.

    Example:
        >>> torch_backend("aarch64"), torch_backend("x86_64")
        ('cu130', 'cu128')
    """
    return "cu130" if (machine or platform.machine()) == "aarch64" else "cu128"


def venv_ptxas(venv: Path) -> Path | None:
    """Return the pip-installed CUDA ``ptxas`` inside ``venv``, if present.

    Knows both wheel layouts: ``nvidia-cuda-nvcc`` 13.x installs
    ``nvidia/cu13/bin/ptxas``, ``nvidia-cuda-nvcc-cu12`` installs
    ``nvidia/cuda_nvcc/bin/ptxas``. The CUDA 13 one wins when both are present —
    it is the only one that targets Jetson Thor (``sm_110``).

    Split out of ``make_isolated_env`` so a sidecar that execs by some other
    route — or a test — can ask the same question. Returns ``None`` when no
    such wheel is installed, which is the normal case on x86_64.
    """
    for rel in ("nvidia/cu13/bin/ptxas", "nvidia/cuda_nvcc/bin/ptxas"):
        for lib in sorted(venv.glob("lib/python3.*/site-packages")):
            candidate = lib / rel
            if candidate.is_file():
                return candidate
    return None


def exec_server(venv: Path, wrapper: Path, env: dict[str, str]) -> None:
    """Replace this process with the sidecar venv's python running ``wrapper``.

    Uses ``os.execvpe`` so signals (Ctrl-C) reach the server directly. Does not
    return.
    """
    py = str(venv / "bin" / "python")
    os.execvpe(py, [py, str(wrapper)], env)


def build_parser(
    *,
    description: str,
    default_home: Path,
    default_embodiment_tag: str,
    model_help: str,
    quant_help: str,
) -> argparse.ArgumentParser:
    """Construct the shared sidecar CLI (``--model/--port/--quantization/...``)."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", required=True, help=model_help)
    p.add_argument("--port", type=int, default=5555, help="ZMQ port to bind (default 5555).")
    p.add_argument(
        "--quantization", choices=("none", "nf4", "int8"), default="nf4", help=quant_help
    )
    p.add_argument(
        "--embodiment-tag",
        default=default_embodiment_tag,
        help="EmbodimentTag passed to the server (drives the modality config — "
        "video / state / action / language keys + horizons).",
    )
    p.add_argument(
        "--home",
        type=Path,
        default=default_home,
        help=f"Sidecar work directory (default {default_home}).",
    )
    return p


def run_sidecar(
    *,
    label: str,
    family: str,
    repo_url: str,
    repo_sha: str,
    args: argparse.Namespace,
    install_deps: Callable[..., Path],
    make_wrapper: Callable[..., Path],
) -> int:
    """Orchestrate a sidecar boot: ensure uv → clone → install → wrapper → exec.

    ``family`` (``"rldx"`` / ``"gr00t"``) is recorded — together with the
    checkpoint, embodiment tag, and quantization — in the sidecar identity
    file so the adapter can verify a pre-existing sidecar before reusing it.
    ``install_deps(source, uv, quantization) -> venv`` and
    ``make_wrapper(work, source, args) -> wrapper_path`` are the per-family
    callbacks. ``repo_sha`` pins the upstream commit (``ensure_source``).
    Does not return (``exec_server`` replaces the process); the ``return 0``
    is for type-checkers only.
    """
    # The clone's build code (`uv sync` in install_deps) runs here, before the
    # server: no operator credential may reach it either.
    scrub_environ()
    uv = ensure_uv()
    work: Path = args.home
    source = ensure_source(label, work, repo_url, repo_sha)
    venv = install_deps(source=source, uv=uv, quantization=args.quantization)
    wrapper = make_wrapper(work=work, source=source, args=args)
    # Stamp the identity record before exec: the server binds the port within
    # the same process (execvpe keeps the PID), so by the time the adapter's
    # ping succeeds this file is already in place. Another launcher for the same
    # port may write its own over it: the server carries this one along, too.
    record = write_sidecar_identity(
        port=int(args.port),
        family=family,
        model=str(args.model),
        embodiment_tag=str(args.embodiment_tag),
        quantization=str(args.quantization),
    )
    print(
        f"[{label}] launching server: model={args.model} port={args.port} "
        f"quant={args.quantization} embodiment={args.embodiment_tag}",
        flush=True,
    )
    env = make_isolated_env(venv)
    env[_SIDECAR_RECORD_ENV] = record
    exec_server(venv, wrapper, env)
    return 0  # unreachable — execvpe replaced the process

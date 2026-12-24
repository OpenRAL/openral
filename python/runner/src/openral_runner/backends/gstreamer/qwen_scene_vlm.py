"""Scene-VLM backend backed by the Qwen3.5-4B sidecar.

``Qwen/Qwen3.5-4B`` is a natively-multimodal vision-language model that, given
an RGB image and a natural-language question, returns a free-text answer. It
powers the reasoner's read-only ``query_scene`` tool — open-ended scene-state
verification ("has the robot grasped the mug?", "is the task complete?",
"did we drop the object?").

The model runs in an isolated sidecar process (bf16 open; the NF4 variant under
OpenRAL Pro, ADR-0139)
(``tools.qwen_vlm_sidecar``) for dependency / VRAM isolation; this backend is
the ZMQ client. It mirrors the lifecycle of
``LocateAnythingDetector``
(lazy connect, auto-spawn, teardown only the child we started) but its result is
*text*, not ``ObjectsMetadata`` — a scene VLM is a reasoning
aid, not a localizer (use the detector for boxes).
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import time
from pathlib import Path

from openral_core import RSkillManifest
from openral_core.exceptions import ROSConfigError
from openral_rskill.loader import check_deployment_license
from openral_rskill.quantization_gate import (
    manifest_weights_source,
    require_finished_check,
    runtime_dtype_for_manifest,
    sidecar_token_for_dtype,
)

from ._zmq_sidecar import ZmqSidecarMixin


def _find_sidecar_script() -> Path:
    """Locate ``tools/qwen_vlm_sidecar.py`` (env override or repo walk)."""
    override = os.environ.get("OPENRAL_QWEN_VLM_SIDECAR")
    if override:
        return Path(override)
    for parent in Path(__file__).resolve().parents:
        cand = parent / "tools" / "qwen_vlm_sidecar.py"
        if cand.exists():
            return cand
    raise ROSConfigError(
        "could not locate tools/qwen_vlm_sidecar.py; set OPENRAL_QWEN_VLM_SIDECAR to its path"
    )


class QwenSceneVlm(ZmqSidecarMixin):
    """ZMQ client + auto-managed lifecycle for the Qwen3.5-4B scene-VLM sidecar.

    Ping the server, auto-spawn the sidecar if it isn't already up, and tear
    down only the child we started.
    """

    def __init__(
        self,
        *,
        model_id: str,
        weights_source: str | None = None,
        host: str = "127.0.0.1",
        port: int = 5759,
        auto_spawn: bool = True,
        boot_timeout_s: float = 1200.0,
        request_timeout_s: float = 180.0,
        max_side: int = 1024,
        max_new_tokens: int | None = None,
        quantization: str = "none",
    ) -> None:
        """Store config; connection to the sidecar is deferred to first query().

        ``quantization`` is the sidecar's ``--quantization`` token: ``none`` loads
        ``weights_source`` at bf16, ``nf4`` loads it 4-bit (OpenRAL Pro, ADR-0123).
        """
        self._model_id = model_id
        self._weights_source = weights_source or model_id
        self._quantization = quantization
        self._host = host
        self._port = port
        self._auto_spawn = auto_spawn
        self._boot_timeout_s = boot_timeout_s
        self._max_side = max_side
        self._max_new_tokens = max_new_tokens
        self._request_timeout_ms = int(request_timeout_s * 1000)
        # Connection is established lazily on first query() so construction is
        # cheap and side-effect-free — the dispatch path and tests can build the
        # backend without a running sidecar or a GPU. `Any` because pyzmq attrs
        # aren't typed under strict (mirrors the LocateAnything backend).
        self._zmq = None
        self._ctx = None
        self._sock = None
        self._child: subprocess.Popen[bytes] | None = None

    def warm_up(self) -> None:
        """Connect to (or spawn) the sidecar now rather than on the first query.

        Spark R225 (2026-10-22): the first query spawned and loaded the model, longer than
        the completion check's hold could wait.
        """
        self._ensure_ready()

    # -- wire ---------------------------------------------------------------

    def _ensure_ready(self) -> None:
        """Connect to the sidecar (spawning it if needed) on first use."""
        if self._sock is not None:
            self._recheck_after_timeout()
            return
        # Before connecting: a sidecar that already runs has these weights loaded.
        self._weights_source = require_finished_check(
            self._weights_source, what=f"rSkill {self._model_id!r}"
        )
        try:
            import zmq  # type: ignore[import-not-found,import-untyped,unused-ignore]  # noqa: PLC0415 — lazy: keep zmq off the module import path
        except ImportError as exc:  # pragma: no cover — env-provisioning guard
            raise ROSConfigError(
                "Qwen scene VLM needs the ZMQ + msgpack sidecar client; "
                "install it with `uv sync --group qwen-vlm` (provides pyzmq + msgpack)."
            ) from exc

        self._zmq = zmq
        self._ctx = zmq.Context.instance()
        self._connect()
        if not self._try_ping():
            if not self._auto_spawn:
                self._disconnect()
                raise ROSConfigError(
                    f"no Qwen scene-VLM sidecar at tcp://{self._host}:{self._port} "
                    "and auto_spawn=False"
                )
            try:
                self._spawn_and_wait(self._boot_timeout_s)
            except BaseException:
                # Neither its socket nor the child outlives a failed boot: the next call
                # would use whatever answers on the port by then without a check.
                self.close()
                raise
        self._require_sidecar_identity(
            "Qwen scene-VLM", model=self._weights_source, quantization=self._quantization
        )

    def _spawn_and_wait(self, boot_timeout_s: float) -> None:
        import sys  # noqa: PLC0415 — lazy: only needed on the auto-spawn path

        script = _find_sidecar_script()
        cmd = [
            sys.executable,
            str(script),
            "--host",
            self._host,
            "--port",
            str(self._port),
            "--model",
            self._weights_source,
            "--max-side",
            str(self._max_side),
            "--quantization",
            self._quantization,
        ]
        print(f"[qwen-vlm] spawning sidecar: {' '.join(cmd)}", flush=True)
        self._child = subprocess.Popen(cmd)
        deadline = time.monotonic() + boot_timeout_s
        while time.monotonic() < deadline:
            if self._child.poll() is not None:
                raise ROSConfigError(
                    f"Qwen scene-VLM sidecar exited early (code {self._child.returncode})"
                )
            if self._try_ping():
                print("[qwen-vlm] sidecar ready", flush=True)
                return
            time.sleep(2.0)
        raise ROSConfigError(f"Qwen scene-VLM sidecar not ready within {boot_timeout_s}s")

    # -- public api ---------------------------------------------------------

    def query(self, frame_bgr: bytes, width: int, height: int, question: str) -> str:
        """Ask ``question`` about a raw BGR frame; return the VLM's text answer.

        Args:
            frame_bgr: Raw BGR888 bytes (``height * width * 3``).
            width: Frame width in pixels.
            height: Frame height in pixels.
            question: Natural-language question about the scene.

        Returns:
            The model's free-text answer (whitespace-stripped).

        Raises:
            ROSConfigError: If the question is empty or the sidecar errors.
        """
        if not question.strip():
            raise ROSConfigError("scene query question must be non-empty")

        import numpy as np  # noqa: PLC0415 — lazy: keep numpy/PIL off the import path
        from PIL import Image  # noqa: PLC0415

        self._ensure_ready()

        arr = np.frombuffer(frame_bgr, dtype=np.uint8).reshape(height, width, 3)
        rgb = arr[:, :, ::-1]  # BGR -> RGB
        buf = io.BytesIO()
        Image.fromarray(rgb, "RGB").save(buf, format="PNG")

        req: dict[str, object] = {
            "op": "query",
            "image": buf.getvalue(),
            "question": question.strip(),
            "max_side": self._max_side,
        }
        # None = the sidecar's own budget (1024: thinking is on, a trace measured ~801
        # tokens). A 256 sent with every request overrode it and truncated every answer
        # (Spark R230, 2026-10-22: "Qwen hit the 256-token ceiling").
        if self._max_new_tokens is not None:
            req["max_new_tokens"] = self._max_new_tokens
        reply = self._rpc(req)
        if not reply.get("ok"):
            raise ROSConfigError(f"Qwen scene-VLM sidecar error: {reply.get('error')}")
        return str(reply["answer"]).strip()

    def close(self) -> None:
        """Close the socket and terminate the sidecar if we spawned it."""
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        if self._child is not None and self._child.poll() is None:
            with contextlib.suppress(Exception):
                self._rpc({"op": "shutdown"}, recv_timeout_ms=2000)
            try:
                self._child.terminate()
                self._child.wait(timeout=10)
            except Exception:  # best-effort teardown; escalate to kill
                self._child.kill()
            self._child = None


def build_scene_vlm(
    manifest: RSkillManifest,
    *,
    host: str = "127.0.0.1",
    port: int = 5759,
) -> QwenSceneVlm:
    """Build a ``QwenSceneVlm`` from a ``kind: "vlm"`` rSkill manifest.

    Args:
        manifest: A validated rSkill manifest with ``kind == "vlm"``.
        host: Sidecar host to connect to.
        port: Sidecar port to connect to.

    Returns:
        A lazily-connecting ``QwenSceneVlm`` (no sidecar spawned until the
        first ``QwenSceneVlm.query``).

    Raises:
        ROSConfigError: If the manifest is not ``kind == "vlm"``, or a commercial
            deployment may not load the weights' license.
    """
    if manifest.kind != "vlm":
        raise ROSConfigError(
            f"build_scene_vlm requires kind='vlm', got {manifest.kind!r} for {manifest.name!r}"
        )
    check_deployment_license(manifest)
    # ADR-0123/0139: bf16 open, the int4 variant (its own NF4 pack) under Pro.
    dtype = runtime_dtype_for_manifest(manifest)
    # The checkpoint for that dtype: the upstream weights at bf16, the variant's
    # pinned pack at int4 (the sidecar server loads a pre-quantized config directly).
    # Any ``@rev`` pin is kept: the sidecar server passes it as ``revision=`` to every loader.
    weights_source = manifest_weights_source(manifest, dtype)
    return QwenSceneVlm(
        model_id=manifest.name,
        weights_source=weights_source,
        host=host,
        port=port,
        quantization=sidecar_token_for_dtype(dtype, what=f"rSkill {manifest.name!r}"),
    )

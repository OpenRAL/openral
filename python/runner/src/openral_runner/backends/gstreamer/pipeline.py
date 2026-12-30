"""GStreamer pipeline-string builder + platform detection.

Import-safe on hosts without GStreamer or PyGObject: never imports ``gi`` at
module load. Responsibilities:

1. Detect the NVIDIA platform (``Platform``) via ``/etc/nv_tegra_release``
   and ``gst-inspect-1.0`` probes for ``nvarguscamerasrc`` (Tegra) /
   ``nvh264dec`` (desktop NVIDIA).
2. Build a pipeline string from a typed ``PipelineSpec``, selecting
   source / decoder / converter elements per platform.
3. Ensure the trailing ``appsink`` carries a known name (default
   ``bh_sink``) via ``Gst.Bin.get_by_name``.

Output is fed verbatim to ``Gst.parse_launch`` in the reader; the pure-Python
string builder is unit-testable without NVIDIA plugins or PyGObject.
"""

from __future__ import annotations

import functools
import re
import shutil
import subprocess
from enum import Enum
from typing import Final

from openral_core.exceptions import ROSSafetyViolation
from openral_core.gpu import is_tegra_host
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "LEAKY_BRANCH_QUEUE",
    "TEE_NAME",
    "PipelineSpec",
    "Platform",
    "Source",
    "bgr_convert_chain",
    "build_pipeline_string",
    "detect_platform",
    "ensure_appsink_name",
    "inspect_element_present",
    "leaky_branch",
    "nvmm_convert_element",
    "nvmm_reader_missing",
    "packed_rows",
]


# Default name attached to the trailing appsink so the reader can look it up
# via Gst.Bin.get_by_name without parsing the string back.
_DEFAULT_APPSINK_NAME: Final[str] = "bh_sink"

# Name of the per-camera ``tee`` that fans the decoded / GPU-uploaded frame to
# the policy leg and every optional leg. This tee is the **perception-bus
# attach point**: the runtime ``TeeManager`` looks it up by name via
# ``Gst.Bin.get_by_name`` to request pads for reasoner-activated consumers (the
# object detector now, VLAs later) at runtime. Exported so that module can
# reference the same name the static builder emits.
TEE_NAME: Final[str] = "openral_cam_tee"

# Per-branch leaky queue. Every tee branch is prefixed with this so a slow or
# crashing consumer drops its own frames rather than backpressuring the policy
# leg (isolation invariant). Defined once and shared by the static
# builder (``leaky_branch``) and the runtime ``TeeManager`` so a dynamically
# attached branch carries the identical isolation policy.
LEAKY_BRANCH_QUEUE: Final[str] = "queue leaky=downstream max-size-buffers=2"


def leaky_branch(elements: str, *, tee_name: str = TEE_NAME) -> str:
    """Return one ``tee`` branch: ``<tee>. ! <leaky queue> ! <elements>``.

    The single definition of the per-branch isolation policy (a
    ``leaky=downstream`` queue) so the static pipeline builder and
    the runtime ``TeeManager`` construct branches identically — a
    stalled consumer drops its own frames instead of stalling the policy leg.

    Args:
        elements: The branch body downstream of the leaky queue (e.g. an
            ``appsink``, or a ``nvvidconv ! ... ! appsink`` chain).
        tee_name: Name of the upstream ``tee`` to branch from. Defaults to
            ``TEE_NAME``.

    Returns:
        A pipeline-string fragment beginning ``<tee_name>. ! queue ...``.

    Example:
        >>> leaky_branch("appsink name=bh_sink", tee_name="t")
        't. ! queue leaky=downstream max-size-buffers=2 ! appsink name=bh_sink'
    """
    return f"{tee_name}. ! {LEAKY_BRANCH_QUEUE} ! {elements}"


# Timeout for the gst-inspect-1.0 probe. The tool returns in well under a
# second on a warm host; the timeout exists to keep an unhealthy plugin
# registry from hanging tests.
_GST_INSPECT_TIMEOUT_S: Final[float] = 5.0

# The two NVMM-aware colour converters, named once because the choice between
# them is load-bearing for caps negotiation (see ``bgr_convert_chain``).
_NVVIDEOCONVERT: Final[str] = "nvvideoconvert"  # DeepStream
_NVVIDCONV: Final[str] = "nvvidconv"  # Tegra / L4T multimedia stack
_VIDEOCONVERT: Final[str] = "videoconvert"  # stock, system memory / CPU

# ``nvvidconv`` cannot emit packed 3-byte ``BGR``; ``BGRx`` is the closest
# format it does advertise and is a plain byte-drop away from ``BGR``.
_NVVIDCONV_BGR_BRIDGE_FORMAT: Final[str] = "BGRx"


class Platform(str, Enum):
    """The kind of host the runner is executing on.

    ``TEGRA`` (Jetson / Spark): L4T multimedia stack — ``nvarguscamerasrc``
    (MIPI CSI), ``nvv4l2decoder`` (H.264/HEVC), ``nvvidconv`` (NVMM-aware
    colour convert). Buffers are ``video/x-raw(memory:NVMM)``, liftable to
    CUDA zero-copy via ``libnvbufsurface.so``.

    ``NVIDIA_DEEPSTREAM``: x86_64 with DeepStream (the OpenRAL Pro image,
    ``docker/Dockerfile.x86-pro`` FROMs ``openral:x86`` + DeepStream/NVMM/TensorRT,
    tagged ``openral:x86-deepstream-latest``). Detected by **both**
    ``nvjpegdec`` and ``nvvideoconvert`` present. ``nvjpegdec`` decodes MJPG
    directly into ``video/x-raw(memory:NVMM)`` (only the compressed JPEG
    crosses PCIe); ``nvvideoconvert`` colour-converts on-GPU; the appsink
    receives NVMM buffers lifted to a CUDA device pointer via
    ``libnvbufsurface.so``.

    ``NVIDIA_DESKTOP``: x86_64 with an NVIDIA GPU and
    ``gstreamer1.0-plugins-bad`` ``nvcodec`` (``nvh264dec``, ``nvh264enc``,
    ``cudaupload``/``cudadownload``) but no DeepStream, hence no
    ``nvvideoconvert``. ``_build_convert`` falls back to stock
    ``videoconvert``; no element in the reader pipeline produces
    ``memory:NVMM`` caps.

    ``CPU_ONLY``: stock GStreamer plugins only, system memory, no NVMM path.
    """

    TEGRA = "tegra"
    NVIDIA_DEEPSTREAM = "nvidia_deepstream"
    NVIDIA_DESKTOP = "nvidia_desktop"
    CPU_ONLY = "cpu_only"


class Source(str, Enum):
    """What kind of upstream feeds the pipeline.

    The ``Source`` selects the head element of the pipeline; the
    ``Platform`` selects which NVIDIA-accelerated variant of
    decoder / converter follows it.
    """

    USB = "usb"
    """``/dev/videoN`` v4l2 device — USB webcam or capture card."""

    CSI = "csi"
    """Jetson MIPI CSI camera via ``nvarguscamerasrc`` (Tegra only)."""

    RTSP = "rtsp"
    """Network camera over RTSP."""

    FILE = "file"
    """A media file on disk (mostly for offline replay / regression tests)."""

    TESTSRC = "testsrc"
    """``videotestsrc`` — synthetic frames; runs anywhere, no hardware."""


class PipelineSpec(BaseModel):
    """Validated description of a GStreamer ingest pipeline.

    A ``PipelineSpec`` is a *structured* alternative to passing a
    raw GStreamer pipeline string through
    ``SensorReaderConfig.backend_params["pipeline"]``. The reader's
    factory accepts either form: when the YAML supplies ``pipeline``
    directly the string is passed through (with the appsink name
    ensured); when the YAML supplies ``source / device / ...`` we
    materialise a ``PipelineSpec`` and build the string here.

    Args:
        source: The upstream element family (see ``Source``).
        device: Source-specific device locator. ``int`` for v4l2 device
            indices, ``str`` for paths (``/dev/video0``, ``/path/to/file.mp4``,
            ``rtsp://...``, etc.). Ignored when ``source == TESTSRC``.
        width: Negotiated frame width in pixels. ``None`` lets the source
            element pick its default.
        height: Negotiated frame height in pixels. ``None`` lets the source
            element pick its default.
        fps: Capture / framerate hint forwarded to the source.
        encoded: ``True`` when the upstream stream is compressed
            (H.264 / HEVC, e.g. typical USB-UVC H.264 or RTSP). Drives
            decoder selection.
        jpeg: ``True`` when the USB camera delivers MJPG (the common
            UVC compressed mode; e.g. the icspring wrist cam exposes no
            raw modes at all). Inserts an ``image/jpeg`` capsfilter +
            JPEG decoder after ``v4l2src``: ``nvjpegdec`` on
            ``Platform.NVIDIA_DEEPSTREAM`` (decodes straight into
            NVMM), stock ``jpegdec`` elsewhere. USB source
            only; mutually exclusive with ``encoded``.
        enable_nvmm: Hint to keep frames in ``memory:NVMM`` caps for
            NVMM→CUDA handoff. Honored only when the platform is
            ``Platform.TEGRA`` or ``Platform.NVIDIA_DESKTOP``.
        enable_ros_tee: When ``True``, the builder inserts a ``tee`` so
            a second branch can feed a ROS 2 publisher (commit #4).
        enable_event_tee: When ``True``, the builder adds a third
            ``tee`` branch terminating in ``event_appsink_name``. The
            event branch lifts frames to system memory and rate-limits
            via ``videorate`` to ``event_rate_hz``; the
            ``PerceptionEventPublisher`` runs
            detectors on its samples and publishes
            ``PromptStamped`` on ``/openral/perception/<kind>``. Policy
            and event legs share the ``cuda_context`` shared CUDA
            context singleton, per the shared CUDA context design
            (now living in the private OpenRAL Pro plugin).
        appsink_name: Name attached to the openral appsink for
            ``Gst.Bin.get_by_name``. Defaults to ``bh_sink``.
        ros_appsink_name: Name attached to the ROS-side appsink (when
            ``enable_ros_tee`` is ``True``). Defaults to ``ros_sink``.
        event_appsink_name: Name attached to the event-leg appsink (when
            ``enable_event_tee`` is ``True``). Defaults to
            ``event_sink``.
        event_rate_hz: Maximum framerate on the event branch in Hz. The
            event leg is for vision events (motion, scene change,
            objects, OCR) and runs at a fraction of the policy rate so
            CPU detectors keep up. Defaults to 5 Hz, matching the
            reasoner tick rate.
        max_buffers: ``max-buffers`` property on the appsink. The reader
            wants ``1`` (latest-only) but tests with finite
            ``num-buffers`` may set higher to avoid drop messages.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Source
    device: int | str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: int = Field(default=30, gt=0)
    encoded: bool = False
    jpeg: bool = False
    enable_nvmm: bool = True
    enable_ros_tee: bool = False
    enable_event_tee: bool = False
    appsink_name: str = _DEFAULT_APPSINK_NAME
    ros_appsink_name: str = "ros_sink"
    event_appsink_name: str = "event_sink"
    event_rate_hz: float = Field(default=5.0, gt=0)
    max_buffers: int = Field(default=1, gt=0)

    @field_validator("appsink_name", "ros_appsink_name", "event_appsink_name")
    @classmethod
    def _validate_element_name(cls, value: str) -> str:
        """GStreamer element names are restricted; reject obviously bad ones."""
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]*", value):
            raise ValueError(
                f"appsink name {value!r} is not a valid GStreamer element name; "
                "expected /[A-Za-z_][A-Za-z0-9_-]*/"
            )
        return value

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: int | str | None) -> int | str | None:
        """The locator is spliced into ``parse_launch`` syntax; keep it one plain token.

        Whitespace, ``!``, quotes and backslashes would let a locator end its
        property and add properties or elements (e.g. a ``filesink``) to the graph.
        """
        if isinstance(value, str) and (not value or re.search(r"[\s!\"'\\]", value)):
            raise ValueError(
                f"device {value!r} must be one token without whitespace, '!', quotes "
                "or backslashes (it is a GStreamer launch-syntax property value)"
            )
        return value

    @model_validator(mode="after")
    def _validate_jpeg(self) -> PipelineSpec:
        """``jpeg`` describes a UVC MJPG mode — USB only, and not also H.264."""
        if self.jpeg and self.source is not Source.USB:
            raise ValueError(
                f"jpeg=True requires source=usb (MJPG is a UVC mode), got {self.source}"
            )
        if self.jpeg and self.encoded:
            raise ValueError("jpeg and encoded are mutually exclusive (MJPG vs H.264 upstream)")
        return self


@functools.lru_cache(maxsize=1)
def detect_platform() -> Platform:
    """Detect which NVIDIA platform we are on.

    Order:

    1. If ``/etc/nv_tegra_release`` exists, this is a Tegra host
       (Jetson Nano / NX / AGX / Thor / Spark). Return
       ``Platform.TEGRA``.
    2. Else, if ``gst-inspect-1.0`` reports **both** ``nvjpegdec`` and
       ``nvvideoconvert``, this is an x86 DeepStream install (the
       ``ds-on`` image). Return ``Platform.NVIDIA_DEEPSTREAM``.
    3. Else, if ``gst-inspect-1.0`` reports the ``nvh264dec`` element
       present, this is a desktop NVIDIA host with the ``nvcodec``
       plugin family installed. Return ``Platform.NVIDIA_DESKTOP``.
    4. Otherwise return ``Platform.CPU_ONLY``.

    The result is cached for the lifetime of the Python process via
    ``functools.lru_cache``; platform never changes mid-run.

    Returns:
        The detected ``Platform``.

    Example:
        >>> detect_platform() in {Platform.TEGRA, Platform.NVIDIA_DESKTOP, Platform.CPU_ONLY}
        True
    """
    if is_tegra_host():
        return Platform.TEGRA
    if inspect_element_present("nvjpegdec") and inspect_element_present("nvvideoconvert"):
        return Platform.NVIDIA_DEEPSTREAM
    if inspect_element_present("nvh264dec"):
        return Platform.NVIDIA_DESKTOP
    return Platform.CPU_ONLY


def inspect_element_present(element_name: str) -> bool:
    """Return ``True`` when ``gst-inspect-1.0 <element_name>`` succeeds.

    Used by ``detect_platform`` to probe for ``nvh264dec``,
    ``nvarguscamerasrc``, etc. Falls back to ``False`` when
    ``gst-inspect-1.0`` is not on ``$PATH`` (i.e. GStreamer not
    installed at all).

    Args:
        element_name: GStreamer element factory name.

    Returns:
        ``True`` iff the element is registered with the local GStreamer
        plugin registry.
    """
    if shutil.which("gst-inspect-1.0") is None:
        return False
    try:
        result = subprocess.run(
            ["gst-inspect-1.0", "--exists", element_name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_GST_INSPECT_TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return result.returncode == 0


def nvmm_convert_element() -> str | None:
    """Return the NVMM-aware colour-convert element registered on this host, or ``None``.

    DeepStream (the x86 ``ds-on`` image) provides ``nvvideoconvert``; the Tegra/L4T
    multimedia stack provides ``nvvidconv``. Prefer ``nvvideoconvert`` when present
    (the detector's NVMM aggregator tier is validated in the DeepStream container),
    else ``nvvidconv``. Returns ``None`` when neither is registered — the host has no
    NVMM colour-convert path.

    Example:
        >>> nvmm_convert_element() in {"nvvideoconvert", "nvvidconv", None}
        True
    """
    if inspect_element_present(_NVVIDEOCONVERT):
        return _NVVIDEOCONVERT
    if inspect_element_present(_NVVIDCONV):
        return _NVVIDCONV
    return None


def bgr_convert_chain(convert: str) -> str:
    """Return ``convert`` extended so the chain can emit system-memory ``BGR``.

    The two NVMM-aware converters diverge on system-memory src caps:

    * DeepStream's ``nvvideoconvert`` lists packed 3-byte ``BGR`` — links
      directly, no extra CPU copy.
    * Tegra/L4T ``nvvidconv`` does not. Its system-memory ``video/x-raw`` src
      template on a Jetson AGX Thor (plain L4T, no DeepStream) is::

          {I420, UYVY, YUY2, YVYU, NV12, NV16, NV24, GRAY8, BGRx, RGBA, Y42B, Y444}

      ``BGRx`` is offered, ``BGR`` is not — pinning ``format=BGR`` directly
      fails at ``Gst.parse_launch`` with ``could not link nvvconv0 to <sink>,
      nvvconv0 can't handle caps``. Fix: land on ``BGRx``, let stock
      ``videoconvert`` drop the padding byte.

    Decision is made on the resolved element **name**, matching whichever
    ``nvmm_convert_element`` picked.

    Args:
        convert: The colour-convert element already resolved for this host —
            e.g. the return of ``nvmm_convert_element``, or stock
            ``videoconvert``.

    Returns:
        Either ``convert`` unchanged, or a
        ``<convert> ! video/x-raw,format=BGRx ! videoconvert`` chain. The
        caller appends its own ``! video/x-raw,format=BGR[,...]`` capsfilter
        either way.

    Example:
        >>> bgr_convert_chain("nvvideoconvert")
        'nvvideoconvert'
        >>> bgr_convert_chain("videoconvert")
        'videoconvert'
        >>> bgr_convert_chain("nvvidconv")
        'nvvidconv ! video/x-raw,format=BGRx ! videoconvert'
    """
    if convert == _NVVIDCONV:
        return f"{_NVVIDCONV} ! video/x-raw,format={_NVVIDCONV_BGR_BRIDGE_FORMAT} ! {_VIDEOCONVERT}"
    return convert


def ensure_appsink_name(pipeline: str, name: str = _DEFAULT_APPSINK_NAME) -> str:
    """Inject ``name=<name>`` into the trailing ``appsink`` element if absent.

    The reader (commit #2) looks the appsink up by name via
    ``Gst.Bin.get_by_name``. Users who pass a raw pipeline string in
    YAML often forget to name the appsink; this function rewrites the
    string to add ``name=bh_sink`` so the reader can find it.

    If the pipeline already names its trailing appsink (e.g.
    ``... ! appsink name=my_sink``), the string is returned unchanged
    — the caller is expected to pass the same name to
    ``GStreamerSensorReader`` via ``appsink_name``.

    Args:
        pipeline: GStreamer pipeline string. Must end in an ``appsink``
            element (case-sensitive). A trailing ``!`` separator is
            allowed but not required.
        name: The name to set on the appsink. Validated by
            ``PipelineSpec``.

    Returns:
        The (possibly rewritten) pipeline string.

    Raises:
        ValueError: When the pipeline does not appear to terminate in
            an ``appsink`` element.

    Example:
        >>> ensure_appsink_name("videotestsrc ! videoconvert ! appsink")
        'videotestsrc ! videoconvert ! appsink name=bh_sink'
        >>> ensure_appsink_name("v4l2src ! appsink name=already_named")
        'v4l2src ! appsink name=already_named'
    """
    pipeline = pipeline.strip()
    # Match the last appsink element. ``appsink`` may be followed by
    # whitespace + optional properties, terminated either by end of
    # string or another ``!``. We only touch the *trailing* appsink so
    # an intermediate ``! tee ! ... ! appsink name=ros_sink t. ! ... !
    # appsink`` is handled correctly: the second match is the ral sink.
    match = re.search(r"\bappsink\b([^!]*)$", pipeline)
    if match is None:
        raise ValueError(
            f"Pipeline string must terminate in an 'appsink' element; got: {pipeline!r}"
        )
    tail = match.group(1)
    if re.search(r"\bname\s*=", tail):
        return pipeline
    suffix = f" name={name}"
    insert_at = match.end(1)
    return pipeline[:insert_at] + suffix + pipeline[insert_at:]


def build_pipeline_string(spec: PipelineSpec, platform: Platform | None = None) -> str:
    """Materialise a GStreamer pipeline string from a ``PipelineSpec``.

    Element selection is platform-aware:

    * Source: ``v4l2src`` for USB on every platform; ``nvarguscamerasrc``
      for CSI on Tegra (raises on non-Tegra); ``rtspsrc`` for RTSP;
      ``filesrc`` for file; ``videotestsrc`` for synthetic.
    * Decode: MJPG USB (``spec.jpeg``) → ``image/jpeg`` caps +
      ``nvjpegdec`` (DeepStream tier, decodes straight into NVMM)
      or ``jpegdec`` elsewhere; H.264 (``spec.encoded``) →
      ``nvv4l2decoder`` on Tegra / DeepStream, ``nvh264dec`` on desktop
      NVIDIA, ``avdec_h264`` on CPU-only.
    * Colour convert: ``nvvidconv`` on Tegra; ``nvvideoconvert`` on the
      DeepStream tier (on-GPU, NVMM-native); ``videoconvert`` on desktop
      NVIDIA (open-core bundles no DeepStream — H.264 dec stays on the GPU
      but colour conversion runs on the CPU) and CPU-only. When the leg
      terminates in system-memory ``BGR``, ``nvvidconv`` bridges via
      ``BGRx`` + ``videoconvert`` (it advertises no packed ``BGR``); see
      ``bgr_convert_chain``.
    * Memory: ``video/x-raw(memory:NVMM)`` caps when
      ``spec.enable_nvmm`` AND the platform supports it (Tegra → NV12,
      DeepStream → RGBA); ``video/x-raw`` (system memory) otherwise.
    * ROS tee: when ``spec.enable_ros_tee``, a second branch is inserted
      that lifts NVMM frames to system memory before the ROS-side appsink.

    Args:
        spec: The validated ``PipelineSpec``.
        platform: Override platform detection. Used by tests to force
            CPU-only builds on a Tegra host or vice versa. ``None`` ⇒
            call ``detect_platform``.

    Returns:
        A GStreamer pipeline string. Always terminates in an ``appsink``
        named per ``PipelineSpec.appsink_name``.

    Raises:
        ValueError: When the requested ``source`` is incompatible with
            the platform (e.g. ``CSI`` on ``CPU_ONLY``).

    Example:
        >>> spec = PipelineSpec(source=Source.TESTSRC, fps=30, width=320, height=240)
        >>> out = build_pipeline_string(spec, platform=Platform.CPU_ONLY)
        >>> out.startswith("videotestsrc is-live=true")
        True
        >>> "videoconvert" in out and "appsink name=bh_sink" in out
        True
    """
    if platform is None:
        platform = detect_platform()

    head = _build_head(spec, platform)
    decode = _build_decode(spec, platform)
    convert = _build_convert(spec, platform)
    caps = _build_caps(spec, platform)
    appsink = _build_appsink(spec.appsink_name, max_buffers=spec.max_buffers)

    parts: list[str] = [head]
    if decode:
        parts.append(decode)
    if convert:
        parts.append(convert)
    if caps:
        parts.append(caps)

    if spec.enable_ros_tee or spec.enable_event_tee:
        # Fan the frame to the policy leg + every optional leg off a single
        # named tee — the perception-bus attach point the runtime
        # TeeManager later requests pads on. Each leg is wrapped by
        # ``leaky_branch`` so a slow / crashing consumer drops its own frames
        # rather than backpressuring the policy leg (isolation invariant).
        branches: list[str] = [leaky_branch(appsink)]
        if spec.enable_ros_tee:
            branches.append(leaky_branch(_build_ros_tee_branch(spec, platform)))
        if spec.enable_event_tee:
            branches.append(leaky_branch(_build_event_tee_branch(spec, platform)))
        return " ! ".join(parts) + f" ! tee name={TEE_NAME}  " + "  ".join(branches)

    parts.append(appsink)
    return " ! ".join(parts)


# ── Element builders ───────────────────────────────────────────────────────────


def _build_head(spec: PipelineSpec, platform: Platform) -> str:
    """Return the source element + its properties."""
    if spec.source is Source.TESTSRC:
        return "videotestsrc is-live=true"
    if spec.source is Source.USB:
        device = _coerce_device_str(spec.device, default="/dev/video0")
        return f"v4l2src device={device}"
    if spec.source is Source.CSI:
        if platform is not Platform.TEGRA:
            raise ValueError(
                f"Source.CSI requires Platform.TEGRA, got {platform}. "
                "MIPI CSI cameras are only exposed via nvarguscamerasrc on Jetson / Spark."
            )
        # nvarguscamerasrc takes a bare integer sensor-id (0, 1, …), not a /dev path.
        sensor_id = str(spec.device) if spec.device is not None else "0"
        if not sensor_id.isdigit():
            raise ValueError(f"Source.CSI device must be an integer sensor-id, got {sensor_id!r}")
        return f"nvarguscamerasrc sensor-id={sensor_id}"
    if spec.source is Source.RTSP:
        location = _coerce_device_str(spec.device, default=None)
        if location is None:
            raise ValueError("Source.RTSP requires backend_params.device=<rtsp url>")
        # latency=0 to avoid the default 200ms jitter buffer when feeding a
        # real-time policy; the runner's deadline guard catches stalls.
        return f"rtspsrc location={location} latency=0"
    if spec.source is Source.FILE:
        location = _coerce_device_str(spec.device, default=None)
        if location is None:
            raise ValueError("Source.FILE requires backend_params.device=<file path>")
        return f"filesrc location={location}"
    raise ValueError(f"Unhandled Source: {spec.source}")  # pragma: no cover — enum-exhaustive


def _build_decode(spec: PipelineSpec, platform: Platform) -> str:
    """Return the decoder + parser when the upstream stream is encoded.

    File source defers to ``decodebin`` (auto-picks decoder); MJPG USB
    cameras (``spec.jpeg``) get an ``image/jpeg`` capsfilter (pinning
    width/height/framerate *before* the decoder so v4l2 negotiates the
    MJPG mode) followed by ``nvjpegdec`` on the DeepStream tier — which
    decodes **directly into NVMM** — or stock ``jpegdec``
    elsewhere; RTSP and encoded USB share a per-platform H.264 decoder
    lookup, with RTSP prefixing the depay element.
    """
    if spec.source is Source.FILE:
        return "decodebin"
    if spec.jpeg:
        fields: list[str] = []
        if spec.width is not None:
            fields.append(f"width={spec.width}")
        if spec.height is not None:
            fields.append(f"height={spec.height}")
        fields.append(f"framerate={spec.fps}/1")
        jpeg_caps = f"image/jpeg,{','.join(fields)}"
        if platform is Platform.NVIDIA_DEEPSTREAM:
            # jpegparse frame-aligns the UVC MJPG stream and max-errors=-1
            # keeps a corrupt camera frame (routine on cheap UVC cams — the
            # icspring wrist cam emits one every ~minute) from fataling the
            # pipeline: nvjpegdec errors out the whole stream by default,
            # where CPU jpegdec just drops the frame. Live-observed 2026-07-06.
            return f"{jpeg_caps} ! jpegparse ! nvjpegdec max-errors=-1"
        return f"{jpeg_caps} ! jpegdec"
    h264_decoder = {
        Platform.TEGRA: "nvv4l2decoder",
        Platform.NVIDIA_DEEPSTREAM: "nvv4l2decoder",
        Platform.NVIDIA_DESKTOP: "nvh264dec",
        Platform.CPU_ONLY: "avdec_h264",
    }[platform]
    if spec.source is Source.RTSP:
        return f"rtph264depay ! h264parse ! {h264_decoder}"
    if not spec.encoded:
        return ""
    # USB cameras that deliver an H.264 stream — rare in practice but supported
    # by some industrial cams. Mirrors the RTSP branch sans depay.
    return f"h264parse ! {h264_decoder}"


def _platform_convert_element(platform: Platform) -> str:
    """Return the bare colour-conversion element appropriate for the platform.

    ``nvvidconv`` exists on Tegra (L4T multimedia stack, NVMM-aware).
    ``nvvideoconvert`` is a NVIDIA DeepStream element used on
    ``Platform.NVIDIA_DEEPSTREAM`` (the ``ds-on`` image) —
    it converts on-GPU and negotiates ``memory:NVMM`` caps on x86. It is
    **not** in the open-source ``gstreamer1.0-plugins-bad`` ``nvcodec``
    plugin family; OpenRAL's open-core licensing deliberately rejects
    bundling DeepStream into open-core, so ``Platform.NVIDIA_DESKTOP`` falls back
    to stock ``videoconvert`` (CPU) — H.264 dec/enc stays on GPU there,
    only the colour-space convert runs on CPU.

    The result is the *element*, not a BGR-capable chain: callers that pin
    system-memory ``format=BGR`` downstream must pass it through
    ``bgr_convert_chain`` first.
    """
    if platform is Platform.TEGRA:
        return _NVVIDCONV
    if platform is Platform.NVIDIA_DEEPSTREAM:
        return _NVVIDEOCONVERT
    return _VIDEOCONVERT


def uses_nvmm(spec: PipelineSpec, platform: Platform) -> bool:
    """Return whether the policy leg negotiates ``memory:NVMM`` caps.

    Single definition shared by ``_build_convert`` (which needs to know
    whether the converter has to reach system-memory ``BGR``) and
    ``_build_caps`` (which emits the caps themselves), so the two can
    never disagree about which memory the appsink sees.
    """
    return spec.enable_nvmm and platform in (Platform.TEGRA, Platform.NVIDIA_DEEPSTREAM)


def packed_rows(data: bytes, width: int, height: int, channels: int) -> bytes:
    """A mapped 8-bit frame without the bytes that GStreamer fills each row up with.

    A row of ``BGR`` / ``RGB`` / ``GRAY8`` takes a multiple of 4 bytes, so at a width like 854
    the buffer is longer than the picture, and readers of packed frames refuse it.

    Example:
        >>> packed_rows(b"abc_def_", 1, 2, 3)
        b'abcdef'
    """
    row = width * channels
    stride = (row + 3) // 4 * 4
    if stride == row or len(data) != stride * height:
        return data
    return b"".join(data[at : at + row] for at in range(0, len(data), stride))


def nvmm_reader_missing() -> str:
    """Why nothing here can read ``memory:NVMM`` frames, or ``""``.

    OpenRAL Pro's ``nvbufsurface`` module reads them. It imports without the vendor library it
    needs and opens that on ``load()``, so ``load()`` is part of the question.
    """
    from openral_rskill.backend_registry import load_pro_module  # noqa: PLC0415

    module, reason = load_pro_module("nvbufsurface")
    if module is None:
        return reason
    try:
        module.load()
    except ROSSafetyViolation:
        raise
    except Exception as exc:  # reason: whatever a private module raises, the open path stays
        return f"installed but unusable ({type(exc).__name__}: {exc})"
    return ""


def _build_convert(spec: PipelineSpec, platform: Platform) -> str:
    """Return the colour-conversion stage for the policy leg.

    On the NVMM path the converter stays a single element: the caps
    ``_build_caps`` emits (``NV12`` on Tegra, ``RGBA`` on DeepStream) are
    both on the platform converter's own src template.

    On the system-memory path the caps are ``BGR``, which ``nvvidconv`` cannot
    produce — ``bgr_convert_chain`` bridges via ``BGRx`` there and leaves
    every other element untouched.
    """
    convert = _platform_convert_element(platform)
    if uses_nvmm(spec, platform):
        return convert
    return bgr_convert_chain(convert)


def _build_caps(spec: PipelineSpec, platform: Platform) -> str:
    """Return a capsfilter element with negotiated format / size / framerate.

    The format is pinned to ``BGR`` on the CPU path so the appsink callback
    sees a known per-pixel encoding (the CPU branch of the reader rejects
    NV12 / I420). On NVMM paths the format is ``NV12`` on Tegra (what
    ``nvvidconv`` outputs by default and the NvBufSurface ctypes wrapper
    expects) and ``RGBA`` on ``Platform.NVIDIA_DEEPSTREAM`` (what the
    NVMM→CUDA consumers — ``TrtNvmmExecutor`` and the detector NVMM
    branch — take as input).

    NVMM caps are emitted for ``Platform.TEGRA`` and
    ``Platform.NVIDIA_DEEPSTREAM``. On ``Platform.NVIDIA_DESKTOP`` the
    open-core image does not bundle DeepStream, so no element in the
    standard reader pipeline produces ``memory:NVMM`` caps after
    ``videoconvert``; claiming NVMM there would fail caps negotiation.
    """
    use_nvmm = uses_nvmm(spec, platform)
    raw = "video/x-raw(memory:NVMM)" if use_nvmm else "video/x-raw"
    fmt = ("RGBA" if platform is Platform.NVIDIA_DEEPSTREAM else "NV12") if use_nvmm else "BGR"
    fields: list[str] = [f"format={fmt}"]
    if spec.width is not None:
        fields.append(f"width={spec.width}")
    if spec.height is not None:
        fields.append(f"height={spec.height}")
    fields.append(f"framerate={spec.fps}/1")
    return f"{raw},{','.join(fields)}"


def _build_appsink(name: str, *, max_buffers: int) -> str:
    """Return the openral appsink with the standard reader properties.

    ``emit-signals=true`` enables the ``new-sample`` signal the reader
    connects to. ``drop=true`` + ``max-buffers=1`` (configurable) keeps
    only the latest frame in the sink — older frames are discarded as
    soon as a newer one arrives, which is exactly the latest-only
    contract ``SensorReader.read_latest`` needs.

    ``sync=false`` lets the appsink ingest as fast as upstream
    delivers, regardless of clock — we use monotonic timestamps from
    the buffer PTS rather than realtime sync.
    """
    return f"appsink name={name} emit-signals=true max-buffers={max_buffers} drop=true sync=false"


def _build_ros_tee_branch(spec: PipelineSpec, platform: Platform) -> str:
    """Return the secondary branch fed into the ROS publisher (commit #4).

    The ROS path **always** lifts frames to system memory before the
    appsink so that the publisher and the ral appsink don't share
    NVMM buffer ownership.
    """
    convert = _lift_convert(spec, platform)
    # Force system memory caps on the ROS side regardless of upstream.
    return (
        f"{convert} ! video/x-raw,format=BGR ! "
        f"appsink name={spec.ros_appsink_name} emit-signals=true "
        f"max-buffers=1 drop=true sync=false"
    )


def _build_event_tee_branch(spec: PipelineSpec, platform: Platform) -> str:
    """Return the perception/event branch fed into the event detector.

    The event branch is the third leg of the per-camera ``tee`` (after the
    policy NVMM/CUDA leg and the ROS observability leg). It always lifts
    frames to system memory because Python-level event detectors
    (``cv2``, ``tflite``) consume system-memory buffers; on Jetson the
    in-pipeline ``nvinfer`` element runs upstream of this branch via a
    downstream patch and only the post-inference metadata reaches the
    appsink. A ``videorate`` cap pins the leg to
    ``PipelineSpec.event_rate_hz`` so a 30 Hz policy leg coexists
    with a 5 Hz detector loop.
    """
    convert = _lift_convert(spec, platform)
    # event_rate_hz is float; render as Gst fraction (rate/1) by rounding to int.
    # ``videorate`` then drops or duplicates frames as needed to honour the cap.
    rate = max(1, round(spec.event_rate_hz))
    return (
        f"{convert} ! videorate ! "
        f"video/x-raw,format=BGR,framerate={rate}/1 ! "
        f"appsink name={spec.event_appsink_name} emit-signals=true "
        f"max-buffers=1 drop=true sync=false"
    )


def _lift_convert(spec: PipelineSpec, platform: Platform) -> str:
    """Return the chain that lifts a tee-leg frame to system-memory ``BGR``.

    Tee legs (ROS / event) always terminate in system-memory ``BGR`` for
    CPU consumers. When the policy leg runs NVMM (Tegra / DeepStream),
    stock ``videoconvert`` cannot accept ``memory:NVMM`` caps — the lift
    needs the platform's NVMM-aware converter. When it does not, the tee
    already carries system-memory ``BGR``, which ``nvvidconv`` does not list
    as an input: stock ``videoconvert`` then, which passes it through.

    The two NVMM converters diverge on how they reach ``BGR``:
    ``nvvideoconvert`` emits it directly (verified against DS 9
    ``nvvideoconvert`` src caps), while the Tegra ``nvvidconv`` only offers
    ``BGRx`` on its system-memory src pad. ``bgr_convert_chain`` owns that
    distinction so every leg negotiates it the same way.
    """
    if not uses_nvmm(spec, platform):
        return _VIDEOCONVERT
    return bgr_convert_chain(_platform_convert_element(platform))


def _coerce_device_str(device: int | str | None, *, default: str | None) -> str | None:
    """Convert YAML-typed device value to a string for the pipeline."""
    if device is None:
        return default
    if isinstance(device, int):
        return f"/dev/video{device}"
    return str(device)

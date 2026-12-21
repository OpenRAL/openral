"""Detector prompts whose outline the image itself refused, kept so they are not re-sent.

A detector box is sent to the segmenter as a box prompt, and its mask is fitted. Some fit
refusals are decided by the image alone: A1 (``a1_border_truncated``) refuses a mask whose
non-robot pixels touch the image border, whatever the map or the tracks hold. The locator
finds the same detections every search, so a camera that sees an object cut off by its
frame sends the same doomed prompt again and again (restock sim, Spark 2026-12-13: 70 of
75 edge-cut prompts in one run repeated an earlier one), and each costs an outline-and-fit
request ahead of the target's own.

:class:`RefusedPrompts` remembers such a prompt with the depth inside its box. A later
detection is skipped only while the refusal must repeat: the same camera, a box that
overlaps the remembered one at ``iou`` or more, no robot pixel in the box (a robot pixel
leaves the fit's silhouette, so it can change the verdict), and depth in the box that has
not changed: no pixel's validity changed and at most ``max_changed_fraction`` of them moved
by more than ``depth_tol_m`` (the same view of the same things; the fraction absorbs a real
camera's per-pixel noise, a simulator's depth repeats exactly). Every entry expires
after ``ttl_s`` source seconds, so a skipped detection is re-tried at least that often.
Nothing here mints, refits or clears a track: a skipped detection is refused, as it was
before, only without the request.

Pure numpy, no ROS.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from openral_world_state.object_tracker.fit import ROBOT_PIXEL, UNCERTAIN_PIXEL

#: Fit refusals the image alone decides (never the map, the tracks or the support).
IMAGE_REFUSALS = frozenset({"a1_border_truncated"})

Box = tuple[float, float, float, float]


def _pixels(box: Box, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """``box`` as clipped integer pixel bounds ``(x0, y0, x1, y1)`` on a ``shape`` raster."""
    h, w = shape[:2]
    x0, y0 = max(int(np.floor(box[0])), 0), max(int(np.floor(box[1])), 0)
    x1, y1 = min(int(np.ceil(box[2])), w), min(int(np.ceil(box[3])), h)
    return x0, y0, max(x1, x0), max(y1, y0)


def box_iou(a: Box, b: Box) -> float:
    """Image-plane IoU of two ``xyxy`` boxes.

    Example:
        >>> box_iou((0, 0, 10, 10), (5, 0, 15, 10))
        0.3333333333333333
    """
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def robot_in_box(box: Box, robot_mask: NDArray[np.uint8] | None) -> bool:
    """Whether a ROBOT or uncertain-band pixel lies in ``box`` (no mask: unknown, so yes)."""
    if robot_mask is None:
        return True
    x0, y0, x1, y1 = _pixels(box, robot_mask.shape)
    sub = robot_mask[y0:y1, x0:x1]
    return bool(((sub == ROBOT_PIXEL) | (sub == UNCERTAIN_PIXEL)).any())


@dataclass(frozen=True)
class RefusedPrompt:
    """One refused detector prompt.

    Attributes:
        camera: The camera it was sent for.
        box: The detector box (depth-raster pixels).
        depth: The depth inside ``box`` when it was refused.
        reason: The image refusal (one of :data:`IMAGE_REFUSALS`).
        stamp_ns: The frame's source stamp.
    """

    camera: str
    box: Box
    depth: NDArray[np.float64]
    reason: str
    stamp_ns: int


class RefusedPrompts:
    """Remembered image-refused detector prompts (module docstring).

    Example:
        >>> depth = np.full((40, 60), 1.0)
        >>> clear = np.zeros(depth.shape, np.uint8)
        >>> memo = RefusedPrompts(
        ...     ttl_s=5.0, iou=0.8, depth_tol_m=0.01, max_changed_fraction=0.02, capacity=8
        ... )
        >>> memo.add("top", (0.0, 5.0, 20.0, 25.0), depth, clear, "a1_border_truncated", 0)
        True
        >>> memo.match("top", (0.0, 6.0, 20.0, 25.0), depth, clear, 1_000_000_000).reason
        'a1_border_truncated'
        >>> depth2 = depth.copy()
        >>> depth2[5:25, 0:20] = 0.8  # something moved into the box
        >>> memo.match("top", (0.0, 5.0, 20.0, 25.0), depth2, clear, 1_000_000_000) is None
        True
        >>> memo.match("top", (0.0, 5.0, 20.0, 25.0), depth, clear, 6_000_000_000) is None
        True
    """

    def __init__(
        self,
        *,
        ttl_s: float,
        iou: float,
        depth_tol_m: float,
        max_changed_fraction: float,
        capacity: int,
    ) -> None:
        """Keep at most ``capacity`` entries, each ``ttl_s`` source seconds (class docstring)."""
        self.ttl_ns = int(ttl_s * 1e9)
        self.iou = iou
        self.depth_tol_m = depth_tol_m
        self.max_changed_fraction = max_changed_fraction
        self.capacity = capacity
        self._entries: list[RefusedPrompt] = []

    def add(
        self,
        camera: str,
        box: Box,
        depth_m: NDArray[np.float64],
        robot_mask: NDArray[np.uint8] | None,
        reason: str,
        stamp_ns: int,
    ) -> bool:
        """Remember a refused prompt; ``False`` (not kept) unless the image alone decided it.

        Kept only for an :data:`IMAGE_REFUSALS` reason and a box with no robot pixel in it.
        """
        if reason not in IMAGE_REFUSALS or robot_in_box(box, robot_mask):
            return False
        x0, y0, x1, y1 = _pixels(box, depth_m.shape)
        if x1 <= x0 or y1 <= y0:
            return False
        self._entries = [
            e for e in self._entries if not (e.camera == camera and box_iou(e.box, box) >= self.iou)
        ]
        self._entries.append(
            RefusedPrompt(camera, box, depth_m[y0:y1, x0:x1].copy(), reason, stamp_ns)
        )
        del self._entries[: -self.capacity]
        return True

    def match(
        self,
        camera: str,
        box: Box,
        depth_m: NDArray[np.float64],
        robot_mask: NDArray[np.uint8] | None,
        stamp_ns: int,
    ) -> RefusedPrompt | None:
        """The remembered refusal ``box`` must repeat on this frame, else ``None``."""
        self._entries = [e for e in self._entries if stamp_ns - e.stamp_ns < self.ttl_ns]
        if robot_in_box(box, robot_mask):
            return None
        for e in self._entries:
            if e.camera != camera or box_iou(e.box, box) < self.iou:
                continue
            if robot_in_box(e.box, robot_mask) or not self._unchanged(e, depth_m):
                continue
            return e
        return None

    def _unchanged(self, e: RefusedPrompt, depth_m: NDArray[np.float64]) -> bool:
        """Whether ``e``'s box holds the depth it held (validity exact, depth within noise)."""
        x0, y0, x1, y1 = _pixels(e.box, depth_m.shape)
        now = depth_m[y0:y1, x0:x1]
        if now.shape != e.depth.shape:
            return False
        valid_then = np.isfinite(e.depth) & (e.depth > 0)
        valid_now = np.isfinite(now) & (now > 0)
        if (valid_then != valid_now).any():
            return False
        if not valid_now.any():
            return True
        moved = np.abs(now[valid_now] - e.depth[valid_now]) > self.depth_tol_m
        return float(moved.mean()) <= self.max_changed_fraction

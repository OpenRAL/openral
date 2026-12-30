"""Whose turn it is at the segmenter: detector boxes followed from one search to the next.

openral-pro#130: only ``max_age_s * segment_hz`` boxes of a search are segmented before the rest
expire, and every search began again with the detector's first few: with 12 cartons in view 8 were
never segmented. :class:`PromptTurns` remembers how long each box has waited, counted from when it
was first seen or last segmented, so a box that is new in this search never overtakes one that
already waits. Boxes are matched in the image alone; no scene data is read and none is dropped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from openral_world_state.object_tracker.refused_prompts import Box, box_iou


@dataclass
class _Seen:
    """One detector box, as last seen, and since when it waits."""

    query: tuple[str, str]
    camera: str
    box: Box
    since_ns: int
    seen_ns: int
    failures: int = 0


def _padded(box: Box, pad_px: float) -> Box:
    return box[0] - pad_px, box[1] - pad_px, box[2] + pad_px, box[3] + pad_px


class PromptTurns:
    """How long each detector box has waited for the segmenter (module docstring).

    Args:
        iou: Image IoU at which two boxes, each grown by ``pad_px``, may be one object.
        pad_px: Growth per side: a box a few pixels wide shifts by a large part of itself.
        capacity: Boxes remembered per query and camera; the one seen longest ago is dropped first.
        free_failures: Failed requests in a row that leave a box its place.

    Example:
        >>> turns = PromptTurns(iou=0.3, pad_px=4.0, capacity=8, free_failures=2)
        >>> q, a, b = ("g", "q0"), (0.0, 0.0, 10.0, 10.0), (50.0, 0.0, 60.0, 10.0)
        >>> turns.seen(q, "top", [a, b], 100)
        [100, 100]
        >>> turns.served(q, "top", a, 200)
        >>> new = (90.0, 0.0, 99.0, 10.0)
        >>> turns.seen(q, "top", [new, (1.0, 0.0, 11.0, 10.0), b], 300)  # b waits longest
        [300, 200, 100]
    """

    def __init__(self, *, iou: float, pad_px: float, capacity: int, free_failures: int) -> None:
        """Start with no boxes."""
        self._iou = iou
        self._pad_px = pad_px
        self._capacity = capacity
        self._free_failures = free_failures
        self._boxes: list[_Seen] = []

    def __len__(self) -> int:
        """Boxes remembered."""
        return len(self._boxes)

    def seen(
        self, query: tuple[str, str], camera: str, boxes: Sequence[Box], now_ns: int
    ) -> list[int]:
        """Since when each of one search's ``boxes`` waits (source ns).

        Each remembered box answers for at most one new box, the best overlap first: two
        overlapping detections keep a place each.
        """
        known = [e for e in self._boxes if e.query == query and e.camera == camera]
        pairs = sorted(
            (
                (box_iou(_padded(e.box, self._pad_px), _padded(b, self._pad_px)), i, j)
                for i, e in enumerate(known)
                for j, b in enumerate(boxes)
            ),
            key=lambda p: (-p[0], p[1], p[2]),
        )
        match: dict[int, _Seen] = {}
        used: set[int] = set()
        for iou, i, j in pairs:
            if iou < self._iou:
                break
            if i not in used and j not in match:
                used.add(i)
                match[j] = known[i]
        since: list[int] = []
        for j, b in enumerate(boxes):
            entry = match.get(j)
            if entry is None:
                entry = _Seen(query, camera, b, now_ns, now_ns)
                self._boxes.append(entry)
            entry.box, entry.seen_ns = b, now_ns
            since.append(entry.since_ns)
        mine = [e for e in self._boxes if e.query == query and e.camera == camera]
        if len(mine) > self._capacity:
            # Per query and camera: a shared limit dropped the ones searched next.
            kept = sorted(mine, key=lambda e: e.seen_ns)[-self._capacity :]
            others = [e for e in self._boxes if e.query != query or e.camera != camera]
            self._boxes = others + kept
        return since

    def served(
        self, query: tuple[str, str], camera: str, box: Box, now_ns: int, *, failed: bool = False
    ) -> None:
        """``box`` of the newest searches was segmented: it waits from now on.

        ``failed``: the request failed. The box keeps its place ``free_failures`` times in a
        row (a service that was down), then it had its turn: one that can never be segmented
        (no depth at its centre) would otherwise stay the longest-waiting for good.
        """
        mine = [e for e in self._boxes if e.query == query and e.camera == camera]
        best = max(mine, key=lambda e: box_iou(e.box, box), default=None)
        if best is None or box_iou(best.box, box) <= 0.0:
            return
        best.failures = best.failures + 1 if failed else 0
        if not failed or best.failures > self._free_failures:
            best.since_ns, best.failures = now_ns, 0

    def forget_goal(self, goal_id: str) -> None:
        """Drop a closed goal's boxes."""
        self._boxes = [e for e in self._boxes if e.query[0] != goal_id]

    def clear(self) -> None:
        """Drop every box: the camera moved."""
        self._boxes = []

"""A drive whose goal lies in a peer robot's keep-out zone ends with the reason (#768).

Nav2 keeps the base out of each peer's arm reach (``openral_nav2_bringup``'s scan filter adds
the zones to the scan). A goal inside a zone is then unreachable, and Nav2 alone says so only
after its recoveries run out: minutes, with no reason. This gate gives the reasoner the reason
in bounded time, on the path it already reads (``ExecuteRskill.Result.failure_reason`` /
``FAILURE_PLANNING_ERROR``):

- ``check_goal`` — before Nav2 is asked. The goal is refused when it is nearer a peer than
  the zone's radius plus this chassis's inscribed radius: no heading puts the chassis there.
- ``check_progress`` — while Nav2 drives. The drive is ended when the goal is nearer a peer
  than the radius plus the chassis's circumscribed radius (the zone may block it, depending on
  heading, or a peer arrived) AND the base has come no closer to the goal for
  ``blocked_timeout_s``.

Both raise ``ROSPlanningError``: the goal cannot be planned as sent, the class the runner
already uses for a move it refuses to plan. Not a safety violation: nothing was stopped, the
base was only never sent, or stood still.

A zone is used only while its peer's pose is fresh. A stale pose, a peer the scene lists but
no zone names, or a goal that cannot be placed in the zones' frame skips the check, with a log
line saying why: a goal is never refused on a zone that cannot be placed.

The zones come from ``/openral/nav2/peer_zones`` (``PEER_ZONES_TOPIC``): one cylinder marker per
peer, in the shared scene frame, stamped with the peer pose it was placed from.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from openral_core.exceptions import ROSPlanningError

__all__ = [
    "PEER_ZONES_TOPIC",
    "PeerZoneFix",
    "PeerZoneGate",
    "chassis_radii",
    "fixes_from_markers",
    "zone_verdicts",
]

#: ``openral_nav2_bringup.payload_scan_filter_node.PEER_ZONES_TOPIC``, repeated: this package
#: does not import the Nav2 bringup. ``tests/unit/test_peer_zone_gate.py`` pins that they agree.
PEER_ZONES_TOPIC = "/openral/nav2/peer_zones"
#: Coming this much closer to the goal counts as progress.
_PROGRESS_M = 0.05


@dataclass(frozen=True)
class PeerZoneFix:
    """One peer's keep-out zone as last published: where, how wide, and from what pose stamp."""

    name: str
    x: float
    y: float
    radius_m: float
    #: Stamp of the peer pose the zone was placed from; 0 for a static peer (it does not age).
    stamp_ns: int


def fixes_from_markers(markers: Iterable[Any]) -> tuple[str, list[PeerZoneFix]]:
    """``(frame_id, zones)`` from a ``visualization_msgs/MarkerArray``'s markers.

    The scan filter writes one cylinder per peer: ``ns`` the peer's name, ``scale.x`` the
    zone's diameter, ``header.stamp`` the peer pose's stamp.
    """
    frame = ""
    fixes: list[PeerZoneFix] = []
    for marker in markers:
        frame = str(marker.header.frame_id)
        stamp = marker.header.stamp
        fixes.append(
            PeerZoneFix(
                name=str(marker.ns),
                x=float(marker.pose.position.x),
                y=float(marker.pose.position.y),
                radius_m=float(marker.scale.x) / 2.0,
                stamp_ns=int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec),
            )
        )
    return frame, fixes


def chassis_radii(
    footprint_polygon: Sequence[tuple[float, float]] | None, footprint_radius: float | None
) -> tuple[float, float]:
    """``(inscribed, circumscribed)`` radius of the chassis outline about the base origin.

    Inscribed: the nearest the outline comes to the origin, so the chassis reaches at least
    that far toward a peer on any heading. Circumscribed: the farthest vertex. Without a
    polygon both are ``footprint_radius`` (0 when the manifest declares neither).

    Example:
        >>> chassis_radii([(0.4, 0.3), (-0.4, 0.3), (-0.4, -0.3), (0.4, -0.3)], None)
        (0.3, 0.5)
        >>> chassis_radii(None, 0.35)
        (0.35, 0.35)
    """
    if not footprint_polygon:
        radius = float(footprint_radius or 0.0)
        return radius, radius
    points = [(float(x), float(y)) for x, y in footprint_polygon]
    inscribed = math.inf
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1], strict=True):
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq == 0.0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length_sq))
        inscribed = min(inscribed, math.hypot(ax + t * dx, ay + t * dy))
    return inscribed, max(math.hypot(x, y) for x, y in points)


def zone_verdicts(
    goal_xy: tuple[float, float],
    zones: Sequence[PeerZoneFix],
    *,
    reach_m: float,
    now_ns: int,
    max_age_ns: int,
) -> tuple[list[tuple[PeerZoneFix, float]], list[str]]:
    """Which zones block a goal, and which were skipped as stale.

    Args:
        goal_xy: The goal position in the zones' frame.
        zones: The published zones.
        reach_m: How far this chassis reaches from its base origin toward a peer.
        now_ns: The reader's clock.
        max_age_ns: A zone whose peer pose is older, or stamped further ahead, is skipped.

    Returns:
        ``(blocking, skipped)``: each blocking zone with the goal's distance to its peer, a
        goal being blocked when that distance is under ``radius + reach_m`` (on the edge is
        not); and one reason per skipped zone.

    Example:
        >>> zone = PeerZoneFix("a", 0.0, 0.0, 0.9, stamp_ns=0)
        >>> [
        ...     (z.name, d)
        ...     for z, d in zone_verdicts((0.8, 0.0), [zone], reach_m=0.3, now_ns=0, max_age_ns=1)[
        ...         0
        ...     ]
        ... ]
        [('a', 0.8)]
        >>> zone_verdicts((1.2, 0.0), [zone], reach_m=0.3, now_ns=0, max_age_ns=1)
        ([], [])
    """
    blocking: list[tuple[PeerZoneFix, float]] = []
    skipped: list[str] = []
    for zone in zones:
        age_ns = now_ns - zone.stamp_ns
        if zone.stamp_ns and abs(age_ns) > max_age_ns:
            skipped.append(f"peer {zone.name!r}: its pose is {age_ns / 1e9:.1f} s old")
            continue
        distance = math.hypot(goal_xy[0] - zone.x, goal_xy[1] - zone.y)
        if distance < zone.radius_m + reach_m:
            blocking.append((zone, distance))
    return blocking, skipped


class PeerZoneGate:
    """Refuses, or ends, a drive whose goal a peer's keep-out zone covers.

    Args:
        scene_frame: The frame the scene's robots share, which the zones are published in.
        inscribed_m: This chassis's inscribed radius (``chassis_radii``).
        circumscribed_m: Its circumscribed radius.
        max_age_s: A zone older than this is not used.
        blocked_timeout_s: How long the base may stand no closer to a covered goal before the
            drive is ended.
        now_ns: The clock the zones are stamped on (the graph clock).
        lookup: ``(target_frame, source_frame) -> (x, y, yaw)`` of the source frame's origin
            in the target frame; raises when the transform is unknown.
        log: Where a skipped check is reported.
        expected_peers: The scene's peer names; one with no zone is reported as skipped.
    """

    def __init__(
        self,
        *,
        scene_frame: str,
        inscribed_m: float,
        circumscribed_m: float,
        max_age_s: float,
        blocked_timeout_s: float,
        now_ns: Callable[[], int],
        lookup: Callable[[str, str], tuple[float, float, float]],
        log: Callable[[str], None],
        expected_peers: Sequence[str] = (),
    ) -> None:
        """Store the bounds; no zone is known until ``on_zones``."""
        self._inscribed_m = inscribed_m
        self._circumscribed_m = circumscribed_m
        self._max_age_ns = int(max_age_s * 1e9)
        self._blocked_timeout_ns = int(blocked_timeout_s * 1e9)
        self._now_ns = now_ns
        self._lookup = lookup
        self._log = log
        self._expected = tuple(expected_peers)
        self._frame = scene_frame
        self._zones: list[PeerZoneFix] = []
        self._goal: tuple[float, float] | None = None  # in the zones' frame
        self._best_m = math.inf
        self._best_ns = 0
        self._skips: set[str] = set()

    def on_zones(self, markers: Iterable[Any]) -> None:
        """Take the latest ``PEER_ZONES_TOPIC`` message's markers."""
        frame, zones = fixes_from_markers(markers)
        if zones and frame != self._frame:
            self._zones = []
            self._skip(f"zones are published in {frame!r}, not the scene frame {self._frame!r}")
            return
        self._zones = zones

    def clear(self) -> None:
        """Forget the drive being watched (its goal ended)."""
        self._goal = None

    def _skip(self, why: str) -> None:
        if why not in self._skips:  # once per drive
            self._skips.add(why)
            self._log(f"peer keep-out check skipped: {why}")

    def _verdicts(
        self, goal: tuple[float, float], reach_m: float
    ) -> list[tuple[PeerZoneFix, float]]:
        blocking, skipped = zone_verdicts(
            goal, self._zones, reach_m=reach_m, now_ns=self._now_ns(), max_age_ns=self._max_age_ns
        )
        named = {zone.name for zone in self._zones}
        for name in self._expected:
            if name not in named:
                skipped.append(f"peer {name!r}: no zone is published for it (its pose is unknown)")
        for why in skipped:
            self._skip(why)
        return blocking

    def _reason(self, zone: PeerZoneFix, distance: float) -> str:
        return (
            f"the goal is inside the keep-out zone Nav2 holds around peer robot {zone.name!r}: "
            f"{distance:.2f} m from its base, zone radius {zone.radius_m:.2f} m (its arm reach) "
            f"plus this chassis. A goal at least {zone.radius_m + self._circumscribed_m:.2f} m "
            f"from {zone.name!r} is accepted. Choose another stop, or wait for {zone.name!r} "
            "to leave and send the goal again."
        )

    def check_goal(self, frame_id: str, x: float, y: float) -> None:
        """Refuse a drive to ``(x, y)`` in ``frame_id`` that no heading can reach.

        Starts watching the drive for ``check_progress``.

        Raises:
            ROSPlanningError: The goal is nearer a peer than its zone plus this chassis's
                inscribed radius. The message names the peer, the radius, the goal's
                distance and the nearest distance that is accepted.
        """
        self._skips.clear()
        self._goal = None
        if not self._zones and not self._expected:
            return
        try:
            ox, oy, yaw = self._lookup(self._frame, frame_id)
        except Exception as exc:  # reason: tf2 raises several unrelated types
            self._skip(f"cannot place the goal's frame {frame_id!r} in {self._frame!r} ({exc})")
            return
        goal = (
            ox + x * math.cos(yaw) - y * math.sin(yaw),
            oy + x * math.sin(yaw) + y * math.cos(yaw),
        )
        blocking = self._verdicts(goal, self._inscribed_m)
        if blocking:
            zone, distance = min(blocking, key=lambda item: item[1])
            raise ROSPlanningError(
                f"drive refused before Nav2 was asked: {self._reason(zone, distance)}"
            )
        self._goal, self._best_m, self._best_ns = goal, math.inf, self._now_ns()

    def check_progress(self, base_frame: str) -> None:
        """End a watched drive that a zone covers and that has stopped closing on its goal.

        Raises:
            ROSPlanningError: A fresh zone covers the goal (within its radius plus this
                chassis's circumscribed radius) and the base has come no closer to the goal
                for ``blocked_timeout_s``.
        """
        if self._goal is None:
            return
        now = self._now_ns()
        blocking = self._verdicts(self._goal, self._circumscribed_m)
        try:
            bx, by, _ = self._lookup(self._frame, base_frame)
        except Exception as exc:  # reason: tf2 raises several unrelated types
            self._skip(f"cannot place {base_frame!r} in {self._frame!r} ({exc})")
            blocking = []
        if not blocking:
            self._best_m, self._best_ns = math.inf, now  # the bound runs only while covered
            return
        remaining = math.hypot(self._goal[0] - bx, self._goal[1] - by)
        if remaining < self._best_m - _PROGRESS_M:
            self._best_m, self._best_ns = remaining, now
            return
        if now - self._best_ns >= self._blocked_timeout_ns:
            zone, distance = min(blocking, key=lambda item: item[1])
            raise ROSPlanningError(
                f"drive ended {remaining:.2f} m short, after "
                f"{self._blocked_timeout_ns / 1e9:.0f} s without coming closer: "
                f"{self._reason(zone, distance)}"
            )

"""A peer robot's keep-out zone in the scan Nav2 reads (#768).

The scan filter adds each peer as a circle of its arm reach: a beam that enters the circle
returns where it enters. These pin the geometry against an independent point test (every
added return lies on the circle, every beam that misses it is untouched) and the two
directions that must never happen: a zone that hides a nearer real return, and a zone that
walls in a base already inside it.
"""

from __future__ import annotations

import math

import pytest
from openral_core.exceptions import ROSConfigError
from openral_nav2_bringup.payload_scan_filter_node import (
    add_zone_returns,
    held_zone_radius,
    parse_peer_zones,
)

_N_BEAMS = 360
_ANGLE_MIN = -math.pi
_ANGLE_INCREMENT = 2.0 * math.pi / _N_BEAMS
_RANGE = {"range_min": 0.05, "range_max": 12.0}
#: The OpenAMRobot 2.0's planar arm reach (``_peer_keepout_zones``), a peer 2 m ahead-left.
_ZONE = (1.6, 1.2, 0.898)


def _add(ranges: list[float], zones: list[tuple[float, float, float]]) -> list[float]:
    return add_zone_returns(
        ranges, angle_min=_ANGLE_MIN, angle_increment=_ANGLE_INCREMENT, zones=zones, **_RANGE
    )


def _point(index: int, r: float) -> tuple[float, float]:
    angle = _ANGLE_MIN + index * _ANGLE_INCREMENT
    return r * math.cos(angle), r * math.sin(angle)


def test_a_beam_that_enters_the_zone_returns_on_its_near_side() -> None:
    cx, cy, radius = _ZONE
    out = _add([math.inf] * _N_BEAMS, [_ZONE])

    hits = [i for i, r in enumerate(out) if math.isfinite(r)]
    assert hits, "no beam met a 0.9 m circle 2 m away"
    for i in hits:
        x, y = _point(i, out[i])
        assert math.hypot(x - cx, y - cy) == pytest.approx(radius, abs=1e-9)
        # The near side: nothing along the beam before the return is inside the circle.
        nx, ny = _point(i, out[i] - 0.01)
        assert math.hypot(nx - cx, ny - cy) > radius
    # Every beam left as "no return" really misses the circle (sampled along its length).
    for i in set(range(_N_BEAMS)) - set(hits):
        for step in range(1, 240):
            x, y = _point(i, 0.05 * step)
            assert math.hypot(x - cx, y - cy) > radius - 1e-9
    # The zone subtends 2 * asin(r / d) of the fan.
    expected = 2.0 * math.asin(radius / math.hypot(cx, cy)) / _ANGLE_INCREMENT
    assert abs(len(hits) - expected) <= 2


def test_a_nearer_real_return_is_kept_and_a_farther_one_is_shortened() -> None:
    bearing = round((math.atan2(_ZONE[1], _ZONE[0]) - _ANGLE_MIN) / _ANGLE_INCREMENT)
    entry = math.hypot(_ZONE[0], _ZONE[1]) - _ZONE[2]

    near = [3.0] * _N_BEAMS
    near[bearing] = 0.5  # an obstacle between this robot and the zone
    assert _add(near, [_ZONE])[bearing] == pytest.approx(0.5)

    far = [3.0] * _N_BEAMS  # a wall behind the peer
    assert _add(far, [_ZONE])[bearing] == pytest.approx(entry, abs=1e-3)
    # Beams that miss the zone keep the wall: Nav2 still raytraces them, which is what
    # clears a zone the peer has left.
    behind = (bearing + _N_BEAMS // 2) % _N_BEAMS
    assert _add(far, [_ZONE])[behind] == pytest.approx(3.0)


def test_a_zone_beyond_the_sensor_range_adds_nothing() -> None:
    out = _add([math.inf] * _N_BEAMS, [(20.0, 0.0, 0.9)])
    assert all(math.isinf(r) for r in out)


def test_a_lidar_inside_the_zone_is_not_walled_in() -> None:
    """Unheld, a circle about the lidar adds nothing: no beam can return "behind" itself."""
    ranges = [3.0] * _N_BEAMS
    assert _add(ranges, [(0.3, 0.0, 0.898)]) == ranges


def test_a_base_inside_the_zone_gets_it_held_off_its_chassis() -> None:
    """0.8 m from a peer with a 0.898 m zone, chassis reach 0.46 m + 0.1 m clearance.

    The zone is held at 0.24 m: a wall 0.56 m toward the peer, outside the chassis, so every
    direction away from the peer is open and a move toward it is not.
    """
    keep_clear = 0.46 + 0.1
    radius = held_zone_radius(0.898, 0.8, keep_clear)
    assert radius == pytest.approx(0.24)

    out = _add([math.inf] * _N_BEAMS, [(0.8, 0.0, radius)])
    ahead = round((0.0 - _ANGLE_MIN) / _ANGLE_INCREMENT)
    assert out[ahead] == pytest.approx(keep_clear)
    assert math.isinf(out[(ahead + _N_BEAMS // 2) % _N_BEAMS])
    assert math.isinf(out[(ahead + _N_BEAMS // 4) % _N_BEAMS])
    # Outside the zone the radius is the peer's reach, unchanged; on top of the peer, nothing.
    assert held_zone_radius(0.898, 2.0, keep_clear) == pytest.approx(0.898)
    assert held_zone_radius(0.898, 0.3, keep_clear) == 0.0


def test_the_zone_never_gives_way_to_the_bases_own_approach() -> None:
    """Driving up to a peer that stands still leaves the wall where it is (review of #854).

    Recomputing the held radius from the live distance kept the wall a constant 0.56 m
    ahead of the base all the way in: three short goals parked it at 0.80 m again.
    """
    keep_clear = 0.46 + 0.1
    held: float | None = None
    for i, distance in enumerate((3.0, 1.5, 1.35, 1.1, 0.8, 0.6)):
        held = held_zone_radius(0.898, distance, keep_clear, held_m=held, may_shrink=i == 0)
        assert held == pytest.approx(0.898), distance

    # Spawned inside, the zone gives way once, then only grows back as the base drives out.
    held = held_zone_radius(0.898, 0.8, keep_clear, held_m=None, may_shrink=True)
    assert held == pytest.approx(0.24)
    held = held_zone_radius(0.898, 0.7, keep_clear, held_m=held, may_shrink=False)
    assert held == pytest.approx(0.24), "a step toward the peer must not move the wall"
    for distance, expected in ((1.0, 0.44), (1.3, 0.74), (1.6, 0.898), (1.2, 0.898)):
        held = held_zone_radius(0.898, distance, keep_clear, held_m=held, may_shrink=False)
        assert held == pytest.approx(expected), distance
    # The peer drove up (it moved): the zone gives way again.
    assert held_zone_radius(0.898, 0.9, keep_clear, held_m=0.898, may_shrink=True) == pytest.approx(
        0.34
    )


def test_a_beam_stopped_short_of_its_range_gets_no_zone_return() -> None:
    """A finite reading under ``range_min`` is something too close to range, not "no return"."""
    ranges = [0.02] * _N_BEAMS  # under range_min (0.05)
    assert _add(ranges, [_ZONE]) == ranges
    out = _add([math.nan] * _N_BEAMS, [_ZONE])
    assert any(math.isfinite(r) for r in out), "a beam with no reading at all takes the zone"


def test_peer_zones_parameter() -> None:
    zone = '{"name": "b", "domain": 34, "base_frame": "base_footprint", "radius_m": 0.898}'
    assert parse_peer_zones("") == []
    (parsed,) = parse_peer_zones(f"[{zone}]")
    assert (parsed.name, parsed.domain, parsed.radius_m) == ("b", 34, 0.898)
    for bad in (
        "{}",
        "[{}]",
        f"[{zone}, {zone}]",  # one peer twice
        zone.replace("0.898", "-1").join("[]"),
        zone.replace("34", "999").join("[]"),
    ):
        with pytest.raises(ROSConfigError, match="peer_zones"):
            parse_peer_zones(bad)

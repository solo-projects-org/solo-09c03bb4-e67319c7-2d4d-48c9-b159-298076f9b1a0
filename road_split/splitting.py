"""Split old road rows into non-overlapping new segments, exactly, in 1-D.

An old road row is a straight directed stretch of a layer.  Rows belong to the
same physical line when they share the layer and lie on the same infinite line,
whether they run the same way or opposite ways.  The physical road is the union
of all their extents.  Project every endpoint onto that line's canonical axis;
between consecutive break-points the set of covering old rows is constant, and
each such stretch becomes one new segment.  Opposite-direction rows cover the
same physical stretch, so they share one new segment rather than duplicating it.

Every new segment points along the line's canonical direction.  That keeps the
new table independent of upload order, and mapping ratios only needs an exact
linear transform.  Computation is integer-only: no metre-by-metre expansion,
so kilometre-long segments with many overlaps are cheap and exact.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise

from .geometry import Direction, Point
from .models import NewSegment, Road


@dataclass(frozen=True)
class ProjectedRow:
    """One old row projected onto its line's canonical axis."""

    road: Road
    first: int  # axis step of the row's start
    last: int  # axis step of the row's end

    @property
    def forward(self) -> bool:
        return self.first < self.last

    @property
    def low(self) -> int:
        return min(self.first, self.last)

    @property
    def high(self) -> int:
        return max(self.first, self.last)


@dataclass
class LineGroup:
    """Old rows of one layer on one infinite line."""

    group_id: int
    layer: str
    direction: Direction  # primitive canonical direction
    origin: Point
    rows: list[ProjectedRow]

    @property
    def norm(self) -> int:
        return self.direction.squared_norm()

    def axis_step(self, point: Point) -> int:
        """Integer k with point == origin + k * direction."""
        dx = point.x - self.origin.x
        dy = point.y - self.origin.y
        numerator = dx * self.direction.x + dy * self.direction.y
        if numerator % self.norm:
            raise ValueError("point is not on this integer line")
        return numerator // self.norm

    def point_at(self, step: int) -> Point:
        return Point(
            self.origin.x + step * self.direction.x,
            self.origin.y + step * self.direction.y,
        )


def _line_key(road: Road) -> tuple[str, tuple[int, int], int]:
    direction = Direction.from_points(road.start, road.end)
    assert direction is not None
    canonical = direction.canonical()
    # Offset in doubled-area units: cross(direction, point) is constant along
    # the line, and the canonical direction makes the key undirected.
    offset = canonical.x * road.start.y - canonical.y * road.start.x
    return (road.layer, canonical.key(), offset)


def group_by_line(roads: list[Road]) -> list[LineGroup]:
    buckets: dict[tuple, list[Road]] = defaultdict(list)
    for road in roads:
        buckets[_line_key(road)].append(road)
    groups: list[LineGroup] = []
    ordered = sorted(buckets.items(), key=lambda item: min(r.row for r in item[1]))
    for group_id, ((layer, direction_key, _offset), members) in enumerate(ordered, start=1):
        members.sort(key=lambda r: r.row)
        direction = Direction(*direction_key)
        origin = members[0].start
        group = LineGroup(group_id=group_id, layer=layer, direction=direction, origin=origin, rows=[])
        for road in members:
            group.rows.append(
                ProjectedRow(
                    road=road,
                    first=group.axis_step(road.start),
                    last=group.axis_step(road.end),
                )
            )
        groups.append(group)
    return groups


def _sweep(group: LineGroup) -> list[tuple[int, int, list[ProjectedRow]]]:
    """Cut the group into constant-coverage stretches with a sweep.

    Every old-row endpoint is a break-point, so between two consecutive
    break-points no row begins or ends.  Sweeping and maintaining the set of
    rows that have started but not ended yields the exact covering set for each
    stretch in ``O(n log n)`` time, rather than scanning all rows per stretch.
    """
    starts: dict[int, list[ProjectedRow]] = defaultdict(list)
    ends: dict[int, list[ProjectedRow]] = defaultdict(list)
    breaks: set[int] = set()
    for row in group.rows:
        starts[row.low].append(row)
        ends[row.high].append(row)
        breaks.add(row.low)
        breaks.add(row.high)

    active: dict[int, ProjectedRow] = {}
    stretches: list[tuple[int, int, list[ProjectedRow]]] = []
    ordered = sorted(breaks)
    for left, right in pairwise(ordered):
        if left == right:
            continue
        for row in starts.get(left, []):
            active[row.road.row] = row
        for row in ends.get(left, []):
            active.pop(row.road.row, None)
        if active:
            covering = sorted(active.values(), key=lambda row: row.road.row)
            stretches.append((left, right, covering))
    return stretches


def _direction_between(start: Point, end: Point) -> Direction:
    direction = Direction.from_points(start, end)
    assert direction is not None
    return direction


def split_groups(groups: list[LineGroup]) -> list[NewSegment]:
    """Cut every line group at all its old-row endpoints."""
    segments: list[NewSegment] = []
    number = 1
    for group in groups:
        for low, high, covering in _sweep(group):
            # Coverage direction is relative to the canonical axis the new
            # segment runs along; "same"/"reverse" describe the old rows.
            same = [row for row in covering if row.forward]
            opposite = [row for row in covering if not row.forward]
            start = group.point_at(low)
            end = group.point_at(high)
            segments.append(
                NewSegment(
                    segment_id=f"N{number:05d}",
                    layer=group.layer,
                    start=start,
                    end=end,
                    direction=_direction_between(start, end),
                    axis_start=low,
                    axis_end=high,
                    group_id=group.group_id,
                    covering=tuple(row.road for row in covering),
                    same_direction_covering=tuple(row.road for row in same),
                    reverse_covering=tuple(row.road for row in opposite),
                )
            )
            number += 1
    return segments


def split_roads(roads: list[Road]) -> list[NewSegment]:
    """Split all old rows into the new-segment table (convenience wrapper)."""
    return split_groups(group_by_line(roads))


__all__ = [
    "LineGroup",
    "ProjectedRow",
    "group_by_line",
    "split_groups",
    "split_roads",
]

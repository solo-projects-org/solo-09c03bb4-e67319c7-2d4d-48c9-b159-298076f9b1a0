"""Domain objects shared by parsing, splitting, mapping and export."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .geometry import Direction, Point, format_ref


@dataclass(frozen=True)
class Road:
    """One row of the uploaded old road table.

    ``start`` -> ``end`` is the recorded direction; disease ratios are measured
    from ``start`` (0) to ``end`` (1).
    """

    row: int
    district: str
    segment: str
    layer: str
    start: Point
    end: Point

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.district, self.segment, self.layer)

    @property
    def ref(self) -> str:
        return format_ref(self.key)


@dataclass(frozen=True)
class NewSegment:
    """A maximal stretch of one line whose set of covering old roads is constant.

    New segments all run in their line's canonical direction (x > 0, or
    straight up when x == 0).  That makes the new baseline independent of upload
    order and of whether the old rows happened to be recorded in reverse.
    """

    segment_id: str
    layer: str
    start: Point
    end: Point
    direction: Direction
    axis_start: int  # low end, in canonical-axis step units
    axis_end: int  # high end, in canonical-axis step units
    group_id: int
    covering: tuple[Road, ...]
    same_direction_covering: tuple[Road, ...]
    reverse_covering: tuple[Road, ...]

    @property
    def covering_refs(self) -> str:
        return ";".join(road.ref for road in self.covering)

    @property
    def same_direction_refs(self) -> str:
        return ";".join(road.ref for road in self.same_direction_covering)

    @property
    def reverse_refs(self) -> str:
        return ";".join(road.ref for road in self.reverse_covering)

    @property
    def covering_districts(self) -> tuple[str, ...]:
        return tuple(sorted({road.district for road in self.covering}))

    @property
    def has_reverse_overlap(self) -> bool:
        return bool(self.same_direction_covering and self.reverse_covering)

    @property
    def axis_length(self) -> int:
        return self.axis_end - self.axis_start

    @property
    def length_metres(self) -> float:
        return self.axis_length * self.direction.length()

    def ratio_from_axis(self, position: Fraction) -> Fraction:
        """Ratio of an axis position in this segment's own 0..1 direction."""
        return (position - self.axis_start) / self.axis_length


@dataclass(frozen=True)
class RawDisease:
    """One parsed disease row, before its original road reference is resolved."""

    row: int
    record_id: str
    original_ref: str
    start_ratio: Fraction
    end_ratio: Fraction


@dataclass(frozen=True)
class ResolvedDisease:
    """A disease row matched to its original road."""

    raw: RawDisease
    road: Road


@dataclass(frozen=True)
class DiseasePiece:
    """One disease interval clipped to one new segment.

    ``start_ratio`` and ``end_ratio`` are the traversal entry/exit of the
    disease, expressed in the new segment's own 0..1 direction.  When the new
    segment runs against the disease's original direction, the entry ratio is
    greater than the exit ratio; ``same_direction`` makes that explicit.
    """

    disease: ResolvedDisease
    sequence: int
    new_segment: NewSegment
    start_ratio: Fraction
    end_ratio: Fraction
    same_direction: bool

    @property
    def relation(self) -> str:
        if self.start_ratio == self.end_ratio:
            return "点状"
        return "同向" if self.same_direction else "反向"

    @property
    def length_metres(self) -> float:
        return abs(float(self.end_ratio - self.start_ratio)) * self.new_segment.length_metres


@dataclass(frozen=True)
class Issue:
    """A validation or processing problem; any issue blocks the whole batch."""

    source: str  # "roads" | "diseases" | "batch"
    row: int | None
    record_id: str | None
    message: str

    @property
    def source_label(self) -> str:
        return {"roads": "道路表", "diseases": "病害表", "batch": "批次"}[self.source]

    @property
    def location(self) -> str:
        parts: list[str] = []
        if self.record_id:
            parts.append(f"记录号 {self.record_id}")
        if self.row is not None:
            parts.append(f"第 {self.row} 行")
        return "，".join(parts)


def parse_ref(text: str) -> tuple[str, str, str] | None:
    """Parse ``区号/段号/层号`` (full-width slash accepted)."""
    normalised = text.strip().replace("／", "/")
    parts = [part.strip() for part in normalised.split("/")]
    if len(parts) != 3 or not all(parts):
        return None
    return (parts[0], parts[1], parts[2])

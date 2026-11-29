"""Resolve disease rows to old roads and map them onto new segments.

Mapping is exact: a disease's ratios are turned into exact axis positions on
the old road's line (``Fraction``), clipped against each new segment's integer
axis bounds, and converted back to the new segment's own ratios.  Because the
clipping is done with exact arithmetic, a disease crossing several cut points
is reported once in every segment it traverses, with no gap at a cut point and
no duplicate piece where two segments merely touch.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from .models import (
    DiseasePiece,
    Issue,
    NewSegment,
    RawDisease,
    ResolvedDisease,
    Road,
    parse_ref,
)
from .splitting import LineGroup, ProjectedRow


@dataclass(frozen=True)
class Placement:
    """Where an old road sits on its line group."""

    group: LineGroup
    row: ProjectedRow


def placement_index(groups: list[LineGroup]) -> dict[tuple[str, str, str], Placement]:
    index: dict[tuple[str, str, str], Placement] = {}
    for group in groups:
        for row in group.rows:
            index[row.road.key] = Placement(group=group, row=row)
    return index


def resolve_diseases(
    diseases: list[RawDisease],
    roads_by_key: dict[tuple[str, str, str], Road],
    placements: dict[tuple[str, str, str], Placement],
) -> tuple[list[ResolvedDisease], list[Issue]]:
    """Match each disease row to an existing old road and check its interval."""
    resolved: list[ResolvedDisease] = []
    issues: list[Issue] = []
    for raw in diseases:
        key = parse_ref(raw.original_ref)
        if key is None:
            issues.append(
                Issue(
                    "diseases",
                    raw.row,
                    raw.record_id,
                    f"原路段“{raw.original_ref}”格式不是 区号/段号/层号",
                )
            )
            continue
        road = roads_by_key.get(key)
        if road is None:
            issues.append(
                Issue(
                    "diseases",
                    raw.row,
                    raw.record_id,
                    f"原路段“{raw.original_ref}”在道路表中不存在",
                )
            )
            continue
        if key not in placements:
            issues.append(
                Issue(
                    "diseases",
                    raw.row,
                    raw.record_id,
                    f"原路段“{raw.original_ref}”没有对应的新路段，无法换算",
                )
            )
            continue
        problems: list[str] = []
        if not (0 <= raw.start_ratio <= 1) or not (0 <= raw.end_ratio <= 1):
            problems.append(
                f"起止比例 {_ratio_text(raw.start_ratio)}～{_ratio_text(raw.end_ratio)} 超出 0～1"
            )
        if raw.start_ratio > raw.end_ratio:
            problems.append(
                f"起始比例 {_ratio_text(raw.start_ratio)} 大于结束比例 {_ratio_text(raw.end_ratio)}"
            )
        if problems:
            issues.append(Issue("diseases", raw.row, raw.record_id, "；".join(problems)))
            continue
        resolved.append(ResolvedDisease(raw=raw, road=road))
    return resolved, issues


def _ratio_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def map_diseases(
    resolved: list[ResolvedDisease],
    placements: dict[tuple[str, str, str], Placement],
    segments: list[NewSegment],
) -> tuple[list[DiseasePiece], list[Issue]]:
    """Map every resolved disease onto the new segments it passes through."""
    by_group: dict[int, list[NewSegment]] = defaultdict(list)
    for segment in segments:
        by_group[segment.group_id].append(segment)
    starts_by_group: dict[int, list[int]] = {}
    for group_id, bucket in by_group.items():
        bucket.sort(key=lambda s: s.axis_start)
        starts_by_group[group_id] = [s.axis_start for s in bucket]

    pieces: list[DiseasePiece] = []
    issues: list[Issue] = []
    for disease in resolved:
        placement = placements.get(disease.road.key)
        if placement is None:
            issues.append(
                Issue(
                    "diseases",
                    disease.raw.row,
                    disease.raw.record_id,
                    "找不到原路段所在直线，无法换算",
                )
            )
            continue
        group_segments = by_group.get(placement.group.group_id, [])
        group_pieces = _pieces_for(
            disease, placement, group_segments, starts_by_group.get(placement.group.group_id, [])
        )
        covered = sum(
            abs(piece.end_ratio - piece.start_ratio) * piece.new_segment.axis_length
            for piece in group_pieces
        )
        expected = abs(disease.raw.end_ratio - disease.raw.start_ratio) * abs(
            placement.row.last - placement.row.first
        )
        if covered != expected:
            issues.append(
                Issue(
                    "diseases",
                    disease.raw.row,
                    disease.raw.record_id,
                    "内部校验失败：病害区间未能完整落到新路段上",
                )
            )
            continue
        if not group_pieces and disease.raw.start_ratio != disease.raw.end_ratio:
            issues.append(
                Issue(
                    "diseases",
                    disease.raw.row,
                    disease.raw.record_id,
                    "病害区间没有落到任何新路段上",
                )
            )
            continue
        pieces.extend(group_pieces)
    return pieces, issues


def _pieces_for(
    disease: ResolvedDisease,
    placement: Placement,
    segments: list[NewSegment],
    starts: list[int],
) -> list[DiseasePiece]:
    row = placement.row
    span = Fraction(row.last - row.first)
    pa = Fraction(row.first) + disease.raw.start_ratio * span
    pb = Fraction(row.first) + disease.raw.end_ratio * span
    original_forward = row.forward

    if pa == pb:
        # A point exactly on a cut belongs to two touching new segments.  Prefer
        # the one still covered by the disease's own old road, so the mapping
        # never reports a disease on a segment its old road does not cover.
        candidates = [
            segment
            for segment in segments
            if segment.axis_start <= pa <= segment.axis_end
        ]
        own = [
            segment
            for segment in candidates
            if any(road.key == disease.road.key for road in segment.covering)
        ]
        chosen = (own or candidates or [None])[0]
        if chosen is None:
            return []
        ratio = chosen.ratio_from_axis(pa)
        return [
            DiseasePiece(
                disease=disease,
                sequence=1,
                new_segment=chosen,
                start_ratio=ratio,
                end_ratio=ratio,
                same_direction=original_forward,
            )
        ]

    low, high = (pa, pb) if pa < pb else (pb, pa)
    forward = pb > pa
    first_index = max(0, bisect_right(starts, low) - 1)
    hits: list[NewSegment] = []
    for segment in segments[first_index:]:
        if segment.axis_start >= high:
            break
        if segment.axis_end > low:
            hits.append(segment)
    hits.sort(key=lambda segment: segment.axis_start, reverse=not forward)
    pieces: list[DiseasePiece] = []
    for sequence, segment in enumerate(hits, start=1):
        overlap_low = max(low, Fraction(segment.axis_start))
        overlap_high = min(high, Fraction(segment.axis_end))
        if forward:
            entry, exit_ = overlap_low, overlap_high
        else:
            entry, exit_ = overlap_high, overlap_low
        pieces.append(
            DiseasePiece(
                disease=disease,
                sequence=sequence,
                new_segment=segment,
                start_ratio=segment.ratio_from_axis(entry),
                end_ratio=segment.ratio_from_axis(exit_),
                same_direction=forward,
            )
        )
    return pieces

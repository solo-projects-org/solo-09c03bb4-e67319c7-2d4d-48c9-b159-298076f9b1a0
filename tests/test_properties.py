"""Randomised consistency checks for splitting and remapping.

These complement the hand-written cases: for random input, the generated
segments must partition every covered stretch exactly once, and every disease
must be represented exactly once per new segment it touches.
"""

from __future__ import annotations

import random
from fractions import Fraction
from itertools import pairwise

from road_split.mapping import map_diseases, placement_index
from road_split.models import Point, RawDisease, ResolvedDisease, Road
from road_split.splitting import group_by_line, split_groups


def make_roads(rng: random.Random, count: int) -> list[Road]:
    roads: list[Road] = []
    for i in range(count):
        start = rng.randrange(0, 50) * 10
        length = rng.randrange(1, 12) * 10
        reverse = rng.random() < 0.4
        district = rng.choice(["A", "B"])
        a = Point(start, 0)
        b = Point(start + length, 0)
        roads.append(
            Road(i + 2, district, str(i), "1", b if reverse else a, a if reverse else b)
        )
    return roads


def _x_span(segment) -> tuple[int, int]:
    return (min(segment.start.x, segment.end.x), max(segment.start.x, segment.end.x))


def test_segments_partition_every_covered_point_exactly_once():
    rng = random.Random(20260501)
    for _trial in range(200):
        roads = make_roads(rng, rng.randrange(1, 12))
        if not roads:
            continue
        segments = split_groups(group_by_line(roads))

        boundaries = {0}
        for road in roads:
            boundaries.add(road.start.x)
            boundaries.add(road.end.x)
        points = sorted(boundaries)
        samples = [Fraction(p) for p in points]
        for a, b in pairwise(points):
            samples.append(Fraction(a + b, 2))

        for sample in samples:
            hits = [
                s
                for s in segments
                if Fraction(_x_span(s)[0]) <= sample <= Fraction(_x_span(s)[1])
            ]
            expected = any(
                min(r.start.x, r.end.x) <= sample <= max(r.start.x, r.end.x)
                for r in roads
            )
            assert expected == bool(hits)
            if not hits:
                continue
            # A covered sample is inside one segment, or exactly on the cut
            # between two neighbours; never inside three at once.
            assert len(hits) <= 2
            interiors = [
                s
                for s in segments
                if Fraction(_x_span(s)[0]) < sample < Fraction(_x_span(s)[1])
            ]
            assert len(interiors) <= 1
            assert all(s.covering_refs for s in hits)


def test_segments_in_a_group_never_overlap_and_are_sorted():
    rng = random.Random(7)
    for _trial in range(200):
        roads = make_roads(rng, rng.randrange(1, 12))
        if not roads:
            continue
        segments = split_groups(group_by_line(roads))
        by_group: dict[int, list] = {}
        for segment in segments:
            by_group.setdefault(segment.group_id, []).append(segment)
        for bucket in by_group.values():
            for left, right in pairwise(bucket):
                assert left.axis_end <= right.axis_start


def test_segment_covering_sets_are_constant_within_a_segment():
    rng = random.Random(11)
    for _trial in range(100):
        roads = make_roads(rng, rng.randrange(1, 12))
        if not roads:
            continue
        for segment in split_groups(group_by_line(roads)):
            lo, hi = _x_span(segment)
            covering = set(segment.covering_refs.split(";"))
            assert covering
            expected = {
                road.ref
                for road in roads
                if min(road.start.x, road.end.x) <= lo
                and max(road.start.x, road.end.x) >= hi
            }
            # No old row may start or end strictly inside a new segment, so the
            # covering set is exactly the rows spanning the whole segment.
            assert covering == expected


def test_random_diseases_are_fully_covered_once_per_segment():
    rng = random.Random(99)
    for _trial in range(100):
        roads = make_roads(rng, rng.randrange(2, 12))
        if not roads:
            continue
        groups = group_by_line(roads)
        segments = split_groups(groups)
        placements = placement_index(groups)
        road = rng.choice(roads)
        start = Fraction(rng.randrange(0, 11), 10)
        end = Fraction(rng.randrange(0, 11), 10)
        if start > end:
            start, end = end, start
        disease = RawDisease(2, "R", road.ref, start, end)
        resolved = [ResolvedDisease(disease, road)]
        pieces, issues = map_diseases(resolved, placements, segments)
        assert issues == []
        if start == end:
            assert len(pieces) == 1
            continue
        total_expected = abs((end - start) * (road.end.x - road.start.x))
        total_actual = sum(
            abs(piece.end_ratio - piece.start_ratio) * piece.new_segment.axis_length
            for piece in pieces
        )
        assert total_actual == total_expected
        # Pieces are listed along the original direction and never repeat a
        # new segment; each contributes a non-empty slice.
        x_positions = [_x_span(piece.new_segment) for piece in pieces]
        if road.end.x > road.start.x:
            assert [lo for lo, _ in x_positions] == sorted(lo for lo, _ in x_positions)
        else:
            assert [hi for _, hi in x_positions] == sorted(
                (hi for _, hi in x_positions), reverse=True
            )
        assert len({piece.new_segment.segment_id for piece in pieces}) == len(pieces)
        assert all(piece.start_ratio != piece.end_ratio for piece in pieces)

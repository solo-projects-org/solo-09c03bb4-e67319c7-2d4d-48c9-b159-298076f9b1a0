"""Tests for exact geometry, splitting and disease remapping."""

from __future__ import annotations

from fractions import Fraction

import pytest

from road_split.geometry import Point, format_metres, format_ratio
from road_split.models import Road
from road_split.parsing import parse_diseases, parse_roads
from road_split.pipeline import run_batch
from road_split.splitting import group_by_line, split_groups


def road(row: int, district: str, segment: str, layer: str, start, end) -> Road:
    return Road(row, district, segment, layer, Point(*start), Point(*end))


def run(roads_text: str, diseases_text: str):
    return run_batch(roads_text.encode("utf-8"), diseases_text.encode("utf-8"))


def pieces_by_record(result) -> dict[str, list]:
    grouped = {}
    for piece in result.pieces:
        grouped.setdefault(piece.disease.raw.record_id, []).append(piece)
    return grouped


# --------------------------------------------------------------------------
# Parsing


def test_parse_roads_accepts_bom_and_aliases():
    text = "﻿区号,段号,层号,起点X,起点Y,终点X,终点Y\nA,1,1,0,0,10,0\n"
    parsed = parse_roads(text)
    assert not parsed.issues
    assert parsed.roads[0].key == ("A", "1", "1")


def test_parse_roads_rejects_duplicate_ref():
    text = "区号,段号,层号,起点x,起点y,终点x,终点y\nA,1,1,0,0,10,0\nA,1,1,5,0,15,0\n"
    parsed = parse_roads(text)
    assert parsed.issues[0].row == 3
    assert "重复" in parsed.issues[0].message


def test_parse_roads_rejects_zero_length():
    text = "区号,段号,层号,起点x,起点y,终点x,终点y\nA,1,1,5,5,5,5\n"
    parsed = parse_roads(text)
    assert parsed.issues and "起终点相同" in parsed.issues[0].message


def test_parse_diseases_reads_percent_and_fraction():
    text = "记录号,原路段,起始比例,结束比例\nR1,A/1/1,25%,0.5\n"
    parsed = parse_diseases(text)
    assert not parsed.issues
    assert parsed.diseases[0].start_ratio == Fraction(1, 4)


# --------------------------------------------------------------------------
# Splitting


def test_adjacent_same_direction_rows_join_into_one_line():
    roads = [
        road(2, "A", "1", "1", (0, 0), (100, 0)),
        road(3, "A", "2", "1", (100, 0), (300, 0)),
    ]
    groups = group_by_line(roads)
    assert len(groups) == 1
    segments = split_groups(groups)
    assert [(s.axis_start, s.axis_end) for s in segments] == [(0, 100), (100, 300)]
    # Distinct covering rows still produce distinct segments, as coverage changes.
    assert segments[0].covering_refs == "A/1/1"
    assert segments[1].covering_refs == "A/2/1"


def test_overlapping_rows_split_at_every_endpoint():
    roads = [
        road(2, "A", "1", "1", (0, 0), (200, 0)),
        road(3, "A", "2", "1", (150, 0), (400, 0)),
    ]
    segments = split_groups(group_by_line(roads))
    assert [(s.axis_start, s.axis_end) for s in segments] == [(0, 150), (150, 200), (200, 400)]
    assert [s.covering_refs for s in segments] == ["A/1/1", "A/1/1;A/2/1", "A/2/1"]
    assert all(not s.has_reverse_overlap for s in segments)


def test_reverse_overlap_shares_one_segment():
    roads = [
        road(2, "A", "1", "1", (0, 0), (200, 0)),
        road(3, "B", "2", "1", (200, 0), (0, 0)),
    ]
    segments = split_groups(group_by_line(roads))
    assert len(segments) == 1
    segment = segments[0]
    assert segment.has_reverse_overlap
    assert segment.covering_refs == "A/1/1;B/2/1"
    assert segment.reverse_refs == "B/2/1"
    # New segments always follow the canonical direction.
    assert (segment.start, segment.end) == (Point(0, 0), Point(200, 0))


def test_opposite_partial_overlap_creates_three_segments():
    roads = [
        road(2, "A", "1", "1", (0, 0), (200, 0)),
        road(3, "B", "2", "1", (300, 0), (100, 0)),
    ]
    segments = split_groups(group_by_line(roads))
    assert [(s.axis_start, s.axis_end, s.covering_refs) for s in segments] == [
        (0, 100, "A/1/1"),
        (100, 200, "A/1/1;B/2/1"),
        (200, 300, "B/2/1"),
    ]


def test_different_layers_do_not_merge():
    roads = [
        road(2, "A", "1", "1", (0, 0), (100, 0)),
        road(3, "A", "2", "2", (0, 0), (100, 0)),
    ]
    segments = split_groups(group_by_line(roads))
    assert len(segments) == 2
    assert {s.layer for s in segments} == {"1", "2"}


def test_parallel_but_offset_lines_do_not_merge():
    roads = [
        road(2, "A", "1", "1", (0, 0), (100, 0)),
        road(3, "A", "2", "1", (0, 5), (100, 5)),
    ]
    segments = split_groups(group_by_line(roads))
    assert len(segments) == 2


def test_collinear_diagonal_line_uses_integer_axis():
    roads = [
        road(2, "A", "1", "1", (0, 0), (300, 400)),
        road(3, "A", "2", "1", (600, 800), (300, 400)),
    ]
    segments = split_groups(group_by_line(roads))
    assert len(segments) == 2
    assert segments[0].length_metres == pytest.approx(500)
    assert segments[1].length_metres == pytest.approx(500)


def test_long_road_is_not_expanded_per_metre():
    # A 10,000,000 m road with two overlaps must produce only a few segments.
    roads = [
        road(2, "A", "1", "1", (0, 0), (10_000_000, 0)),
        road(3, "A", "2", "1", (4_000_000, 0), (6_000_000, 0)),
    ]
    segments = split_groups(group_by_line(roads))
    assert len(segments) == 3


# --------------------------------------------------------------------------
# Mapping


def _batch(roads, diseases):
    roads_text = "区号,段号,层号,起点x,起点y,终点x,终点y\n" + "\n".join(
        f"{r.district},{r.segment},{r.layer},{r.start.x},{r.start.y},{r.end.x},{r.end.y}"
        for r in roads
    )
    disease_text = "记录号,原路段,起始比例,结束比例\n" + "\n".join(
        f"{record},{ref},{start},{end}" for record, ref, start, end in diseases
    )
    return run(roads_text, disease_text)


def test_disease_pieces_cover_cut_points_without_gaps_or_duplicates():
    result = _batch(
        [
            road(2, "A", "1", "1", (0, 0), (100, 0)),
            road(3, "A", "2", "1", (100, 0), (300, 0)),
            road(4, "A", "3", "1", (300, 0), (600, 0)),
        ],
        [("R1", "A/1/1", "0.5", "1")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert [p.new_segment.segment_id for p in pieces] == ["N00001"]
    # The disease ends at axis 100, exactly the cut point; it belongs to N00001 only.
    assert pieces[0].start_ratio == Fraction(1, 2)
    assert pieces[0].end_ratio == 1


def test_disease_crossing_cut_points_lists_segments_in_original_direction():
    result = _batch(
        [
            road(2, "A", "1", "1", (0, 0), (300, 0)),
            road(3, "A", "2", "1", (100, 0), (200, 0)),
        ],
        [("R1", "A/1/1", "0.25", "1")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert [p.sequence for p in pieces] == [1, 2, 3]
    assert [p.new_segment.segment_id for p in pieces] == ["N00001", "N00002", "N00003"]
    assert (pieces[0].start_ratio, pieces[0].end_ratio) == (Fraction(3, 4), 1)
    assert (pieces[1].start_ratio, pieces[1].end_ratio) == (0, 1)
    assert (pieces[2].start_ratio, pieces[2].end_ratio) == (0, 1)
    # 75 m of the 300 m road, no gap and no double count.
    assert sum(p.length_metres for p in pieces) == pytest.approx(225)


def test_disease_on_reverse_road_gets_reversed_ratios_in_canonical_segments():
    result = _batch(
        [
            road(2, "A", "1", "1", (0, 0), (200, 0)),
            road(3, "B", "2", "1", (200, 0), (0, 0)),
        ],
        [("R1", "B/2/1", "0", "0.5")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert len(pieces) == 1
    piece = pieces[0]
    # B/2/1 starts at axis 200 and runs to axis 0; half of it reaches axis 100.
    assert piece.same_direction is False
    assert piece.start_ratio == 1
    assert piece.end_ratio == Fraction(1, 2)


def test_disease_on_reverse_road_crossing_multiple_segments():
    result = _batch(
        [
            road(2, "A", "1", "1", (0, 0), (100, 0)),
            road(3, "A", "2", "1", (100, 0), (200, 0)),
            road(4, "B", "3", "1", (200, 0), (0, 0)),
        ],
        [("R1", "B/3/1", "0", "1")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert [p.new_segment.segment_id for p in pieces] == ["N00002", "N00001"]
    assert [(p.start_ratio, p.end_ratio) for p in pieces] == [(1, 0), (1, 0)]
    assert all(not p.same_direction for p in pieces)


def test_point_disease_maps_to_one_piece():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A/1/1", "0.3", "0.3")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert len(pieces) == 1
    assert pieces[0].relation == "点状"
    assert pieces[0].length_metres == 0


def test_disease_starting_exactly_at_a_cut_point_does_not_duplicate_previous_segment():
    result = _batch(
        [
            road(2, "A", "1", "1", (0, 0), (100, 0)),
            road(3, "A", "2", "1", (100, 0), (200, 0)),
        ],
        [("R1", "A/1/1", "0.5", "1")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert len(pieces) == 1
    assert pieces[0].new_segment.segment_id == "N00001"


def test_whole_road_disease_is_clipped_to_every_covering_segment():
    result = _batch(
        [
            road(2, "A", "1", "2", (0, 0), (120, 0)),
            road(3, "A", "2", "2", (40, 0), (80, 0)),
        ],
        [("R1", "A/2/2", "0", "1")],
    )
    assert result.ok
    pieces = pieces_by_record(result)["R1"]
    assert [p.new_segment.segment_id for p in pieces] == ["N00002"]
    assert sum(p.length_metres for p in pieces) == pytest.approx(40)


def test_long_road_disease_is_clipped_to_all_covering_segments():
    result = _batch(
        [
            road(2, "A", "1", "2", (0, 0), (120, 0)),
            road(3, "A", "2", "2", (40, 0), (80, 0)),
        ],
        [("R1", "A/1/2", "0", "1"), ("R2", "A/2/2", "0", "1")],
    )
    assert result.ok
    grouped = pieces_by_record(result)
    assert [p.new_segment.segment_id for p in grouped["R1"]] == [
        "N00001",
        "N00002",
        "N00003",
    ]
    assert sum(p.length_metres for p in grouped["R1"]) == pytest.approx(120)
    assert [p.new_segment.segment_id for p in grouped["R2"]] == ["N00002"]


# --------------------------------------------------------------------------
# Validation: whole batch must fail


def test_missing_original_road_blocks_whole_batch():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A/1/1", "0", "1"), ("R2", "Z/9/9", "0", "1")],
    )
    assert not result.ok
    assert len(result.issues) == 1
    issue = result.issues[0]
    assert issue.source == "diseases"
    assert issue.record_id == "R2"
    assert issue.row == 3
    assert "不存在" in issue.message
    # No export contents are produced for a failed batch.
    assert result.pieces == []


def test_out_of_range_ratio_blocks_whole_batch():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A/1/1", "0.2", "1.2")],
    )
    assert not result.ok
    assert "超出" in result.issues[0].message


def test_inverted_ratio_blocks_whole_batch():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A/1/1", "0.8", "0.2")],
    )
    assert not result.ok
    assert "大于" in result.issues[0].message


def test_bad_reference_format_blocks_whole_batch():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A-1-1", "0", "1")],
    )
    assert not result.ok
    assert "格式" in result.issues[0].message


def test_all_issues_are_collected_not_just_the_first():
    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [
            ("R1", "Z/1/1", "0", "1"),
            ("R2", "A/1/1", "0", "2"),
            ("R3", "A/1/1", "-1", "0.5"),
        ],
    )
    assert not result.ok
    assert {issue.record_id for issue in result.issues} == {"R1", "R2", "R3"}


# --------------------------------------------------------------------------
# Formatting


def test_format_ratio_is_exact_for_terminating_values_and_rounded_otherwise():
    assert format_ratio(Fraction(1, 4)) == "0.25"
    assert format_ratio(Fraction(1, 3), places=6) == "0.333333"
    assert format_ratio(Fraction(2, 3), places=6) == "0.666667"


def test_format_metres_trims_zeros():
    assert format_metres(150.0) == "150"
    assert format_metres(0.0) == "0"
    assert format_metres(12.5) == "12.5"


# --------------------------------------------------------------------------
# Pipeline output


def test_csv_export_has_matching_row_counts_and_bom():
    from road_split.export import diseases_csv, roads_csv

    result = _batch(
        [road(2, "A", "1", "1", (0, 0), (100, 0))],
        [("R1", "A/1/1", "0", "1")],
    )
    assert result.ok
    roads = roads_csv(result.segments)
    diseases = diseases_csv(result.pieces)
    assert roads.startswith("﻿".encode())
    assert diseases.startswith("﻿".encode())
    assert len(roads.decode("utf-8-sig").strip().splitlines()) == 2
    assert len(diseases.decode("utf-8-sig").strip().splitlines()) == 2

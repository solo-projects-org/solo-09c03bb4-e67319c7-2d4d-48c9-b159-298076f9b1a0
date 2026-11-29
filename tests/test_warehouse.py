"""Tests for staged warehouse submissions, persistence and scale rules."""

from __future__ import annotations

import threading
from fractions import Fraction

import pytest

from road_split.geometry import Direction, Point
from road_split.models import DiseasePiece, NewSegment, RawDisease, ResolvedDisease, Road
from road_split.warehouse import StoredPiece, WarehouseStore, warehouse_csv

SEGMENTS = {
    "N1": NewSegment(
        segment_id="N1", layer="1", start=Point(0, 0), end=Point(10, 0),
        direction=Direction(1, 0), axis_start=0, axis_end=10, group_id=1,
        covering=(), same_direction_covering=(), reverse_covering=(),
    ),
    "N2": NewSegment(
        segment_id="N2", layer="1", start=Point(10, 0), end=Point(20, 0),
        direction=Direction(1, 0), axis_start=10, axis_end=20, group_id=1,
        covering=(), same_direction_covering=(), reverse_covering=(),
    ),
}
STUB_ROAD = Road(0, "A", "1", "1", Point(0, 0), Point(10, 0))


def make_piece(
    row: int,
    record: str,
    segment_id: str,
    start_ratio: str,
    end_ratio: str,
    sequence: int = 1,
    same_direction: bool = True,
) -> DiseasePiece:
    raw = RawDisease(
        row=row,
        record_id=record,
        original_ref="A/1/1",
        start_ratio=Fraction(start_ratio),
        end_ratio=Fraction(end_ratio),
    )
    return DiseasePiece(
        disease=ResolvedDisease(raw=raw, road=STUB_ROAD),
        sequence=sequence,
        new_segment=SEGMENTS[segment_id],
        start_ratio=Fraction(start_ratio),
        end_ratio=Fraction(end_ratio),
        same_direction=same_direction,
    )


def pieces_by_row(mapping: dict[int, list[DiseasePiece]]) -> dict[int, list[DiseasePiece]]:
    return mapping


@pytest.fixture()
def store(tmp_path) -> WarehouseStore:
    return WarehouseStore(tmp_path / "batch-token")


def test_first_round_publishes_pieces_with_scales(store):
    mapping = pieces_by_row({2: [make_piece(2, "R1", "N1", "1/4", "1/2")]})
    result = store.submit(["2"], mapping, now=1.0)
    assert result.accepted
    assert result.published_rows == [2]
    assert result.round_no == 1
    piece = result.state.pieces[0]
    assert piece.source_row == 2 and piece.record_id == "R1" and piece.segment_id == "N1"
    assert abs(piece.start_scale - 250) <= 1
    assert abs(piece.end_scale - 500) <= 1
    assert piece.start_scale < piece.end_scale


def test_unselected_rows_do_not_consume_scales(store):
    # Submit only row 2 first; row 3's position must not pin anything.
    mapping = {
        2: [make_piece(2, "R1", "N1", "1/2", "1/2")],
        3: [make_piece(3, "R2", "N1", "1/4", "1/4")],
    }
    first = store.submit(["2"], mapping, now=1.0)
    scale_at_half = first.state.pieces[0].start_scale
    second = store.submit(["3"], mapping, now=2.0)
    # Row 3 sits before row 2 on the segment and gets a strictly smaller scale.
    later_piece = next(piece for piece in second.state.pieces if piece.source_row == 3)
    assert later_piece.start_scale < scale_at_half
    assert second.round_no == 2


def test_same_exact_position_shares_the_published_scale(store):
    mapping = {
        2: [make_piece(2, "R1", "N1", "1/3", "1/3")],
        3: [make_piece(3, "R2", "N1", "1/3", "1/3")],
    }
    first = store.submit(["2"], mapping, now=1.0)
    first_scale = first.state.pieces[0].start_scale
    second = store.submit(["3"], mapping, now=2.0)
    second_piece = next(piece for piece in second.state.pieces if piece.source_row == 3)
    assert second_piece.start_scale == first_scale
    assert second_piece.end_scale == first_scale


def test_duplicate_source_row_adds_no_new_detail(store):
    mapping = {2: [make_piece(2, "R1", "N1", "0", "1")]}
    first = store.submit(["2", "2"], mapping, now=1.0)
    assert first.accepted and len(first.state.pieces) == 1
    second = store.submit(["2"], mapping, now=2.0)
    assert second.accepted
    assert second.published_rows == []
    assert second.skipped_rows == [2]
    assert len(second.state.pieces) == 1
    assert second.round_no == 1


def test_invalid_row_number_rejects_whole_round_and_keeps_prior_state(store):
    mapping = {2: [make_piece(2, "R1", "N1", "0", "1")]}
    store.submit(["2"], mapping, now=1.0)
    result = store.submit(["2", "99"], mapping, now=2.0)
    assert result.rejected
    assert result.invalid_rows == [99]
    assert result.published_rows == []
    # Prior publication is untouched and still on disk.
    view = store.load_view("token")
    assert [piece.source_row for piece in view.state.pieces] == [2]
    assert view.state.round_no == 1


def test_non_integer_input_is_reported_as_invalid_input(store):
    mapping = {2: [make_piece(2, "R1", "N1", "0", "1")]}
    result = store.submit(["abc", "2", "3"], mapping, now=1.0)
    assert result.rejected
    assert result.invalid_inputs == ["abc"]
    assert result.invalid_rows == [3]


def test_scale_shortage_rejects_whole_round_without_partial_publish(store):
    # 1002 distinct interior positions on one segment cannot fit 0..1000 with
    # strict ordering; every one of them is in the same rejected round.
    mapping = {
        2: [
            make_piece(2, f"R{i}", "N1", f"{i}/1003", f"{i}/1003")
            for i in range(1, 1003)
        ]
    }
    result = store.submit(["2"], mapping, now=1.0)
    assert result.rejected
    assert result.scale_errors and result.scale_errors[0]["segment_id"] == "N1"
    assert store.load_view("token") is None  # nothing was written


def test_published_scales_are_fixed_across_rounds(store):
    mapping = {
        2: [make_piece(2, "R1", "N1", "1/2", "1/2")],
        3: [make_piece(3, "R2", "N1", "1/2", "3/4")],
    }
    first = store.submit(["2"], mapping, now=1.0)
    fixed = first.state.pieces[0].start_scale
    second = store.submit(["3"], mapping, now=2.0)
    half_piece = next(
        piece for piece in second.state.pieces
        if piece.source_row == 3 and piece.start_position == Fraction(1, 2)
    )
    assert half_piece.start_scale == fixed
    assert half_piece.end_scale > fixed


def test_reverse_piece_keeps_original_start_end_order(store):
    # Reverse piece: start_ratio > end_ratio; the start scale must stay larger.
    mapping = {2: [make_piece(2, "R1", "N1", "3/4", "1/4", same_direction=False)]}
    result = store.submit(["2"], mapping, now=1.0)
    piece = result.state.pieces[0]
    assert piece.relation == "反向"
    assert piece.start_scale > piece.end_scale
    assert abs(piece.start_scale - 750) <= 1
    assert abs(piece.end_scale - 250) <= 1


def test_cross_cut_disease_keeps_one_detail_per_segment_in_sequence(store):
    mapping = {
        2: [
            make_piece(2, "R1", "N1", "1/2", "1", sequence=1),
            make_piece(2, "R1", "N2", "0", "1", sequence=2),
        ]
    }
    result = store.submit(["2"], mapping, now=1.0)
    pieces = result.state.pieces
    assert [piece.segment_id for piece in pieces] == ["N1", "N2"]
    assert [piece.sequence for piece in pieces] == [1, 2]
    # Segment N1's disease ends exactly at its pinned end; N2 spans its full axis.
    assert pieces[0].end_scale == 1000
    assert (pieces[1].start_scale, pieces[1].end_scale) == (0, 1000)


def test_state_persists_between_store_instances(tmp_path):
    directory = tmp_path / "batch-token"
    mapping = {2: [make_piece(2, "R1", "N1", "0", "1")]}
    WarehouseStore(directory).submit(["2"], mapping, now=1.0)
    view = WarehouseStore(directory).load_view("token")
    assert view is not None
    assert view.state.pieces[0].record_id == "R1"
    assert view.pieces_by_row[2][0].source_row == 2


def test_concurrent_rounds_serialise_and_all_rows_are_published(store):
    mapping = {
        row: [make_piece(row, f"R{row}", "N1", f"{row}/100", f"{row}/100")]
        for row in range(2, 22)
    }
    errors: list[Exception] = []

    def worker(rows: list[int]) -> None:
        try:
            store.submit([str(row) for row in rows], mapping, now=1.0)
        except Exception as exc:  # pragma: no cover - surfaced via assertion
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=([row],))
        for row in range(2, 22)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    view = store.load_view("token")
    assert len(view.state.pieces) == 20
    # Strictly ordered, distinct interior scales; each within one step.
    scales = sorted(piece.start_scale for piece in view.state.pieces)
    assert scales == sorted(set(scales))
    for piece in view.state.pieces:
        assert abs(piece.start_scale - 1000 * piece.start_position) <= 1


def test_warehouse_csv_contains_required_columns_and_all_published_rows(store):
    mapping = {
        2: [
            make_piece(2, "R1", "N1", "1/2", "1", sequence=1),
            make_piece(2, "R1", "N2", "0", "1/4", sequence=2),
        ],
        3: [make_piece(3, "R2", "N1", "1/4", "1/4")],
    }
    store.submit(["2", "3"], mapping, now=1.0)
    view = store.load_view("token")
    data = warehouse_csv(view.state.pieces).decode("utf-8-sig")
    lines = data.strip().splitlines()
    assert lines[0].startswith("来源行号,记录号,原路段,新段号,经过序号,起始刻度,结束刻度,方向关系")
    body = lines[1:]
    assert len(body) == 3
    assert all(line.split(",")[0] in {"2", "3"} for line in body)
    # Sorted by source row then sequence.
    assert body[0].split(",")[0] == "2" and body[1].split(",")[0] == "2"
    assert body[2].split(",")[0] == "3"


def test_stored_piece_json_round_trip():
    piece = StoredPiece(
        source_row=2, record_id="R1", original_ref="A/1/1", segment_id="N1",
        sequence=1, start_position=Fraction(1, 3), end_position=Fraction(2, 3),
        start_scale=333, end_scale=667, same_direction=True,
    )
    restored = StoredPiece.from_json(piece.to_json())
    assert restored == piece

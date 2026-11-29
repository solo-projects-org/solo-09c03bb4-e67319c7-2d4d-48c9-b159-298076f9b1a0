"""Tests for the integer 0..1000 scale assignment algorithm."""

from __future__ import annotations

from fractions import Fraction

import pytest

from road_split.scaling import SCALE_MAX, SCALE_MIN, PositionRequest, ScaleError, assign_scales


def pos(value: str, fixed: bool = False, scale: int | None = None) -> PositionRequest:
    return PositionRequest(Fraction(value), fixed=fixed, fixed_scale=scale)


def test_ends_are_pinned_to_0_and_1000_even_without_requests():
    assignment = assign_scales([])
    assert assignment[Fraction(0)] == 0
    assert assignment[Fraction(1)] == 1000


def test_midpoint_position_within_one_step_of_exact_value():
    assignment = assign_scales([pos("1/3"), pos("2/3")])
    assert abs(assignment[Fraction(1, 3)] - 1000 / 3) <= 1
    assert abs(assignment[Fraction(2, 3)] - 2000 / 3) <= 1
    assert assignment[Fraction(1, 3)] < assignment[Fraction(2, 3)]


def test_same_position_shares_one_scale():
    assignment = assign_scales([pos("1/4"), pos("1/4"), pos("1/4")])
    # Greedy picks the smallest feasible scale (249 is one step off exact 250).
    assert assignment[Fraction(1, 4)] == 249
    assert abs(assignment[Fraction(1, 4)] - 250) <= 1
    # Two pinned ends plus one distinct interior position.
    assert len(assignment) == 3


def test_distinct_positions_keep_strict_order():
    requests = [pos(f"{i}/10") for i in range(1, 10)]
    assignment = assign_scales(requests)
    scales = [assignment[Fraction(i, 10)] for i in range(0, 11)]
    assert scales[0] == 0 and scales[-1] == 1000
    for left, right in zip(scales, scales[1:]):
        assert left < right
    for i, scale in enumerate(scales):
        assert abs(scale - 100 * i) <= 1


def test_every_assigned_scale_respects_one_step_tolerance():
    requests = [pos(f"{i}/7") for i in range(1, 7)]
    assignment = assign_scales(requests)
    for position, scale in assignment.items():
        assert SCALE_MIN <= scale <= SCALE_MAX
        assert abs(scale - 1000 * position) <= 1


def test_fixed_anchor_is_immutable_and_shared():
    assignment = assign_scales([pos("1/2", fixed=True, scale=499), pos("1/2")])
    assert assignment[Fraction(1, 2)] == 499
    # Still within one step of the exact position (500).
    assert abs(499 - 500) <= 1


def test_fixed_anchor_forces_later_positions_after_it():
    # The anchor at 0.5 = 800 (200 steps off) violates tolerance itself, so the
    # request must be rejected rather than silently moved.
    with pytest.raises(ScaleError):
        assign_scales([pos("1/2", fixed=True, scale=800)])


def test_tolerance_conflict_between_very_close_positions_is_detected():
    # Both exact positions round onto scale 0 inside the one-step tolerance, so
    # they cannot receive two strictly increasing integer scales.
    with pytest.raises(ScaleError):
        assign_scales([pos("1/10000"), pos("1/5000")])


def test_more_than_1001_distinct_positions_cannot_fit():
    # 1002 distinct positions need strictly increasing integers from a set of
    # 1001 values; the last groups exhaust the available scales.
    requests = [pos(f"{i}/1001") for i in range(1, 1002)]
    with pytest.raises(ScaleError):
        assign_scales(requests)


def test_second_round_keeps_published_scale_and_extends_order():
    first = assign_scales([pos("1/4"), pos("1/2")])
    anchors = [
        pos("1/4", True, first[Fraction(1, 4)]),
        pos("1/2", True, first[Fraction(1, 2)]),
    ]
    second = assign_scales([*anchors, pos("3/4"), pos("9/10")])
    assert second[Fraction(1, 4)] == first[Fraction(1, 4)]
    assert second[Fraction(1, 2)] == first[Fraction(1, 2)]
    assert second[Fraction(1, 2)] < second[Fraction(3, 4)] < second[Fraction(9, 10)] < 1000
    for position, scale in second.items():
        assert abs(scale - 1000 * position) <= 1


def test_dense_first_round_blocks_later_insertion_and_round_is_rejected():
    # Publish two positions that occupy the only feasible scales near the start.
    first = assign_scales([pos("1/2000"), pos("1/1000")])
    anchors = [
        pos(Fraction(1, 2000), True, first[Fraction(1, 2000)]),
        pos(Fraction(1, 1000), True, first[Fraction(1, 1000)]),
    ]
    # A new distinct position between them cannot be inserted later.
    with pytest.raises(ScaleError):
        assign_scales([*anchors, pos("3/4000")])


def test_positions_at_exact_ends_use_pinned_scales():
    assignment = assign_scales([pos("0"), pos("1"), pos("1/2")])
    assert assignment[Fraction(0)] == 0
    assert assignment[Fraction(1)] == 1000
    assert 0 < assignment[Fraction(1, 2)] < 1000


def test_point_disease_positions_round_to_nearest_feasible_scale():
    assignment = assign_scales([pos("0.3"), pos("0.3005")])
    scales = sorted(assignment.values())
    assert all(0 <= scale <= 1000 for scale in scales)
    # The close pair must remain strictly ordered.
    assert assignment[Fraction(3005, 10000)] > assignment[Fraction(3, 10)]

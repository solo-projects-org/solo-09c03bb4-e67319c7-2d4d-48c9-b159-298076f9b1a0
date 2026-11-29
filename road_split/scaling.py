"""Integer 0..1000 scale assignment along a new segment.

A warehouse stores every published disease position as an integer scale on its
new segment.  The segment's two ends are pinned to 0 and 1000.  A disease has
an exact position ``p`` (a ``Fraction`` in 0..1, measured along the segment's
own direction); its scale ``s`` must satisfy::

    |s - 1000*p| <= 1            (at most one scale-step off the exact value)
    s in {0, 1, ..., 1000}

Two disease details at the *same* exact position share one scale, while two
*different* positions keep a strict order.  Scales already published are fixed
forever: they enter every later batch as immutable anchors.

The assignment problem is therefore an order-preserving integer embedding with
fixed anchors and per-position tolerance intervals.  Positions are processed
left to right in groups (one group per distinct exact position, fixed and
candidate intervals intersected); a single greedy pass is both necessary and
sufficient because every interval is an integer range and the lower bound only
grows.  When the feasible interval of some group is empty, or a fixed anchor
contradicts an earlier one, the whole batch is infeasible ("刻度不足") and no
scale may be published — the caller rejects the entire batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

SCALE_MIN = 0
SCALE_MAX = 1000
TOLERANCE = 1  # |assigned scale - exact scaled position| may not exceed one step


class ScaleError(ValueError):
    """No feasible integer scale assignment exists for a new segment."""


@dataclass(frozen=True)
class PositionRequest:
    """One exact position a batch wants to place on a new segment.

    ``fixed`` marks positions already published (their scale is immutable);
    several requests with the same position collapse onto one scale.
    """

    position: Fraction
    fixed: bool = False
    fixed_scale: int | None = None


def _tolerance_bounds(position: Fraction) -> tuple[int, int]:
    """Integer interval [ceil(1000p-1), floor(1000p+1)] clipped to 0..1000."""
    target = SCALE_MAX * position
    low = target - TOLERANCE
    high = target + TOLERANCE
    low_int = -(-low.numerator // low.denominator)  # ceil, valid for non-negative values
    high_int = high.numerator // high.denominator  # floor
    return max(SCALE_MIN, low_int), min(SCALE_MAX, high_int)


@dataclass(frozen=True)
class _Group:
    position: Fraction
    low: int
    high: int
    fixed_scale: int | None  # set when the position is already published


def _build_groups(
    requests: list[PositionRequest],
) -> list[_Group]:
    by_position: dict[Fraction, _Group] = {}
    for request in requests:
        tol_low, tol_high = _tolerance_bounds(request.position)
        existing = by_position.get(request.position)
        if existing is None:
            fixed_scale = request.fixed_scale if request.fixed else None
            by_position[request.position] = _Group(
                position=request.position,
                low=tol_low,
                high=tol_high,
                fixed_scale=fixed_scale,
            )
            continue
        # Same exact position: intersect tolerance intervals and merge anchors.
        low = max(existing.low, tol_low)
        high = min(existing.high, tol_high)
        fixed_scale = existing.fixed_scale
        if request.fixed:
            if fixed_scale is not None and fixed_scale != request.fixed_scale:
                raise ScaleError(
                    f"位置 {request.position} 的已发布刻度冲突：{fixed_scale} != {request.fixed_scale}"
                )
            fixed_scale = request.fixed_scale
        if fixed_scale is not None:
            low = max(low, fixed_scale)
            high = min(high, fixed_scale)
        by_position[request.position] = _Group(request.position, low, high, fixed_scale)

    groups = sorted(by_position.values(), key=lambda group: group.position)

    # The two segment ends are pinned permanently.
    pinned: list[_Group] = [
        _Group(Fraction(0), SCALE_MIN, SCALE_MIN, SCALE_MIN),
        _Group(Fraction(1), SCALE_MAX, SCALE_MAX, SCALE_MAX),
    ]
    merged = {group.position: group for group in groups}
    for pin in pinned:
        if pin.position in merged:
            group = merged[pin.position]
            scale = pin.fixed_scale
            merged[pin.position] = _Group(
                group.position,
                max(group.low, scale),
                min(group.high, scale),
                scale if group.fixed_scale is None else group.fixed_scale,
            )
        else:
            merged[pin.position] = pin
    return sorted(merged.values(), key=lambda group: group.position)


def assign_scales(requests: list[PositionRequest]) -> dict[Fraction, int]:
    """Assign one integer scale per distinct exact position.

    Returns a mapping ``position -> scale`` covering every requested position
    (including the pinned ends).  Raises :class:`ScaleError` when no feasible
    assignment exists; in that case the caller must reject the whole batch.
    """
    groups = _build_groups(requests)
    assignment: dict[Fraction, int] = {}
    previous = SCALE_MIN - 1
    for index, group in enumerate(groups):
        low = max(group.low, previous + 1)
        high = group.high
        if group.fixed_scale is not None:
            # A published anchor cannot move; verify it against its interval and
            # the strict ordering of distinct positions.
            if not (low <= group.fixed_scale <= high):
                raise ScaleError(
                    f"位置 {group.position} 无法在 0..1000 整数刻度内保持先后与一格误差"
                )
            chosen = group.fixed_scale
        else:
            if low > high:
                raise ScaleError(
                    f"位置 {group.position} 附近刻度不足，无法保持严格先后且误差不超过一格"
                )
            # Smallest feasible value leaves the most room for later positions.
            chosen = low
        assignment[group.position] = chosen
        previous = chosen

    # Defensive invariant: the last distinct position must reach the pinned end.
    if previous != SCALE_MAX:
        raise ScaleError("新段末端刻度必须固定为 1000")
    return assignment

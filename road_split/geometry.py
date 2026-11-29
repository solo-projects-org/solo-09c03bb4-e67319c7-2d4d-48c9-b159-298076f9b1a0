"""Exact one-dimensional geometry on integer-metre road segments.

All splitting and ratio conversion happens in integer axis parameters and
``Fraction`` values.  Long roads are never sampled metre by metre, and no
floating point error can move a cut-point or lose a millimetre at a boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from math import gcd


@dataclass(frozen=True)
class Point:
    """An endpoint in integer metres."""

    x: int
    y: int

    def as_tuple(self) -> tuple[int, int]:
        return (self.x, self.y)


@dataclass(frozen=True)
class Direction:
    """A direction vector, normally reduced to its primitive integer form."""

    x: int
    y: int

    @classmethod
    def from_points(cls, start: Point, end: Point) -> Direction | None:
        dx = end.x - start.x
        dy = end.y - start.y
        if dx == 0 and dy == 0:
            return None
        return cls(dx, dy).normalised()

    def normalised(self) -> Direction:
        """Reduce to the primitive integer vector, preserving sign."""
        divisor = gcd(abs(self.x), abs(self.y))
        if divisor == 0:
            raise ValueError("zero direction vector")
        return Direction(self.x // divisor, self.y // divisor)

    def canonical(self) -> Direction:
        """Orient so that x > 0, or x == 0 and y > 0."""
        if self.x < 0 or (self.x == 0 and self.y < 0):
            return self.opposite()
        return self

    def key(self) -> tuple[int, int]:
        return (self.x, self.y)

    def opposite(self) -> Direction:
        return Direction(-self.x, -self.y)

    def dot(self, other: Direction) -> int:
        return self.x * other.x + self.y * other.y

    def squared_norm(self) -> int:
        return self.x * self.x + self.y * self.y

    def length(self) -> float:
        return self.squared_norm() ** 0.5

    def __neg__(self) -> Direction:
        return self.opposite()


def format_ratio(value: Fraction, places: int = 12) -> str:
    """Render an exact ratio as a decimal string.

    Terminating decimals are exact.  Repeating decimals are rounded half-up at
    ``places`` digits, far finer than survey precision, while every internal
    calculation stays exact.
    """
    if value.denominator == 1:
        return str(value.numerator)
    with localcontext() as ctx:
        ctx.prec = 50
        decimal_value = Decimal(value.numerator) / Decimal(value.denominator)
        quant = Decimal(1).scaleb(-places)
        rounded = decimal_value.quantize(quant, rounding=ROUND_HALF_UP)
    return _trim(rounded)


def format_metres(value: float, places: int = 3) -> str:
    """Render a length in metres, trimming trailing zeros."""
    if value == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = 30
        quant = Decimal(1).scaleb(-places)
        rounded = Decimal(value).quantize(quant, rounding=ROUND_HALF_UP)
    return _trim(rounded)


def _trim(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def format_ref(key: tuple[str, str, str]) -> str:
    return f"{key[0]}/{key[1]}/{key[2]}"

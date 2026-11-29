"""CSV reading, header validation and row parsing for both uploads."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from fractions import Fraction

from .geometry import Point
from .models import Issue, RawDisease, Road

ROAD_HEADERS = {
    "district": ("区号", "district"),
    "segment": ("段号", "segment"),
    "layer": ("层号", "layer"),
    "start_x": ("起点x", "起点X", "start_x"),
    "start_y": ("起点y", "起点Y", "start_y"),
    "end_x": ("终点x", "终点X", "end_x"),
    "end_y": ("终点y", "终点Y", "end_y"),
}

DISEASE_HEADERS = {
    "record": ("记录号", "record", "record_id"),
    "original": ("原路段", "original", "original_ref", "路段"),
    "start_ratio": ("起始比例", "原方向起始比例", "start_ratio"),
    "end_ratio": ("结束比例", "原方向结束比例", "end_ratio"),
}


class HeaderError(ValueError):
    """The uploaded CSV is empty or lacks required columns."""


class CsvReadError(ValueError):
    """The uploaded bytes cannot be read as UTF-8 CSV."""


def decode_csv(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CsvReadError("无法识别编码，请使用 UTF-8 或 GB18030 编码的 CSV")


def _read_rows(text: str) -> tuple[list[str], list[tuple[int, list[str]]]]:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise HeaderError("CSV 文件为空") from None
    rows: list[tuple[int, list[str]]] = []
    for line_no, row in enumerate(reader, start=2):
        if not row or all(not cell.strip() for cell in row):
            continue
        rows.append((line_no, row))
    return header, rows


def _clean(names: list[str]) -> list[str]:
    return [name.strip().lstrip("﻿") for name in names]


def _missing_headers(header: list[str], spec: dict[str, tuple[str, ...]]) -> list[str]:
    present = set(_clean(header))
    return [aliases[0] for aliases in spec.values() if not any(a in present for a in aliases)]


def _column_index(header: list[str], spec: dict[str, tuple[str, ...]]) -> dict[str, int]:
    cleaned = _clean(header)
    index: dict[str, int] = {}
    for canonical, aliases in spec.items():
        for alias in aliases:
            if alias in cleaned:
                index[canonical] = cleaned.index(alias)
                break
    return index


def _cell(row: list[str], index: dict[str, int], name: str) -> str:
    position = index[name]
    return row[position].strip() if position < len(row) else ""


@dataclass
class ParsedRoads:
    roads: list[Road]
    issues: list[Issue]


@dataclass
class ParsedDiseases:
    diseases: list[RawDisease]
    issues: list[Issue]


def _parse_int(value: str, label: str, row: int, issues: list[Issue]) -> int | None:
    if not value:
        issues.append(Issue("roads", row, None, f"{label}为空"))
        return None
    try:
        return int(value)
    except ValueError:
        issues.append(Issue("roads", row, None, f"{label}“{value}”不是整数米"))
        return None


def parse_roads(text: str) -> ParsedRoads:
    try:
        header, rows = _read_rows(text)
    except HeaderError as exc:
        return ParsedRoads([], [Issue("roads", None, None, str(exc))])
    missing = _missing_headers(header, ROAD_HEADERS)
    if missing:
        return ParsedRoads([], [Issue("roads", None, None, "缺少列：" + "、".join(missing))])
    index = _column_index(header, ROAD_HEADERS)
    issues: list[Issue] = []
    roads: list[Road] = []
    seen: dict[tuple[str, str, str], int] = {}
    for row_no, row in rows:
        district = _cell(row, index, "district")
        segment = _cell(row, index, "segment")
        layer = _cell(row, index, "layer")
        if not district or not segment or not layer:
            issues.append(Issue("roads", row_no, None, "区号/段号/层号不能为空"))
            continue
        sx = _parse_int(_cell(row, index, "start_x"), "起点x", row_no, issues)
        sy = _parse_int(_cell(row, index, "start_y"), "起点y", row_no, issues)
        ex = _parse_int(_cell(row, index, "end_x"), "终点x", row_no, issues)
        ey = _parse_int(_cell(row, index, "end_y"), "终点y", row_no, issues)
        if None in (sx, sy, ex, ey):
            continue
        start, end = Point(sx, sy), Point(ex, ey)
        if start == end:
            issues.append(
                Issue("roads", row_no, None, f"路段 {district}/{segment}/{layer} 起终点相同，无法确定方向")
            )
            continue
        key = (district, segment, layer)
        if key in seen:
            issues.append(
                Issue(
                    "roads",
                    row_no,
                    None,
                    f"路段 {district}/{segment}/{layer} 重复定义（首次出现于第 {seen[key]} 行）",
                )
            )
            continue
        seen[key] = row_no
        roads.append(Road(row_no, district, segment, layer, start, end))
    if not roads and not issues:
        issues.append(Issue("roads", None, None, "道路表没有数据行"))
    return ParsedRoads(roads, issues)


def _parse_ratio(value: str, label: str, row: int, record: str, issues: list[Issue]) -> Fraction | None:
    if not value:
        issues.append(Issue("diseases", row, record, f"{label}为空"))
        return None
    text = value.strip()
    percent = text.endswith("%")
    if percent:
        text = text[:-1].strip()
    try:
        ratio = Fraction(text)
    except (ValueError, ZeroDivisionError):
        issues.append(Issue("diseases", row, record, f"{label}“{value}”不是数字"))
        return None
    return ratio / 100 if percent else ratio


def parse_diseases(text: str) -> ParsedDiseases:
    try:
        header, rows = _read_rows(text)
    except HeaderError as exc:
        return ParsedDiseases([], [Issue("diseases", None, None, str(exc))])
    missing = _missing_headers(header, DISEASE_HEADERS)
    if missing:
        return ParsedDiseases([], [Issue("diseases", None, None, "缺少列：" + "、".join(missing))])
    index = _column_index(header, DISEASE_HEADERS)
    issues: list[Issue] = []
    diseases: list[RawDisease] = []
    for row_no, row in rows:
        record = _cell(row, index, "record")
        original = _cell(row, index, "original")
        if not record:
            issues.append(Issue("diseases", row_no, None, "记录号为空"))
            continue
        if not original:
            issues.append(Issue("diseases", row_no, record, "原路段为空"))
            continue
        start = _parse_ratio(_cell(row, index, "start_ratio"), "起始比例", row_no, record, issues)
        end = _parse_ratio(_cell(row, index, "end_ratio"), "结束比例", row_no, record, issues)
        if start is None or end is None:
            continue
        diseases.append(
            RawDisease(
                row=row_no,
                record_id=record,
                original_ref=original,
                start_ratio=start,
                end_ratio=end,
            )
        )
    if not diseases and not issues:
        issues.append(Issue("diseases", None, None, "病害表没有数据行"))
    return ParsedDiseases(diseases, issues)

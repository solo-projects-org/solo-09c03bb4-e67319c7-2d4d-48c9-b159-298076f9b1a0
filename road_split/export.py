"""CSV export for the generated new-segment and disease tables.

Both downloads are produced from the same in-memory batch that was shown on
the page, so the road table and the disease table always agree.  Files start
with a UTF-8 BOM so spreadsheet tools open the Chinese headers correctly.
"""

from __future__ import annotations

import csv
import io

from .geometry import format_metres, format_ratio
from .models import DiseasePiece, NewSegment

ROAD_COLUMNS = [
    "新段编号",
    "层号",
    "共线组号",
    "起点x",
    "起点y",
    "终点x",
    "终点y",
    "方向dx",
    "方向dy",
    "段长(米)",
    "覆盖区号",
    "覆盖原路段",
    "同向原路段",
    "反向原路段",
    "反向重合",
]

DISEASE_COLUMNS = [
    "记录号",
    "原路段",
    "原方向起比例",
    "原方向止比例",
    "新段编号",
    "新段层号",
    "新段起点x",
    "新段起点y",
    "新段终点x",
    "新段终点y",
    "在新段方向的起始比例",
    "在新段方向的结束比例",
    "新段内比例下限",
    "新段内比例上限",
    "方向关系",
    "段内长度(米)",
    "经过序号",
]


def _writer(buffer: io.StringIO) -> csv.writer:
    return csv.writer(buffer, lineterminator="\r\n")


def roads_csv(segments: list[NewSegment]) -> bytes:
    buffer = io.StringIO()
    writer = _writer(buffer)
    writer.writerow(ROAD_COLUMNS)
    for segment in segments:
        writer.writerow(
            [
                segment.segment_id,
                segment.layer,
                segment.group_id,
                segment.start.x,
                segment.start.y,
                segment.end.x,
                segment.end.y,
                segment.direction.x,
                segment.direction.y,
                format_metres(segment.length_metres),
                ";".join(segment.covering_districts),
                segment.covering_refs,
                segment.same_direction_refs,
                segment.reverse_refs,
                "是" if segment.has_reverse_overlap else "否",
            ]
        )
    return ("﻿" + buffer.getvalue()).encode("utf-8")


def diseases_csv(pieces: list[DiseasePiece]) -> bytes:
    buffer = io.StringIO()
    writer = _writer(buffer)
    writer.writerow(DISEASE_COLUMNS)
    for piece in pieces:
        disease = piece.disease
        segment = piece.new_segment
        writer.writerow(
            [
                disease.raw.record_id,
                disease.raw.original_ref,
                format_ratio(disease.raw.start_ratio),
                format_ratio(disease.raw.end_ratio),
                segment.segment_id,
                segment.layer,
                segment.start.x,
                segment.start.y,
                segment.end.x,
                segment.end.y,
                format_ratio(piece.start_ratio),
                format_ratio(piece.end_ratio),
                format_ratio(min(piece.start_ratio, piece.end_ratio)),
                format_ratio(max(piece.start_ratio, piece.end_ratio)),
                piece.relation,
                format_metres(piece.length_metres),
                piece.sequence,
            ]
        )
    return ("﻿" + buffer.getvalue()).encode("utf-8")

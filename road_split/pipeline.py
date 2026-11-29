"""End-to-end batch pipeline: parse, split, resolve, map, package.

A batch either succeeds completely or reports issues and produces nothing.
That keeps a partially reconciled export from being mistaken for a finished
one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .export import diseases_csv, roads_csv
from .mapping import map_diseases, placement_index, resolve_diseases
from .models import DiseasePiece, Issue, NewSegment
from .parsing import (
    CsvReadError,
    ParsedDiseases,
    ParsedRoads,
    decode_csv,
    parse_diseases,
    parse_roads,
)
from .splitting import LineGroup, group_by_line, split_groups

MAX_ISSUES_SHOWN = 200


@dataclass
class BatchResult:
    issues: list[Issue] = field(default_factory=list)
    roads: list = field(default_factory=list)
    groups: list[LineGroup] = field(default_factory=list)
    segments: list[NewSegment] = field(default_factory=list)
    pieces: list[DiseasePiece] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def total_issue_count(self) -> int:
        return len(self.issues)

    @property
    def shown_issues(self) -> list[Issue]:
        return self.issues[:MAX_ISSUES_SHOWN]

    @property
    def hidden_issue_count(self) -> int:
        return max(0, len(self.issues) - MAX_ISSUES_SHOWN)

    def roads_csv(self) -> bytes:
        return roads_csv(self.segments)

    def diseases_csv(self) -> bytes:
        return diseases_csv(self.pieces)

    @property
    def reverse_overlap_segments(self) -> list[NewSegment]:
        return [segment for segment in self.segments if segment.has_reverse_overlap]


def run_batch(roads_data: bytes, diseases_data: bytes) -> BatchResult:
    """Run a whole batch from two uploaded files' bytes."""
    try:
        roads_text = decode_csv(roads_data)
    except CsvReadError as exc:
        return BatchResult(issues=[Issue("roads", None, None, str(exc))])
    try:
        diseases_text = decode_csv(diseases_data)
    except CsvReadError as exc:
        return BatchResult(issues=[Issue("diseases", None, None, str(exc))])

    parsed_roads: ParsedRoads = parse_roads(roads_text)
    parsed_diseases: ParsedDiseases = parse_diseases(diseases_text)
    issues = list(parsed_roads.issues) + list(parsed_diseases.issues)
    if issues:
        return BatchResult(issues=issues, roads=parsed_roads.roads)

    groups = group_by_line(parsed_roads.roads)
    segments = split_groups(groups)
    placements = placement_index(groups)
    roads_by_key = {road.key: road for road in parsed_roads.roads}

    resolved, resolve_issues = resolve_diseases(parsed_diseases.diseases, roads_by_key, placements)
    if resolve_issues:
        return BatchResult(
            issues=resolve_issues,
            roads=parsed_roads.roads,
            groups=groups,
            segments=segments,
        )
    pieces, map_issues = map_diseases(resolved, placements, segments)
    if map_issues:
        return BatchResult(
            issues=map_issues,
            roads=parsed_roads.roads,
            groups=groups,
            segments=segments,
            pieces=pieces,
        )
    return BatchResult(
        issues=[],
        roads=parsed_roads.roads,
        groups=groups,
        segments=segments,
        pieces=pieces,
    )

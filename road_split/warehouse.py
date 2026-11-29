"""Disease warehouse: staged submissions onto published integer scales.

After a merge batch has produced the new-segment / disease-piece tables, the
operator submits disease rows into the warehouse in several rounds, referencing
the *original disease-table row numbers*.  Each round is one transaction:

* invalid source row numbers, or a new segment that cannot fit the requested
  positions into its 0..1000 integer scales, reject the **whole** round —
  nothing is published and previously published rounds stay downloadable;
* a source row already published is skipped and never adds a second detail;
* every newly published piece becomes immutable and pins its exact position to
  an integer scale, so later rounds share the same scale at the same position
  and keep a strict order between distinct positions;
* cross-cut-point diseases keep one detail per new segment, and reverse pieces
  keep the original start-before-end order (start scale >= end scale).

State lives in ``warehouse.json`` next to a batch's export files and is guarded
by an ``flock`` on a sibling lock file, so gunicorn workers and threads all
serialise on the actual on-disk state.  Concurrent rounds therefore receive
scales in the order in which they actually acquire the lock.
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from .models import DiseasePiece
from .scaling import PositionRequest, ScaleError, assign_scales

WAREHOUSE_FILENAME = "warehouse.json"
LOCK_FILENAME = "warehouse.lock"
SCHEMA_VERSION = 1

# In-process lock so threads inside one process do not even race for flock
# ordering; flock itself serialises across gunicorn worker processes.
_THREAD_LOCK = threading.RLock()

WAREHOUSE_COLUMNS = [
    "来源行号",
    "记录号",
    "原路段",
    "新段号",
    "经过序号",
    "起始刻度",
    "结束刻度",
    "方向关系",
]


@dataclass(frozen=True)
class StoredPiece:
    """One published disease detail on one new segment."""

    source_row: int
    record_id: str
    original_ref: str
    segment_id: str
    sequence: int
    start_position: Fraction  # exact position of the original start on this segment
    end_position: Fraction
    start_scale: int
    end_scale: int
    same_direction: bool

    @property
    def relation(self) -> str:
        if self.start_position == self.end_position:
            return "点状"
        return "同向" if self.same_direction else "反向"

    def to_json(self) -> dict:
        return {
            "source_row": self.source_row,
            "record_id": self.record_id,
            "original_ref": self.original_ref,
            "segment_id": self.segment_id,
            "sequence": self.sequence,
            "start_position": _fraction_text(self.start_position),
            "end_position": _fraction_text(self.end_position),
            "start_scale": self.start_scale,
            "end_scale": self.end_scale,
            "same_direction": self.same_direction,
        }

    @classmethod
    def from_json(cls, data: dict) -> "StoredPiece":
        return cls(
            source_row=int(data["source_row"]),
            record_id=data["record_id"],
            original_ref=data["original_ref"],
            segment_id=data["segment_id"],
            sequence=int(data["sequence"]),
            start_position=Fraction(data["start_position"]),
            end_position=Fraction(data["end_position"]),
            start_scale=int(data["start_scale"]),
            end_scale=int(data["end_scale"]),
            same_direction=bool(data["same_direction"]),
        )


@dataclass
class WarehouseState:
    pieces: list[StoredPiece] = field(default_factory=list)
    round_no: int = 0
    last_published_at: float | None = None

    @property
    def published_rows(self) -> set[int]:
        return {piece.source_row for piece in self.pieces}

    def to_json(self, now: float) -> dict:
        return {
            "version": SCHEMA_VERSION,
            "round_no": self.round_no,
            "last_published_at": now,
            "pieces": [piece.to_json() for piece in self.pieces],
        }

    @classmethod
    def from_json(cls, data: dict) -> "WarehouseState":
        state = cls(
            pieces=[StoredPiece.from_json(item) for item in data.get("pieces", [])],
            round_no=int(data.get("round_no", 0)),
            last_published_at=data.get("last_published_at"),
        )
        return state


@dataclass
class RejectedRound:
    """A round that was refused without touching the warehouse."""

    invalid_rows: list[int] = field(default_factory=list)
    invalid_inputs: list[str] = field(default_factory=list)
    scale_errors: list[dict] = field(default_factory=list)  # {"segment_id", "message"}

    @property
    def rejected(self) -> bool:
        return bool(self.invalid_rows or self.invalid_inputs or self.scale_errors)


@dataclass
class RoundResult:
    """Outcome of one submission attempt."""

    accepted: bool
    round_no: int | None
    published_rows: list[int]
    skipped_rows: list[int]
    invalid_rows: list[int]
    invalid_inputs: list[str]
    scale_errors: list[dict]
    state: WarehouseState

    @property
    def rejected(self) -> bool:
        return not self.accepted


@dataclass
class WarehouseView:
    """Everything the templates need to render the warehouse panel."""

    token: str
    state: WarehouseState
    pieces_by_row: dict[int, list[StoredPiece]]
    last_result: RoundResult | None = None


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


class WarehouseStore:
    """File-backed warehouse for one merge batch token."""

    def __init__(self, batch_dir: Path) -> None:
        self._dir = Path(batch_dir)
        self._path = self._dir / WAREHOUSE_FILENAME
        self._lock_path = self._dir / LOCK_FILENAME

    @property
    def exists(self) -> bool:
        return self._path.is_file()

    @contextmanager
    def _locked(self, exclusive: bool):
        import fcntl  # POSIX only; the shipped image and CI are Linux.

        self._dir.mkdir(parents=True, exist_ok=True)
        lock_file = open(self._lock_path, "a+")
        try:
            with _THREAD_LOCK:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        finally:
            lock_file.close()

    def _load(self) -> WarehouseState:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return WarehouseState()
        return WarehouseState.from_json(data)

    def _save(self, state: WarehouseState, now: float) -> None:
        staging = self._dir / f".tmp-{WAREHOUSE_FILENAME}-{os.getpid()}-{id(state)}"
        staging.write_text(
            json.dumps(state.to_json(now), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(staging, self._path)

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(
        self,
        row_inputs: list[str],
        pieces_by_source_row: dict[int, list[DiseasePiece]],
        now: float,
    ) -> RoundResult:
        """Validate and atomically publish one round of source rows."""
        with self._locked(exclusive=True):
            state = self._load()
            already = state.published_rows

            cleaned, invalid_inputs, invalid_rows = _parse_row_inputs(
                row_inputs, set(pieces_by_source_row)
            )
            rejected = RejectedRound(
                invalid_rows=sorted(invalid_rows),
                invalid_inputs=invalid_inputs,
            )

            # Rows already published never add details again; they are simply
            # skipped, even when resubmitted together with brand-new rows.
            candidate_rows = sorted(row for row in cleaned if row not in already)
            skipped_rows = sorted(row for row in cleaned if row in already)

            new_pieces: list[StoredPiece] = []
            if candidate_rows and not rejected.rejected:
                try:
                    new_pieces = self._plan_pieces(state, candidate_rows, pieces_by_source_row)
                except _ScaleFailure as failure:
                    rejected.scale_errors = failure.errors

            if rejected.rejected:
                # Whole round bounces; on-disk state is untouched.
                return RoundResult(
                    accepted=False,
                    round_no=None,
                    published_rows=[],
                    skipped_rows=skipped_rows,
                    invalid_rows=rejected.invalid_rows,
                    invalid_inputs=rejected.invalid_inputs,
                    scale_errors=rejected.scale_errors,
                    state=state,
                )

            if new_pieces:
                state.round_no += 1
                state.last_published_at = now
                state.pieces.extend(new_pieces)
                state.pieces.sort(key=lambda piece: (piece.source_row, piece.sequence, piece.segment_id))
                self._save(state, now)

            return RoundResult(
                accepted=True,
                round_no=state.round_no if new_pieces else state.round_no,
                published_rows=candidate_rows,
                skipped_rows=skipped_rows,
                invalid_rows=[],
                invalid_inputs=[],
                scale_errors=[],
                state=state,
            )

    def _plan_pieces(
        self,
        state: WarehouseState,
        candidate_rows: list[int],
        pieces_by_source_row: dict[int, list[DiseasePiece]],
    ) -> list[StoredPiece]:
        """Compute scales for every new piece across all touched segments.

        All segments are planned before anything is saved so a single short
        segment rejects the entire round.
        """
        candidate_pieces = [
            piece
            for row in candidate_rows
            for piece in sorted(pieces_by_source_row[row], key=lambda item: item.sequence)
        ]
        segment_ids = sorted({piece.new_segment.segment_id for piece in candidate_pieces})
        errors: list[dict] = []
        planned: list[StoredPiece] = []

        for segment_id in segment_ids:
            requests = self._requests_for_segment(state, candidate_pieces, segment_id)
            try:
                scales = assign_scales(requests)
            except ScaleError as exc:
                errors.append({"segment_id": segment_id, "message": str(exc)})
                continue
            for piece in candidate_pieces:
                if piece.new_segment.segment_id != segment_id:
                    continue
                raw = piece.disease.raw
                planned.append(
                    StoredPiece(
                        source_row=raw.row,
                        record_id=raw.record_id,
                        original_ref=raw.original_ref,
                        segment_id=segment_id,
                        sequence=piece.sequence,
                        start_position=piece.start_ratio,
                        end_position=piece.end_ratio,
                        start_scale=scales[piece.start_ratio],
                        end_scale=scales[piece.end_ratio],
                        same_direction=piece.same_direction,
                    )
                )
        if errors:
            raise _ScaleFailure(errors)
        return planned

    @staticmethod
    def _requests_for_segment(
        state: WarehouseState,
        candidate_pieces: list[DiseasePiece],
        segment_id: str,
    ) -> list[PositionRequest]:
        requests: list[PositionRequest] = []
        seen: set[tuple[Fraction, bool]] = set()

        def add(position: Fraction, fixed: bool, fixed_scale: int | None) -> None:
            key = (position, fixed)
            if key in seen:
                return
            seen.add(key)
            requests.append(PositionRequest(position, fixed=fixed, fixed_scale=fixed_scale))

        # Published anchors first; they are immutable constraints.
        for stored in state.pieces:
            if stored.segment_id != segment_id:
                continue
            add(stored.start_position, True, stored.start_scale)
            add(stored.end_position, True, stored.end_scale)
        for piece in candidate_pieces:
            if piece.new_segment.segment_id != segment_id:
                continue
            add(piece.start_ratio, False, None)
            add(piece.end_ratio, False, None)
        return requests

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def load_view(self, token: str) -> WarehouseView | None:
        if not self.exists:
            return None
        with self._locked(exclusive=False):
            state = self._load()
        grouped: dict[int, list[StoredPiece]] = {}
        for piece in state.pieces:
            grouped.setdefault(piece.source_row, []).append(piece)
        for rows in grouped.values():
            rows.sort(key=lambda piece: (piece.sequence, piece.segment_id))
        return WarehouseView(token=token, state=state, pieces_by_row=grouped)


class _ScaleFailure(Exception):
    def __init__(self, errors: list[dict]) -> None:
        super().__init__("scale assignment failed")
        self.errors = errors


def _parse_row_inputs(
    row_inputs: list[str], valid_rows: set[int]
) -> tuple[list[int], list[str], list[int]]:
    """Split free-form row input into unique rows, junk tokens and bad rows."""
    cleaned: list[int] = []
    invalid_inputs: list[str] = []
    invalid_rows: list[int] = []
    seen: set[int] = set()
    for token in row_inputs:
        text = token.strip()
        if not text:
            continue
        try:
            row = int(text)
        except ValueError:
            invalid_inputs.append(text)
            continue
        if row <= 0 or row not in valid_rows:
            invalid_rows.append(row)
            continue
        if row not in seen:
            seen.add(row)
            cleaned.append(row)
    return cleaned, invalid_inputs, invalid_rows


def warehouse_csv(pieces: list[StoredPiece]) -> bytes:
    """Point-in-time snapshot of every published record."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(WAREHOUSE_COLUMNS)
    ordered = sorted(pieces, key=lambda piece: (piece.source_row, piece.sequence, piece.segment_id))
    for piece in ordered:
        writer.writerow(
            [
                piece.source_row,
                piece.record_id,
                piece.original_ref,
                piece.segment_id,
                piece.sequence,
                piece.start_scale,
                piece.end_scale,
                piece.relation,
            ]
        )
    return ("﻿" + buffer.getvalue()).encode("utf-8")

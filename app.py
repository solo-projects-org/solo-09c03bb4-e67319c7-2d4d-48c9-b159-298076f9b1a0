"""Flask entry point for the road-baseline reconciliation tool.

Two CSV uploads (old roads and diseases) are processed as one batch.  A batch
that has any validation problem produces no export; a clean batch is kept under
an opaque token so the road table and the disease table can both be downloaded
from the very same run.
"""

from __future__ import annotations

import io
import json
import os
import re
import secrets
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import quote

from flask import Flask, abort, render_template, request, send_file, url_for

from road_split.geometry import format_metres, format_ratio
from road_split.models import DiseasePiece
from road_split.pipeline import BatchResult, run_batch
from road_split.warehouse import WarehouseStore, warehouse_csv

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "samples"
BATCH_TTL_SECONDS = 6 * 60 * 60
MAX_DISPLAY_ROWS = 300
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
TOKEN_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"
# A fixed default so every gunicorn worker shares one batch directory; point
# BATCH_DIR at a volume in production to survive container restarts.
DEFAULT_BATCH_DIR = Path(tempfile.gettempdir()) / "road-split-batches"


@dataclass
class StoredBatch:
    created: float
    roads_csv: bytes
    diseases_csv: bytes
    road_count: int
    piece_count: int


PIECES_FILENAME = "pieces-index.json"


def _piece_index(result: BatchResult) -> list[dict]:
    """Compact serialisation of disease pieces used by later warehouse rounds."""
    return [
        {
            "row": piece.disease.raw.row,
            "record_id": piece.disease.raw.record_id,
            "original_ref": piece.disease.raw.original_ref,
            "segment_id": piece.new_segment.segment_id,
            "sequence": piece.sequence,
            "start_ratio": f"{piece.start_ratio.numerator}/{piece.start_ratio.denominator}",
            "end_ratio": f"{piece.end_ratio.numerator}/{piece.end_ratio.denominator}",
            "same_direction": piece.same_direction,
        }
        for piece in result.pieces
    ]


def load_piece_index(directory: Path) -> dict[int, list[dict]]:
    """Load a batch's disease pieces grouped by original disease-table row."""
    data = json.loads((directory / PIECES_FILENAME).read_text(encoding="utf-8"))
    grouped: dict[int, list[dict]] = {}
    for item in data:
        grouped.setdefault(int(item["row"]), []).append(item)
    return grouped


class BatchStore:
    """Batches on disk under a temp dir, keyed by random tokens.

    Disk-backed rather than in-process so that gunicorn's multiple workers can
    all serve downloads for a batch created by any one of them.  Tokens are
    unguessable; entries expire after ``BATCH_TTL_SECONDS``.
    """

    def __init__(self, root: Path | None = None) -> None:
        self._root = root or Path(tempfile.mkdtemp(prefix="road-split-"))
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def put(self, result: BatchResult) -> str:
        token = secrets.token_urlsafe(18)
        # Build the batch in a sibling directory and rename it into place, so a
        # concurrent download never sees a half-written batch.
        staging = self._root / f".tmp-{token}"
        staging.mkdir(parents=True, exist_ok=False)
        try:
            (staging / "roads.csv").write_bytes(result.roads_csv())
            (staging / "diseases.csv").write_bytes(result.diseases_csv())
            (staging / PIECES_FILENAME).write_text(
                json.dumps(_piece_index(result), ensure_ascii=False),
                encoding="utf-8",
            )
            meta = {
                "created": time.time(),
                "road_count": len(result.segments),
                "piece_count": len(result.pieces),
            }
            (staging / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            staging.rename(self._root / token)
        except BaseException:
            self._remove(staging)
            raise
        self._purge()
        return token

    def get(self, token: str) -> StoredBatch | None:
        if not re.fullmatch(TOKEN_PATTERN, token):
            return None
        directory = self._root / token
        meta_path = directory / "meta.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            roads_csv = (directory / "roads.csv").read_bytes()
            diseases_csv = (directory / "diseases.csv").read_bytes()
        except (OSError, ValueError):
            return None
        if time.time() - meta["created"] > BATCH_TTL_SECONDS:
            self._remove(directory)
            return None
        return StoredBatch(
            created=meta["created"],
            roads_csv=roads_csv,
            diseases_csv=diseases_csv,
            road_count=meta["road_count"],
            piece_count=meta["piece_count"],
        )

    def _purge(self) -> None:
        with self._lock:
            cutoff = time.time() - BATCH_TTL_SECONDS
            for directory in self._root.iterdir():
                if not directory.is_dir() or directory.name.startswith(".tmp-"):
                    continue
                meta_path = directory / "meta.json"
                try:
                    created = json.loads(meta_path.read_text(encoding="utf-8"))["created"]
                except (OSError, ValueError, KeyError):
                    continue
                if created < cutoff:
                    self._remove(directory)

    @staticmethod
    def _remove(directory: Path) -> None:
        """Best-effort removal; another worker may be purging the same entry.

        The directory may also contain warehouse state (``warehouse.json`` and
        its lock file), so the whole tree is removed rather than unlinking a
        fixed list of export files.
        """
        import shutil

        shutil.rmtree(directory, ignore_errors=True)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    store = BatchStore(Path(os.environ.get("BATCH_DIR", DEFAULT_BATCH_DIR)))

    def render_result(result: BatchResult, title: str, mode: str = "upload", token: str | None = None):
        preview_segments = result.segments[:MAX_DISPLAY_ROWS]
        preview_pieces = result.pieces[:MAX_DISPLAY_ROWS]
        return render_template(
            "result.html",
            title=title,
            mode=mode,
            result=result,
            token=token,
            format_metres=format_metres,
            format_ratio=format_ratio,
            preview_segments=preview_segments,
            preview_pieces=preview_pieces,
            truncated_segments=max(0, len(result.segments) - len(preview_segments)),
            truncated_pieces=max(0, len(result.pieces) - len(preview_pieces)),
            max_display_rows=MAX_DISPLAY_ROWS,
        )

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            sample_available=SAMPLE_DIR.is_dir(),
        )

    @app.post("/process")
    def process():
        roads_file = request.files.get("roads")
        diseases_file = request.files.get("diseases")
        missing = [
            label
            for label, upload in (("道路表", roads_file), ("病害表", diseases_file))
            if upload is None or not upload.filename
        ]
        if missing:
            return (
                render_template(
                    "index.html",
                    sample_available=SAMPLE_DIR.is_dir(),
                    form_error="请选择上传文件：" + "、".join(missing),
                ),
                400,
            )
        result = run_batch(roads_file.read(), diseases_file.read())
        token = store.put(result) if result.ok else None
        return render_result(result, "处理结果", mode="upload", token=token)

    @app.post("/demo")
    def demo():
        roads_path = SAMPLE_DIR / "roads.csv"
        diseases_path = SAMPLE_DIR / "diseases.csv"
        if not roads_path.is_file() or not diseases_path.is_file():
            abort(404, description="示例文件不存在")
        result = run_batch(roads_path.read_bytes(), diseases_path.read_bytes())
        token = store.put(result) if result.ok else None
        return render_result(result, "反向重合示例", mode="demo", token=token)

    @app.get("/download/<token>/<kind>")
    def download(token: str, kind: str):
        batch = store.get(token)
        if batch is None:
            abort(410, description="该批结果不存在或已过期，请重新处理上传文件")
        if kind == "roads":
            return _csv_download(batch.roads_csv, "roads.csv", "新路段表.csv")
        if kind == "diseases":
            return _csv_download(batch.diseases_csv, "diseases.csv", "病害新段对照表.csv")
        abort(404)

    def _warehouse_dir(token: str) -> Path | None:
        if not re.fullmatch(TOKEN_PATTERN, token):
            return None
        directory = store._root / token
        if not (directory / "meta.json").is_file():
            return None
        return directory

    def _rehydrate_pieces(directory: Path) -> dict[int, list[DiseasePiece]]:
        """Rebuild lightweight DiseasePiece-like objects from the batch index."""
        from fractions import Fraction

        from road_split.models import (
            DiseasePiece as Piece,
            NewSegment,
            RawDisease,
            ResolvedDisease,
            Road,
        )
        from road_split.geometry import Direction, Point

        # The warehouse only needs identities, ratios and segment ids, so the
        # geometry placeholders are never dereferenced.
        stub_segment = NewSegment(
            segment_id="",
            layer="",
            start=Point(0, 0),
            end=Point(0, 0),
            direction=Direction(1, 0),
            axis_start=0,
            axis_end=1,
            group_id=0,
            covering=(),
            same_direction_covering=(),
            reverse_covering=(),
        )
        stub_road = Road(0, "", "", "", Point(0, 0), Point(1, 0))
        grouped: dict[int, list[Piece]] = {}
        for row, items in load_piece_index(directory).items():
            bucket: list[Piece] = []
            for item in items:
                raw = RawDisease(
                    row=int(item["row"]),
                    record_id=item["record_id"],
                    original_ref=item["original_ref"],
                    start_ratio=Fraction(item["start_ratio"]),
                    end_ratio=Fraction(item["end_ratio"]),
                )
                piece = Piece(
                    disease=ResolvedDisease(raw=raw, road=stub_road),
                    sequence=int(item["sequence"]),
                    new_segment=replace(stub_segment, segment_id=item["segment_id"]),
                    start_ratio=Fraction(item["start_ratio"]),
                    end_ratio=Fraction(item["end_ratio"]),
                    same_direction=bool(item["same_direction"]),
                )
                bucket.append(piece)
            grouped[row] = bucket
        return grouped

    @app.post("/warehouse/<token>/submit")
    def warehouse_submit(token: str):
        directory = _warehouse_dir(token)
        if directory is None:
            abort(410, description="该批结果不存在或已过期，请重新处理上传文件")
        raw_text = request.form.get("rows", "")
        row_inputs = [part for part in re.split(r"[，,；;、\s]+", raw_text) if part.strip()]
        pieces_by_row = _rehydrate_pieces(directory)
        warehouse = WarehouseStore(directory)
        if not row_inputs:
            view = warehouse.load_view(token)
            return (
                render_template(
                    "warehouse.html",
                    title="病害分次入仓",
                    token=token,
                    view=view,
                    available_rows=sorted(pieces_by_row),
                    empty_error=True,
                ),
                400,
            )
        round_result = warehouse.submit(row_inputs, pieces_by_row, time.time())
        view = warehouse.load_view(token)
        available_rows = sorted(pieces_by_row)
        return render_template(
            "warehouse.html",
            title="病害分次入仓",
            token=token,
            view=view,
            available_rows=available_rows,
            last_result=round_result,
        )

    @app.get("/warehouse/<token>")
    def warehouse_page(token: str):
        directory = _warehouse_dir(token)
        if directory is None:
            abort(410, description="该批结果不存在或已过期，请重新处理上传文件")
        view = WarehouseStore(directory).load_view(token)
        pieces_by_row = _rehydrate_pieces(directory)
        available_rows = sorted(pieces_by_row)
        return render_template(
            "warehouse.html",
            title="病害分次入仓",
            token=token,
            view=view,
            available_rows=available_rows,
        )

    @app.get("/warehouse/<token>/download")
    def warehouse_download(token: str):
        directory = _warehouse_dir(token)
        if directory is None:
            abort(410, description="该批结果不存在或已过期，请重新处理上传文件")
        view = WarehouseStore(directory).load_view(token)
        if view is None:
            abort(404, description="仓库还没有发布任何记录")
        return _csv_download(
            warehouse_csv(view.state.pieces),
            "warehouse.csv",
            "病害入仓明细.csv",
        )

    @app.get("/samples/<name>")
    def sample_file(name: str):
        if name not in {"roads.csv", "diseases.csv"}:
            abort(404)
        path = SAMPLE_DIR / name
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="text/csv", as_attachment=True, download_name=name)

    @app.errorhandler(413)
    def too_large(_error):
        return (
            render_template(
                "index.html",
                sample_available=SAMPLE_DIR.is_dir(),
                form_error=f"上传文件过大，单次合计不能超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
            ),
            413,
        )

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    return app


def _csv_download(data: bytes, ascii_name: str, chinese_name: str):
    """Serve CSV with an ASCII filename fallback plus the RFC 5987 UTF-8 name."""
    response = send_file(
        io.BytesIO(data),
        mimetype="text/csv; charset=utf-8",
        as_attachment=True,
        download_name=ascii_name,
    )
    quoted = quote(chinese_name)
    response.headers["Content-Disposition"] = (
        f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quoted}'
    )
    return response


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        debug=False,
    )

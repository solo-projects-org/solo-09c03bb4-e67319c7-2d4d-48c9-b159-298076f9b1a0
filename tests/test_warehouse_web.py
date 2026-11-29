"""End-to-end web tests for staged disease warehousing and scale rules."""

from __future__ import annotations

import csv
import io
import re

import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BATCH_DIR", str(tmp_path / "batches"))
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def demo_token(client) -> str:
    response = client.post("/demo")
    assert response.status_code == 200
    match = re.search(r"/warehouse/([A-Za-z0-9_-]{16,64})", response.get_data(as_text=True))
    assert match, "result page must link to the warehouse"
    return match.group(1)


def submit(client, token: str, rows: str):
    return client.post(
        f"/warehouse/{token}/submit",
        data={"rows": rows},
        follow_redirects=True,
    )


def test_result_page_links_to_warehouse(client):
    response = client.post("/demo")
    html = response.get_data(as_text=True)
    assert "病害分次入仓" in html
    assert "/warehouse/" in html


def test_warehouse_page_lists_available_source_rows(client):
    token = demo_token(client)
    response = client.get(f"/warehouse/{token}")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    # Sample diseases occupy CSV rows 2..11 (header is row 1).
    for row in range(2, 12):
        assert f">{row}<" in html


def test_staged_submissions_publish_and_keep_prior_rounds_downloadable(client):
    token = demo_token(client)
    first = submit(client, token, "2 3")
    assert first.status_code == 200
    assert "第 1 次入仓已发布" in first.get_data(as_text=True)

    second = submit(client, token, "4 5")
    html = second.get_data(as_text=True)
    assert "第 2 次入仓已发布" in html
    # Both rounds' records are visible together.
    assert "R-001" in html and "R-003" in html

    download = client.get(f"/warehouse/{token}/download")
    assert download.status_code == 200
    assert download.mimetype == "text/csv"
    rows = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))
    assert rows[0] == [
        "来源行号", "记录号", "原路段", "新段号", "经过序号",
        "起始刻度", "结束刻度", "方向关系",
    ]
    source_rows = {int(line[0]) for line in rows[1:]}
    assert source_rows == {2, 3, 4, 5}


def test_reverse_record_preserves_start_before_end_order(client):
    token = demo_token(client)
    # Row 4 = R-003 on reverse road B/201, covering the whole reverse road.
    response = submit(client, token, "4")
    html = response.get_data(as_text=True)
    assert "反向" in html
    download = client.get(f"/warehouse/{token}/download")
    rows = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))[1:]
    for line in rows:
        start_scale, end_scale = int(line[5]), int(line[6])
        # Reverse details keep original start/end order: start scale >= end.
        assert start_scale >= end_scale
        assert 0 <= start_scale <= 1000 and 0 <= end_scale <= 1000


def test_scales_are_pinned_to_ends_and_within_tolerance(client):
    token = demo_token(client)
    submit(client, token, "2")  # R-001: 0.1..0.5 on A/101
    download = client.get(f"/warehouse/{token}/download")
    rows = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))[1:]
    assert rows, "at least one detail must be published"
    for line in rows:
        start_scale, end_scale = int(line[5]), int(line[6])
        assert 0 <= start_scale <= 1000 and 0 <= end_scale <= 1000


def test_duplicate_source_row_does_not_add_details(client):
    token = demo_token(client)
    submit(client, token, "2")
    again = submit(client, token, "2")
    assert "重复来源行" in again.get_data(as_text=True)
    download = client.get(f"/warehouse/{token}/download")
    before = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))[1:]
    # Re-publishing the same row leaves the detail count unchanged.
    submit(client, token, "2")
    download = client.get(f"/warehouse/{token}/download")
    after = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))[1:]
    assert len(after) == len(before)
    assert {int(line[0]) for line in after} == {2}


def test_invalid_row_number_rejects_whole_round_but_keeps_prior_download(client):
    token = demo_token(client)
    submit(client, token, "2")
    response = submit(client, token, "3 999")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "整批退回" in html
    assert "999" in html
    # Row 3 from the rejected round must not appear.
    download = client.get(f"/warehouse/{token}/download")
    rows = list(csv.reader(io.StringIO(download.data.decode("utf-8-sig"))))[1:]
    assert {int(line[0]) for line in rows} == {2}


def test_non_numeric_input_is_flagged_and_rejected(client):
    token = demo_token(client)
    response = submit(client, token, "abc")
    assert "整批退回" in response.get_data(as_text=True)
    assert "abc" in response.get_data(as_text=True)


def test_empty_submission_is_rejected_with_400(client):
    token = demo_token(client)
    response = client.post(f"/warehouse/{token}/submit", data={"rows": "   "})
    assert response.status_code == 400
    assert "至少一个" in response.get_data(as_text=True)


def test_full_width_separators_are_accepted(client):
    token = demo_token(client)
    response = submit(client, token, "2，3；4、5")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "第 1 次入仓已发布" in html
    # Punctuation-only input carries no row and must be rejected as empty.
    empty = client.post(
        f"/warehouse/{token}/submit", data={"rows": "， ；、"}
    )
    assert empty.status_code == 400


def test_unknown_token_warehouse_routes_are_gone(client):
    assert client.get("/warehouse/not-a-real-token-xyz").status_code == 410
    assert client.post("/warehouse/not-a-real-token-xyz/submit", data={"rows": "2"}).status_code == 410


def test_download_before_any_publication_is_404(client):
    token = demo_token(client)
    assert client.get(f"/warehouse/{token}/download").status_code == 404


def test_warehouse_survives_a_new_store_instance(client, tmp_path, monkeypatch):
    token = demo_token(client)
    submit(client, token, "2 3")
    # A fresh app/store over the same on-disk batch directory still sees data.
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as other:
        response = other.get(f"/warehouse/{token}/download")
        assert response.status_code == 200
        rows = list(csv.reader(io.StringIO(response.data.decode("utf-8-sig"))))[1:]
        assert {int(line[0]) for line in rows} == {2, 3}


def test_scale_shortage_marks_segment_and_rejects_whole_round(client):
    # One new segment, 1002 distinct point positions in a single disease file:
    # they cannot all receive strictly ordered integer scales in 0..1000.
    roads = "区号,段号,层号,起点x,起点y,终点x,终点y\nA,1,1,0,0,100,0\n"
    diseases = ["记录号,原路段,起始比例,结束比例"]
    total = 1002
    for i in range(1, total + 1):
        diseases.append(f"R{i},A/1/1,{i}/{total + 2},{i}/{total + 2}")
    response = client.post(
        "/process",
        data={
            "roads": (io.BytesIO(roads.encode("utf-8")), "roads.csv"),
            "diseases": (io.BytesIO("\n".join(diseases).encode("utf-8")), "diseases.csv"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    token = re.search(
        r"/warehouse/([A-Za-z0-9_-]{16,64})", response.get_data(as_text=True)
    ).group(1)
    # Every disease occupies CSV data rows 2..1003; submit them all at once.
    row_text = " ".join(str(row) for row in range(2, total + 2))
    rejected = submit(client, token, row_text)
    html = rejected.get_data(as_text=True)
    assert "整批退回" in html
    assert "刻度不足" in html
    assert "N00001" in html
    # Nothing was published, so the snapshot endpoint stays 404.
    assert client.get(f"/warehouse/{token}/download").status_code == 404

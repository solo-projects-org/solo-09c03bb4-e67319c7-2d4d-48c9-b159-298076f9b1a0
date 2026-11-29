"""Web route tests using Flask's test client."""

from __future__ import annotations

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


ROADS = (
    "区号,段号,层号,起点x,起点y,终点x,终点y\n"
    "A,1,1,0,0,200,0\n"
    "B,2,1,200,0,0,0\n"
)
DISEASES = "记录号,原路段,起始比例,结束比例\nR1,A/1/1,0,1\n"


def upload(client, roads=ROADS, diseases=DISEASES):
    return client.post(
        "/process",
        data={
            "roads": (io.BytesIO(roads.encode("utf-8")), "roads.csv"),
            "diseases": (io.BytesIO(diseases.encode("utf-8")), "diseases.csv"),
        },
        content_type="multipart/form-data",
    )


def test_index_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "上传" in response.get_data(as_text=True)


def test_demo_shows_reverse_overlap_and_offers_both_downloads(client):
    response = client.post("/demo")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批处理完成" in html
    assert "反向重合" in html
    links = re.findall(r'href="(/download/[^"]+)"', html)
    assert len(links) == 2
    kinds = {link.rsplit("/", 1)[-1] for link in links}
    assert kinds == {"roads", "diseases"}


def test_demo_downloads_are_csv_with_bom(client):
    from urllib.parse import unquote

    for kind, filename in (("roads", "新路段表"), ("diseases", "病害新段对照表")):
        response = client.post("/demo")
        pattern = f'href="/download/([^/]+)/{kind}"'
        token = re.search(pattern, response.get_data(as_text=True)).group(1)
        download = client.get(f"/download/{token}/{kind}")
        assert download.status_code == 200
        assert download.mimetype == "text/csv"
        assert download.data.startswith("﻿".encode())
        disposition = download.headers["Content-Disposition"]
        assert filename in unquote(disposition)
        # An ASCII fallback name lets older clients save a usable file too.
        assert f'filename="{kind}.csv"' in disposition


def test_upload_success_matches_demo_semantics(client):
    response = upload(client)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批处理完成" in html
    assert "N00001" in html


def test_upload_failure_shows_record_and_no_downloads(client):
    bad = "记录号,原路段,起始比例,结束比例\nR1,A/1/1,0,1\nR2,Z/9/9,0,1\nR3,A/1/1,0,1.5\n"
    response = upload(client, diseases=bad)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "本批未生成任何结果" in html
    assert "R2" in html and "R3" in html
    assert "/download/" not in html


def test_upload_missing_file_is_rejected(client):
    response = client.post(
        "/process",
        data={"roads": (io.BytesIO(ROADS.encode("utf-8")), "roads.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "病害表" in response.get_data(as_text=True)


def test_unknown_download_token_is_gone(client):
    assert client.get("/download/unknown-token/roads").status_code == 410


def test_download_kind_is_validated(client):
    response = client.post("/demo")
    token = re.search(r'href="/download/([^/]+)/roads"', response.get_data(as_text=True)).group(1)
    assert client.get(f"/download/{token}/secrets").status_code == 404


def test_health(client):
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_header_error_is_reported_not_crashed(client):
    response = upload(client, roads="区号,段号\nA,1\n")
    assert response.status_code == 200
    assert "缺少列" in response.get_data(as_text=True)


def test_gbk_encoded_upload_is_decoded(client):
    roads = ROADS.encode("gb18030")
    diseases = DISEASES.encode("gb18030")
    response = client.post(
        "/process",
        data={
            "roads": (io.BytesIO(roads), "roads.csv"),
            "diseases": (io.BytesIO(diseases), "diseases.csv"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert "本批处理完成" in response.get_data(as_text=True)

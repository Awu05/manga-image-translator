import io
import zipfile

import pytest
from fastapi.testclient import TestClient

import server.main as server_main


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(server_main, "RESULT_ROOT", tmp_path)
    for folder, content in [("100-a-2048-ENG-none", b"page one"), ("200-b-2048-ENG-none", b"page two")]:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "final.png").write_bytes(content)
    (tmp_path / "300-c-2048-ENG-none").mkdir()  # failed run: no final.png
    return tmp_path


@pytest.fixture
def client():
    return TestClient(server_main.app)


def test_zip_keeps_paths_inside_the_uploaded_folder(results, client):
    response = client.post("/results/zip", json={
        "name": "Chapter 01",
        "pages": [
            {"folder": "100-a-2048-ENG-none", "path": "001.jpg"},
            {"folder": "200-b-2048-ENG-none", "path": "extras/bonus page.webp"},
        ],
    })

    assert response.status_code == 200
    assert "Chapter%2001-translated.zip" in response.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["001.png", "extras/bonus page.png"]
        assert archive.read("001.png") == b"page one"
        assert archive.read("extras/bonus page.png") == b"page two"


def test_zip_renames_pages_that_would_overwrite_each_other(results, client):
    response = client.post("/results/zip", json={
        "name": "Chapter 01",
        "pages": [
            {"folder": "100-a-2048-ENG-none", "path": "001.jpg"},
            {"folder": "200-b-2048-ENG-none", "path": "001.png"},
        ],
    })

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert sorted(archive.namelist()) == ["001 (2).png", "001.png"]


@pytest.mark.parametrize("page", [
    {"folder": "..", "path": "001.png"},
    {"folder": "../etc", "path": "001.png"},
    {"folder": "100-a-2048-ENG-none", "path": "../../escape.png"},
    {"folder": "100-a-2048-ENG-none", "path": "C:/escape.png"},
])
def test_zip_rejects_paths_outside_the_results(results, client, page):
    response = client.post("/results/zip", json={"name": "x", "pages": [page]})

    assert response.status_code in (400, 404)


def test_zip_reports_a_missing_result(results, client):
    response = client.post("/results/zip", json={
        "name": "x",
        "pages": [{"folder": "300-c-2048-ENG-none", "path": "001.png"}],
    })

    assert response.status_code == 404


def test_delete_removes_one_result_folder(results, client):
    response = client.delete("/results/100-a-2048-ENG-none")

    assert response.status_code == 200
    assert not (results / "100-a-2048-ENG-none").exists()
    assert (results / "200-b-2048-ENG-none").exists()
    assert client.delete("/results/100-a-2048-ENG-none").status_code == 404


def test_zip_leaves_no_temporary_file_behind(results, client, tmp_path_factory, monkeypatch):
    scratch = tmp_path_factory.mktemp("zip-scratch")
    monkeypatch.setattr(server_main.tempfile, "tempdir", str(scratch))

    response = client.post("/results/zip", json={
        "name": "Chapter 01",
        "pages": [{"folder": "100-a-2048-ENG-none", "path": "001.png"}],
    })

    assert response.status_code == 200
    assert zipfile.ZipFile(io.BytesIO(response.content)).read("001.png") == b"page one"
    assert list(scratch.iterdir()) == []

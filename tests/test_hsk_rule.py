"""Uji aturan level HSK (src/hsk_rule.py) dan endpoint /api/v1/predict-hsk."""
import pytest
from fastapi.testclient import TestClient

from src.hsk_rule import saran_hsk


@pytest.mark.parametrize("args,level", [
    ((False,), 1),
    ((True, 1, 12, 75), 2),
    ((True, 3, 24, 60), 4),      # batas: skor 60 dan umur 24 bulan masih naik
    ((True, 3, 25, 80), 3),      # umur lewat 24 bulan
    ((True, 3, 6, 59.9), 3),     # skor di bawah 60
    ((True, 2, 30, 40), 2),
])
def test_aturan(args, level):
    assert saran_hsk(*args)[0] == level


@pytest.fixture()
def client():
    from src.app.main import app
    return TestClient(app)


def test_endpoint_naik(client):
    r = client.post("/api/v1/predict-hsk", json={"punya_sertifikat": True, "level_sertifikat_terakhir": 2,
                                                  "umur_sertifikat_bulan": 10, "skor_sertif_total": 85}).json()
    assert r["level_saran"] == "HSK 3" and r["metode"] == "aturan" and "laoshi" in r["catatan"]


def test_endpoint_tanpa_sertifikat(client):
    r = client.post("/api/v1/predict-hsk", json={"punya_sertifikat": False})
    assert r.status_code == 200 and r.json()["level_saran"] == "HSK 1"


@pytest.mark.parametrize("data", [
    {"punya_sertifikat": True},
    {"punya_sertifikat": True, "level_sertifikat_terakhir": 2, "umur_sertifikat_bulan": 10},
    {"punya_sertifikat": True, "level_sertifikat_terakhir": 9, "umur_sertifikat_bulan": 10, "skor_sertif_total": 80},
    {"punya_sertifikat": True, "level_sertifikat_terakhir": 2, "umur_sertifikat_bulan": 10, "skor_sertif_total": 120},
    {},
])
def test_endpoint_tidak_valid(client, data):
    assert client.post("/api/v1/predict-hsk", json=data).status_code == 422

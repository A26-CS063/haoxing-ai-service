"""Uji /api/v1/predict-hsk (rubrik 6 poin -> saran level HSK 1, 2, 3, 4A, 4B)."""
import pytest
from fastapi.testclient import TestClient

from src.preprocess import LEVELS_HSK

SEMUA = ["pelafalan", "kelancaran", "tata_bahasa", "kosakata", "nada", "komunikasi"]


def body(nilai):
    return {k: nilai for k in SEMUA}


@pytest.fixture()
def client():
    from src.app.main import app
    return TestClient(app)


def test_skor_rendah_dan_tinggi(client):
    rendah = client.post("/api/v1/predict-hsk", json=body(40)).json()
    tinggi = client.post("/api/v1/predict-hsk", json=body(92)).json()
    assert rendah["level_saran"] == "HSK 1"
    assert tinggi["level_saran"] == "HSK 4B"
    assert set(tinggi["probabilitas"]) == set(LEVELS_HSK)
    assert abs(sum(tinggi["probabilitas"].values()) - 1) < 0.01


def test_bentuk_respons(client):
    r = client.post("/api/v1/predict-hsk", json={
        "pelafalan": 80, "kelancaran": 75, "tata_bahasa": 70, "kosakata": 65, "nada": 70, "komunikasi": 60}).json()
    assert r["nilai_akhir"] == 71.0 and r["kategori"] == "Good"
    assert "laoshi" in r["catatan"] and r["level_saran"] in LEVELS_HSK


def test_level_naik_seiring_skor(client):
    urut = [LEVELS_HSK.index(client.post("/api/v1/predict-hsk", json=body(n)).json()["level_saran"])
            for n in (35, 50, 60, 70, 80, 95)]
    assert urut == sorted(urut)


@pytest.mark.parametrize("data", [
    {**body(50), "pelafalan": 120},
    {**body(50), "nada": -1},
    {k: 50 for k in SEMUA[:-1]},
    {**body(50), "kosakata": "abc"},
    {"punya_sertifikat": False},            # format sertifikat (versi sebelumnya) ditolak
    {},
])
def test_input_tidak_valid(client, data):
    assert client.post("/api/v1/predict-hsk", json=data).status_code == 422


def test_health_memuat_dua_model(client):
    assert client.get("/health").json()["model_loaded"] is True

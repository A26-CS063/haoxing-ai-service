"""Uji modul embedding tanpa memanggil layanan luar (httpx dipalsukan)."""
import numpy as np

from src.app import embedding


class _Resp:
    def __init__(self, vals, code=200):
        self._v, self.status_code = vals, code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http")

    def json(self):
        return {"embedding": {"values": self._v}}


def test_embed_normal_dan_isi_permintaan(monkeypatch):
    dilihat = {}

    def palsu(url, headers=None, json=None, timeout=None):
        dilihat.update(url=url, headers=headers, body=json)
        return _Resp([3.0, 4.0])

    monkeypatch.setattr(embedding.httpx, "post", palsu)
    a = embedding.embed(["halo"], "KUNCI-UJI", "RETRIEVAL_QUERY")
    assert a.shape == (1, 2) and a.dtype == np.float32
    assert abs(float(np.linalg.norm(a[0])) - 1.0) < 1e-6
    assert dilihat["headers"] == {"x-goog-api-key": "KUNCI-UJI"}
    assert dilihat["body"]["taskType"] == "RETRIEVAL_QUERY"
    assert dilihat["body"]["outputDimensionality"] == embedding.DIM
    assert dilihat["url"].endswith(":embedContent")


def test_embed_ulangi_saat_sibuk(monkeypatch):
    panggilan = []

    def palsu(url, headers=None, json=None, timeout=None):
        panggilan.append(1)
        return _Resp([1.0, 0.0], 503 if len(panggilan) == 1 else 200)

    monkeypatch.setattr(embedding.httpx, "post", palsu)
    monkeypatch.setattr(embedding.time, "sleep", lambda s: None)
    a = embedding.embed(["halo"], "K", "RETRIEVAL_DOCUMENT")
    assert len(panggilan) == 2 and a.shape == (1, 2)

"""Uji pencarian hibrida (RAG) tanpa memanggil layanan luar: embedding dan indeks dipalsukan."""
import json

import numpy as np

from src.app import faq as F


class _IndeksPalsu:
    """Menggantikan indeks FAISS: mengembalikan potongan tertentu dengan skor yang ditentukan."""

    def __init__(self, ids, skor):
        self.ids, self.skor, self.ntotal = ids, skor, 72

    def search(self, v, k):
        return np.array([self.skor[:k]], dtype="float32"), np.array([self.ids[:k]])


def _engine(ids, skor):
    e = F.FaqEngine()
    e.index = _IndeksPalsu(ids, skor)
    return e


def _idx(e, potongan):
    return next(i for i, c in enumerate(e.chunks) if potongan in c)


def _siap(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "K")
    monkeypatch.setattr(F, "embed", lambda *a, **k: np.zeros((1, 4), dtype="float32"))


def test_gerbang_menolak_bila_skor_teratas_rendah(monkeypatch):
    _siap(monkeypatch)
    e = _engine([0, 1, 2, 3], [0.60, 0.55, 0.50, 0.40])
    assert e.retrieve("Berapa harga HSK 1?") == []  # TF-IDF akan menemukan, gerbang vektor menolak


def test_lolos_gerbang_mengambil_semua_k_teratas(monkeypatch):
    _siap(monkeypatch)
    # skor ke-2 dst di bawah ambang, tetapi skor teratas lolos: semua k potongan dibawa
    a, b, c, d = (_idx(F.FaqEngine(), t) for t in ("Durasi tiap pertemuan", "jam malam", "Kontak admin", "Instagram"))
    e = _engine([a, b, c, d], [0.70, 0.60, 0.55, 0.50])
    hasil = e.retrieve("pertanyaan acak")
    assert all(e.chunks[i] in hasil for i in (a, b, c, d))


def test_tfidf_menambah_kata_kunci_yang_kalah_di_vektor(monkeypatch):
    _siap(monkeypatch)
    e = F.FaqEngine()
    asrama = _idx(e, "jam malam")
    e = _engine([asrama, asrama + 1], [0.75, 0.70])  # vektor tidak menemukan potongan alamat
    hasil = e.retrieve("Di mana alamat Haoxing?")
    assert any("Alamat:" in c for c in hasil)


def test_bagian_yang_sama_diperluas(monkeypatch):
    _siap(monkeypatch)
    e = F.FaqEngine()
    hsk = [i for i, c in enumerate(e.chunks) if c.startswith("## Kelas HSK Offline")]
    assert len(hsk) >= 5
    e = _engine(hsk[:2], [0.75, 0.70])
    hasil = e.retrieve("pertanyaan acak")
    assert all(e.chunks[i] in hasil for i in hsk)  # seluruh bagian HSK ikut


def test_konteks_dibatasi(monkeypatch):
    _siap(monkeypatch)
    e = F.FaqEngine()
    e = _engine(list(range(4)), [0.9, 0.9, 0.9, 0.9])
    assert len(e.retrieve("harga kelas pengajar asrama refund")) <= F.MAKS_KONTEKS


def test_embedding_gagal_jatuh_ke_tfidf(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "K")

    def gagal(*a, **k):
        raise RuntimeError("API mati")

    monkeypatch.setattr(F, "embed", gagal)
    e = _engine([0, 1, 2, 3], [0.9, 0.9, 0.9, 0.9])
    assert any("HSK 1" in c for c in e.retrieve("Berapa harga HSK 1?"))


def test_tanpa_kunci_memakai_tfidf(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def tidak_boleh(*a, **k):
        raise AssertionError("embed tidak boleh dipanggil tanpa kunci")

    monkeypatch.setattr(F, "embed", tidak_boleh)
    e = _engine([0, 1, 2, 3], [0.9, 0.9, 0.9, 0.9])
    assert any("HSK 1" in c for c in e.retrieve("Berapa harga HSK 1?"))


def test_indeks_basi_tidak_dimuat(monkeypatch, tmp_path):
    (tmp_path / "i.faiss").write_bytes(b"x")
    (tmp_path / "i.json").write_text(json.dumps({"chunks": ["potongan lama"]}), encoding="utf-8")
    monkeypatch.setattr(F, "INDEX_PATH", tmp_path / "i.faiss")
    monkeypatch.setattr(F, "META_PATH", tmp_path / "i.json")
    assert F.FaqEngine().index is None

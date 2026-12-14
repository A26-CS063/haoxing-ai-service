"""Basis pengetahuan memuat alur pendaftaran dan keterangan bimbingan HSK; aturan jawaban sebagian ada."""
from src.app.faq import OFF_TOPIC_MSG, SYSTEM, _chunks, _prompt


def test_kb_memuat_alur_pendaftaran_dan_bimbingan_hsk():
    teks = "\n".join(_chunks())
    assert "Alur pendaftaran siswa" in teks
    assert "mendaftar, lalu mengikuti pre-test" in teks
    assert "Bimbingan persiapan ujian HSK" in teks


def test_aturan_jawaban_sebagian_dan_penolakan_tetap_persis():
    assert "sebagian jawaban" in SYSTEM
    assert OFF_TOPIC_MSG in SYSTEM
    p = _prompt("Bagaimana cara daftar?", ["a | b"])
    assert p.rstrip().endswith("Jawaban:")

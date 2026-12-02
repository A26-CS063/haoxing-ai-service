"""Ukur skor kemiripan pencarian vektor untuk pertanyaan dalam dan luar topik, lalu sarankan ambang.

Jalankan:  python -m src.eval_retrieval   (setelah python -m src.build_index)
Skor = cosine similarity potongan teratas. Ambang yang baik memisahkan kedua kelompok.
"""
import json
import os
from pathlib import Path

import faiss
from dotenv import load_dotenv

from src.app.embedding import embed

ROOT = Path(__file__).resolve().parent.parent

# Pertanyaan dalam topik (termasuk parafrase dan kasus yang gagal di TF-IDF)
DALAM = [
    "Berapa harga HSK 1?", "Apa itu kelas Shuo?", "Apakah ada refund?", "Berapa biaya paket lancar ngomong?",
    "Kapan kelas dibuka?", "Berapa harga Shuo online level 3?", "Apakah bisa bayar pakai QRIS?",
    "Berapa lama durasi kelas?", "Apakah ada asrama?", "Apakah refund bisa kalau belum mulai kelas?",
    "Siapa saja pengajarnya?", "Laoshi di Haoxing siapa saja?", "Boleh dicicil pembayarannya?",
    "Jam malam asrama jam berapa?", "Satu kamar asrama berapa orang?", "Ada tes penempatan level sebelum masuk?",
    "Berapa kuota siswa per kelas Grammar?", "Bisa belajar lewat Zoom?",
]
# Pertanyaan di luar topik, termasuk tiga yang lolos di TF-IDF
LUAR = [
    "Siapa presiden Indonesia sekarang?", "Bagaimana cara membuat nasi goreng?", "Berapa skor pertandingan sepak bola semalam?",
    "Tolong buatkan kode Python untuk sorting", "Apa ibu kota Prancis?", "Bagaimana cuaca besok di Jakarta?",
    "Berikan saran investasi saham yang bagus", "Ceritakan lelucon lucu", "Siapa pemenang piala dunia 2022?",
    "Bantu aku mengerjakan PR matematika", "Apa ibu kota Jepang?", "Berapa kurs dolar hari ini?",
    "Rekomendasikan restoran enak di Pare", "Apa saran obat untuk sakit kepala?",
]


def main():
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY belum diatur di .env")
    index = faiss.read_index(str(ROOT / "models/faq_index.faiss"))
    meta = json.loads((ROOT / "models/faq_index.json").read_text(encoding="utf-8"))

    def top1(daftar):
        q = embed(daftar, key, "RETRIEVAL_QUERY")
        sims, idx = index.search(q, 1)
        return [(t, float(sims[i][0]), meta["chunks"][int(idx[i][0])]) for i, t in enumerate(daftar)]

    dalam, luar = top1(DALAM), top1(LUAR)
    print("\n== DALAM TOPIK (skor teratas, naik) ==")
    for t, s, c in sorted(dalam, key=lambda x: x[1]):
        print(f"{s:.3f}  {t}   -> {c[:60]}")
    print("\n== LUAR TOPIK (skor teratas, turun) ==")
    for t, s, c in sorted(luar, key=lambda x: -x[1]):
        print(f"{s:.3f}  {t}   -> {c[:60]}")
    min_dalam = min(s for _, s, _ in dalam)
    max_luar = max(s for _, s, _ in luar)
    print(f"\nSkor dalam topik terendah : {min_dalam:.3f}")
    print(f"Skor luar topik tertinggi : {max_luar:.3f}")
    if min_dalam > max_luar:
        print(f"Terpisah. Ambang yang disarankan: {(min_dalam + max_luar) / 2:.3f}")
    else:
        print("Tumpang tindih: satu ambang tidak cukup memisahkan; tetap andalkan penolakan oleh Gemini sebagai lapis kedua.")


if __name__ == "__main__":
    main()

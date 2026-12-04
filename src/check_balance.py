"""Periksa keseimbangan jumlah data antarkelas pada dataset dari tim Data Science, lalu catat penanganannya.

Jalankan:  python -m src.check_balance   (setelah python -m src.train_level)
Hasil: docs/class_balance.md

Ambang: rasio kelas terbesar : kelas terkecil lebih dari 1,5 dianggap tidak seimbang.
Bagian "uji penanganan" membaca models/metrics.json hasil src.train_level. Jalankan ulang bila data berubah.
"""
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AMBANG = 1.5

# (berkas, kolom target, dipakai melatih model?, catatan penanganan)
DATASET = [
    ("shuo_level.csv", "level_final_laoshi", "Ya (model saran level Shuo)",
     "Tidak seimbang (rasio sekitar 8,5). Tiga cara dibandingkan pada data latih yang sama: tanpa penanganan, "
     "class_weight=\"balanced\", dan oversampling acak (hanya di data latih tiap lipatan). Hasil di bawah."),
    ("hsk_rubrik.csv", "level_final_laoshi", "Ya (model saran level HSK, penilaian terbaru per siswa)",
     "Dibuat seimbang oleh tim DS (baris tiap level hampir sama; rasio 1,3 setelah satu baris per siswa), jadi "
     "tidak diberi penanganan kelas. Pembagian latih/uji berstratifikasi dan satu baris per siswa."),
    ("hsk_level.csv", "level_final_laoshi", "Tidak (data format sertifikat, tidak dipakai)",
     "Tidak seimbang (rasio sekitar 17,6), tetapi tidak dipakai: tim memutuskan level HSK dari rubrik, bukan "
     "sertifikat (lihat README bagian 14). Label berkas ini mengikuti aturan sertifikat."),
    ("student_reviews.csv", "sentimen", "Belum (model sentimen belum dibuat)",
     "Tidak seimbang dan banyak kalimat duplikat. Bila dipakai: hapus duplikat, pisahkan data latih dan uji "
     "berdasarkan kalimat unik, class_weight=\"balanced\", evaluasi dengan F1-macro."),
]


def main():
    md = [
        "# Keseimbangan kelas dataset", "",
        f"Dibuat oleh `src/check_balance.py` pada {date.today().isoformat()}. "
        f"Ambang tidak seimbang: rasio kelas terbesar banding terkecil lebih dari {AMBANG}.", "",
        "| Dataset | Kolom target | Baris | Sebaran kelas | Rasio maks:min | Seimbang? | Dipakai melatih model? |",
        "|---|---|---|---|---|---|---|",
    ]
    catatan = []
    for berkas, kolom, dipakai, tindak in DATASET:
        path = ROOT / "data/raw" / berkas
        if not path.exists():
            md.append(f"| `{berkas}` | {kolom} | - | berkas tidak ditemukan | - | - | {dipakai} |")
            continue
        vc = pd.read_csv(path)[kolom].value_counts()
        rasio = vc.max() / vc.min()
        sebaran = ", ".join(f"{k}: {v}" for k, v in sorted(vc.items(), key=lambda kv: str(kv[0])))
        md.append(f"| `{berkas}` | {kolom} | {int(vc.sum())} | {sebaran} | {rasio:.1f} | "
                  f"{'Ya' if rasio <= AMBANG else 'Tidak'} | {dipakai} |")
        catatan.append(f"- `{berkas}`: {tindak}")
    md += ["", "## Penanganan", ""] + catatan

    m = ROOT / "models/metrics.json"
    if m.exists():
        res = json.loads(m.read_text(encoding="utf-8"))
        md += ["", "## Hasil penanganan pada data Shuo (dari `src/train_level.py`)", "",
               "Pembagian data latih/uji sama untuk semua baris (seed 42, stratifikasi). Recall per level pada data uji.", "",
               "| Model | Penanganan | CV F1-macro | F1-macro uji | Recall Shuo 1 | Recall Shuo 3 | Recall Shuo 5 |",
               "|---|---|---|---|---|---|---|"]
        for r in res["results"]:
            if r["model"].startswith("Baseline"):
                continue
            rc = r["recall_per_level"]
            md.append(f"| {r['model']} | {r['penanganan']} | {r['cv_f1_macro']} | {r['test_f1_macro']} | "
                      f"{rc['Shuo 1']} | {rc['Shuo 3']} | {rc['Shuo 5']} |")
        md += ["", f"Model terpilih: {res['best']} ({res['best_penanganan']}).", "",
               "Keterbatasan: data DUMMY dari tim Data Science, jadi pola ketidakseimbangan dan hasil di atas belum tentu",
               "sama di data siswa asli. Jalankan ulang skrip ini dan `src/train_level.py` bila data berubah.", ""]
    else:
        md += ["", "(Hasil penanganan belum ada: jalankan `python -m src.train_level` lalu ulangi skrip ini.)", ""]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/class_balance.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

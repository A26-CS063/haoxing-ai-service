"""Periksa keseimbangan jumlah data antarkelas pada dataset proyek, lalu catat penanganannya.

Jalankan:  python -m src.check_balance
Hasil: docs/class_balance.md

Ambang: rasio kelas terbesar : kelas terkecil lebih dari 1,5 dianggap tidak seimbang.
Jalankan ulang setelah Data Science mengirim data rubrik final.
"""
from datetime import date
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import FEATURES, TARGET, load_clean

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
AMBANG = 1.5

# (berkas, kolom target, dipakai melatih model?, catatan penanganan)
DATASET = [
    ("rubrik_shuo_sintetis.csv", "level", "Ya (model saran level Shuo)",
     "Seimbang karena dibuat 120 baris per level. Penanganan pencegahan tetap dipakai: class_weight=\"balanced\" "
     "pada Logistic Regression dan Random Forest, pembagian data berstratifikasi, dan metrik F1-macro."),
    ("students_and_pretest.csv", "recommended_level", "Tidak (format lama, digantikan rubrik 6 poin)",
     "Tidak dipakai melatih model. 16 kelas dengan 3 sampai 16 baris per kelas; bila nanti dipakai, kelas jarang "
     "harus digabung dulu dan dievaluasi dengan F1-macro."),
    ("student_reviews.csv", "sentimen", "Belum (model sentimen belum dibuat)",
     "Tidak seimbang dan banyak kalimat duplikat. Bila dipakai: hapus duplikat, pisahkan data latih dan uji "
     "berdasarkan kalimat unik, class_weight=\"balanced\", dan evaluasi dengan F1-macro. Menunggu tambahan data dari DS."),
]


def _hitung(path: Path, kolom: str) -> pd.Series:
    return pd.read_csv(path)[kolom].value_counts()


def _simulasi() -> list[dict]:
    """Bukti bahwa penanganan bekerja: ketidakseimbangan dibuat sengaja pada data level."""
    df = load_clean(ROOT / "data/raw/rubrik_shuo_sintetis.csv")
    keep = {"Shuo 1": 120, "Shuo 2": 120, "Shuo 3": 120, "Shuo 4": 40, "Shuo 5": 15}
    parts = [df[df[TARGET] == k].sample(n=v, random_state=SEED) for k, v in keep.items()]
    tim = pd.concat(parts).reset_index(drop=True)
    X, y = tim[FEATURES], tim[TARGET].astype(object)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    hasil = []
    for nama, cw in [("Tanpa penanganan", None), ("class_weight=\"balanced\"", "balanced")]:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=cw))
        s = cross_val_score(m, X, y, cv=cv, scoring="f1_macro")
        # recall kelas terkecil (Shuo 5)
        rec = []
        for tr, te in cv.split(X, y):
            m.fit(X.iloc[tr], y.iloc[tr])
            p = m.predict(X.iloc[te])
            yt = y.iloc[te]
            mask = yt == "Shuo 5"
            rec.append(float((p[mask] == "Shuo 5").mean()) if mask.any() else float("nan"))
        hasil.append({"cara": nama, "f1": round(float(s.mean()), 3), "std": round(float(s.std()), 3),
                      "recall_shuo5": round(float(pd.Series(rec).mean()), 3)})
    return hasil, keep


def main():
    md = [
        "# Keseimbangan kelas dataset",
        "",
        f"Dibuat oleh `src/check_balance.py` pada {date.today().isoformat()}. "
        f"Ambang tidak seimbang: rasio kelas terbesar banding terkecil lebih dari {AMBANG}.",
        "",
        "| Dataset | Kolom target | Baris | Sebaran kelas | Rasio maks:min | Seimbang? | Dipakai melatih model? |",
        "|---|---|---|---|---|---|---|",
    ]
    catatan = []
    for berkas, kolom, dipakai, tindak in DATASET:
        path = ROOT / "data/raw" / berkas
        if not path.exists():
            md.append(f"| `{berkas}` | {kolom} | - | berkas tidak ditemukan | - | - | {dipakai} |")
            continue
        vc = _hitung(path, kolom)
        rasio = vc.max() / vc.min()
        sebaran = ", ".join(f"{k}: {v}" for k, v in sorted(vc.items(), key=lambda kv: (-kv[1], str(kv[0]))))
        md.append(f"| `{berkas}` | {kolom} | {int(vc.sum())} | {sebaran} | {rasio:.1f} | "
                  f"{'Ya' if rasio <= AMBANG else 'Tidak'} | {dipakai} |")
        catatan.append(f"- `{berkas}`: {tindak}")

    md += ["", "## Penanganan", ""] + catatan

    sim, keep = _simulasi()
    md += [
        "", "## Uji penanganan pada ketidakseimbangan buatan", "",
        "Karena data level aslinya seimbang, ketidakseimbangan dibuat sengaja dengan memangkas data: "
        + ", ".join(f"{k}: {v}" for k, v in keep.items()) + ". Logistic Regression, cross-validation 5 lipat.",
        "", "| Cara | CV F1-macro | Recall Shuo 5 (kelas terkecil) |", "|---|---|---|",
    ]
    md += [f"| {r['cara']} | {r['f1']} ± {r['std']} | {r['recall_shuo5']} |" for r in sim]
    md += [
        "",
        "Keterbatasan: simulasi ini memakai data tiruan dan sampel kecil, jadi selisih yang kecil tidak boleh dianggap bukti kuat. "
        "Pemeriksaan harus diulang pada data rubrik final dari Data Science.",
        "",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/class_balance.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

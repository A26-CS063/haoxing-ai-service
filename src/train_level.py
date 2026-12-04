"""Latih dan bandingkan model saran level Shuo dan HSK dari 6 poin rubrik (Shuo ditambah level yang diminta siswa).

Jalankan:  python -m src.train_level          (melatih Shuo dan HSK)
           python -m src.train_level hsk      (satu saja: shuo atau hsk)
Data Shuo: data/raw/shuo_level.csv (dummy DS, 15.000 baris, satu baris per siswa).
Data HSK : data/raw/hsk_rubrik.csv (dummy DS, pipeline klasifikasi_mandarin; penilaian terbaru per siswa).
Hasil Shuo: models/level_model.joblib, models/metrics.json, docs/model_comparison.md
Hasil HSK : models/hsk_model.joblib, models/metrics_hsk.json, docs/model_comparison_hsk.md

Bila kelas tidak seimbang (rasio terbesar:terkecil > 1,5, seperti Shuo), tiap model dicoba dengan tiga cara penanganan:
tanpa penanganan, class_weight="balanced", dan oversampling acak (hanya di data latih). Bila seimbang (HSK), tanpa penanganan.
"""
import json
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.imbalance import Oversample
import sys

from src.preprocess import FEATURES, LEVELS, LEVELS_HSK, MODEL_FEATURES, TARGET, load_hsk, load_shuo

ROOT = Path(__file__).resolve().parent.parent
AMBANG_SEIMBANG = 1.5
TES = {
    "shuo": dict(nama="Shuo", data=ROOT / "data/raw/shuo_level.csv", load=load_shuo, fitur=MODEL_FEATURES, levels=LEVELS,
                 model="models/level_model.joblib", metrik="models/metrics.json", doc="docs/model_comparison.md",
                 sumber="`data/raw/shuo_level.csv`, data DUMMY dari tim Data Science (15.000 baris, satu baris per siswa)",
                 fitur_doc="6 poin rubrik + `level_diminta` (level yang diminta siswa saat pre-test: 3, 4, atau 5)"),
    "hsk": dict(nama="HSK", data=ROOT / "data/raw/hsk_rubrik.csv", load=load_hsk, fitur=FEATURES, levels=LEVELS_HSK,
                model="models/hsk_model.joblib", metrik="models/metrics_hsk.json", doc="docs/model_comparison_hsk.md",
                sumber="`data/raw/hsk_rubrik.csv`, data DUMMY dari tim Data Science (pipeline `klasifikasi_mandarin`; "
                       "penilaian terbaru per siswa)",
                fitur_doc="6 poin rubrik"),
}
SEED = 42
TOLERANSI = 0.01
PENANGANAN = ["tanpa penanganan", 'class_weight="balanced"', "oversampling acak"]


def siapkan(tes="shuo"):
    """Data bersih dan pembagian 80/20 berstratifikasi (satu baris = satu siswa, jadi tidak ada siswa di kedua sisi)."""
    c = TES[tes]
    df = c["load"](c["data"])
    X, y = df[c["fitur"]], df[TARGET].astype(object)
    return df, X, y, *train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def model_dasar():
    """Konfigurasi awal tiap model, tanpa penanganan ketidakseimbangan."""
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    }


def dengan_penanganan(nama, dasar, cara):
    if cara == "tanpa penanganan":
        return clone(dasar)
    if cara == 'class_weight="balanced"':
        m = clone(dasar)
        m.set_params(**({"logisticregression__class_weight": "balanced"} if nama == "Logistic Regression"
                        else {"class_weight": "balanced"}))
        return m
    return Oversample(clone(dasar), seed=SEED)


def latih(tes):
    c = TES[tes]
    df, X, y, X_tr, X_te, y_tr, y_te = siapkan(tes)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    vc = y.value_counts()
    rasio = float(vc.max() / vc.min())
    daftar_cara = PENANGANAN if rasio > AMBANG_SEIMBANG else PENANGANAN[:1]

    rows = []
    kandidat = {("Baseline (kelas mayoritas)", "-"): DummyClassifier(strategy="most_frequent")}
    for nama, dasar in model_dasar().items():
        for cara in daftar_cara:
            kandidat[(nama, cara)] = dengan_penanganan(nama, dasar, cara)

    for (nama, cara), model in kandidat.items():
        cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1_macro").mean()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rec = recall_score(y_te, pred, labels=c["levels"], average=None, zero_division=0)
        rows.append({
            "model": nama, "penanganan": cara,
            "cv_f1_macro": round(float(cv_f1), 3),
            "test_accuracy": round(float(accuracy_score(y_te, pred)), 3),
            "test_f1_macro": round(float(f1_score(y_te, pred, average="macro")), 3),
            "recall_per_level": {l: round(float(r), 3) for l, r in zip(c["levels"], rec)},
        })

    real = [r for r in rows if not r["model"].startswith("Baseline")]
    # Aturan pemilihan: ambil CV F1-macro tertinggi; bila ada yang selisihnya kurang dari TOLERANSI (di bawah
    # simpangan baku antar-lipat), pilih yang paling sederhana (Logistic Regression, lalu tanpa penanganan).
    top = max(r["cv_f1_macro"] for r in real)
    kandidat_dekat = [r for r in real if top - r["cv_f1_macro"] < TOLERANSI]
    best = min(kandidat_dekat, key=lambda r: (r["model"] != "Logistic Regression", r["penanganan"] != "tanpa penanganan",
                                              -r["cv_f1_macro"]))
    final = clone(kandidat[(best["model"], best["penanganan"])]).fit(X, y)  # latih ulang di seluruh data

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": c["fitur"], "name": best["model"],
                 "penanganan": best["penanganan"], "data": "dummy (tim Data Science)"}, ROOT / c["model"])
    (ROOT / c["metrik"]).write_text(json.dumps({
        "results": rows, "best": best["model"], "best_penanganan": best["penanganan"],
        "n_train": len(X_tr), "n_test": len(X_te), "class_counts": y.value_counts().to_dict(),
        "rasio_kelas": round(rasio, 1),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"Level {c['nama']}: {len(df)} siswa, rasio kelas terbesar:terkecil {rasio:.1f} "
          f"({'tidak seimbang, tiga penanganan dicoba' if rasio > AMBANG_SEIMBANG else 'seimbang, tanpa penanganan'}).", "",
          "| Model | Penanganan kelas | CV F1-macro (5-fold, data latih) | Akurasi (uji) | F1-macro (uji) | Recall terendah per level (uji) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        lo = min(r["recall_per_level"], key=r["recall_per_level"].get)
        md.append(f"| {r['model']} | {r['penanganan']} | {r['cv_f1_macro']} | {r['test_accuracy']} | "
                  f"{r['test_f1_macro']} | {r['recall_per_level'][lo]} ({lo}) |")
    md += ["", f"Model terpilih: **{best['model']}**, penanganan **{best['penanganan']}** "
               "(model paling sederhana dengan CV F1-macro dalam 0,01 dari yang tertinggi).", "",
           "Recall per level pada data uji untuk model terpilih: "
           + ", ".join(f"{l} {v}" for l, v in best["recall_per_level"].items()) + ".", "",
           f"Fitur: {c['fitur_doc']}.",
           f"Data: {c['sumber']};",
           "angka di atas belum mencerminkan kualitas pada data siswa asli Haoxing."]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / c["doc"]).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"=== {c['nama']} ===")
    print("\n".join(md))


def main():
    for tes in (sys.argv[1:] or list(TES)):
        latih(tes)


if __name__ == "__main__":
    main()

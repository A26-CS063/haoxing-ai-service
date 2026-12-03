"""Latih dan bandingkan model saran level Shuo dari 6 poin rubrik + level yang diminta siswa.

Jalankan:  python -m src.train_level
Data: data/raw/shuo_level.csv (dummy dari tim Data Science, 15.000 baris, satu baris per siswa).
Hasil: models/level_model.joblib, models/metrics.json, docs/model_comparison.md

Kelas tidak seimbang (Shuo 2 jauh lebih banyak dari Shuo 1 dan Shuo 5), jadi tiap model dicoba dengan tiga
cara penanganan: tanpa penanganan, class_weight="balanced", dan oversampling acak (hanya di data latih).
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
from src.preprocess import LEVELS, MODEL_FEATURES, TARGET, load_shuo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/raw/shuo_level.csv"
SEED = 42
TOLERANSI = 0.01
PENANGANAN = ["tanpa penanganan", 'class_weight="balanced"', "oversampling acak"]


def siapkan():
    """Data bersih dan pembagian 80/20 berstratifikasi (satu baris = satu siswa, jadi tidak ada siswa di kedua sisi)."""
    df = load_shuo(DATA)
    X, y = df[MODEL_FEATURES], df[TARGET].astype(object)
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


def main():
    df, X, y, X_tr, X_te, y_tr, y_te = siapkan()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows = []
    kandidat = {("Baseline (kelas mayoritas)", "-"): DummyClassifier(strategy="most_frequent")}
    for nama, dasar in model_dasar().items():
        for cara in PENANGANAN:
            kandidat[(nama, cara)] = dengan_penanganan(nama, dasar, cara)

    for (nama, cara), model in kandidat.items():
        cv_f1 = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="f1_macro").mean()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        rec = recall_score(y_te, pred, labels=LEVELS, average=None, zero_division=0)
        rows.append({
            "model": nama, "penanganan": cara,
            "cv_f1_macro": round(float(cv_f1), 3),
            "test_accuracy": round(float(accuracy_score(y_te, pred)), 3),
            "test_f1_macro": round(float(f1_score(y_te, pred, average="macro")), 3),
            "recall_per_level": {l: round(float(r), 3) for l, r in zip(LEVELS, rec)},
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
    joblib.dump({"model": final, "features": MODEL_FEATURES, "name": best["model"],
                 "penanganan": best["penanganan"], "data": "dummy (tim Data Science)"},
                ROOT / "models/level_model.joblib")
    (ROOT / "models/metrics.json").write_text(json.dumps({
        "results": rows, "best": best["model"], "best_penanganan": best["penanganan"],
        "n_train": len(X_tr), "n_test": len(X_te), "class_counts": y.value_counts().to_dict(),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    md = ["| Model | Penanganan kelas | CV F1-macro (5-fold, data latih) | Akurasi (uji) | F1-macro (uji) | Recall terendah per level (uji) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        lo = min(r["recall_per_level"], key=r["recall_per_level"].get)
        md.append(f"| {r['model']} | {r['penanganan']} | {r['cv_f1_macro']} | {r['test_accuracy']} | "
                  f"{r['test_f1_macro']} | {r['recall_per_level'][lo]} ({lo}) |")
    md += ["", f"Model terpilih: **{best['model']}**, penanganan **{best['penanganan']}** "
               "(model paling sederhana dengan CV F1-macro dalam 0,01 dari yang tertinggi).", "",
           f"Recall per level pada data uji untuk model terpilih: "
           + ", ".join(f"{l} {v}" for l, v in best["recall_per_level"].items()) + ".", "",
           "Fitur: 6 poin rubrik + `level_diminta` (level yang diminta siswa saat pre-test: 3, 4, atau 5).",
           "Data: `data/raw/shuo_level.csv`, data DUMMY dari tim Data Science (15.000 baris, satu baris per siswa);",
           "angka di atas belum mencerminkan kualitas pada data siswa asli Haoxing."]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/model_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

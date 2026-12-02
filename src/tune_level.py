"""Penyetelan hyperparameter model saran level Shuo, lalu catat pengaruhnya.

Jalankan:  python -m src.tune_level
Hasil: docs/tuning.md dan models/tuning.json

Cara kerja:
- Pembagian data SAMA dengan src/train_level.py (seed 42, 20% uji, stratifikasi),
  jadi angka "sebelum" sebanding dengan docs/model_comparison.md.
- Pencarian grid hanya memakai data latih (cross-validation 5 lipat, F1-macro).
  Data uji disentuh sekali, setelah konfigurasi terbaik dipilih.
- Skrip ini TIDAK menimpa models/level_model.joblib. Model layanan tetap hasil
  `python -m src.train_level`; ganti hanya bila hasil di sini memang lebih baik pada data nyata.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import FEATURES, TARGET, load_clean

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def _setup():
    data = ROOT / "data/raw/rubrik_shuo_sintetis.csv"
    if not data.exists():
        from src.make_dummy_rubrik import build
        data.parent.mkdir(parents=True, exist_ok=True)
        build().to_csv(data, index=False)
    df = load_clean(data)
    X, y = df[FEATURES], df[TARGET].astype(object)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    return X_tr, X_te, y_tr, y_te


def _cv_scores(model, X, y, cv):
    s = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
    return float(s.mean()), float(s.std())


def main():
    X_tr, X_te, y_tr, y_te = _setup()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Konfigurasi awal = persis yang dipakai di train_level.py
    # Ruang pencarian: parameter kunci masing-masing model.
    spaces = {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
            {
                "logisticregression__C": [0.01, 0.1, 1, 10, 100],
                "logisticregression__class_weight": ["balanced", None],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=SEED),
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED),
            {
                "n_estimators": [100, 200, 400],
                "max_depth": [3, 5, 8, None],
                "min_samples_leaf": [1, 3, 5, 10],
            },
        ),
    }

    rows, detail = [], {}
    for name, (est, default, grid) in spaces.items():
        d_mean, d_std = _cv_scores(default, X_tr, y_tr, cv)
        default.fit(X_tr, y_tr)
        d_test = float(f1_score(y_te, default.predict(X_te), average="macro"))

        gs = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        t_mean = float(gs.best_score_)
        t_std = float(gs.cv_results_["std_test_score"][gs.best_index_])
        t_test = float(f1_score(y_te, gs.predict(X_te), average="macro"))
        params = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
        rows.append({
            "model": name,
            "n_kombinasi": len(gs.cv_results_["params"]),
            "cv_sebelum": round(d_mean, 3), "cv_sebelum_std": round(d_std, 3),
            "cv_sesudah": round(t_mean, 3), "cv_sesudah_std": round(t_std, 3),
            "uji_sebelum": round(d_test, 3), "uji_sesudah": round(t_test, 3),
            "parameter_terbaik": params,
        })
        detail[name] = {"best_params": params}

    md = [
        "# Penyetelan hyperparameter model saran level Shuo",
        "",
        "Skrip: `src/tune_level.py` (jalankan: `python -m src.tune_level`).",
        "Pembagian data sama dengan `docs/model_comparison.md` (seed 42, 20% data uji, stratifikasi).",
        "Pencarian grid memakai cross-validation 5 lipat pada data latih saja, metrik F1-macro.",
        "Data uji dipakai sekali setelah konfigurasi terbaik dipilih.",
        "",
        "| Model | Kombinasi dicoba | CV F1 sebelum | CV F1 sesudah | F1 uji sebelum | F1 uji sesudah | Parameter terbaik |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['model']} | {r['n_kombinasi']} | {r['cv_sebelum']} ± {r['cv_sebelum_std']} "
            f"| {r['cv_sesudah']} ± {r['cv_sesudah_std']} | {r['uji_sebelum']} | {r['uji_sesudah']} "
            f"| `{r['parameter_terbaik']}` |"
        )
    md += [
        "",
        "Angka ± adalah simpangan baku antar-lipat cross-validation.",
        "",
        "## Cara membaca hasil",
        "",
        "- Kenaikan yang lebih kecil dari simpangan baku antar-lipat tidak boleh dianggap perbaikan nyata.",
        "- Semua angka dihitung pada data TIRUAN (`data/raw/rubrik_shuo_sintetis.csv`). Data ini dibuat dari rata-rata",
        "  dan sebaran yang kami tetapkan sendiri, sehingga batas atas skor ditentukan oleh tumpang-tindih antar-level",
        "  di generator, bukan oleh pilihan hyperparameter. Hasil ini menunjukkan alur penyetelan berjalan,",
        "  bukan kualitas di data siswa nyata.",
        "- Model yang dipakai layanan tidak diganti otomatis oleh skrip ini. Jalankan ulang skrip ini setelah data",
        "  penilaian laoshi atau data Data Science masuk, lalu putuskan konfigurasi berdasarkan hasil di data tersebut.",
        "",
        "Tidak dilakukan augmentasi data: pada data tabular skor rubrik, menambah baris sintetis hanya mengulang asumsi",
        "generator yang sama dan tidak menambah informasi.",
        "",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs/tuning.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "models/tuning.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

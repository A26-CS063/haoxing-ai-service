"""Penyetelan hyperparameter model saran level Shuo, lalu catat pengaruhnya.

Jalankan:  python -m src.tune_level
Hasil: docs/tuning.md dan models/tuning.json

Cara kerja:
- Data dan pembagian SAMA dengan src/train_level.py (seed 42, 20% uji, stratifikasi), sehingga angka "sebelum"
  (konfigurasi awal tanpa penanganan kelas) sebanding dengan docs/model_comparison.md.
- Pencarian grid hanya memakai data latih (cross-validation 5 lipat, F1-macro). Data uji disentuh sekali,
  setelah konfigurasi terbaik dipilih. Penanganan class_weight ikut dicari bersama hyperparameter lain.
- Skrip ini TIDAK menimpa models/level_model.joblib. Model layanan tetap hasil `python -m src.train_level`.
"""
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.train_level import SEED, model_dasar, siapkan

ROOT = Path(__file__).resolve().parent.parent


def main():
    _, _, _, X_tr, X_te, y_tr, y_te = siapkan()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    dasar = model_dasar()

    ruang = {
        "Logistic Regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100],
             "logisticregression__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED),
            {"n_estimators": [100, 300], "max_depth": [8, 16, None],
             "min_samples_leaf": [1, 5], "class_weight": [None, "balanced"]},
        ),
    }

    rows = []
    for nama, (est, grid) in ruang.items():
        awal = dasar[nama]
        s = cross_val_score(awal, X_tr, y_tr, cv=cv, scoring="f1_macro")
        awal.fit(X_tr, y_tr)
        uji_awal = float(f1_score(y_te, awal.predict(X_te), average="macro"))

        gs = GridSearchCV(est, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_tr, y_tr)
        std = float(gs.cv_results_["std_test_score"][gs.best_index_])
        uji_akhir = float(f1_score(y_te, gs.predict(X_te), average="macro"))
        rows.append({
            "model": nama, "n_kombinasi": len(gs.cv_results_["params"]),
            "cv_sebelum": round(float(s.mean()), 3), "cv_sebelum_std": round(float(s.std()), 3),
            "cv_sesudah": round(float(gs.best_score_), 3), "cv_sesudah_std": round(std, 3),
            "uji_sebelum": round(uji_awal, 3), "uji_sesudah": round(uji_akhir, 3),
            "parameter_terbaik": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
        })

    md = [
        "# Penyetelan hyperparameter model saran level Shuo", "",
        "Skrip: `src/tune_level.py` (jalankan: `python -m src.tune_level`).",
        "Data dan pembagian sama dengan `docs/model_comparison.md` (seed 42, 20% data uji, stratifikasi).",
        "Pencarian grid memakai cross-validation 5 lipat pada data latih saja, metrik F1-macro; `class_weight`",
        "ikut dicari. Data uji dipakai sekali setelah konfigurasi terbaik dipilih.", "",
        "| Model | Kombinasi dicoba | CV F1 sebelum | CV F1 sesudah | F1 uji sebelum | F1 uji sesudah | Parameter terbaik |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['model']} | {r['n_kombinasi']} | {r['cv_sebelum']} ± {r['cv_sebelum_std']} "
                  f"| {r['cv_sesudah']} ± {r['cv_sesudah_std']} | {r['uji_sebelum']} | {r['uji_sesudah']} "
                  f"| `{r['parameter_terbaik']}` |")
    md += [
        "", "Angka ± adalah simpangan baku antar-lipat cross-validation.", "",
        "## Cara membaca hasil", "",
        "- Kenaikan yang lebih kecil dari simpangan baku antar-lipat tidak boleh dianggap perbaikan nyata.",
        "- Skor CV \"sesudah\" cenderung optimistis karena konfigurasi dipilih dari skor yang sama; angka uji lebih jujur.",
        "- Data adalah DUMMY dari tim Data Science (`data/raw/shuo_level.csv`), jadi hasil ini menunjukkan alur",
        "  penyetelan berjalan, bukan kualitas di data siswa nyata.",
        "- Model yang dipakai layanan tidak diganti otomatis oleh skrip ini. Jalankan ulang setelah data penilaian",
        "  laoshi yang sebenarnya masuk, lalu putuskan konfigurasi berdasarkan hasil di data tersebut.", "",
        "Tidak dilakukan augmentasi data: data sudah 15.000 baris, dan baris sintetis tambahan hanya mengulang",
        "asumsi pembangkit data yang sama. Penanganan ketidakseimbangan kelas dibahas di `docs/class_balance.md`.", "",
    ]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/tuning.md").write_text("\n".join(md), encoding="utf-8")
    (ROOT / "models/tuning.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

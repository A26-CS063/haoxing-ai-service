# Penyetelan hyperparameter model saran level Shuo

Skrip: `src/tune_level.py` (jalankan: `python -m src.tune_level`).
Data dan pembagian sama dengan `docs/model_comparison.md` (seed 42, 20% data uji, stratifikasi).
Pencarian grid memakai cross-validation 5 lipat pada data latih saja, metrik F1-macro; `class_weight`
ikut dicari. Data uji dipakai sekali setelah konfigurasi terbaik dipilih.

| Model | Kombinasi dicoba | CV F1 sebelum | CV F1 sesudah | F1 uji sebelum | F1 uji sesudah | Parameter terbaik |
|---|---|---|---|---|---|---|
| Logistic Regression | 10 | 0.863 ± 0.006 | 0.864 ± 0.01 | 0.88 | 0.878 | `{'C': 0.1, 'class_weight': None}` |
| Random Forest | 24 | 0.866 ± 0.008 | 0.867 ± 0.008 | 0.88 | 0.88 | `{'class_weight': None, 'max_depth': None, 'min_samples_leaf': 1, 'n_estimators': 300}` |

Angka ± adalah simpangan baku antar-lipat cross-validation.

## Cara membaca hasil

- Kenaikan yang lebih kecil dari simpangan baku antar-lipat tidak boleh dianggap perbaikan nyata.
- Skor CV "sesudah" cenderung optimistis karena konfigurasi dipilih dari skor yang sama; angka uji lebih jujur.
- Data adalah DUMMY dari tim Data Science (`data/raw/shuo_level.csv`), jadi hasil ini menunjukkan alur
  penyetelan berjalan, bukan kualitas di data siswa nyata.
- Model yang dipakai layanan tidak diganti otomatis oleh skrip ini. Jalankan ulang setelah data penilaian
  laoshi yang sebenarnya masuk, lalu putuskan konfigurasi berdasarkan hasil di data tersebut.

Tidak dilakukan augmentasi data: data sudah 15.000 baris, dan baris sintetis tambahan hanya mengulang
asumsi pembangkit data yang sama. Penanganan ketidakseimbangan kelas dibahas di `docs/class_balance.md`.

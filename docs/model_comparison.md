Level Shuo: 15000 siswa, rasio kelas terbesar:terkecil 8.5 (tidak seimbang, tiga penanganan dicoba).

| Model | Penanganan kelas | CV F1-macro (5-fold, data latih) | Akurasi (uji) | F1-macro (uji) | Recall terendah per level (uji) |
|---|---|---|---|---|---|
| Baseline (kelas mayoritas) | - | 0.118 | 0.417 | 0.118 | 0.0 (Shuo 1) |
| Logistic Regression | tanpa penanganan | 0.863 | 0.87 | 0.88 | 0.746 (Shuo 3) |
| Logistic Regression | class_weight="balanced" | 0.842 | 0.857 | 0.854 | 0.798 (Shuo 3) |
| Logistic Regression | oversampling acak | 0.842 | 0.855 | 0.854 | 0.798 (Shuo 3) |
| Random Forest | tanpa penanganan | 0.866 | 0.875 | 0.88 | 0.755 (Shuo 3) |
| Random Forest | class_weight="balanced" | 0.86 | 0.868 | 0.87 | 0.79 (Shuo 3) |
| Random Forest | oversampling acak | 0.863 | 0.873 | 0.878 | 0.756 (Shuo 3) |

Model terpilih: **Logistic Regression**, penanganan **tanpa penanganan** (model paling sederhana dengan CV F1-macro dalam 0,01 dari yang tertinggi).

Recall per level pada data uji untuk model terpilih: Shuo 1 0.852, Shuo 2 0.896, Shuo 3 0.746, Shuo 4 0.949, Shuo 5 0.946.

Fitur: 6 poin rubrik + `level_diminta` (level yang diminta siswa saat pre-test: 3, 4, atau 5).
Data: `data/raw/shuo_level.csv`, data DUMMY dari tim Data Science (15.000 baris, satu baris per siswa);
angka di atas belum mencerminkan kualitas pada data siswa asli Haoxing.

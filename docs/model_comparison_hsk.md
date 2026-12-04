Level HSK: 6204 siswa, rasio kelas terbesar:terkecil 1.3 (seimbang, tanpa penanganan).

| Model | Penanganan kelas | CV F1-macro (5-fold, data latih) | Akurasi (uji) | F1-macro (uji) | Recall terendah per level (uji) |
|---|---|---|---|---|---|
| Baseline (kelas mayoritas) | - | 0.073 | 0.222 | 0.073 | 0.0 (HSK 2) |
| Logistic Regression | tanpa penanganan | 0.895 | 0.906 | 0.902 | 0.812 (HSK 4A) |
| Random Forest | tanpa penanganan | 0.89 | 0.89 | 0.887 | 0.793 (HSK 4A) |

Model terpilih: **Logistic Regression**, penanganan **tanpa penanganan** (model paling sederhana dengan CV F1-macro dalam 0,01 dari yang tertinggi).

Recall per level pada data uji untuk model terpilih: HSK 1 0.971, HSK 2 0.924, HSK 3 0.861, HSK 4A 0.812, HSK 4B 0.948.

Fitur: 6 poin rubrik.
Data: `data/raw/hsk_rubrik.csv`, data DUMMY dari tim Data Science (pipeline `klasifikasi_mandarin`; penilaian terbaru per siswa);
angka di atas belum mencerminkan kualitas pada data siswa asli Haoxing.

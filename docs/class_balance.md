# Keseimbangan kelas dataset

Dibuat oleh `src/check_balance.py` pada 2026-12-04. Ambang tidak seimbang: rasio kelas terbesar banding terkecil lebih dari 1.5.

| Dataset | Kolom target | Baris | Sebaran kelas | Rasio maks:min | Seimbang? | Dipakai melatih model? |
|---|---|---|---|---|---|---|
| `shuo_level.csv` | level_final_laoshi | 15000 | Shuo 1: 744, Shuo 2: 6257, Shuo 3: 3836, Shuo 4: 3428, Shuo 5: 735 | 8.5 | Tidak | Ya (model saran level Shuo) |
| `hsk_rubrik.csv` | level_final_laoshi | 7481 | HSK 1: 1491, HSK 2: 1504, HSK 3: 1496, HSK 4A: 1503, HSK 4B: 1487 | 1.0 | Ya | Ya (model saran level HSK, penilaian terbaru per siswa) |
| `hsk_level.csv` | level_final_laoshi | 15000 | HSK 1: 6123, HSK 2: 3440, HSK 3: 2565, HSK 4: 1628, HSK 5: 896, HSK 6: 348 | 17.6 | Tidak | Tidak (data format sertifikat, tidak dipakai) |
| `student_reviews.csv` | sentimen | 50 | negatif: 12, positif: 38 | 3.2 | Tidak | Belum (model sentimen belum dibuat) |

## Penanganan

- `shuo_level.csv`: Tidak seimbang (rasio sekitar 8,5). Tiga cara dibandingkan pada data latih yang sama: tanpa penanganan, class_weight="balanced", dan oversampling acak (hanya di data latih tiap lipatan). Hasil di bawah.
- `hsk_rubrik.csv`: Dibuat seimbang oleh tim DS (baris tiap level hampir sama; rasio 1,3 setelah satu baris per siswa), jadi tidak diberi penanganan kelas. Pembagian latih/uji berstratifikasi dan satu baris per siswa.
- `hsk_level.csv`: Tidak seimbang (rasio sekitar 17,6), tetapi tidak dipakai: tim memutuskan level HSK dari rubrik, bukan sertifikat (lihat README bagian 14). Label berkas ini mengikuti aturan sertifikat.
- `student_reviews.csv`: Tidak seimbang dan banyak kalimat duplikat. Bila dipakai: hapus duplikat, pisahkan data latih dan uji berdasarkan kalimat unik, class_weight="balanced", evaluasi dengan F1-macro.

## Hasil penanganan pada data Shuo (dari `src/train_level.py`)

Pembagian data latih/uji sama untuk semua baris (seed 42, stratifikasi). Recall per level pada data uji.

| Model | Penanganan | CV F1-macro | F1-macro uji | Recall Shuo 1 | Recall Shuo 3 | Recall Shuo 5 |
|---|---|---|---|---|---|---|
| Logistic Regression | tanpa penanganan | 0.863 | 0.88 | 0.852 | 0.746 | 0.946 |
| Logistic Regression | class_weight="balanced" | 0.842 | 0.854 | 0.98 | 0.798 | 0.993 |
| Logistic Regression | oversampling acak | 0.842 | 0.854 | 0.98 | 0.798 | 0.993 |
| Random Forest | tanpa penanganan | 0.866 | 0.88 | 0.852 | 0.755 | 0.946 |
| Random Forest | class_weight="balanced" | 0.86 | 0.87 | 0.926 | 0.79 | 0.966 |
| Random Forest | oversampling acak | 0.863 | 0.878 | 0.879 | 0.756 | 0.973 |

Model terpilih: Logistic Regression (tanpa penanganan).

Keterbatasan: data DUMMY dari tim Data Science, jadi pola ketidakseimbangan dan hasil di atas belum tentu
sama di data siswa asli. Jalankan ulang skrip ini dan `src/train_level.py` bila data berubah.

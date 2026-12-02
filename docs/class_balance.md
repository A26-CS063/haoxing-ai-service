# Keseimbangan kelas dataset

Dibuat oleh `src/check_balance.py` pada 2026-12-02. Ambang tidak seimbang: rasio kelas terbesar banding terkecil lebih dari 1.5.

| Dataset | Kolom target | Baris | Sebaran kelas | Rasio maks:min | Seimbang? | Dipakai melatih model? |
|---|---|---|---|---|---|---|
| `rubrik_shuo_sintetis.csv` | level | 600 | Shuo 1: 120, Shuo 2: 120, Shuo 3: 120, Shuo 4: 120, Shuo 5: 120 | 1.0 | Ya | Ya (model saran level Shuo) |
| `students_and_pretest.csv` | recommended_level | 120 | Grammar 2: 16, Shuo Basic: 12, Basic: 11, HSK 1: 10, Shuo 1: 9, HSK 4B: 8, Shuo 2: 8, Grammar 1: 7, Grammar 4A: 7, HSK 2: 6, HSK 3: 6, Grammar Basic: 5, Grammar 3: 4, Shuo 3: 4, Shuo 4: 4, HSK 4A: 3 | 5.3 | Tidak | Tidak (format lama, digantikan rubrik 6 poin) |
| `student_reviews.csv` | sentimen | 50 | positif: 38, negatif: 12 | 3.2 | Tidak | Belum (model sentimen belum dibuat) |

## Penanganan

- `rubrik_shuo_sintetis.csv`: Seimbang karena dibuat 120 baris per level. Penanganan pencegahan tetap dipakai: class_weight="balanced" pada Logistic Regression dan Random Forest, pembagian data berstratifikasi, dan metrik F1-macro.
- `students_and_pretest.csv`: Tidak dipakai melatih model. 16 kelas dengan 3 sampai 16 baris per kelas; bila nanti dipakai, kelas jarang harus digabung dulu dan dievaluasi dengan F1-macro.
- `student_reviews.csv`: Tidak seimbang dan banyak kalimat duplikat. Bila dipakai: hapus duplikat, pisahkan data latih dan uji berdasarkan kalimat unik, class_weight="balanced", dan evaluasi dengan F1-macro. Menunggu tambahan data dari DS.

## Uji penanganan pada ketidakseimbangan buatan

Karena data level aslinya seimbang, ketidakseimbangan dibuat sengaja dengan memangkas data: Shuo 1: 120, Shuo 2: 120, Shuo 3: 120, Shuo 4: 40, Shuo 5: 15. Logistic Regression, cross-validation 5 lipat.

| Cara | CV F1-macro | Recall Shuo 5 (kelas terkecil) |
|---|---|---|
| Tanpa penanganan | 0.49 ± 0.067 | 0.2 |
| class_weight="balanced" | 0.488 ± 0.043 | 0.533 |

Keterbatasan: simulasi ini memakai data tiruan dan sampel kecil, jadi selisih yang kecil tidak boleh dianggap bukti kuat. Pemeriksaan harus diulang pada data rubrik final dari Data Science.

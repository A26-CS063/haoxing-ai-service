# Penyetelan hyperparameter model saran level Shuo

Skrip: `src/tune_level.py` (jalankan: `python -m src.tune_level`).
Pembagian data sama dengan `docs/model_comparison.md` (seed 42, 20% data uji, stratifikasi).
Pencarian grid memakai cross-validation 5 lipat pada data latih saja, metrik F1-macro.
Data uji dipakai sekali setelah konfigurasi terbaik dipilih.

| Model | Kombinasi dicoba | CV F1 sebelum | CV F1 sesudah | F1 uji sebelum | F1 uji sesudah | Parameter terbaik |
|---|---|---|---|---|---|---|
| Logistic Regression | 10 | 0.579 ± 0.041 | 0.589 ± 0.058 | 0.61 | 0.605 | `{'C': 0.1, 'class_weight': 'balanced'}` |
| Random Forest | 48 | 0.563 ± 0.06 | 0.607 ± 0.044 | 0.58 | 0.627 | `{'max_depth': 3, 'min_samples_leaf': 10, 'n_estimators': 200}` |

Angka ± adalah simpangan baku antar-lipat cross-validation.

## Cara membaca hasil

- Kenaikan yang lebih kecil dari simpangan baku antar-lipat tidak boleh dianggap perbaikan nyata.
- Semua angka dihitung pada data TIRUAN (`data/raw/rubrik_shuo_sintetis.csv`). Data ini dibuat dari rata-rata
  dan sebaran yang kami tetapkan sendiri, sehingga batas atas skor ditentukan oleh tumpang-tindih antar-level
  di generator, bukan oleh pilihan hyperparameter. Hasil ini menunjukkan alur penyetelan berjalan,
  bukan kualitas di data siswa nyata.
- Model yang dipakai layanan tidak diganti otomatis oleh skrip ini. Jalankan ulang skrip ini setelah data
  penilaian laoshi atau data Data Science masuk, lalu putuskan konfigurasi berdasarkan hasil di data tersebut.

Tidak dilakukan augmentasi data: pada data tabular skor rubrik, menambah baris sintetis hanya mengulang asumsi
generator yang sama dan tidak menambah informasi.

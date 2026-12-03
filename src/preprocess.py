"""Preprocessing data pre-test Shuo (rubrik 6 poin + level yang diminta) untuk model saran level.

Sumber rubrik: "Rubrik Penilaian Kelas Speaking" Haoxing Mandarin Center.
Tiap poin dinilai 0-100; nilai akhir = rata-rata berbobot.
Sumber data: data/raw/shuo_level.csv (dummy, dari tim Data Science).
"""
import pandas as pd

# Urutan sesuai rubrik. Bobot dalam persen (total 100).
BOBOT = {
    "pelafalan": 20,
    "kelancaran": 20,
    "tata_bahasa": 20,
    "kosakata": 20,
    "nada": 10,
    "komunikasi": 10,
}
FEATURES = list(BOBOT)  # 6 poin rubrik
MODEL_FEATURES = FEATURES + ["level_diminta"]  # + level yang diminta siswa saat pre-test (3, 4, atau 5)
LEVEL_DIMINTA = (3, 4, 5)
LEVELS = ["Shuo 1", "Shuo 2", "Shuo 3", "Shuo 4", "Shuo 5"]
TARGET = "level"


def nilai_akhir(skor: dict[str, float]) -> float:
    """Rata-rata berbobot dari 6 poin rubrik (skala 0-100)."""
    return sum(skor[f] * BOBOT[f] for f in FEATURES) / sum(BOBOT.values())


def kategori(nilai: float) -> str:
    """Kategori nilai menurut rubrik Haoxing."""
    if nilai >= 90:
        return "Excellent"
    if nilai >= 80:
        return "Very Good"
    if nilai >= 70:
        return "Good"
    if nilai >= 60:
        return "Fair"
    return "Needs Improvement"


def load_shuo(path) -> pd.DataFrame:
    """Baca data Shuo dari tim DS, ubah nama kolom, lalu buang baris tidak valid.

    Kolom sumber: skor_<poin> (6), level_diminta_n, level_final_laoshi. Kolom skor_total tidak dipakai karena
    hanya rata-rata berbobot dari 6 poin (dihitung API lewat nilai_akhir).
    """
    df = pd.read_csv(path)
    df = df.rename(columns={**{f"skor_{f}": f for f in FEATURES},
                            "level_diminta_n": "level_diminta", "level_final_laoshi": TARGET})
    df = df.drop_duplicates(subset="student_id")
    df = df.dropna(subset=MODEL_FEATURES + [TARGET])
    for c in FEATURES:
        df = df[df[c].between(0, 100)]
    df = df[df["level_diminta"].isin(LEVEL_DIMINTA) & df[TARGET].isin(LEVELS)]
    return df[["student_id"] + MODEL_FEATURES + [TARGET]].reset_index(drop=True)

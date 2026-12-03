"""Aturan saran level HSK dari sertifikat. BUKAN model ML.

Sumber aturan: data tim Data Science (data/raw/hsk_level.csv). Di data itu aturan berlaku 100% (15.000 baris):
- tanpa sertifikat                                  -> HSK 1
- punya sertifikat level n:
    skor_sertif_total >= 60 dan umur sertifikat <= 24 bulan -> HSK n+1
    selain itu                                              -> HSK n
Aturan ini diambil dari data DUMMY dan BELUM dikonfirmasi laoshi/Haoxing. Level HSK di Haoxing: 1, 2, 3, 4A, 4B.
Untuk hasil level 4 ke atas, pembagian 4A/4B diputuskan laoshi.
"""
SKOR_MIN = 60
UMUR_MAKS_BULAN = 24
LEVEL_MAKS = 6  # data DS memakai HSK 1-6, program Haoxing berhenti di 4B


def saran_hsk(punya_sertifikat: bool, level_sertifikat_terakhir: int | None = None,
              umur_sertifikat_bulan: int | None = None, skor_sertif_total: float | None = None) -> tuple[int, str]:
    """Kembalikan (level, alasan)."""
    if not punya_sertifikat:
        return 1, "Belum punya sertifikat HSK, mulai dari HSK 1."
    n = int(level_sertifikat_terakhir)
    if skor_sertif_total >= SKOR_MIN and umur_sertifikat_bulan <= UMUR_MAKS_BULAN:
        return min(n + 1, LEVEL_MAKS), (f"Sertifikat HSK {n} dengan skor {skor_sertif_total:g} (minimal {SKOR_MIN}) "
                                        f"dan umur {umur_sertifikat_bulan} bulan (maksimal {UMUR_MAKS_BULAN}): naik ke HSK {min(n + 1, LEVEL_MAKS)}.")
    alasan = []
    if skor_sertif_total < SKOR_MIN:
        alasan.append(f"skor {skor_sertif_total:g} di bawah {SKOR_MIN}")
    if umur_sertifikat_bulan > UMUR_MAKS_BULAN:
        alasan.append(f"sertifikat berumur {umur_sertifikat_bulan} bulan (lebih dari {UMUR_MAKS_BULAN})")
    return n, f"Sertifikat HSK {n}, tetapi {' dan '.join(alasan)}: tetap di HSK {n}."

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PredictLevelRequest(BaseModel):
    """6 poin rubrik penilaian laoshi (0-100) dan level Shuo yang diminta siswa saat pre-test (3, 4, atau 5)."""
    level_diminta: Literal[3, 4, 5]
    pelafalan: float = Field(ge=0, le=100)
    kelancaran: float = Field(ge=0, le=100)
    tata_bahasa: float = Field(ge=0, le=100)
    kosakata: float = Field(ge=0, le=100)
    nada: float = Field(ge=0, le=100)
    komunikasi: float = Field(ge=0, le=100)


class PredictLevelResponse(BaseModel):
    level_saran: str
    probabilitas: dict[str, float]
    nilai_akhir: float
    kategori: str
    catatan: str
    model: str


class FaqRequest(BaseModel):
    pertanyaan: str = Field(min_length=3, max_length=500)


class FaqResponse(BaseModel):
    jawaban: str
    sumber: list[str]
    mode: str  # "generative" atau "fallback"


class PredictHskRequest(BaseModel):
    """Data sertifikat HSK siswa. Bila punya_sertifikat true, tiga field sertifikat wajib diisi."""
    punya_sertifikat: bool
    level_sertifikat_terakhir: int | None = Field(default=None, ge=1, le=5)
    umur_sertifikat_bulan: int | None = Field(default=None, ge=0, le=600)
    skor_sertif_total: float | None = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def _lengkap(self):
        if self.punya_sertifikat and None in (self.level_sertifikat_terakhir, self.umur_sertifikat_bulan,
                                              self.skor_sertif_total):
            raise ValueError("level_sertifikat_terakhir, umur_sertifikat_bulan, dan skor_sertif_total wajib diisi bila punya_sertifikat true")
        return self


class PredictHskResponse(BaseModel):
    level_saran: str
    alasan: str
    metode: str
    catatan: str

"""FastAPI: serving model rekomendasi level + asisten FAQ. Swagger di /docs."""
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.app.faq import FaqEngine
from src.preprocess import BOBOT, kategori, nilai_akhir
from src.app.schemas import FaqRequest, FaqResponse, PredictHskRequest, PredictLevelRequest, PredictLevelResponse

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title="Haoxing AI Service", version="1.0.0",
              description="Saran level Shuo dari rubrik penilaian laoshi dan asisten FAQ (dipanggil oleh backend aplikasi).")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

MODEL_FILE = {"shuo": "models/level_model.joblib", "hsk": "models/hsk_model.joblib"}
_bundles: dict = {}
_faq = None


def bundle(tes: str = "shuo"):
    if tes not in _bundles:
        path = ROOT / MODEL_FILE[tes]
        if not path.exists():
            raise HTTPException(503, "Model belum tersedia. Jalankan: python -m src.train_level")
        _bundles[tes] = joblib.load(path)
    return _bundles[tes]


def faq_engine():
    global _faq
    if _faq is None:
        _faq = FaqEngine()
    return _faq


def prediksi(tes: str, req) -> PredictLevelResponse:
    """Saran level dari bundle model: probabilitas tiap level, nilai akhir berbobot, dan kategori."""
    b = bundle(tes)
    skor = {f: float(getattr(req, f)) for f in b["features"]}
    X = pd.DataFrame([skor], columns=b["features"])
    model = b["model"]
    proba = model.predict_proba(X)[0]
    classes = [str(c) for c in model.classes_]
    total = nilai_akhir({f: v for f, v in skor.items() if f in BOBOT})
    return PredictLevelResponse(
        level_saran=classes[int(proba.argmax())],
        probabilitas={c: round(float(p), 3) for c, p in zip(classes, proba)},
        nilai_akhir=round(total, 1),
        kategori=kategori(total),
        catatan="Saran saja, keputusan akhir di laoshi",
        model=b["name"],
    )


@app.get("/", include_in_schema=False)
def root():
    return {"service": "Haoxing AI Service", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "model_loaded": all((ROOT / f).exists() for f in MODEL_FILE.values())}


@app.post("/api/v1/predict-level", response_model=PredictLevelResponse, tags=["level"])
def predict_level(req: PredictLevelRequest):
    """Saran level Shuo (1-5) dari 6 skor rubrik dan level yang diminta siswa."""
    return prediksi("shuo", req)


@app.post("/api/v1/predict-hsk", response_model=PredictLevelResponse, tags=["level"])
def predict_hsk(req: PredictHskRequest):
    """Saran level HSK (1, 2, 3, 4A, 4B) dari 6 skor rubrik."""
    return prediksi("hsk", req)


@app.post("/api/v1/faq", response_model=FaqResponse, tags=["faq"])
def faq(req: FaqRequest):
    return faq_engine().answer(req.pertanyaan.strip())

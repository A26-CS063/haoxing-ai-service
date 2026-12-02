"""Embedding teks lewat Gemini (REST) untuk pencarian FAQ berbasis vektor (RAG).

Vektor dipotong ke DIM dimensi lalu dinormalisasi, sehingga inner product = cosine similarity.
"""
import os
import time

import httpx
import numpy as np

EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
DIM = 768
BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _embed_satu(text: str, key: str, task: str, percobaan: int = 3, timeout: float = 30) -> list[float]:
    url = f"{BASE}/{EMBED_MODEL}:embedContent"
    body = {"content": {"parts": [{"text": text}]}, "taskType": task, "outputDimensionality": DIM}
    for i in range(percobaan):  # ulangi bila Gemini sibuk atau kena batas laju (429/503)
        r = httpx.post(url, headers={"x-goog-api-key": key}, json=body, timeout=timeout)
        if r.status_code not in (429, 503):
            break
        time.sleep(2 * (i + 1))
    r.raise_for_status()
    return r.json()["embedding"]["values"]


def embed(texts: list[str], key: str, task: str, percobaan: int = 3, timeout: float = 30) -> np.ndarray:
    """task: "RETRIEVAL_DOCUMENT" untuk potongan dokumen, "RETRIEVAL_QUERY" untuk pertanyaan.

    Mengembalikan array float32 berbentuk (n, DIM), tiap baris sudah dinormalisasi.
    """
    a = np.array([_embed_satu(t, key, task, percobaan, timeout) for t in texts], dtype="float32")
    return a / np.linalg.norm(a, axis=1, keepdims=True)

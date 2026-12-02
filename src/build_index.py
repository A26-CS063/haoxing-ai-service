"""Bangun indeks vektor FAISS dari dokumen FAQ (jalankan lagi setiap kali dokumen FAQ berubah).

Jalankan:  python -m src.build_index
Butuh GEMINI_API_KEY di .env. Hasil: models/faq_index.faiss dan models/faq_index.json
(isi potongan, nama model embedding, dimensi, dan hash dokumen supaya indeks basi bisa dikenali).
"""
import hashlib
import json
import os
from pathlib import Path

import faiss
from dotenv import load_dotenv

from src.app.embedding import DIM, EMBED_MODEL, embed
from src.app.faq import DOC, _chunks

ROOT = Path(__file__).resolve().parent.parent


def doc_hash() -> str:
    return hashlib.sha256(DOC.read_bytes()).hexdigest()


def main():
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise SystemExit("GEMINI_API_KEY belum diatur di .env")
    chunks = _chunks()
    print(f"{len(chunks)} potongan dokumen, model {EMBED_MODEL}, dimensi {DIM}")
    vecs = embed(chunks, key, "RETRIEVAL_DOCUMENT")
    index = faiss.IndexFlatIP(DIM)
    index.add(vecs)
    (ROOT / "models").mkdir(exist_ok=True)
    faiss.write_index(index, str(ROOT / "models/faq_index.faiss"))
    meta = {"model": EMBED_MODEL, "dim": DIM, "doc_sha256": doc_hash(), "chunks": chunks}
    (ROOT / "models/faq_index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Indeks tersimpan: {index.ntotal} vektor")


if __name__ == "__main__":
    main()

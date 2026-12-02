
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pymupdf
from docx import Document
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
CHUNKS_FILE = ROOT / "task-2-document-processing" / "results" / "chunks.jsonl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
API_KEY = os.getenv("SEARCH_API_KEY", "assessment-local-key")


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: Optional[str] = None
    min_score: Optional[float] = Field(default=None, ge=0, le=1)


class SearchService:
    def __init__(self):
        self.model = None
        self.index = None
        self.documents = []

    def load(self):
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.IndexFlatIP(384)
        if CHUNKS_FILE.exists():
            with CHUNKS_FILE.open(encoding="utf-8") as file:
                self.documents = [json.loads(line) for line in file if line.strip()]
        self._rebuild()

    def _rebuild(self):
        self.index = faiss.IndexFlatIP(384)
        if not self.documents:
            return
        vectors = self.model.encode(
            [item["text"] for item in self.documents],
            normalize_embeddings=True
        )
        self.index.add(np.asarray(vectors, dtype="float32"))

    def add_document(self, filename, text, doc_type):
        parts = [part.strip() for part in text.split("\n") if part.strip()]
        added = 0
        for page, part in enumerate(parts, start=1):
            vector_id = f"{filename}:{page}"
            if any(d["id"] == vector_id for d in self.documents):
                continue
            self.documents.append({
                "id": vector_id,
                "source": filename,
                "page": page,
                "section": "Uploaded document",
                "created_at": "2026-12-02",
                "chunk_index": page - 1,
                "doc_type": doc_type,
                "text": part
            })
            added += 1
        self._rebuild()
        return added

    def search(self, request):
        if not self.documents:
            return []
        vector = self.model.encode(
            [request.query], normalize_embeddings=True
        ).astype("float32")
        scores, indices = self.index.search(
            vector, min(len(self.documents), len(self.documents))
        )
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.documents[int(idx)]
            if request.doc_type and item["doc_type"].upper() != request.doc_type.upper():
                continue
            if request.min_score is not None and float(score) < request.min_score:
                continue
            results.append({
                "source": item["source"],
                "page": item["page"],
                "section": item["section"],
                "score": round(float(score), 4),
                "text": item["text"],
                "doc_type": item["doc_type"]
            })
            if len(results) >= request.top_k:
                break
        return results


service = SearchService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(title="Semantic Search Service", version="1.0.0", lifespan=lifespan)


def verify_key(key):
    if key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "documents": len(service.documents),
        "model_loaded": service.model is not None
    }


@app.post("/search")
def search(request: SearchRequest, x_api_key: str = Header(default="")):
    verify_key(x_api_key)
    if service.model is None:
        raise HTTPException(status_code=503, detail="Search model is not ready")
    return {
        "query": request.query,
        "results": service.search(request)
    }


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    x_api_key: str = Header(default="")
):
    verify_key(x_api_key)
    filename = Path(file.filename or "uploaded.txt").name
    suffix = Path(filename).suffix.lower()
    content = await file.read()

    try:
        if suffix == ".pdf":
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                text = "\n".join(page.get_text() for page in pdf)
        elif suffix == ".docx":
            with tempfile.NamedTemporaryFile(suffix=".docx") as temp:
                temp.write(content)
                temp.flush()
                text = "\n".join(p.text for p in Document(temp.name).paragraphs)
        elif suffix == ".txt":
            text = content.decode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="Supported formats: PDF, DOCX, TXT")

        if not text.strip():
            raise HTTPException(status_code=400, detail="No extractable text found")

        count = service.add_document(filename, text, suffix[1:].upper())
        return {"filename": filename, "chunks_indexed": count}
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Text file must use UTF-8 encoding")

"""FastAPI backend for Task 2 Multi-Hop AI Investigation Agent."""

from __future__ import annotations

import json
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from task2.agent import get_agent_graph, investigate
from task2.config import TASK2_DIR, settings
from task2.tools import get_store

app = FastAPI(
    title="NexusAI Task 2 — Multi-Hop Investigation Agent",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InvestigateRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)


@app.on_event("startup")
def warm_up() -> None:
    get_agent_graph()


@app.get("/api/health")
def health():
    store = get_store()
    return {
        "status": "ok",
        "framework": "LangGraph",
        "llm_model": settings.groq_model,
        "embedding_model": settings.embedding_model,
        "articles_count": len(store.docs_by_id),
        "chunks_count": len(store.chunks),
    }


@app.get("/api/samples")
def get_samples():
    queries_path = settings.data_dir / "queries.json"
    if not queries_path.exists():
        return []
    all_q = json.loads(queries_path.read_text(encoding="utf-8"))
    # Return 3 per category (12 total) for clean UI browsing
    counts = {}
    picks = []
    for q in all_q:
        qt = q["question_type"]
        counts[qt] = counts.get(qt, 0) + 1
        if counts[qt] <= 3:
            picks.append(q)
    return picks


@app.get("/api/documents")
def list_documents():
    store = get_store()
    return [
        {
            "doc_id": d["doc_id"],
            "title": d["title"],
            "source": d["source"],
            "published_at": d["published_at"],
            "category": d["category"],
            "url": d["url"],
        }
        for d in store.docs_by_id.values()
    ]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    store = get_store()
    doc = store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return doc


@app.post("/api/investigate")
def run_investigation(req: InvestigateRequest):
    result = investigate(req.query.strip())
    return result.to_dict()


FRONTEND_DIR = TASK2_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

"""FastAPI backend for the Evidence-Based Panama Papers RAG Research Assistant."""

from __future__ import annotations

import csv
from functools import lru_cache
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import BASE_DIR, settings
from backend.ingest import DocumentRecord, load_documents
from backend.rag import RAGPipeline
from backend.retriever import RetrievalMode

app = FastAPI(
    title="NexusAI Panama Papers RAG API",
    version="1.0.0",
    description="Evidence-based RAG research assistant with FAISS, BM25 hybrid search, Cross-Encoder reranking, and Groq LLM grounding.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


@lru_cache(maxsize=1)
def get_documents_map() -> Dict[str, DocumentRecord]:
    return {doc.document_id: doc for doc in load_documents()}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=12)


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    document_id: str
    chunk_index: int
    title: str
    document_type: str
    reference_date: str
    source_urls: List[str]
    text: str
    rank: int
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None


class CitationOut(BaseModel):
    document_id: str
    title: str
    reference_date: str
    source_urls: List[str]
    verified_in_context: bool


class QueryResponse(BaseModel):
    query: str
    mode: RetrievalMode
    answer: str
    abstained: bool
    evidence_strength: str
    top_score: float
    citations: List[CitationOut]
    unverified_citations: List[str]
    retrieved_chunks: List[RetrievedChunkOut]


@app.get("/api/health")
def health():
    pipeline = get_pipeline()
    docs = get_documents_map()
    return {
        "status": "ok",
        "llm_model": settings.groq_model,
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "documents_count": len(docs),
        "chunks_count": len(pipeline.retriever.chunks),
        "chunk_size": pipeline.retriever.chunk_size,
        "chunk_overlap": pipeline.retriever.chunk_overlap,
    }


@app.get("/api/documents")
def list_documents():
    docs = get_documents_map()
    return [
        {
            "document_id": d.document_id,
            "title": d.title,
            "document_type": d.document_type,
            "reference_date": d.reference_date,
            "source_urls": d.source_urls,
            "source_label": d.source_label,
        }
        for d in docs.values()
    ]


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    docs = get_documents_map()
    doc = docs.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return {
        "document_id": doc.document_id,
        "filename": doc.filename,
        "title": doc.title,
        "document_type": doc.document_type,
        "reference_date": doc.reference_date,
        "source_urls": doc.source_urls,
        "source_label": doc.source_label,
        "body_text": doc.body_text,
    }


@app.get("/api/samples")
def get_sample_questions():
    """Return representative benchmark questions across all categories for quick testing."""
    csv_path = settings.data_dir / "benchmark_questions.csv"
    if not csv_path.exists():
        return []
    picks = {"Q01", "Q05", "Q06", "Q09", "Q13", "Q15", "Q25", "Q26", "Q30", "Q33"}
    samples = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["question_id"] in picks:
                samples.append(
                    {
                        "question_id": row["question_id"],
                        "question_type": row["question_type"],
                        "question": row["question"],
                        "expected_document_ids": [
                            d.strip()
                            for d in row["expected_document_ids"].split(";")
                            if d.strip() and d.strip() != "NONE"
                        ],
                    }
                )
    return samples


@app.post("/api/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    pipeline = get_pipeline()
    res = pipeline.answer(query=req.query, mode=req.mode, top_k=req.top_k)
    return QueryResponse(
        query=res.query,
        mode=res.mode,
        answer=res.answer,
        abstained=res.abstained,
        evidence_strength=res.evidence_strength,
        top_score=res.top_score,
        citations=[
            CitationOut(
                document_id=c.document_id,
                title=c.title,
                reference_date=c.reference_date,
                source_urls=c.source_urls,
                verified_in_context=c.verified_in_context,
            )
            for c in res.citations
        ],
        unverified_citations=res.unverified_citations,
        retrieved_chunks=[
            RetrievedChunkOut(
                chunk_id=r.chunk.chunk_id,
                document_id=r.chunk.document_id,
                chunk_index=r.chunk.chunk_index,
                title=r.chunk.title,
                document_type=r.chunk.document_type,
                reference_date=r.chunk.reference_date,
                source_urls=r.chunk.source_urls,
                text=r.chunk.text,
                rank=r.rank,
                score=r.score,
                vector_score=r.vector_score,
                bm25_score=r.bm25_score,
                rerank_score=r.rerank_score,
            )
            for r in res.retrieved_chunks
        ],
    )


FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

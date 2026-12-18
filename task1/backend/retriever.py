"""Vector (FAISS), BM25 Hybrid, and Cross-Encoder Reranking retriever."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from backend.config import settings
from backend.ingest import ChunkRecord, chunk_documents, load_documents

RetrievalMode = Literal["vector", "hybrid", "hybrid_rerank"]


@dataclass
class RetrievedChunk:
    chunk: ChunkRecord
    rank: int
    score: float
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rerank_score: Optional[float] = None


def _tokenize(text: str) -> List[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]+", text.lower())


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(min(x, 20.0), -20.0)))


class RAGRetriever:
    """Manages FAISS vector index, BM25 index, and Cross-Encoder reranker."""

    def __init__(
        self,
        embedding_model_name: str = settings.embedding_model,
        reranker_model_name: str = settings.reranker_model,
        index_dir: Optional[Path] = None,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
        persist: bool = True,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name
        self.index_dir = index_dir or settings.index_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.persist = persist

        self._embedder: Optional[SentenceTransformer] = None
        self._reranker: Optional[CrossEncoder] = None
        self.chunks: List[ChunkRecord] = []
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.bm25: Optional[BM25Okapi] = None

        self._load_or_build()

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.reranker_model_name)
        return self._reranker

    def _index_paths(self) -> tuple[Path, Path, Path]:
        return (
            self.index_dir / "faiss.index",
            self.index_dir / "chunks.json",
            self.index_dir / "meta.json",
        )

    def _load_or_build(self) -> None:
        faiss_path, chunks_path, meta_path = self._index_paths()
        if self.persist and faiss_path.exists() and chunks_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("embedding_model") == self.embedding_model_name
                and meta.get("chunk_size") == self.chunk_size
                and meta.get("chunk_overlap") == self.chunk_overlap
            ):
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                self.chunks = [ChunkRecord(**c) for c in raw_chunks]
                self.faiss_index = faiss.read_index(str(faiss_path))
                self._build_bm25()
                return

        self.build_index(self.chunk_size, self.chunk_overlap)

    def _build_bm25(self) -> None:
        tokenized_corpus = [_tokenize(c.embedding_text) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def build_index(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        documents = load_documents()
        self.chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        texts = [c.embedding_text for c in self.chunks]
        embeddings = self.embedder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)
        self._build_bm25()

        if self.persist:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            faiss_path, chunks_path, meta_path = self._index_paths()
            faiss.write_index(self.faiss_index, str(faiss_path))
            chunks_path.write_text(
                json.dumps([c.to_dict() for c in self.chunks], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            meta_path.write_text(
                json.dumps(
                    {
                        "embedding_model": self.embedding_model_name,
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                        "num_chunks": len(self.chunks),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = settings.default_top_k,
    ) -> List[RetrievedChunk]:
        if not self.chunks or self.faiss_index is None or self.bm25 is None:
            return []

        pool_k = min(len(self.chunks), max(top_k * 3, 15))

        # 1. Vector search (cosine similarity via normalized IP)
        query_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        vec_scores_arr, vec_idx_arr = self.faiss_index.search(query_vec, pool_k)

        vec_scores: Dict[int, float] = {}
        vec_ranks: Dict[int, int] = {}
        for rank_idx, (doc_idx, score) in enumerate(zip(vec_idx_arr[0], vec_scores_arr[0])):
            if doc_idx >= 0:
                vec_scores[int(doc_idx)] = float(score)
                vec_ranks[int(doc_idx)] = rank_idx + 1

        if mode == "vector":
            ordered = sorted(vec_scores.keys(), key=lambda idx: vec_scores[idx], reverse=True)[:top_k]
            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=i + 1,
                    score=round(vec_scores[idx], 4),
                    vector_score=round(vec_scores[idx], 4),
                )
                for i, idx in enumerate(ordered)
            ]

        # 2. BM25 keyword search
        query_tokens = _tokenize(query)
        raw_bm25 = self.bm25.get_scores(query_tokens)
        bm25_top_indices = np.argsort(raw_bm25)[::-1][:pool_k]
        max_bm25 = float(np.max(raw_bm25)) if len(raw_bm25) > 0 and np.max(raw_bm25) > 0 else 1.0

        bm25_scores: Dict[int, float] = {}
        bm25_ranks: Dict[int, int] = {}
        for rank_idx, idx in enumerate(bm25_top_indices):
            idx_int = int(idx)
            if raw_bm25[idx_int] > 0:
                bm25_scores[idx_int] = float(raw_bm25[idx_int] / max_bm25)
                bm25_ranks[idx_int] = rank_idx + 1

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_k = 60.0
        candidate_indices = set(vec_ranks.keys()) | set(bm25_ranks.keys())
        rrf_scores: Dict[int, float] = {}
        for idx in candidate_indices:
            score = 0.0
            if idx in vec_ranks:
                score += 1.0 / (rrf_k + vec_ranks[idx])
            if idx in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[idx])
            rrf_scores[idx] = score

        hybrid_ordered = sorted(candidate_indices, key=lambda idx: rrf_scores[idx], reverse=True)

        if mode == "hybrid":
            selected = hybrid_ordered[:top_k]
            max_rrf = max((rrf_scores[i] for i in selected), default=1.0) or 1.0
            return [
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    rank=i + 1,
                    score=round(rrf_scores[idx] / max_rrf, 4),
                    vector_score=round(vec_scores.get(idx, 0.0), 4),
                    bm25_score=round(bm25_scores.get(idx, 0.0), 4),
                )
                for i, idx in enumerate(selected)
            ]

        # 4. Cross-Encoder Reranking on top hybrid pool
        rerank_pool = hybrid_ordered[:pool_k]
        pairs = [(query, self.chunks[idx].embedding_text) for idx in rerank_pool]
        ce_raw_scores = self.reranker.predict(pairs, show_progress_bar=False)

        rerank_map: Dict[int, float] = {}
        for idx, raw_s in zip(rerank_pool, ce_raw_scores):
            rerank_map[idx] = _sigmoid(float(raw_s))

        reranked = sorted(rerank_pool, key=lambda idx: rerank_map[idx], reverse=True)[:top_k]
        return [
            RetrievedChunk(
                chunk=self.chunks[idx],
                rank=i + 1,
                score=round(rerank_map[idx], 4),
                vector_score=round(vec_scores.get(idx, 0.0), 4),
                bm25_score=round(bm25_scores.get(idx, 0.0), 4),
                rerank_score=round(rerank_map[idx], 4),
            )
            for i, idx in enumerate(reranked)
        ]

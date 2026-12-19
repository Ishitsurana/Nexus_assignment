"""FAISS vector store and LangChain retrieval tools for Task 2 Investigation Agent."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import faiss
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from task2.config import settings


@dataclass
class ChunkItem:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    published_at: str
    category: str
    url: str
    text: str
    embedding_text: str


class MultiHopDocumentStore:
    """Manages the MultiHop-RAG corpus and FAISS cosine-similarity index."""

    def __init__(self) -> None:
        corpus_path = settings.data_dir / "corpus.json"
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus not found at {corpus_path}. Run task2/setup_data.py first.")

        raw_docs: List[Dict] = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.docs_by_id: Dict[str, Dict] = {d["doc_id"]: d for d in raw_docs}
        self.embedder = SentenceTransformer(settings.embedding_model)
        self.chunks: List[ChunkItem] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self._load_or_build(raw_docs)

    def _load_or_build(self, raw_docs: List[Dict]) -> None:
        index_path = settings.index_dir / "faiss.index"
        chunks_path = settings.index_dir / "chunks.json"

        if index_path.exists() and chunks_path.exists():
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            self.chunks = [ChunkItem(**c) for c in raw_chunks]
            self.index = faiss.read_index(str(index_path))
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        for doc in raw_docs:
            body = doc.get("body", "").strip()
            if not body:
                continue
            pieces = splitter.split_text(body)
            for idx, piece in enumerate(pieces):
                emb_text = f"{doc['title']} ({doc['published_at']}): {piece}"
                self.chunks.append(
                    ChunkItem(
                        chunk_id=f"{doc['doc_id']}_c{idx:02d}",
                        doc_id=doc["doc_id"],
                        title=doc["title"],
                        source=doc["source"],
                        published_at=doc["published_at"],
                        category=doc["category"],
                        url=doc["url"],
                        text=piece,
                        embedding_text=emb_text,
                    )
                )

        embeddings = self.embedder.encode(
            [c.embedding_text for c in self.chunks],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

        settings.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(index_path))
        chunks_path.write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if self.index is None or not self.chunks:
            return []
        q_vec = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, indices = self.index.search(q_vec, min(top_k * 4, len(self.chunks)))
        q_lower = query.lower()
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            c = self.chunks[int(idx)]
            boost = 0.12 if c.source and c.source.lower() in q_lower else 0.0
            results.append(
                {
                    "doc_id": c.doc_id,
                    "chunk_id": c.chunk_id,
                    "title": c.title,
                    "source": c.source,
                    "published_at": c.published_at,
                    "score": round(float(score) + boost, 4),
                    "text": c.text,
                }
            )
        results.sort(key=lambda r: r["score"], reverse=True)
        top_results = results[:top_k]
        for rank, item in enumerate(top_results, start=1):
            item["rank"] = rank
        return top_results

    def get_document(self, doc_id: str) -> Optional[Dict]:
        return self.docs_by_id.get(doc_id.strip())


@lru_cache(maxsize=1)
def get_store() -> MultiHopDocumentStore:
    return MultiHopDocumentStore()


@tool
def search_documents(query: str, top_k: int = 3) -> str:
    """Search the news article database by semantic meaning.

    Use this tool to find articles about specific people, companies, events, or dates.
    For multi-hop questions, call this multiple times with targeted sub-queries.
    """
    store = get_store()
    hits = store.search(query=query, top_k=max(1, min(top_k, 5)))
    if not hits:
        return "No matching passages found."

    lines = []
    for h in hits:
        snippet = h["text"][:380].strip()
        lines.append(
            f"[{h['doc_id']}] (score={h['score']}) | {h['title']} ({h['source']}, {h['published_at']})\n"
            f"Passage: {snippet}"
        )
    return "\n\n---\n\n".join(lines)


@tool
def read_document(doc_id: str) -> str:
    """Read the full text of a specific document by its doc_id (e.g. 'doc_012').

    Use this when a search snippet looks relevant but you need full article context or dates.
    """
    store = get_store()
    doc = store.get_document(doc_id)
    if not doc:
        return f"Document '{doc_id}' not found."
    body = doc["body"][:1600]
    return (
        f"[{doc['doc_id']}] Title: {doc['title']}\n"
        f"Source: {doc['source']} | Published: {doc['published_at']} | Category: {doc['category']}\n"
        f"URL: {doc['url']}\n\n{body}"
    )


INVESTIGATION_TOOLS = [search_documents, read_document]

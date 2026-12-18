"""Unit tests for document ingestion, chunking, and retrieval."""

from backend.ingest import chunk_documents, load_documents
from backend.retriever import RAGRetriever


def test_load_all_25_documents():
    docs = load_documents()
    assert len(docs) == 25
    doc_ids = {d.document_id for d in docs}
    assert "doc001" in doc_ids
    assert "doc007" in doc_ids
    assert "doc010" in doc_ids
    assert "doc025" in doc_ids
    for d in docs:
        assert d.body_text
        assert "Source URLs:" not in d.body_text
        assert len(d.source_urls) >= 1


def test_chunk_metadata_preserved():
    docs = load_documents()
    chunks = chunk_documents(docs, chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 25
    for c in chunks:
        assert c.chunk_id.startswith(c.document_id)
        assert c.title
        assert c.reference_date
        assert c.text in c.embedding_text


def test_retrieval_modes_return_ranked_results():
    retriever = RAGRetriever(persist=False)
    for mode in ("vector", "hybrid", "hybrid_rerank"):
        res = retriever.retrieve("What was Wintris Inc. and why did it matter in Iceland?", mode=mode, top_k=3)
        assert len(res) == 3
        assert any(r.chunk.document_id == "doc007" for r in res)

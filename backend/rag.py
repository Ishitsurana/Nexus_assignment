"""Evidence-grounded RAG generation, citation verification, and abstention."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from groq import Groq

from backend.config import settings
from backend.retriever import RAGRetriever, RetrievalMode, RetrievedChunk

SYSTEM_PROMPT = """You are an evidence-based investigative research assistant analyzing the Panama Papers & ICIJ Offshore Leaks starter corpus.

STRICT RULES:
1. Answer ONLY using the provided context passages below. Do NOT use outside knowledge or fill in unstated facts.
2. Cite supporting documents inline using exact bracketed IDs like [doc001] or [doc005]. Every factual claim must be followed by a citation to the retrieved document(s) supporting it.
3. Preserve time-bound context (e.g., 2016 vs. 2021 vs. 2025 figures) when stated in the documents.
4. Distinguish clearly between reported allegations, investigations, and legal outcomes—never infer guilt or wrongdoing solely from an entity or person appearing in offshore records.
5. INSUFFICIENT EVIDENCE / ABSTENTION: If the provided context does NOT contain enough information to answer the question (for example, specific bank account numbers, private motives, full transaction logs, or anything absent from the passages), you MUST start your response with "INSUFFICIENT_EVIDENCE:" followed by a clear explanation of what is missing in the available corpus. Do not guess or speculate."""


@dataclass
class CitationRef:
    document_id: str
    title: str
    reference_date: str
    source_urls: List[str]
    verified_in_context: bool


@dataclass
class RAGResponse:
    query: str
    mode: RetrievalMode
    answer: str
    abstained: bool
    evidence_strength: str  # "strong" | "moderate" | "weak"
    top_score: float
    citations: List[CitationRef] = field(default_factory=list)
    unverified_citations: List[str] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)


def _format_context(retrieved: List[RetrievedChunk]) -> str:
    blocks = []
    for item in retrieved:
        c = item.chunk
        blocks.append(
            f"[{c.document_id}] (Chunk: {c.chunk_id} | Title: {c.title} | Date: {c.reference_date})\n"
            f"{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _assess_evidence_strength(retrieved: List[RetrievedChunk], mode: RetrievalMode) -> tuple[str, float]:
    if not retrieved:
        return "weak", 0.0
    top_score = retrieved[0].score
    if mode == "vector":
        if top_score >= 0.55:
            return "strong", top_score
        if top_score >= 0.38:
            return "moderate", top_score
        return "weak", top_score
    if mode == "hybrid":
        vec = max((r.vector_score or 0.0) for r in retrieved)
        if vec >= 0.52:
            return "strong", top_score
        if vec >= 0.35:
            return "moderate", top_score
        return "weak", top_score
    # hybrid_rerank (sigmoid of cross-encoder logit)
    if top_score >= 0.65:
        return "strong", top_score
    if top_score >= 0.35:
        return "moderate", top_score
    return "weak", top_score


class RAGPipeline:
    """Coordinates retrieval, Groq LLM generation, and citation verification."""

    def __init__(self, retriever: Optional[RAGRetriever] = None) -> None:
        self.retriever = retriever or RAGRetriever()
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in environment.")
        self.client = Groq(api_key=settings.groq_api_key, timeout=20.0, max_retries=1)

    def answer(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = settings.default_top_k,
        model: str = settings.groq_model,
    ) -> RAGResponse:
        retrieved = self.retriever.retrieve(query=query, mode=mode, top_k=top_k)
        strength, top_score = _assess_evidence_strength(retrieved, mode)
        context_str = _format_context(retrieved)

        user_prompt = (
            f"Question: {query}\n\n"
            f"Retrieved Context Passages:\n{context_str}\n\n"
            f"Provide a concise, evidence-grounded answer with inline [docXXX] citations."
        )

        completion = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )
        raw_answer = (completion.choices[0].message.content or "").strip()

        abstained = raw_answer.startswith("INSUFFICIENT_EVIDENCE:")
        clean_answer = (
            raw_answer.replace("INSUFFICIENT_EVIDENCE:", "", 1).strip() if abstained else raw_answer
        )
        # Normalize any chunk-level or unicode-bracket citations like 【doc001_c00】 -> [doc001]
        clean_answer = re.sub(r"[【\[]\s*(doc\d+)(?:_c\d+)?\s*[】\]]", r"[\1]", clean_answer)

        # Verify that every [docXXX] cited in the answer was actually retrieved
        retrieved_by_doc: Dict[str, RetrievedChunk] = {}
        for item in retrieved:
            if item.chunk.document_id not in retrieved_by_doc:
                retrieved_by_doc[item.chunk.document_id] = item

        cited_ids = list(dict.fromkeys(re.findall(r"\[(doc\d+)\]", clean_answer)))
        citations: List[CitationRef] = []
        unverified: List[str] = []

        for doc_id in cited_ids:
            if doc_id in retrieved_by_doc:
                c = retrieved_by_doc[doc_id].chunk
                citations.append(
                    CitationRef(
                        document_id=doc_id,
                        title=c.title,
                        reference_date=c.reference_date,
                        source_urls=c.source_urls,
                        verified_in_context=True,
                    )
                )
            else:
                unverified.append(doc_id)

        return RAGResponse(
            query=query,
            mode=mode,
            answer=clean_answer,
            abstained=abstained,
            evidence_strength=strength,
            top_score=top_score,
            citations=citations,
            unverified_citations=unverified,
            retrieved_chunks=retrieved,
        )

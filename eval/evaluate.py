"""Evaluation suite for the 33 benchmark questions across retrieval modes & chunk sizes."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import settings
from backend.rag import RAGPipeline
from backend.retriever import RAGRetriever, RetrievalMode


def load_benchmark(csv_path: Path) -> List[Dict]:
    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_expected = row["expected_document_ids"].strip()
            expected = (
                []
                if raw_expected == "NONE"
                else [d.strip() for d in raw_expected.split(";") if d.strip()]
            )
            rows.append(
                {
                    "question_id": row["question_id"].strip(),
                    "question_type": row["question_type"].strip(),
                    "question": row["question"].strip(),
                    "expected_docs": expected,
                    "is_unanswerable": raw_expected == "NONE",
                    "reference_answer": row["reference_answer"].strip(),
                }
            )
    return rows


def evaluate_retrieval(
    retriever: RAGRetriever,
    questions: List[Dict],
    mode: RetrievalMode,
    top_k: int = 5,
) -> Dict:
    answerable = [q for q in questions if not q["is_unanswerable"]]
    recalls = []
    mrrs = []
    hit_any = 0

    for q in answerable:
        retrieved = retriever.retrieve(q["question"], mode=mode, top_k=top_k)
        retrieved_docs = []
        for r in retrieved:
            if r.chunk.document_id not in retrieved_docs:
                retrieved_docs.append(r.chunk.document_id)

        expected = set(q["expected_docs"])
        hits = expected.intersection(retrieved_docs)
        recalls.append(len(hits) / len(expected))
        if hits:
            hit_any += 1

        rr = 0.0
        for rank_idx, doc_id in enumerate(retrieved_docs, start=1):
            if doc_id in expected:
                rr = 1.0 / rank_idx
                break
        mrrs.append(rr)

    return {
        "mode": mode,
        "top_k": top_k,
        "num_answerable": len(answerable),
        "hit_rate_at_k": round(hit_any / len(answerable), 4),
        "recall_at_k": round(sum(recalls) / len(recalls), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
    }


def evaluate_end_to_end(
    pipeline: RAGPipeline,
    questions: List[Dict],
    mode: RetrievalMode,
    top_k: int = 5,
    limit: int = 0,
) -> Dict:
    subset = questions[:limit] if limit > 0 else questions
    results = []
    abstention_correct = 0
    unanswerable_total = 0
    false_abstentions = 0
    answerable_total = 0
    citation_valid_count = 0

    for idx, q in enumerate(subset, start=1):
        print(f"  [{idx}/{len(subset)}] {q['question_id']} ({q['question_type']})...", flush=True)
        res = pipeline.answer(q["question"], mode=mode, top_k=top_k)
        cited_docs = [c.document_id for c in res.citations]
        expected = set(q["expected_docs"])

        if q["is_unanswerable"]:
            unanswerable_total += 1
            if res.abstained:
                abstention_correct += 1
        else:
            answerable_total += 1
            if res.abstained:
                false_abstentions += 1
            if any(d in expected for d in cited_docs) and not res.unverified_citations:
                citation_valid_count += 1

        results.append(
            {
                "question_id": q["question_id"],
                "question_type": q["question_type"],
                "is_unanswerable": q["is_unanswerable"],
                "abstained": res.abstained,
                "expected_docs": q["expected_docs"],
                "cited_docs": cited_docs,
                "unverified_citations": res.unverified_citations,
                "evidence_strength": res.evidence_strength,
                "answer": res.answer,
            }
        )
        time.sleep(0.35)

    return {
        "mode": mode,
        "total_evaluated": len(subset),
        "abstention_accuracy": (
            round(abstention_correct / unanswerable_total, 4) if unanswerable_total else None
        ),
        "false_abstention_rate": (
            round(false_abstentions / answerable_total, 4) if answerable_total else None
        ),
        "expected_citation_hit_rate": (
            round(citation_valid_count / answerable_total, 4) if answerable_total else None
        ),
        "details": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and generation.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--e2e", action="store_true", help="Run full Groq LLM evaluation")
    parser.add_argument("--mode", default="hybrid_rerank", choices=["vector", "hybrid", "hybrid_rerank"])
    parser.add_argument("--limit", type=int, default=0, help="Limit E2E questions (0 = all)")
    args = parser.parse_args()

    questions = load_benchmark(settings.data_dir / "benchmark_questions.csv")
    retriever = RAGRetriever()

    print("=== Retrieval Evaluation (29 Answerable Questions) ===")
    retrieval_summary = []
    for m in ("vector", "hybrid", "hybrid_rerank"):
        metrics = evaluate_retrieval(retriever, questions, mode=m, top_k=args.top_k)
        retrieval_summary.append(metrics)
        print(json.dumps(metrics))

    if args.e2e:
        print(f"\n=== End-to-End Groq Evaluation (mode={args.mode}) ===")
        pipeline = RAGPipeline(retriever=retriever)
        e2e_report = evaluate_end_to_end(
            pipeline, questions, mode=args.mode, top_k=args.top_k, limit=args.limit
        )
        out_path = Path(__file__).resolve().parent / f"e2e_report_{args.mode}.json"
        out_path.write_text(json.dumps(e2e_report, indent=2), encoding="utf-8")
        summary = {k: v for k, v in e2e_report.items() if k != "details"}
        print(json.dumps(summary, indent=2))
        print(f"Saved detailed report to {out_path}")


if __name__ == "__main__":
    main()

"""Run sample multi-hop & unanswerable queries to verify Task 2 LangGraph agent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from task2.agent import investigate
from task2.config import settings


def main() -> None:
    queries_path = settings.data_dir / "queries.json"
    all_q = json.loads(queries_path.read_text(encoding="utf-8"))

    # Pick 1 query from each category
    picked = {}
    for q in all_q:
        qt = q["question_type"]
        if qt not in picked:
            picked[qt] = q
        if len(picked) == 4:
            break

    results = []
    for qtype, q in picked.items():
        print(f"\nRunning [{q['query_id']}] ({qtype}): {q['query']}", flush=True)
        res = investigate(q["query"])
        print(f"  -> hops={res.total_hops}, abstained={res.abstained}, latency={res.latency_ms}ms")
        for s in res.steps:
            print(f"     Hop {s.step}: {s.tool}({s.args}) -> {s.docs_found}")
        print(f"  -> answer: {res.answer[:220]}...")
        results.append(
            {
                "query_id": q["query_id"],
                "question_type": qtype,
                "expected_answer": q["answer"],
                "expected_doc_ids": q["expected_doc_ids"],
                "result": res.to_dict(),
            }
        )

    out_path = settings.data_dir.parent / "sample_outputs.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved sample outputs to {out_path}")


if __name__ == "__main__":
    main()

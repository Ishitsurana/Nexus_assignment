"""Interactive CLI for the Task 2 LangGraph Investigation Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from task2.agent import investigate


def print_result(question: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"QUERY: {question}")
    print("=" * 72)
    res = investigate(question)

    print(f"\n--- Investigation Trace ({res.total_hops} hops | {res.latency_ms} ms) ---")
    for s in res.steps:
        print(f"  [Hop {s.step}] {s.tool}({s.args}) -> docs: {s.docs_found}")
        print(f"           {s.output_preview}")

    status = "ABSTAINED (INSUFFICIENT EVIDENCE)" if res.abstained else "GROUNDED ANSWER"
    print(f"\n--- {status} ---")
    print(res.answer)

    if res.citations:
        print("\n--- Cited Documents ---")
        for c in res.citations:
            print(f"  - [{c.doc_id}] {c.title} ({c.source}, {c.published_at})")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2 Multi-Hop Investigation Agent CLI")
    parser.add_argument("query", nargs="*", help="Investigation question (omit for interactive mode)")
    args = parser.parse_args()

    if args.query:
        print_result(" ".join(args.query))
        return

    print("NexusAI Task 2 — LangGraph Investigation Agent (type 'exit' to quit)")
    while True:
        try:
            q = input("\nInvestigate > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        print_result(q)


if __name__ == "__main__":
    main()

"""Download and prepare a balanced MultiHop-RAG corpus & query subset for Task 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from task2.config import settings

CORPUS_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/corpus.json"
QUERIES_URL = "https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/MultiHopRAG.json"


def _fetch_json(url: str) -> List[Dict]:
    print(f"Fetching {url} ...", flush=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def build_subset(per_type: int = 8, extra_distractors: int = 80) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    corpus_out = settings.data_dir / "corpus.json"
    queries_out = settings.data_dir / "queries.json"

    raw_queries = _fetch_json(QUERIES_URL)
    raw_corpus = _fetch_json(CORPUS_URL)

    # Index corpus by URL and title for reliable matching with evidence_list
    by_url: Dict[str, Dict] = {}
    by_title: Dict[str, Dict] = {}
    for idx, article in enumerate(raw_corpus):
        url = (article.get("url") or "").strip()
        title = (article.get("title") or "").strip()
        if url:
            by_url[url] = article
        if title:
            by_title[title] = article

    target_types = ["inference_query", "comparison_query", "temporal_query", "null_query"]
    counts = {t: 0 for t in target_types}
    selected_queries: List[Dict] = []
    needed_urls = set()

    for q in raw_queries:
        qtype = (q.get("question_type") or "").strip()
        if qtype not in counts or counts[qtype] >= per_type:
            continue

        evidence = q.get("evidence_list") or []
        # Ensure non-null queries have >= 2 evidence articles present in corpus
        if qtype != "null_query":
            matched = [
                ev for ev in evidence
                if (ev.get("url") or "").strip() in by_url or (ev.get("title") or "").strip() in by_title
            ]
            if len(matched) < 2:
                continue

        counts[qtype] += 1
        selected_queries.append(
            {
                "query_id": f"MQ{len(selected_queries) + 1:02d}",
                "question_type": qtype,
                "query": q["query"].strip(),
                "answer": str(q.get("answer", "")).strip(),
                "evidence_list": [
                    {
                        "title": (ev.get("title") or "").strip(),
                        "url": (ev.get("url") or "").strip(),
                        "fact": (ev.get("fact") or "").strip(),
                    }
                    for ev in evidence
                ],
            }
        )
        for ev in evidence:
            u = (ev.get("url") or "").strip()
            if u:
                needed_urls.add(u)

        if all(c >= per_type for c in counts.values()):
            break

    # Build deduplicated corpus: all supporting articles + extra distractors
    selected_articles: List[Dict] = []
    seen_urls = set()

    for u in needed_urls:
        art = by_url.get(u)
        if art and u not in seen_urls:
            seen_urls.add(u)
            selected_articles.append(art)

    for art in raw_corpus:
        if len(selected_articles) >= len(needed_urls) + extra_distractors:
            break
        u = (art.get("url") or "").strip()
        if u and u not in seen_urls:
            seen_urls.add(u)
            selected_articles.append(art)

    formatted_corpus = []
    url_to_doc_id = {}
    for i, art in enumerate(selected_articles, start=1):
        doc_id = f"doc_{i:03d}"
        url = (art.get("url") or "").strip()
        url_to_doc_id[url] = doc_id
        formatted_corpus.append(
            {
                "doc_id": doc_id,
                "title": (art.get("title") or "Untitled").strip(),
                "source": (art.get("source") or "Unknown").strip(),
                "published_at": (art.get("published_at") or "").strip(),
                "category": (art.get("category") or "news").strip(),
                "url": url,
                "body": (art.get("body") or "").strip(),
            }
        )

    # Attach expected doc_ids to each query for evaluation
    for q in selected_queries:
        expected_ids = []
        for ev in q["evidence_list"]:
            did = url_to_doc_id.get(ev["url"])
            if did and did not in expected_ids:
                expected_ids.append(did)
        q["expected_doc_ids"] = expected_ids

    corpus_out.write_text(json.dumps(formatted_corpus, indent=2, ensure_ascii=False), encoding="utf-8")
    queries_out.write_text(json.dumps(selected_queries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(formatted_corpus)} articles to {corpus_out}")
    print(f"Saved {len(selected_queries)} queries ({counts}) to {queries_out}")


if __name__ == "__main__":
    build_subset()

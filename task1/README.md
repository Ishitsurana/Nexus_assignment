# Panama Papers — Evidence-Based RAG Research Assistant

Built for **NexusAI Task 1**: a Retrieval-Augmented Generation (RAG) system that answers queries strictly from the 25-document Panama Papers & ICIJ Offshore Leaks starter corpus, provides verifiable inline `[docXXX]` citations, and explicitly abstains when evidence is insufficient.

**Demo Video:** [Watch the Walkthrough](https://drive.google.com/file/d/1jFxVBY0fg_mHHdsyGlubT1MklV1gYJGu/view?usp=sharing)

## Architecture
- **Ingestion & Chunking (`backend/ingest.py`)**: Parses all 25 UTF-8 documents + `metadata.csv`, strips raw URLs from semantic text while preserving `document_id`, `title`, `reference_date`, `document_type`, and `source_urls`, and splits via `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=100`).
- **Retrieval (`backend/retriever.py`)**:
  - `vector`: FAISS `IndexFlatIP` cosine similarity over normalized `all-MiniLM-L6-v2` embeddings.
  - `hybrid`: FAISS + `rank_bm25` combined via Reciprocal Rank Fusion (RRF).
  - `hybrid_rerank`: Hybrid RRF candidate pool reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Grounded Generation (`backend/rag.py`)**: Groq LLM (`openai/gpt-oss-120b`) prompted for strict context-only answers, time-bound attribution, allegation-vs-finding care, inline `[docXXX]` citation verification, and `INSUFFICIENT_EVIDENCE` abstention.
- **API & Investigative Dossier UI (`backend/main.py`, `frontend/`)**: FastAPI backend serving a split-pane editorial dossier UI with clickable citations, score breakdowns (`Vector`, `BM25`, `Rerank`), a corpus browser, and a slide-over document reader.

## Benchmark Results (33 Questions)

**Retrieval (29 Answerable Questions, `top_k=5`)**

| Mode | Hit Rate@5 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: |
| `vector` (FAISS) | 0.9310 | 0.7356 | 0.7989 |
| `hybrid` (FAISS + BM25) | 0.9655 | 0.8161 | 0.8448 |
| `hybrid_rerank` (+ Cross-Encoder) | **1.0000** | **0.8966** | **0.9167** |

**End-to-End Groq Evaluation (`mode=hybrid_rerank`, all 33 questions)**
- **Abstention Accuracy** (`Q15`, `Q16`, `Q30`, `Q31`): **1.00 (100%)**
- **False Abstention Rate** (29 answerable): **0.00 (0%)**
- **Expected Citation Hit Rate** (verified against retrieved context): **1.00 (100%)**

## Quickstart
```bash
# 1. Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add your GROQ_API_KEY in .env

# 3. Run unit tests
python -m pytest -v

# 4. Run retrieval + end-to-end benchmark evaluation
python eval/evaluate.py --e2e --mode hybrid_rerank

# 5. Launch API + Investigative Dossier UI
uvicorn backend.main:app --reload --port 8000
```
Then open `http://localhost:8000`.

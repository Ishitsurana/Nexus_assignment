# Task 1 · Evidence-Based AI Research Assistant

A retrieval-augmented research assistant for the Panama Papers and ICIJ Offshore Leaks starter corpus. It retrieves supporting passages, generates a cited answer and can abstain when the supplied evidence is insufficient.

[Watch the video walkthrough](https://drive.google.com/file/d/1jFxVBY0fg_mHHdsyGlubT1MklV1gYJGu/view?usp=sharing) · [Repository overview](../README.md)

## What the application does

- Searches 25 documents using vector, hybrid or reranked hybrid retrieval.
- Presents inline document citations and lets readers inspect the underlying documents in the Investigative Dossier UI.
- Exposes retrieval scores and an evidence-strength estimate to help readers inspect the result.
- Prompts the model to preserve dates and distinguish reported allegations from findings.

## Pipeline

```text
Documents + metadata
        ↓
Clean and chunk passages
        ↓
FAISS vector search + BM25 keyword search
        ↓
Reciprocal rank fusion → cross-encoder reranking
        ↓
Groq answer generation → citation checks → dossier UI
```

| Component | Implementation |
| --- | --- |
| Ingestion | `backend/ingest.py` parses the corpus and retains document metadata and source URLs. Default chunks are 500 characters with 100-character overlap. |
| Retrieval | `backend/retriever.py` supports `vector`, `hybrid` and `hybrid_rerank`. |
| Embeddings | `all-MiniLM-L6-v2` with normalized vectors in FAISS `IndexFlatIP`. |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` scores query-passage pairs. |
| Generation | `backend/rag.py` sends retrieved context to Groq and checks whether cited IDs appeared in that context. |
| Interface | `backend/main.py` serves the FastAPI API and the UI in `frontend/`. |

Citation checks establish that a cited document was retrieved. Readers should still inspect whether the passage supports each claim.

## Quickstart

Run from the repository root using Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r task1/requirements.txt
test -f .env || cp .env.example .env
# Set GROQ_API_KEY in the root .env.
cd task1
uvicorn backend.main:app --port 8000
```

Open [http://localhost:8000](http://localhost:8000). The first run may download models and build the local index.

## Retrieval modes

| Mode | Behavior |
| --- | --- |
| `vector` | Ranks passages by embedding similarity. |
| `hybrid` | Combines vector and BM25 ranks using reciprocal rank fusion. |
| `hybrid_rerank` | Reranks the hybrid candidate pool with a cross-encoder. This is the default. |

## Evaluation

From `task1/` with the virtual environment active

```bash
python -m pytest -v
python eval/evaluate.py
python eval/evaluate.py --e2e --mode hybrid_rerank
```

The end-to-end command calls Groq and may take time. Use `--limit 5` to limit generation to five questions while retaining the retrieval evaluation.

### Recorded results

Retrieval results at `top_k=5` over 29 answerable questions from the 33-question benchmark

| Mode | Hit Rate@5 | Recall@5 | MRR |
| --- | ---: | ---: | ---: |
| Vector | 0.9310 | 0.7356 | 0.7989 |
| Hybrid | 0.9655 | 0.8161 | 0.8448 |
| Hybrid + reranking | **1.0000** | **0.8966** | **0.9167** |

The saved [end-to-end report](./eval/e2e_report_hybrid_rerank.json) records 100% abstention accuracy on the four unanswerable questions, 0% false abstention on answerable questions and 100% expected citation hit rate. These results describe this benchmark run. Model outputs can vary.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | Inspect application status |
| GET | `/api/documents` | List corpus documents |
| GET | `/api/documents/{doc_id}` | Read document metadata and text |
| GET | `/api/samples` | Browse benchmark questions |
| POST | `/api/query` | Run retrieval and answer generation |

FastAPI documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

## Configuration and data

The corpus and benchmark live in `data/NexusAI_Task1_Dataset/`. See its [README](./data/NexusAI_Task1_Dataset/README.md) and [source notes](./data/NexusAI_Task1_Dataset/sources.md). The default Groq model is `openai/gpt-oss-120b`, configurable with `GROQ_MODEL`. Other settings include `EMBEDDING_MODEL`, `RERANKER_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP` and `DEFAULT_TOP_K`. If the corpus changes, rebuild the local index before evaluating.

An offshore-record connection alone does not establish wrongdoing. Use the cited documents and their dates when interpreting an answer.

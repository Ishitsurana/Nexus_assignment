# NexusAI Assignments

Two evidence-focused AI applications built for the NexusAI learning phase. Task 1 explores retrieval quality and grounded answers over the Panama Papers starter corpus. Task 2 explores how a LangGraph agent gathers evidence across multiple news articles.

| Project | What to explore | Documentation |
| --- | --- | --- |
| **Task 1 · Evidence-Based AI Research Assistant** | Compare vector, hybrid and reranked retrieval, inspect citations and review benchmark results. | [Task 1 README](./task1/README.md) · [Video walkthrough](https://drive.google.com/file/d/1jFxVBY0fg_mHHdsyGlubT1MklV1gYJGu/view?usp=sharing) |
| **Task 2 · AI Investigation Agent** | Follow tool calls across documents, inspect source articles and observe how the agent handles missing evidence. | [Task 2 README](./task2/README.md) · [Demo video](https://drive.google.com/file/d/17_g_sqyeVNYYWxvcZK6BgEoJGCmE85St/view?usp=sharing) · [Demo recording script](./task2/DEMO_SCRIPT.md) |

## At a glance

| | Task 1 | Task 2 |
| --- | --- | --- |
| Dataset | 25 Panama Papers and ICIJ Offshore Leaks starter documents | 131 MultiHop-RAG articles and 32 queries |
| Retrieval | FAISS, BM25, reciprocal rank fusion and cross-encoder reranking | FAISS semantic search with source-aware score boosting |
| Generation | Groq with retrieved context and citation checks | Groq with a LangGraph agent/tool loop |
| Interface | FastAPI Investigative Dossier | FastAPI investigation dashboard and CLI |
| Local UI | [http://localhost:8000](http://localhost:8000) | [http://localhost:8001](http://localhost:8001) |

## Getting started

Use Python 3.10 or newer in a virtual environment. A Groq API key is required for generated answers and agent runs. The first run may download embedding or reranking models and build local indexes.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
test -f .env || cp .env.example .env
# Edit .env and set GROQ_API_KEY to your key.
```

Install the dependencies for the project you want to run.

```bash
pip install -r task1/requirements.txt
cd task1
uvicorn backend.main:app --port 8000
```

For Task 2, return to the repository root in your terminal and run

```bash
pip install -r task2/requirements.txt
uvicorn task2.app:app --port 8001
```

Open the corresponding local UI. Each task README includes evaluation commands and implementation details.

## Repository layout

```text
.
├── task1/
│   ├── backend/       # Ingestion, retrieval, generation and API
│   ├── data/          # Starter corpus and benchmark questions
│   ├── eval/          # Evaluation script and saved report
│   ├── frontend/      # Investigative Dossier UI
│   └── tests/         # Pipeline tests
├── task2/
│   ├── data/          # MultiHop-RAG subset and queries
│   ├── frontend/      # Investigation dashboard
│   ├── agent.py       # LangGraph investigation loop
│   ├── tools.py       # Semantic search and document reading
│   ├── eval.py        # Sample evaluation runner
│   └── DEMO_SCRIPT.md
└── .env.example       # Environment variable template
```

## Configuration

The root `.env` supplies `GROQ_API_KEY`. Task 1 reads `GROQ_MODEL` and Task 2 reads `TASK2_GROQ_MODEL`. Both support `EMBEDDING_MODEL`. See the task READMEs for defaults and evaluation details. Local indexes and environment files are excluded from Git.

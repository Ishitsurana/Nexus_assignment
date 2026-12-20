# Task 2 · Multi-Hop AI Investigation Agent

A LangGraph agent that investigates questions across news articles. It searches the MultiHop-RAG subset, reads promising documents and combines the retrieved evidence into a cited response. The dashboard exposes the tool trace and source articles for inspection.

[Watch the demo video](https://drive.google.com/file/d/17_g_sqyeVNYYWxvcZK6BgEoJGCmE85St/view?usp=sharing) · [Repository overview](../README.md) · [Demo recording script](./DEMO_SCRIPT.md) · [Saved sample outputs](./sample_outputs.json)

## Capabilities

- **Multi-hop retrieval** follows entities and clues through successive searches.
- **Document reading** gives the agent additional article context when a search passage is too brief.
- **Cited answers** use document IDs that can be opened in the dashboard.
- **Evidence abstention** is prompted when relevant articles cannot be found. A graph recursion limit bounds the run.
- **Trace inspection** shows tool names, arguments, discovered document IDs and output previews.

## Architecture

```text
Question
   ↓
LangGraph agent ── tool call ──→ Search / read document
   ↑                                  │
   └──────────── tool result ─────────┘
   ↓
Cited answer or abstention
   ↓
CLI / FastAPI dashboard
```

| Component | Implementation |
| --- | --- |
| Agent | `agent.py` builds a LangGraph `StateGraph` with agent and tool nodes. Groq provides the language model. |
| Search | `tools.py` indexes normalized Sentence Transformers embeddings in FAISS. Search includes a source-name score boost when the query mentions the source. |
| Document reader | `read_document` returns article metadata and a text excerpt of up to 1,600 characters. The API provides the stored document for inspection. |
| Indexing | Default chunks are 600 characters with 100-character overlap. The index is built on first use and stored under `data/index/`. |
| Interface | `app.py` serves FastAPI and the dashboard in `frontend/`. `cli.py` supports one-off and interactive questions. |
| Evaluation | `eval.py` runs one query per category and saves answers, traces, citations and latency. |

## Dataset

The included subset contains **131 articles and 32 queries**, covering inference, comparison, temporal and null questions. The corpus and queries are in [data/](./data/). The optional `setup_data.py` script fetches source data from the [MultiHop-RAG dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG) and constructs a subset.

## Quickstart

Run from the repository root using Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r task2/requirements.txt
test -f .env || cp .env.example .env
# Set GROQ_API_KEY in the root .env.
uvicorn task2.app:app --port 8001
```

Open [http://localhost:8001](http://localhost:8001). First startup may take longer while the embedding model downloads and the index is built. Generated answers require access to Groq.

## CLI and evaluation

From the repository root with the virtual environment active

```bash
# Interactive mode
python -m task2.cli

# One question
python -m task2.cli "Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"

# Run one sample per category and save results
python task2/eval.py
```

The evaluation writes `task2/sample_outputs.json`, replacing the previous local sample file. It makes live model calls and can take several minutes.

## Recorded examples

The following examples are from the saved sample outputs. Tool choices, latency and answers may vary across runs.

| Query | Category | Recorded behavior |
| --- | --- | --- |
| MQ01 | Inference | Four tool calls; identifies Sam Bankman-Fried with `[doc_005]` and `[doc_020]`. |
| MQ04 | Comparison | Five tool calls; compares reporting in `[doc_045]` and `[doc_007]`. |
| MQ11 | Null | Six tool calls; abstains when the requested evidence cannot be established. |
| MQ13 | Temporal | Six tool calls; the recorded run abstained. |

Inspect the [full traces](./sample_outputs.json) for the queries, tool arguments, document IDs and answers. The sample file demonstrates behavior on these queries and does not establish accuracy across the entire dataset.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/health` | View model and corpus information. |
| GET | `/api/samples` | Retrieve sample questions by category. |
| GET | `/api/documents` | List article metadata. |
| GET | `/api/documents/{doc_id}` | Read a stored article. |
| POST | `/api/investigate` | Run an investigation with a JSON body containing `query`. |

Interactive API docs are available at [http://localhost:8001/docs](http://localhost:8001/docs).

## Configuration and limitations

The root `.env` supplies `GROQ_API_KEY`. The default model is `openai/gpt-oss-20b`, configurable with `TASK2_GROQ_MODEL`. Set `EMBEDDING_MODEL` to change the embedding model.

The agent is prompted to cite retrieved documents and abstain when evidence is missing. Citations and answers should be checked against the source articles. If the corpus or embedding model changes, remove the generated `task2/data/index/` directory before restarting so it can be rebuilt.

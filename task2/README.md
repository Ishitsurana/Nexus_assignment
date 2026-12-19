# NexusAI Task 2 — AI Investigation Agent

A single multi-step AI investigation agent built from scratch using **LangGraph**, **FAISS**, **Sentence Transformers**, and **Groq** (`openai/gpt-oss-120b`) on the **MultiHop-RAG** dataset.

## How the Agent Works

Unlike Task 1's single-shot RAG pipeline, this agent uses a **LangGraph `StateGraph`** (`Agent <-> Tools` ReAct loop) to investigate multi-hop questions across multiple documents:

1. **Corpus & Indexing (`task2/setup_data.py`, `task2/tools.py`)**:
   - Uses a balanced 131-article, 32-query subset of **MultiHop-RAG** (`inference_query`, `comparison_query`, `temporal_query`, and `null_query`).
   - Chunks articles (`chunk_size=600`, `chunk_overlap=100`) and indexes normalized `all-MiniLM-L6-v2` embeddings in a **FAISS** `IndexFlatIP` vector store.
2. **Retrieval Tools (`task2/tools.py`)**:
   - `search_documents(query, top_k)`: Semantic search returning ranked passages with `doc_id`, `title`, `source`, `published_at`, and cosine score.
   - `read_document(doc_id)`: Fetches the full article body & metadata when a snippet needs deeper context.
3. **LangGraph Investigation Loop (`task2/agent.py`)**:
   - **Agent Node**: Inspects the question and conversation state, decomposes multi-hop sub-questions, and emits tool calls (`search_documents` / `read_document`).
   - **Tool Node**: Executes the requested Python tool and returns observations back to the Agent Node.
   - **Grounding & Abstention**: Synthesizes a final answer with inline `[doc_XXX]` citations—or explicitly abstains when evidence is insufficient (with a recursion-limit safeguard).
4. **CLI & Deep Teal Investigation UI (`task2/cli.py`, `task2/app.py`, `task2/frontend/`)**:
   - Visualizes the **LangGraph Investigation Circuit**, step-by-step hop execution log, clickable `[doc_XXX]` citations, and a slide-over article reader.

## Setup & Quickstart

```bash
# 1. Activate the shared virtual environment & install Task 2 dependencies
source .venv/bin/activate
pip install -r task2/requirements.txt

# 2. Ensure GROQ_API_KEY is set in root .env (see .env.example)

# 3. (Optional) Re-fetch dataset subset
python task2/setup_data.py

# 4. Run interactive CLI
python -m task2.cli "Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and conspiracy charges, as reported by both The Verge and TechCrunch?"

# 5. Run sample multi-hop evaluation
python task2/eval.py

# 6. Launch Investigation UI (FastAPI + Deep Teal Frontend)
uvicorn task2.app:app --reload --port 8001
```
Then open `http://localhost:8001`.

## Sample Queries & Observed Outputs

Recorded in [`task2/sample_outputs.json`](./sample_outputs.json) via `python task2/eval.py`:

### 1. Inference Query (`MQ01` — 4 Hops)
- **Query**: *Who is the individual associated with the cryptocurrency industry facing a criminal trial on fraud and conspiracy charges, as reported by both The Verge and TechCrunch, and is accused by prosecutors of committing fraud for personal gain?*
- **Agent Trace**:
  - `Hop 1`: `search_documents("The Verge crypto criminal trial fraud conspiracy personal gain prosecutors accused")` → `['doc_005', 'doc_050']`
  - `Hop 2`: `search_documents("TechCrunch crypto criminal trial fraud conspiracy personal gain prosecutors")` → `['doc_005', 'doc_020', 'doc_093', 'doc_061', 'doc_119']`
  - `Hop 3`: `read_document("doc_005")`
  - `Hop 4`: `read_document("doc_020")`
- **Result**: Grounded answer identifying **Sam Bankman-Fried** (founder of FTX), citing `[doc_005]` and `[doc_020]`.

### 2. Comparison Query (`MQ04` — 5 Hops)
- **Query**: *Do the TechCrunch article on software companies and the Hacker News article on The Epoch Times both report an increase in revenue related to payment and subscription models, respectively?*
- **Agent Trace**:
  - Searched TechCrunch software companies + Rainforest (`doc_045`), read full `doc_045`, then searched Hacker News / The Epoch Times (`doc_007`, `doc_049`).
- **Result**: Grounded comparison noting that the TechCrunch article on Rainforest (`[doc_045]`) does not report a concrete revenue-increase figure, contrasting it with the Epoch Times subscription reporting.

### 3. Unanswerable / Null Query (`MQ11` — Abstained)
- **Query**: *Considering the information from a BBC article detailing Sridevi's achievements in the Indian film industry and a Times of India report on her posthumous honors, which single character...*
- **Result**: `abstained=True` — Agent searched across the corpus, confirmed the required BBC/Times of India articles are absent, and refused to hallucinate.

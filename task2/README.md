# NexusAI Task 2 — AI Investigation Agent

A single multi-step AI investigation agent built from scratch using **LangGraph**, **FAISS**, and **Groq** on the **MultiHop-RAG** dataset.

## Planned Structure
- `task2/setup_data.py` — Fetches and prepares the MultiHop-RAG corpus & benchmark queries.
- `task2/tools.py` — Builds the FAISS vector store and exposes `search_documents` and `read_document` tools.
- `task2/agent.py` — LangGraph ReAct investigation loop (`Agent <-> Tools`) with step tracking and abstention.
- `task2/cli.py` & `task2/app.py` — Interactive CLI and FastAPI + Investigation Trace UI.
- `task2/eval.py` — Multi-hop & unanswerable query evaluation.

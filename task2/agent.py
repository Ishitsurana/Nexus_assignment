"""LangGraph single-agent multi-hop investigation loop."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from task2.config import settings
from task2.tools import INVESTIGATION_TOOLS, get_store

SYSTEM_PROMPT = """You are an AI Investigation Agent answering multi-hop questions using a collection of news documents.

HOW TO INVESTIGATE:
1. Analyze the user's question and break it into sub-questions or key entities.
2. Call `search_documents` to find initial clues.
3. If the first search reveals a bridging entity, person, company, date, or event, perform FOLLOW-UP `search_documents` calls (or `read_document` on a promising `doc_XXX`) to gather all missing pieces across documents. Never repeat the same or nearly identical search query twice.
4. Combine facts ONLY from the retrieved documents. Never rely on outside knowledge or guess.
5. Cite every factual claim inline using exact bracketed IDs like [doc_001] or [doc_042].
6. ABSTENTION: Perform at most 3–4 searches. If after 2–3 targeted searches you do not find relevant articles, STOP searching immediately and begin your final response with `INSUFFICIENT_EVIDENCE:` followed by a clear explanation of what could not be verified."""


@dataclass
class InvestigationStep:
    step: int
    tool: str
    args: Dict
    docs_found: List[str]
    output_preview: str


@dataclass
class CitationInfo:
    doc_id: str
    title: str
    source: str
    published_at: str
    url: str


@dataclass
class InvestigationResult:
    query: str
    answer: str
    abstained: bool
    total_hops: int
    latency_ms: int
    steps: List[InvestigationStep] = field(default_factory=list)
    citations: List[CitationInfo] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


def build_investigation_graph():
    """Build a LangGraph ReAct state machine: Agent <-> Tools."""
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is missing in environment.")

    llm = ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0.1,
        max_tokens=700,
        max_retries=3,
        reasoning_effort="low",
    ).bind_tools(INVESTIGATION_TOOLS)

    def agent_node(state: MessagesState):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(INVESTIGATION_TOOLS)

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


@lru_cache(maxsize=1)
def get_agent_graph():
    # Warm the FAISS index on startup
    get_store()
    return build_investigation_graph()


def investigate(query: str) -> InvestigationResult:
    """Run a multi-step investigation for the given user query and return the full trace."""
    t0 = time.time()
    graph = get_agent_graph()
    store = get_store()

    messages = []
    hit_limit = False
    try:
        for state in graph.stream(
            {"messages": [HumanMessage(content=query)]},
            config={"recursion_limit": settings.max_agent_steps},
            stream_mode="values",
        ):
            messages = state["messages"]
    except GraphRecursionError:
        hit_limit = True

    # Extract ordered tool call steps by pairing AIMessage tool_calls with ToolMessages
    tool_outputs: Dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tool_outputs[msg.tool_call_id] = str(msg.content)

    steps: List[InvestigationStep] = []
    step_num = 0
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                step_num += 1
                raw_out = tool_outputs.get(tc["id"], "")
                docs_found = list(dict.fromkeys(re.findall(r"\[(doc_\d+)\]", raw_out)))
                preview = raw_out[:320].replace("\n", " ").strip()
                if len(raw_out) > 320:
                    preview += "..."
                steps.append(
                    InvestigationStep(
                        step=step_num,
                        tool=tc["name"],
                        args=tc.get("args", {}),
                        docs_found=docs_found,
                        output_preview=preview,
                    )
                )

    raw_answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            raw_answer = str(msg.content).strip()
            break

    # Normalize unicode brackets or chunk suffixes like 【doc_001_c00】 -> [doc_001]
    clean_answer = re.sub(r"[【\[]\s*(doc_\d+)(?:_c\d+)?\s*[】\]]", r"[\1]", raw_answer)
    abstained = hit_limit or clean_answer.startswith("INSUFFICIENT_EVIDENCE:")
    if hit_limit and not clean_answer:
        clean_answer = (
            "Could not find sufficient supporting evidence in the document corpus after multiple "
            "targeted searches. Please verify whether the required articles are present."
        )
    elif clean_answer.startswith("INSUFFICIENT_EVIDENCE:"):
        clean_answer = clean_answer.replace("INSUFFICIENT_EVIDENCE:", "", 1).strip()

    cited_ids = list(dict.fromkeys(re.findall(r"\[(doc_\d+)\]", clean_answer)))
    citations: List[CitationInfo] = []
    for did in cited_ids:
        doc = store.get_document(did)
        if doc:
            citations.append(
                CitationInfo(
                    doc_id=did,
                    title=doc["title"],
                    source=doc["source"],
                    published_at=doc["published_at"],
                    url=doc["url"],
                )
            )

    latency_ms = int((time.time() - t0) * 1000)
    return InvestigationResult(
        query=query,
        answer=clean_answer,
        abstained=abstained,
        total_hops=len(steps),
        latency_ms=latency_ms,
        steps=steps,
        citations=citations,
    )

import os
import sqlite3
import threading
from pathlib import Path

import certifi
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt

from state import ResearchState

from freshness import (
    create_freshness_search_node,
    create_freshness_selection_node,
)

from query_expansion import create_query_expansion_tool

from supervisor import (
    create_supervisor_node,
    route_from_supervisor,
    create_document_retrieval_node,
    create_combined_answer_node,
)

from retriever import create_retriever_node
from writer import create_writer_node
from critic import create_critic_node


os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

Path("data").mkdir(exist_ok=True)

load_dotenv()


DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

ALLOWED_MODELS = [
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "particle-ai/particle-1:free",
    "baidu/ernie-5.5-flash-preview:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "recursive/flint-v1.0:free",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-31b-it:free",
]

MODEL_FALLBACKS = [m for m in ALLOWED_MODELS if m != DEFAULT_MODEL]


def normalize_model_name(model_name=None):
    if not model_name:
        return DEFAULT_MODEL
    model_name = model_name.strip()
    if model_name not in ALLOWED_MODELS:
        return DEFAULT_MODEL
    return model_name


_PAUSE_EVENTS = {}
_PAUSE_LOCK = threading.Lock()


def _get_pause_event(thread_id):
    with _PAUSE_LOCK:
        if thread_id not in _PAUSE_EVENTS:
            _PAUSE_EVENTS[thread_id] = threading.Event()
        return _PAUSE_EVENTS[thread_id]


def request_pause(thread_id):
    if not thread_id:
        return False
    _get_pause_event(thread_id).set()
    return True


def clear_pause(thread_id):
    if not thread_id:
        return
    with _PAUSE_LOCK:
        event = _PAUSE_EVENTS.get(thread_id)
        if event:
            event.clear()


def is_pause_requested(thread_id):
    if not thread_id:
        return False
    return _get_pause_event(thread_id).is_set()


def pause_aware_node(node_name, node):
    def wrapped_node(state, config=None):
        config = config or {}
        thread_id = (
            config.get("configurable", {}).get("thread_id")
            or state.get("thread_id")
        )
        pause_requested = is_pause_requested(thread_id) if thread_id else False
        print(
            f"\n[NODE START] {node_name}\n"
            f"[THREAD ID] {thread_id}\n"
            f"[PAUSE REQUESTED] {pause_requested}"
        )
        if pause_requested:
            print(f"[INTERRUPTING] {node_name}")
            interrupt({"type": "pause", "thread_id": thread_id, "node": node_name})
            print(f"[RESUMED] {node_name}")
        result = node(state)
        print(f"[NODE COMPLETE] {node_name}")
        return result

    return wrapped_node


def build_agent(model_name):
    selected_model = normalize_model_name(model_name)

    llm = ChatOpenAI(
        model=selected_model,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.3,
        extra_body={
            "models": [f for f in MODEL_FALLBACKS if f != selected_model][:3]
        },
        default_headers={
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "AI Research Assistant",
        },
    )

    supervisor_node = create_supervisor_node(llm)
    document_retrieval_node = create_document_retrieval_node(llm)
    combined_answer_node = create_combined_answer_node(llm)
    query_expansion = create_query_expansion_tool(llm)
    freshness_search_node = create_freshness_search_node(
        query_expansion=query_expansion
    )
    freshness_selection_node = create_freshness_selection_node(
        llm=llm, query_expansion=query_expansion,
    )
    writer_node = create_writer_node(llm)
    critic_node = create_critic_node(llm)
    retriever_node_fn = create_retriever_node(llm, query_expansion)

    supervisor_node = pause_aware_node("supervisor", supervisor_node)
    document_retrieval_node = pause_aware_node(
        "document_retrieval", document_retrieval_node
    )
    combined_answer_node = pause_aware_node(
        "combined_answer", combined_answer_node
    )
    freshness_search_node = pause_aware_node(
        "freshness_agent", freshness_search_node
    )
    freshness_selection_node = pause_aware_node(
        "freshness_selection", freshness_selection_node
    )
    academic_retriever_node = pause_aware_node(
        "retriever_agent", retriever_node_fn
    )
    writer_node = pause_aware_node("writer_agent", writer_node)
    critic_node = pause_aware_node("critic_agent", critic_node)

    workflow = StateGraph(ResearchState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("document_retrieval", document_retrieval_node)
    workflow.add_node("combined_answer", combined_answer_node)
    workflow.add_node("freshness_agent", freshness_search_node)
    workflow.add_node("freshness_selection", freshness_selection_node)
    workflow.add_node("retriever_agent", academic_retriever_node)
    workflow.add_node("writer_agent", writer_node)
    workflow.add_node("critic_agent", critic_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "document_retrieval": "document_retrieval",
            "freshness_agent": "freshness_agent",
            "retriever_agent": "retriever_agent",
            "combined_answer": "combined_answer",
            END: END,
        },
    )

    def route_after_document_retrieval(state):
        next_agent = state.get("next_agent")
        if next_agent == "freshness_agent":
            return "freshness_agent"
        if next_agent == "combined_answer":
            return "combined_answer"
        return END

    workflow.add_conditional_edges(
        "document_retrieval",
        route_after_document_retrieval,
        {
            "freshness_agent": "freshness_agent",
            "combined_answer": "combined_answer",
            END: END,
        },
    )

    def route_after_freshness_search(state):
        if state.get("workflow_status") == "awaiting_paper_selection":
            return "freshness_selection"
        return END

    workflow.add_conditional_edges(
        "freshness_agent",
        route_after_freshness_search,
        {"freshness_selection": "freshness_selection", END: END},
    )

    def route_after_freshness_selection(state):
        status = state.get("workflow_status")
        next_agent = state.get("next_agent")
        if status == "search_more_requested":
            return "freshness_agent"
        if status == "freshness_complete":
            return "retriever_agent"
        if status == "follow_up_question":
            return "retriever_agent"
        if status == "new_query_handoff" or next_agent == "supervisor":
            return "supervisor"
        return END

    workflow.add_conditional_edges(
        "freshness_selection",
        route_after_freshness_selection,
        {
            "freshness_agent": "freshness_agent",
            "retriever_agent": "retriever_agent",
            "supervisor": "supervisor",
            END: END,
        },
    )

    def route_after_retriever(state):
        status = state.get("workflow_status")
        next_agent = state.get("next_agent")
        if status == "retrieval_complete" or next_agent == "combined_answer":
            return "combined_answer"
        if (
            status == "retrieval_insufficient"
            or next_agent == "freshness_selection"
        ):
            return "freshness_selection"
        if status == "retrieval_fallback":
            return "combined_answer"
        if status == "retrieval_failed":
            return "freshness_selection"
        return END

    workflow.add_conditional_edges(
        "retriever_agent",
        route_after_retriever,
        {
            "combined_answer": "combined_answer",
            "freshness_selection": "freshness_selection",
            END: END,
        },
    )

    def route_after_combined_answer(state):
        if state.get("next_agent") == "writer_agent":
            return "writer_agent"
        return END

    workflow.add_conditional_edges(
        "combined_answer",
        route_after_combined_answer,
        {"writer_agent": "writer_agent", END: END},
    )

    workflow.add_edge("writer_agent", "critic_agent")

    def route_after_critic(state):
        if state.get("next_agent") == "writer_agent":
            return "writer_agent"
        return END

    workflow.add_conditional_edges(
        "critic_agent",
        route_after_critic,
        {"writer_agent": "writer_agent", END: END},
    )

    conn = sqlite3.connect(
        "data/langraph_checkpoints.sqlite", check_same_thread=False
    )
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()

    return workflow.compile(checkpointer=checkpointer)


_AGENT_CACHE = {}


def get_agent(model_name=None):
    selected_model = normalize_model_name(model_name)
    if selected_model not in _AGENT_CACHE:
        _AGENT_CACHE[selected_model] = build_agent(selected_model)
    return _AGENT_CACHE[selected_model]
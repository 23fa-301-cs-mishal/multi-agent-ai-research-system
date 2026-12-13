from functools import partial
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

from Agent.state import ResearchState
from Agent.node import (
    PauseController, PauseRequested,
)

from Agent.freshness import (
    create_freshness_search_node,
    create_freshness_selection_node,
)

from Tools.query_expansion import (
    create_query_expansion_tool,
    set_current_thread_id,
)

from Agent.supervisor import (
    create_supervisor_node,
    route_from_supervisor,
    create_document_retrieval_node,
    create_combined_answer_node,
)

from Agent.retriever import create_retriever_node
from Agent.writer import create_writer_node
from Agent.critic import create_critic_node


# Use trusted certificates for HTTPS requests.
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

# Create checkpoint storage before opening the database.
Path("data").mkdir(exist_ok=True)

# Load local settings without replacing environment variables.
load_dotenv()


# Use a valid model when no choice is supplied.
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"

# Limit choices to models supported by the UI.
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

# Keep fallback models different from the default.
MODEL_FALLBACKS = [m for m in ALLOWED_MODELS if m != DEFAULT_MODEL]


class ResearchAgentRuntime:
    """Own model graph caching, node routing, and per-conversation pause state."""

    def __init__(self):
        self.__pause_events = {}
        self.__pause_lock = threading.Lock()
        self.__agent_cache = {}
        self.__node_step_cache = {}
        self.__node_step_cache_lock = threading.Lock()

    def manage_pause_state(self, thread_id, action="status"):
        """Request, clear, or inspect thread-level pause state."""
        if not thread_id:
            return None if action == "clear" else False

        with self.__pause_lock:
            event = self.__pause_events.get(thread_id)
            if action == "request":
                if event is None:
                    event = threading.Event()
                    self.__pause_events[thread_id] = event
                event.set()
                return True
            if action == "clear":
                if event is not None:
                    event.clear()
                return None
            if event is None:
                event = threading.Event()
                self.__pause_events[thread_id] = event
            return event.is_set()

    def execute_pause_aware_node(self, node_name, node, state, config=None):
        """Run one workflow node with pause checkpoints and step caching."""
        config = config or {}
        thread_id = (
            config.get("configurable", {}).get("thread_id")
            or state.get("thread_id")
        )
        if thread_id:
            set_current_thread_id(str(thread_id))
        cache_key = (str(thread_id or ""), str(node_name))
        with self.__node_step_cache_lock:
            step_cache = self.__node_step_cache.setdefault(cache_key, {})
        pause_requested = self.manage_pause_state(thread_id, "status")
        print(
            f"\n[NODE START] {node_name}\n"
            f"[THREAD ID] {thread_id}\n"
            f"[PAUSE REQUESTED] {pause_requested}"
        )
        try:
            result = PauseController.execute_node_with_pause(
                partial(self.manage_pause_state, thread_id, "status"), # type: ignore
                step_cache,
                partial(node, state),
            )
            print(f"[NODE COMPLETE] {node_name}")
            with self.__node_step_cache_lock:
                self.__node_step_cache.pop(cache_key, None)
            return result
        except PauseRequested:
            interrupt({
                "type": "pause",
                "thread_id": thread_id,
                "node": node_name,
            })
        except BaseException:
            with self.__node_step_cache_lock:
                self.__node_step_cache.pop(cache_key, None)
            raise

    def route_after_node(self, source_node, state):
        """Select the next graph node from the completed node's output state."""
        status = state.get("workflow_status")
        next_agent = state.get("next_agent")

        if source_node == "document_retrieval":
            if next_agent in {
                "freshness_agent",
                "retriever_agent",
                "combined_answer",
            }:
                return next_agent
            return END

        if source_node == "freshness_agent":
            if status == "awaiting_paper_selection":
                return "freshness_selection"
            return END

        if source_node == "freshness_selection":
            if status == "search_more_requested":
                return "freshness_agent"
            if status in {"freshness_complete", "follow_up_question"}:
                return "retriever_agent"
            if status == "general_follow_up" or next_agent == "combined_answer":
                return "combined_answer"
            if status == "new_query_handoff" or next_agent == "supervisor":
                return "supervisor"
            return END

        if source_node == "retriever_agent":
            if (
                status in {"retrieval_complete", "retrieval_fallback"}
                or next_agent == "combined_answer"
            ):
                return "combined_answer"
            if (
                status in {"retrieval_insufficient", "retrieval_failed"}
                or next_agent == "freshness_selection"
            ):
                return "freshness_selection"
            return END

        if source_node in {"combined_answer", "critic_agent"}:
            if next_agent == "writer_agent":
                return "writer_agent"
            return END

        return END

    def get_agent(self, model_name=None):
        """Normalize the model name and return a cached compiled workflow graph."""
        selected_model = (model_name or "").strip()
        if not selected_model or selected_model not in ALLOWED_MODELS:
            selected_model = DEFAULT_MODEL

        if selected_model in self.__agent_cache:
            return self.__agent_cache[selected_model]

        # Send requests through the provider that hosts the available models.
        # Create one model client for all agents in the graph.
        llm = ChatOpenAI(
            model=selected_model,
            api_key=os.getenv("OPENROUTER_API_KEY"), # type: ignore
            base_url="https://openrouter.ai/api/v1",
            temperature=0.3,
            max_completion_tokens=131072,
            extra_body={
                "models": [f for f in MODEL_FALLBACKS if f != selected_model][:3]
            },
            default_headers={
                "HTTP-Referer": "http://localhost:3000",
                "X-Title": "AI Research Assistant",
            },
        )

        # Share model settings across all agents in this workflow.
        query_expansion = create_query_expansion_tool(llm)
        nodes = {
            "supervisor": create_supervisor_node(llm),
            "document_retrieval": create_document_retrieval_node(llm),
            "combined_answer": create_combined_answer_node(llm),
            "freshness_agent": create_freshness_search_node(
                query_expansion=query_expansion
            ),
            "freshness_selection": create_freshness_selection_node(
                llm=llm, query_expansion=query_expansion,
            ),
            "retriever_agent": create_retriever_node(llm, query_expansion),
            "writer_agent": create_writer_node(llm),
            "critic_agent": create_critic_node(llm),
            "completion_gate": lambda _state: {},
        }

        # Share partial results between agents through one typed state.
        workflow = StateGraph(ResearchState)
        for node_name, node_fn in nodes.items():
            workflow.add_node(
                node_name,
                partial(self.execute_pause_aware_node, node_name, node_fn),
            )
        workflow.add_edge("completion_gate", END)

        # Classify each request before choosing its route.
        workflow.add_edge(START, "supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            route_from_supervisor,
            {
                "document_retrieval": "document_retrieval",
                "freshness_agent": "freshness_agent",
                "retriever_agent": "retriever_agent",
                "combined_answer": "combined_answer",
                END: "completion_gate",
            },
        )

        # Connect downstream specialist nodes to their allowed next steps.
        workflow.add_conditional_edges(
            "document_retrieval",
            partial(self.route_after_node, "document_retrieval"),
            {
                "freshness_agent": "freshness_agent",
                "retriever_agent": "retriever_agent",
                "combined_answer": "combined_answer",
                END: "completion_gate",
            },
        )
        workflow.add_conditional_edges(
            "freshness_agent",
            partial(self.route_after_node, "freshness_agent"),
            {
                "freshness_selection": "freshness_selection",
                END: "completion_gate",
            },
        )
        workflow.add_conditional_edges(
            "freshness_selection",
            partial(self.route_after_node, "freshness_selection"),
            {
                "freshness_agent": "freshness_agent",
                "retriever_agent": "retriever_agent",
                "combined_answer": "combined_answer",
                "supervisor": "supervisor",
                END: "completion_gate",
            },
        )
        workflow.add_conditional_edges(
            "retriever_agent",
            partial(self.route_after_node, "retriever_agent"),
            {
                "combined_answer": "combined_answer",
                "freshness_selection": "freshness_selection",
                END: "completion_gate",
            },
        )
        workflow.add_conditional_edges(
            "combined_answer",
            partial(self.route_after_node, "combined_answer"),
            {"writer_agent": "writer_agent", END: "completion_gate"},
        )
        workflow.add_edge("writer_agent", "critic_agent")
        workflow.add_conditional_edges(
            "critic_agent",
            partial(self.route_after_node, "critic_agent"),
            {"writer_agent": "writer_agent", END: "completion_gate"},
        )

        # Save progress so interrupted conversations can resume.
        conn = sqlite3.connect(
            "data/langraph_checkpoints.sqlite", check_same_thread=False
        )
        checkpointer = SqliteSaver(conn)
        checkpointer.setup()

        compiled_agent = workflow.compile(checkpointer=checkpointer)
        self.__agent_cache[selected_model] = compiled_agent
        return compiled_agent


_AGENT_RUNTIME = ResearchAgentRuntime()


def request_pause(thread_id):
    return _AGENT_RUNTIME.manage_pause_state(thread_id, "request")


def clear_pause(thread_id):
    return _AGENT_RUNTIME.manage_pause_state(thread_id, "clear")


def get_agent(model_name=None):
    return _AGENT_RUNTIME.get_agent(model_name)

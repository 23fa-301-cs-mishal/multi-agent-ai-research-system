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

from Agent.freshness import (
    create_freshness_search_node,
    create_freshness_selection_node,
)

from Tools.query_expansion import create_query_expansion_tool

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
    """Own model graph caching and per-conversation pause state."""

    def __init__(self):
        self._pause_events = {}
        self._pause_lock = threading.Lock()
        self._agent_cache = {}

    def normalize_model_name(self, model_name=None):
        if not model_name:
            return DEFAULT_MODEL
        model_name = model_name.strip()
        if model_name not in ALLOWED_MODELS:
            return DEFAULT_MODEL
        return model_name

    def _get_pause_event(self, thread_id):
        with self._pause_lock:
            if thread_id not in self._pause_events:
                self._pause_events[thread_id] = threading.Event()
            return self._pause_events[thread_id]

    def request_pause(self, thread_id):
        if not thread_id:
            return False
        self._get_pause_event(thread_id).set()
        return True

    def clear_pause(self, thread_id):
        if not thread_id:
            return
        with self._pause_lock:
            event = self._pause_events.get(thread_id)
            if event:
                event.clear()

    def is_pause_requested(self, thread_id):
        if not thread_id:
            return False
        return self._get_pause_event(thread_id).is_set()

    def pause_aware_node(self, node_name, node):
        def wrapped_node(state, config=None):
            config = config or {}
            thread_id = (
                config.get("configurable", {}).get("thread_id")
                or state.get("thread_id")
            )
            pause_requested = self.is_pause_requested(thread_id) if thread_id else False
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

    def build_agent(self, model_name=None):
        return _build_agent(self.normalize_model_name(model_name))

    def get_agent(self, model_name=None):
        selected_model = self.normalize_model_name(model_name)
        if selected_model not in self._agent_cache:
            self._agent_cache[selected_model] = self.build_agent(selected_model)
        return self._agent_cache[selected_model]


_AGENT_RUNTIME = ResearchAgentRuntime()
_PAUSE_EVENTS = _AGENT_RUNTIME._pause_events
_AGENT_CACHE = _AGENT_RUNTIME._agent_cache


def normalize_model_name(model_name=None):
    return _AGENT_RUNTIME.normalize_model_name(model_name)


def _get_pause_event(thread_id):
    return _AGENT_RUNTIME._get_pause_event(thread_id)


def request_pause(thread_id):
    return _AGENT_RUNTIME.request_pause(thread_id)


def clear_pause(thread_id):
    return _AGENT_RUNTIME.clear_pause(thread_id)


def is_pause_requested(thread_id):
    return _AGENT_RUNTIME.is_pause_requested(thread_id)


def pause_aware_node(node_name, node):
    return _AGENT_RUNTIME.pause_aware_node(node_name, node)


def _build_agent(model_name):
    # Use one selected model throughout the compiled workflow.
    selected_model = normalize_model_name(model_name)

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
    # Create the supervisor that chooses each request's path.
    supervisor_node = create_supervisor_node(llm)
    # Create document search for questions about uploaded files.
    document_retrieval_node = create_document_retrieval_node(llm)
    # Create answer generation for direct questions and evidence handoff.
    combined_answer_node = create_combined_answer_node(llm)
    # Create query expansion for broader literature searches.
    query_expansion = create_query_expansion_tool(llm)
    # Create paper discovery and user-facing candidate selection.
    freshness_search_node = create_freshness_search_node(
        query_expansion=query_expansion
    )
    # Create the node that processes the user's paper choices.
    freshness_selection_node = create_freshness_selection_node(
        llm=llm, query_expansion=query_expansion,
    )
    # Create report generation and review nodes.
    writer_node = create_writer_node(llm)
    # Create the critic that checks the writer's report.
    critic_node = create_critic_node(llm)
    # Create retrieval over the selected papers.
    retriever_node_fn = create_retriever_node(llm, query_expansion)

    # Allow every agent to respond to pause requests.
    # Wrap the supervisor so a pause can be handled before classification.
    supervisor_node = pause_aware_node("supervisor", supervisor_node)
    # Wrap document search so long workflows can pause between steps.
    document_retrieval_node = pause_aware_node(
        "document_retrieval", document_retrieval_node
    )
    # Wrap answer generation for the same pause behavior.
    combined_answer_node = pause_aware_node(
        "combined_answer", combined_answer_node
    )
    # Wrap discovery and selection before they call external tools.
    freshness_search_node = pause_aware_node(
        "freshness_agent", freshness_search_node
    )
    # Wrap paper selection so it can honor pause requests.
    freshness_selection_node = pause_aware_node(
        "freshness_selection", freshness_selection_node
    )
    # Wrap retrieval and report agents so each can honor a pause request.
    academic_retriever_node = pause_aware_node(
        "retriever_agent", retriever_node_fn
    )
    # Wrap report writing so it can honor pause requests.
    writer_node = pause_aware_node("writer_agent", writer_node)
    # Wrap report review so it can honor pause requests.
    critic_node = pause_aware_node("critic_agent", critic_node)

    # Share partial results between agents through one typed state.
    # Create the graph with the state shared by all nodes.
    workflow = StateGraph(ResearchState)

    # Register each node under the route name used by the graph.
    workflow.add_node("supervisor", supervisor_node)
    # Register document search for document-related tasks.
    workflow.add_node("document_retrieval", document_retrieval_node)
    # Register answer generation for direct responses.
    workflow.add_node("combined_answer", combined_answer_node)
    # Register paper discovery.
    workflow.add_node("freshness_agent", freshness_search_node)
    # Register paper selection.
    workflow.add_node("freshness_selection", freshness_selection_node)
    # Register retrieval over selected papers.
    workflow.add_node("retriever_agent", academic_retriever_node)
    # Register report writing.
    workflow.add_node("writer_agent", writer_node)
    # Register report review.
    workflow.add_node("critic_agent", critic_node)

    # Classify each request before choosing its route.
    # Begin every run at the supervisor.
    workflow.add_edge(START, "supervisor")

    # Let the supervisor's decision select the first specialist.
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

    # Continue only when document retrieval requests another step.
    def route_after_document_retrieval(state):
        # Read the next step chosen by document retrieval.
        next_agent = state.get("next_agent")
        # Continue with paper discovery for combined document-and-research requests.
        if next_agent == "freshness_agent":
            # Continue to paper discovery for a combined task.
            return "freshness_agent"
        # Continue with answer generation when document search is complete.
        if next_agent == "combined_answer":
            # Continue to answer generation after document search.
            return "combined_answer"
        # Stop when no supported route was requested.
        return END

    # Connect document retrieval to its allowed next steps.
    workflow.add_conditional_edges(
        "document_retrieval",
        route_after_document_retrieval,
        {
            "freshness_agent": "freshness_agent",
            "combined_answer": "combined_answer",
            END: END,
        },
    )

    # Request a selection only when papers are ready for the user.
    def route_after_freshness_search(state):
        # Check whether discovery returned papers that need user selection.
        if state.get("workflow_status") == "awaiting_paper_selection":
            # Request selection from the discovered papers.
            return "freshness_selection"
        # Stop on search errors or empty results.
        return END

    # Do not ask for selection when search did not return candidates.
    workflow.add_conditional_edges(
        "freshness_agent",
        route_after_freshness_search,
        {"freshness_selection": "freshness_selection", END: END},
    )

    # Send each selection result to the correct next stage.
    def route_after_freshness_selection(state):
        # Read the selection outcome and any explicit handoff request.
        status = state.get("workflow_status")
        # Read 'next_agent' from workflow state.
        next_agent = state.get("next_agent")
        # Search again when the user asks for additional papers.
        if status == "search_more_requested":
            # Search for additional papers.
            return "freshness_agent"
        # Retrieve evidence after selected papers are ready.
        if status == "freshness_complete":
            # Retrieve evidence from the selected papers.
            return "retriever_agent"
        # Retrieve evidence for follow-up questions about selected papers.
        if status == "follow_up_question":
            # Retrieve evidence for the follow-up question.
            return "retriever_agent"
        # Answer a general question that interrupted paper selection, such as
        # asking for a saved personal fact instead of choosing a paper.
        if status == "general_follow_up" or next_agent == "combined_answer":
            return "combined_answer"
        # Reclassify when the user changes the topic.
        if status == "new_query_handoff" or next_agent == "supervisor":
            # Reclassify the new topic.
            return "supervisor"
        # Stop for outcomes that need no further processing.
        return END

    # Connect selection outcomes to discovery, retrieval, or reclassification.
    workflow.add_conditional_edges(
        "freshness_selection",
        route_after_freshness_selection,
        {
            "freshness_agent": "freshness_agent",
            "retriever_agent": "retriever_agent",
            "combined_answer": "combined_answer",
            "supervisor": "supervisor",
            END: END,
        },
    )

    # Use a general answer when selected papers provide too little evidence.
    def route_after_retriever(state):
        # Read retrieval's status to choose an evidence or fallback path.
        status = state.get("workflow_status")
        # Read 'next_agent' from workflow state.
        next_agent = state.get("next_agent")
        # Send usable retrieval results to answer construction.
        if status == "retrieval_complete" or next_agent == "combined_answer":
            # Continue to answer construction after successful retrieval.
            return "combined_answer"
        # Let the user add papers when evidence is insufficient or unavailable.
        if (
            status == "retrieval_insufficient"
            or next_agent == "freshness_selection"
        ):
            # Ask for more sources when evidence is insufficient.
            return "freshness_selection"
        # Use the general answer path when retrieval explicitly falls back.
        if status == "retrieval_fallback":
            # Use the general answer path when retrieval falls back.
            return "combined_answer"
        # Retry selection after a retrieval failure.
        if status == "retrieval_failed":
            # Ask the user to select other papers after retrieval fails.
            return "freshness_selection"
        # Stop for any unrecognized outcome.
        return END

    # Connect retrieval results to answering or paper selection.
    workflow.add_conditional_edges(
        "retriever_agent",
        route_after_retriever,
        {
            "combined_answer": "combined_answer",
            "freshness_selection": "freshness_selection",
            END: END,
        },
    )

    # Send reports to the writer; finish ordinary answers here.
    def route_after_combined_answer(state):
        # Reports continue to drafting; completed answers end the graph.
        if state.get("next_agent") == "writer_agent":
            # Draft the report when requested.
            return "writer_agent"
        # End when answer generation is complete.
        return END

    # Add report drafting only when the combined node requests it.
    workflow.add_conditional_edges(
        "combined_answer",
        route_after_combined_answer,
        {"writer_agent": "writer_agent", END: END},
    )

    # Review every drafted report before returning it to the user.
    workflow.add_edge("writer_agent", "critic_agent")

    # Return to the writer only when the critic requests a revision.
    def route_after_critic(state):
        # Repeat drafting only when critic feedback requires revision.
        if state.get("next_agent") == "writer_agent":
            # Revise the report when the critic requests it.
            return "writer_agent"
        # End after review when no revision is needed.
        return END

    # End after approval or a failed/exhausted review.
    workflow.add_conditional_edges(
        "critic_agent",
        route_after_critic,
        {"writer_agent": "writer_agent", END: END},
    )

    # Save progress so interrupted conversations can resume.
    # Allow checkpoint access across worker threads.
    conn = sqlite3.connect(
        "data/langraph_checkpoints.sqlite", check_same_thread=False
    )
    # Attach SQLite checkpoint storage to the graph.
    checkpointer = SqliteSaver(conn)
    # Create checkpoint tables before the graph starts running.
    checkpointer.setup()

    # Compile the routed workflow with persistent state.
    return workflow.compile(checkpointer=checkpointer)


def build_agent(model_name=None):
    return _AGENT_RUNTIME.build_agent(model_name)


def get_agent(model_name=None):
    return _AGENT_RUNTIME.get_agent(model_name)

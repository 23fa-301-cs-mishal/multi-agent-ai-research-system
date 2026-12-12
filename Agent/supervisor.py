
from Agent.node import AgentNode
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.graph import END

from Agent.state import ResearchState
from Tools.agent_tools import search_uploaded_documents


def extract_response_text(response):
    # Handle different response formats consistently.
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def get_user_message(state):
    # Find the latest user message in the current state or chat history.
    user_message = state.get("user_message", "")
    if user_message:
        return str(user_message).strip()
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return extract_response_text(message.content).strip()
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", "")).strip()
    return ""


def get_conversation_history(state, current_user_message, max_messages=12):
    # Keep enough history for follow-ups without sending the entire conversation.
    messages = (
        state.get("conversation_history")
        or state.get("messages", [])
        or []
    )
    conversation = []
    for message in messages:
        role = None
        content = None
        if isinstance(message, HumanMessage):
            role = "User"
            content = extract_response_text(message.content)
        elif isinstance(message, AIMessage):
            role = "Assistant"
            content = extract_response_text(message.content)
        elif isinstance(message, dict):
            mr = str(message.get("role", "")).lower()
            if mr in {"user", "human"}:
                role = "User"
            elif mr in {"assistant", "ai"}:
                role = "Assistant"
            content = extract_response_text(message.get("content", ""))
        else:
            mt = getattr(message, "type", "")
            if mt == "human":
                role = "User"
            elif mt == "ai":
                role = "Assistant"
            if role:
                content = extract_response_text(getattr(message, "content", ""))
        if not role or not content:
            continue
        content = content.strip()
        if not content:
            continue
        conversation.append({"role": role, "content": content})

    if (
        conversation
        and conversation[-1]["role"] == "User"
        and conversation[-1]["content"] == current_user_message
    ):
        conversation.pop()

    conversation = conversation[-max_messages:]
    if not conversation:
        return "No previous conversation is available."

    formatted = []
    for m in conversation:
        content = m["content"]
        if len(content) > 2500:
            content = content[:2500] + "... [truncated]"
        formatted.append(f'{m["role"]}: {content}')
    return "\n\n".join(formatted)


def parse_decision(response_text):
    # Accept fenced JSON but reject invalid decisions.
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            return json.loads(cleaned[start:end + 1])
        raise ValueError("Supervisor returned invalid JSON.")


def normalize_requested_paper_count(value):
    # Limit paper counts to prevent oversized searches.
    try:
        if isinstance(value, bool):
            return 10
        if isinstance(value, str):
            value = value.strip()
            if not value.isdigit():
                return 10
        count = int(value)
        if count < 1:
            return 10
        return min(count, 50)
    except (TypeError, ValueError):
        return 10


def format_candidate_papers(papers):
    if not isinstance(papers, list) or not papers:
        return "No papers from an earlier search are available."

    formatted = []
    for index, paper in enumerate(papers, start=1):
        if not isinstance(paper, dict):
            continue
        metadata = paper.get("metadata")
        if not isinstance(metadata, dict):
            metadata = paper
        title = str(metadata.get("title") or "Untitled paper").strip()
        authors = metadata.get("authors") or []
        if isinstance(authors, str):
            authors = [authors]
        if not isinstance(authors, list):
            authors = []
        author_text = ", ".join(
            str(author.get("name") or author.get("author") or "Unknown")
            if isinstance(author, dict) else str(author)
            for author in authors[:4]
        )
        year = metadata.get("year") or "Unknown year"
        doi = metadata.get("doi") or ""
        details = [f"{index}. {title}", str(year)]
        if author_text:
            details.append(author_text)
        if doi:
            details.append(f"DOI: {doi}")
        formatted.append(" | ".join(details))
    return "\n".join(formatted) or "No papers from an earlier search are available."


def normalize_referenced_paper_numbers(values, paper_count):
    if not isinstance(values, (list, tuple)):
        return []

    normalized = []
    for value in values:
        if isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= paper_count and number not in normalized:
            normalized.append(number)
    return normalized


def normalize_paper_reference_text(value):
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
    return " ".join(normalized.split())


def extract_explicit_paper_numbers(user_message, allow_contextual_number=False):
    found = []
    number_pattern = re.compile(
        r"\b(?:papers?|candidates?)\s*"
        r"(?:(?:numbers?|nos?\.?)\s*)?(?:#\s*)?"
        r"(\d+(?:(?:\s*,\s*|\s+and\s+|\s*&\s*)#?\d+)*)",
        re.IGNORECASE,
    )
    for match in number_pattern.finditer(user_message):
        for value in re.findall(r"\d+", match.group(1)):
            number = int(value)
            if number not in found:
                found.append(number)

    if allow_contextual_number:
        clarification_reply = re.fullmatch(r"\s*(\d+)\s*\.?\s*", user_message)
        if clarification_reply:
            number = int(clarification_reply.group(1))
            if number not in found:
                found.append(number)
    return found


def resolve_candidate_paper_references(
    user_message,
    papers,
    model_numbers,
    model_confidence="",
    allow_bare_number=False,
):
    # Prefer identifiers the user actually supplied over a model's guess.
    explicit_numbers = extract_explicit_paper_numbers(
        user_message, allow_contextual_number=allow_bare_number
    )
    normalized_message = normalize_paper_reference_text(user_message)
    title_numbers = []
    doi_numbers = []

    for index, paper in enumerate(papers, start=1):
        if not isinstance(paper, dict):
            continue
        metadata = paper.get("metadata")
        if not isinstance(metadata, dict):
            metadata = paper

        title = normalize_paper_reference_text(metadata.get("title"))
        if title and len(title.split()) >= 2 and title in normalized_message:
            title_numbers.append(index)

        doi = normalize_paper_reference_text(metadata.get("doi"))
        if doi and doi in normalized_message:
            doi_numbers.append(index)

    direct_references = list(dict.fromkeys(title_numbers + doi_numbers))
    if len(direct_references) > 1:
        return [], "The message matches more than one candidate paper."
    if explicit_numbers:
        if any(number < 1 or number > len(papers) for number in explicit_numbers):
            return [], "A paper number in the message is outside the candidate list."
        if direct_references and direct_references != explicit_numbers:
            return [], "The paper number and paper title in the message do not match."
        return explicit_numbers, ""
    if direct_references:
        return direct_references, ""
    if model_numbers:
        if model_confidence == "high":
            return model_numbers, ""
        return [], (
            "I couldn't confidently determine which candidate paper you mean."
        )
    if model_confidence in {"low", "medium"} and papers:
        return [], "The message does not identify a specific candidate paper."
    return [], ""


def build_paper_reference_clarification(papers, reason):
    return (
        f"{reason} Could you clarify which candidate you mean?\n\n"
        "Candidate papers:\n"
        f"{format_candidate_papers(papers)}"
    )


def get_document_ids(state):
    # Limit document search to this conversation's uploads.
    documents = (
        state.get("processed_documents")
        or state.get("uploaded_documents") or []
    )
    document_ids = []
    for document in documents:
        if not isinstance(document, dict):
            continue
        document_id = document.get("document_id")
        if document_id:
            document_ids.append(str(document_id))
    return list(dict.fromkeys(document_ids))


def has_uploaded_documents(state):
    # Check for uploads before choosing a document task.
    return bool(state.get("processed_documents") or state.get("uploaded_documents"))


def _fresh_turn_outputs():
    """Clear result fields that must not leak from an earlier turn."""
    return {
        "answer": "",
        "report": "",
        "report_content": "",
        "report_approved": False,
        "report_available": False,
        "report_status": "",
        "related_to_previous_research": False,
        "revision_count": 0,
        "quality_target_met": False,
        "critic_quality_score": 0.0,
        "critic_evaluation": {},
        "critic_feedback": [],
        "critique": "",
        "retrieval_query": "",
        "prior_report_context": "",
        "requested_paper_numbers": [],
        "pending_paper_query": "",
        "retrieved_chunks": [],
        "retrieved_context": "",
        "academic_rag_statistics": {},
        "combined_evidence_context": "",
        "source_evidence_chunks": [],
        "uploaded_document_text": "",
        "citations": [],
        "references": [],
        "papers_avg": 0.0,
        "chunks_avg": 0.0,
        "paper_coverage": 0.0,
        "quality_score": 0.0,
        "error": "",
    }


class SupervisorAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("supervisor", llm=llm)
    # Classify the request and return the route the graph should follow.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        # Prefer the current user turn, with history as a fallback.
        user_message = get_user_message(state)
        # Empty input cannot be classified or searched.
        if not user_message:
            # Return this branch result to the workflow graph.
            return {
                **_fresh_turn_outputs(),
                "error": "No user message was provided.",
                "current_agent": "supervisor",
                "next_agent": END,
                "workflow_status": "failed",
            }

        # Check whether the task can use an uploaded document.
        documents_available = has_uploaded_documents(state)
        # Include earlier turns so short follow-ups can be resolved.
        conversation_history = get_conversation_history(
            state=state, current_user_message=user_message,
        )
        candidate_papers = state.get("research_papers") or []
        candidate_paper_context = format_candidate_papers(candidate_papers)
        user_memory = str(state.get("user_memory") or "").strip()
        prior_report_context = str(
            state.get("prior_report_context") or ""
        ).strip()
        pending_paper_query = str(
            state.get("pending_paper_query") or ""
        ).strip()
        report_context_for_classification = prior_report_context[:4000]

        # Log the inputs to help diagnose classification and routing.
        print("\n========== SUPERVISOR DEBUG ==========")
        # Log progress for troubleshooting.
        print(f"Current user message: {user_message}")
        # Log progress for troubleshooting.
        print("Previous conversation:")
        # Log progress for troubleshooting.
        print(conversation_history)
        # Log progress for troubleshooting.
        print("======================================\n")

        # Ask the model to resolve context and classify the user's request.
        prompt = f"""
You are the Supervisor Agent of an AI Multi-Agent Research System.

Classify the user's latest request and determine the correct standalone query.

PREVIOUS CONVERSATION:
{conversation_history}

SAVED USER FACTS AND PREFERENCES:
{user_memory or "No saved personal facts or preferences."}

LATEST SAVED REPORT (context only; do not assume the new question is related):
{report_context_for_classification or "No saved report is available."}

LATEST USER MESSAGE:
{user_message}

UPLOADED DOCUMENTS AVAILABLE:
{documents_available}

PAPERS FROM THIS THREAD'S EARLIER SEARCH:
{candidate_paper_context}

AVAILABLE TASK TYPES:

1. normal_qa — General questions answerable without retrieval.
2. document_qa — Questions requiring the uploaded documents.
3. academic_research — Research questions requiring academic papers.
4. document_and_academic — Requires BOTH uploaded documents AND academic papers.

CONTEXT-RESOLUTION RULES:
1. Use prior turns only to resolve a clear reference in the latest message.
2. Resolve references such as "that report", "those papers", "this finding", or "it" when the connection is clear.
3. A standalone question on a new topic is unrelated even if it follows a research report.
4. Do not assume every question after a report is a follow-up.
5. Set reuse_prior_research to true only when the latest message clearly asks about the prior report, selected papers, or their evidence.
6. Set reuse_prior_research to false for general questions or a changed topic.
7. Do not send unresolved pronouns as an academic query when the topic is known.
8. Do not invent a topic or connection when a reference cannot be resolved.
9. Use saved user facts only when relevant; never invent personal facts.
10. Only classify as academic_research when the user wants academic sources or explicitly requests a report.
11. Any request clearly referring to a prior report or its evidence is a follow-up, regardless of whether the user asks a question, requests an explanation, summary, comparison, critique, table, diagram, or another format.
12. If the user refers to one or more papers in the earlier-search list, return their 1-based list numbers in referenced_paper_numbers. Do this even if their full text has not yet been processed.
13. Resolve paper references by meaning, not only exact words. Use the candidate list order, titles, authors, DOI, descriptions, and prior conversation to interpret natural references such as "the one at the end", "the paper by Zhao", or "the study about the missing global dimension".
14. Set paper_reference_confidence to "high" only when one candidate is clearly identified by the latest message or conversation context. If multiple candidates fit, or there is not enough context, return no paper numbers and use "low".

TASK CLASSIFICATION RULES:
- document_qa when the user references an uploaded document.
- academic_research when the user asks for academic sources, papers, recent literature, or a report.
- document_and_academic when BOTH are explicitly needed.
- normal_qa for general questions, including standalone questions after a report.
- For a clear follow-up about a prior report, use normal_qa unless new academic sources or a new report are requested, and set reuse_prior_research to true.
- When a follow-up asks to compare against a listed candidate paper, include that candidate's number in referenced_paper_numbers.
- document_qa requires uploaded documents. Fall back to normal_qa if none.
- document_and_academic requires documents. Fall back to academic_research if none.

QUERY RULES:
- academic_research / document_and_academic → standalone academic query.
- document_qa → clear document-retrieval query.
- normal_qa → preserve user meaning.

PAPER COUNT RULES:
- For academic_research and document_and_academic: return requested_paper_count.
- Default: 10. Maximum: 50.

Return ONLY valid JSON:
{{
    "task_type": "academic_research",
    "query": "standalone query",
    "requested_paper_count": 20,
    "reuse_prior_research": false,
    "referenced_paper_numbers": [],
    "paper_reference_confidence": "none"
}}
"""

        # Parse structured intent so the graph can route the request.
        try:
            # Request a machine-readable decision from the model.
            response = llm.invoke([
                SystemMessage(content=(
                    "You are the Supervisor Agent. Use prior turns only when the "
                    "latest message clearly refers to them. Treat standalone questions "
                    "as new tasks. Return only valid JSON."
                )),
                HumanMessage(content=prompt),
            ])
            # Parse the decision and use safe defaults for optional fields.
            decision = parse_decision(extract_response_text(response))
            # Use ordinary Q&A when the model omits a task type.
            task_type = decision.get("task_type", "normal_qa")
            # Keep the original question if the model returns no query.
            query = str(decision.get("query") or user_message).strip()
            # Normalize the requested count before search begins.
            requested_paper_count = normalize_requested_paper_count(
                decision.get("requested_paper_count", 10)
            )
            reuse_prior_research = decision.get("reuse_prior_research") is True
            referenced_paper_numbers = normalize_referenced_paper_numbers(
                decision.get("referenced_paper_numbers"),
                len(candidate_papers),
            )
            paper_reference_confidence = str(
                decision.get("paper_reference_confidence") or ""
            ).strip().lower()
            referenced_paper_numbers, reference_error = (
                resolve_candidate_paper_references(
                    user_message,
                    candidate_papers,
                    referenced_paper_numbers,
                    model_confidence=paper_reference_confidence,
                    allow_bare_number=bool(pending_paper_query),
                )
            )
            if reference_error:
                clarification = build_paper_reference_clarification(
                    candidate_papers, reference_error
                )
                return {
                    **_fresh_turn_outputs(),
                    "user_message": user_message,
                    "query": user_message,
                    "original_query": user_message,
                    "answer": clarification,
                    "messages": [AIMessage(content=clarification)],
                    "task_type": "normal_qa",
                    "output_mode": "answer",
                    "current_agent": "supervisor",
                    "next_agent": END,
                    "workflow_status": "paper_reference_clarification",
                    "pending_paper_query": (
                        pending_paper_query or user_message
                    ),
                    "error": "",
                }
            if referenced_paper_numbers:
                reuse_prior_research = True
        except Exception as error:
            # Log progress for troubleshooting.
            print(f"[SUPERVISOR ERROR] {error}")
            # Return this branch result to the workflow graph.
            return {
                **_fresh_turn_outputs(),
                "error": f"Supervisor classification failed: {error}",
                "current_agent": "supervisor",
                "next_agent": END,
                "workflow_status": "failed",
            }

        # Replace unsupported task labels before routing.
        allowed_tasks = {
            "normal_qa", "document_qa",
            "academic_research", "document_and_academic",
        }
        # Fall back to a supported task if the model invents a label.
        if task_type not in allowed_tasks:
            # Set task_type to the value needed here.
            task_type = "normal_qa"
        # Document-only tasks require an uploaded file.
        if task_type == "document_qa" and not documents_available:
            # Set task_type to the value needed here.
            task_type = "normal_qa"
        # Combined tasks become academic searches when no file is available.
        if task_type == "document_and_academic" and not documents_available:
            # Set task_type to the value needed here.
            task_type = "academic_research"

        # Select report output for research tasks and answer output otherwise.
        output_mode = (
            "report" if task_type in {"academic_research", "document_and_academic"}
            else "answer"
        )

        # Route short questions to answers and explicit report requests to reports.
        if task_type in {"academic_research", "document_and_academic"}:
            # Measure the latest request to detect a short follow-up question.
            stripped = user_message.strip()
            # Save the result of len for the next step.
            word_count = len(stripped.split())
            # Save the result of stripped.lower for the next step.
            lower = stripped.lower()
            # Treat short questions as answers unless they clearly request a report.
            is_short_question = (
                word_count < 15
                and (
                    stripped.endswith("?")
                    or any(lower.startswith(w) for w in
                           ["what ", "how ", "why ", "which "])
                )
            )
            # Identify common phrases that explicitly request a full report.
            report_keywords = (
                "report", "write a", "comprehensive", "detailed analysis",
                "literature review", "survey", "in-depth", "full analysis",
            )
            # Keep an explicit report request in report mode.
            is_report = any(kw in lower for kw in report_keywords)
            # Check whether is_report.
            if is_report:
                # Set output_mode to the value needed here.
                output_mode = "report"
            # Avoid generating a report for a brief academic question.
            elif is_short_question:
                # Set output_mode to the value needed here.
                output_mode = "answer"

        # Select the first agent based on the classified task.
        if task_type == "normal_qa":
            # Set next_agent to the value needed here.
            next_agent = "combined_answer"
        # Check whether task_type in {"document_qa", "document_and_academic"}.
        elif task_type in {"document_qa", "document_and_academic"}:
            # Set next_agent to the value needed here.
            next_agent = "document_retrieval"
        else:
            # Set next_agent to the value needed here.
            next_agent = "freshness_agent"

        # Reuse papers already selected for follow-up questions.
        # Load previous paper choices to decide whether discovery can be skipped.
        prior_selected = state.get("selected_papers") or []
        # Check if those choices already have indexed content.
        prior_ingested = bool(state.get("ingested_paper_chunks"))
        # Normalize the request for simple intent checks.
        msg_lower = user_message.strip().lower()

        # Recognize explicit report-generation requests without treating a
        # reference to an existing report as a request to write another one.
        is_report_request = any(kw in msg_lower for kw in (
            "write a report", "generate a report", "create a report",
            "prepare a report", "comprehensive report", "detailed report",
            "literature review", "survey", "in-depth analysis",
            "full analysis", "detailed analysis", "research report on",
        ))
        # Detect requests that need a new paper search.
        asks_new_papers = any(kw in msg_lower for kw in (
            "find ", "search ", "fetch ", "get me", "show me", "new papers",
            "more papers", "latest research", "recent papers", "additional papers",
        ))

        # Reuse indexed papers only for ordinary follow-up questions.
        if (
            reuse_prior_research
            and (
                referenced_paper_numbers
                or (prior_selected and prior_ingested)
            )
            and not is_report_request
            and not asks_new_papers
        ):
            # Record the shortcut for troubleshooting.
            print("\n========== SUPERVISOR FOLLOW-UP DETECTED ==========")
            # Log progress for troubleshooting.
            print(f"Prior papers: {len(prior_selected)}")
            # Route the follow-up directly to retrieval over existing papers.
            resolved_query = query
            resolved_user_message = user_message
            if referenced_paper_numbers:
                paper_titles = []
                for number in referenced_paper_numbers:
                    paper = candidate_papers[number - 1]
                    metadata = paper.get("metadata")
                    if not isinstance(metadata, dict):
                        metadata = paper
                    paper_titles.append(
                        str(metadata.get("title") or "Untitled paper")
                    )
                resolved_user_message = pending_paper_query or user_message
                resolved_query = (
                    f"{resolved_user_message}\n\n"
                    "Confirmed candidate paper(s): "
                    + "; ".join(paper_titles)
                )
            return {
                **_fresh_turn_outputs(),
                "user_message": resolved_user_message,
                "query": resolved_query,
                "original_query": resolved_query,
                "requested_paper_count": requested_paper_count,
                "task_type": "academic_research",
                "output_mode": "answer",
                "current_agent": "supervisor",
                "next_agent": "retriever_agent",
                "workflow_status": "running",
                "related_to_previous_research": True,
                "prior_report_context": prior_report_context,
                "requested_paper_numbers": referenced_paper_numbers,
                "error": "",
            }

        # Log the final route to make supervisor decisions visible.
        print("\n========== SUPERVISOR DECISION ==========")
        # Log progress for troubleshooting.
        print(f"Task type: {task_type}")
        # Log progress for troubleshooting.
        print(f"Original user message: {user_message}")
        # Log progress for troubleshooting.
        print(f"Resolved query: {query}")
        # Log progress for troubleshooting.
        print(f"Requested paper count: {requested_paper_count}")
        # Log progress for troubleshooting.
        print(f"Output mode: {output_mode}")
        # Log progress for troubleshooting.
        print(f"Next agent: {next_agent}")
        # Log progress for troubleshooting.
        print("=========================================\n")

        # Return the values needed by downstream nodes and routing edges.
        return {
            **_fresh_turn_outputs(),
            "user_message": user_message,
            "query": query,
            "original_query": query,
            "requested_paper_count": requested_paper_count,
            "task_type": task_type,
            "output_mode": output_mode,
            "current_agent": "supervisor",
            "next_agent": next_agent,
            "workflow_status": "running",
            "related_to_previous_research": reuse_prior_research,
            "prior_report_context": (
                prior_report_context if reuse_prior_research else ""
            ),
            "requested_paper_numbers": (
                referenced_paper_numbers if reuse_prior_research else []
            ),
            "error": "",
        }

def create_supervisor_node(llm):
    return SupervisorAgent(llm)


def route_from_supervisor(state):
    # Use the supervisor's decision to choose the next agent.
    return state.get("next_agent", END)


class DocumentRetrievalAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("document_retrieval", llm=llm)
    # Keep document search separate from paper discovery.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        # Mark the start of document-specific processing.
        print("\n========== DOCUMENT RETRIEVAL STARTED ==========")
        # Use the resolved query, falling back to the latest user wording.
        query = (state.get("query") or state.get("user_message") or "").strip()
        # Keep the original task to determine where results should go next.
        task_type = state.get("task_type", "document_qa")

        # An empty query cannot find relevant document text.
        if not query:
            # Return this branch result to the workflow graph.
            return {
                "uploaded_document_text": "",
                "error": "Document retrieval received empty query.",
                "current_agent": "document_retrieval",
                "next_agent": (
                    "freshness_agent" if task_type == "document_and_academic"
                    else "combined_answer"
                ),
                "workflow_status": "document_retrieval_failed",
            }

        # Restrict the search to this conversation's uploaded files.
        document_ids = get_document_ids(state)

        # Return retrieval errors so the caller can show what failed.
        try:
            # Search the uploaded-document index for relevant passages.
            result = search_uploaded_documents.invoke({
                "query": query,
                "document_ids": document_ids or None,
            })
            # Convert the tool result to the text consumed by later agents.
            document_text = str(result or "").strip()
        except Exception as error:
            # Log the failure before returning an explicit failed state.
            print(f"Document retrieval failed: {error}")
            # Treat empty and no-match responses as unavailable evidence.
            document_text = ""
            # Return this branch result to the workflow graph.
            return {
                "uploaded_document_text": "",
                "error": f"Document retrieval failed: {error}",
                "current_agent": "document_retrieval",
                "next_agent": (
                    "freshness_agent" if task_type == "document_and_academic"
                    else "combined_answer"
                ),
                "workflow_status": "document_retrieval_failed",
            }

        # Ignore the tool's no-match message as if it were source evidence.
        if (
            not document_text
            or "no relevant uploaded document content found" in document_text.lower()
        ):
            # Set document_text to the value needed here.
            document_text = ""

        # Preserve the input query unless combined research can benefit from refinement.
        updated_query = query

        # Use document context to refine academic searches only for combined tasks.
        if task_type == "document_and_academic" and document_text:
            # Ask for search terms based on the document without answering the question.
            refinement_prompt = f"""
Refine this academic search query using the document evidence.

Original question: {state.get("original_query") or query}
Current query: {query}

Document evidence:
{document_text}

Rules:
- Do not change the user's research topic.
- Do not answer the research question.
- Return only the refined search query.
"""
            # Handle failures from the following operation.
            try:
                # Generate a refined academic query using the uploaded evidence.
                response = llm.invoke([
                    SystemMessage(content="Refine academic queries. Return only the query."),
                    HumanMessage(content=refinement_prompt),
                ])
                # Keep the refined query only when the model returns usable text.
                refined = extract_response_text(response).strip()
                # Check whether refined.
                if refined:
                    # Prepare updated_query for the next workflow step.
                    updated_query = refined
            except Exception as error:
                # Preserve the user's query if refinement fails.
                print(f"Query refinement failed: {error}")
                # Prepare updated_query for the next workflow step.
                updated_query = query

        # Send combined tasks to paper discovery and document-only tasks to answering.
        next_agent = (
            "freshness_agent" if task_type == "document_and_academic"
            else "combined_answer"
        )

        # Log whether evidence was found and where the workflow will continue.
        print(f"Document evidence retrieved: {bool(document_text)}")
        # Log progress for troubleshooting.
        print(f"Academic query prepared: {updated_query}")
        # Log progress for troubleshooting.
        print("========== DOCUMENT RETRIEVAL FINISHED ==========\n")

        # Return document evidence and the next route to the graph.
        return {
            "uploaded_document_text": document_text,
            "query": updated_query,
            "original_query": updated_query,
            "current_agent": "document_retrieval",
            "next_agent": next_agent,
            "workflow_status": "document_retrieval_complete",
            "error": "",
        }

def create_document_retrieval_node(llm):
    return DocumentRetrievalAgent(llm)


class CombinedAnswerAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("combined_answer", llm=llm)
    # Answer questions directly or send report evidence to the writer.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        # Mark the start of final answer preparation.
        print("\n========== COMBINED ANSWER NODE ==========")

        # Read document evidence, academic text, and individual chunks from state.
        document_evidence = str(state.get("uploaded_document_text", "")).strip()
        # Save the result of operation.strip for the next step.
        academic_evidence = str(state.get("retrieved_context", "")).strip()
        # Calculate academic_chunks from the current values.
        academic_chunks = state.get("retrieved_chunks", []) or []
        prior_report_context = (
            str(state.get("prior_report_context") or "").strip()
            if state.get("related_to_previous_research") is True
            else ""
        )

        # Rebuild academic context from chunks if no combined text was stored.
        if not academic_evidence and academic_chunks:
            # Save the result of operation.join for the next step.
            academic_evidence = "\n\n".join(
                str(c.get("content", "")).strip()
                for c in academic_chunks
                if isinstance(c, dict) and c.get("content")
            )

        # Keep source types labeled so the model does not mix their authority.
        combined_parts = []
        # Add uploaded evidence only when retrieval found some.
        if document_evidence:
            # Perform the operation needed at this workflow step.
            combined_parts.append("UPLOADED DOCUMENT EVIDENCE:\n" + document_evidence)
        # Add academic evidence only when retrieval found some.
        if academic_evidence:
            # Perform the operation needed at this workflow step.
            combined_parts.append("ACADEMIC RESEARCH EVIDENCE:\n" + academic_evidence)
        if prior_report_context:
            combined_parts.append(
                "RELATED PRIOR REPORT:\n" + prior_report_context
            )
        # Join the available sources into one prompt context.
        combined_context = "\n\n".join(combined_parts)

        # Read the requested output style and classified task.
        output_mode = state.get("output_mode", "answer")
        # Read 'task_type' from workflow state.
        task_type = state.get("task_type", "normal_qa")

        # Do not generate a report without academic evidence.
        if output_mode == "report":
            # Stop report generation when no academic sources are available.
            if not academic_evidence.strip():
                # Return an error because report generation needs academic sources.
                return {
                    "combined_evidence_context": combined_context,
                    "error": "No academic evidence for report generation.",
                    "current_agent": "combined_answer",
                    "next_agent": END,
                    "workflow_status": "combined_evidence_missing",
                    "messages": [AIMessage(
                        content="No academic evidence available to generate a report."
                    )],
                }
            # Pass the evidence to the writer to draft the report.
            return {
                "combined_evidence_context": combined_context,
                "source_evidence_chunks": academic_chunks,
                "current_agent": "combined_answer",
                "next_agent": "writer_agent",
                "workflow_status": "combined_evidence_ready",
                "error": "",
            }

        # Tell the user when their document has no relevant information.
        if task_type == "document_qa" and not document_evidence:
            # Prepare a clear response instead of answering from unrelated knowledge.
            msg = (
                "I could not find relevant information in the "
                "uploaded document for this question."
            )
            # End the workflow because document-only requests need document evidence.
            return {
                "answer": msg,
                "combined_evidence_context": "",
                "current_agent": "combined_answer",
                "next_agent": END,
                "workflow_status": "completed",
                "error": "",
                "messages": [AIMessage(content=msg)],
            }

        # Recover the user's question for the answer-generation prompt.
        user_query = (
            state.get("user_message") or state.get("original_query") or ""
        ).strip()
        resolved_query = str(
            state.get("query") or user_query
        ).strip()
        user_memory = str(state.get("user_memory") or "").strip()
        memory_context = user_memory or "No saved personal facts or preferences."

        # Ground the response in retrieved sources when any are available.
        if combined_context or prior_report_context:
            # Prepare answer_prompt for the next workflow step.
            answer_prompt = f"""
Answer the user's question using the evidence below.

USER QUESTION:
{user_query}

SUPERVISOR-RESOLVED REQUEST:
{resolved_query}

SAVED USER FACTS AND PREFERENCES:
{memory_context}

AVAILABLE EVIDENCE:
{combined_context or "No additional retrieved evidence is available."}

RULES:
1. Use evidence when relevant.
2. Do not invent facts or citations.
3. Keep uploaded-document evidence distinct from academic evidence.
4. If evidence does not answer part of the question, state what's missing.
5. Provide a clear, direct, well-organized answer.
6. Treat a prior report as context for the requested follow-up, not as new source evidence.
"""
        else:
            # Allow general knowledge answers when no retrieval evidence exists.
            answer_prompt = f"""
Answer the user's question using your knowledge.

USER QUESTION:
{user_query}

SAVED USER FACTS AND PREFERENCES:
{memory_context}

No retrieval evidence was provided. Answer accurately. Use saved facts only when they answer the question.

SUPERVISOR-RESOLVED REQUEST:
{resolved_query}
"""

        # Return generation errors instead of an empty answer.
        try:
            # Ask the model to answer using the available evidence or its general knowledge.
            response = llm.invoke([
                SystemMessage(content=(
                    "You are the CombinedAnswer component. Answer clearly and accurately. "
                    "Use saved user facts only when relevant. If a user asks about a "
                    "saved fact and none is available, say you do not have it. "
                    "Ground research answers in evidence. When related prior report "
                    "context is supplied, use it for the follow-up and do not claim "
                    "that the report is unavailable."
                )),
                HumanMessage(content=answer_prompt),
            ])
            # Normalize the model response to user-facing text.
            answer = extract_response_text(response).strip()
            # Log the response size without printing its potentially sensitive content.
            print(f"[COMBINED_ANSWER] LLM returned {len(answer)} chars")
            # Treat an empty model reply as a generation failure.
            if not answer:
                # Stop when the current result cannot be used.
                raise ValueError("LLM returned empty answer.")
        except Exception as error:
            # Return the error so the caller can explain why answering failed.
            print(f"[COMBINED_ANSWER ERROR] {error}")
            # Return this branch result to the workflow graph.
            return {
                "combined_evidence_context": combined_context,
                "error": f"Answer generation failed: {error}",
                "current_agent": "combined_answer",
                "next_agent": END,
                "workflow_status": "answer_failed",
                "messages": [AIMessage(
                    content=f"I couldn't generate an answer: {error}"
                )],
            }

        # Return this branch result to the workflow graph.
        return {
            "answer": answer,
            "combined_evidence_context": combined_context,
            "current_agent": "combined_answer",
            "next_agent": END,
            "workflow_status": "completed",
            "error": "",
            "messages": [AIMessage(content=answer)],
        }

def create_combined_answer_node(llm):
    return CombinedAnswerAgent(llm)
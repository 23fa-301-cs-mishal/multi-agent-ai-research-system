import json
import re
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.graph import END

from state import ResearchState
from agent_tools import search_uploaded_documents


def extract_response_text(response):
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
    messages = state.get("messages", []) or []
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


def get_document_ids(state):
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
    return bool(state.get("processed_documents") or state.get("uploaded_documents"))


def create_supervisor_node(llm):

    def supervisor_node(state):
        user_message = get_user_message(state)
        if not user_message:
            return {
                "error": "No user message was provided.",
                "current_agent": "supervisor",
                "next_agent": END,
                "workflow_status": "failed",
            }

        documents_available = has_uploaded_documents(state)
        conversation_history = get_conversation_history(
            state=state, current_user_message=user_message,
        )

        print("\n========== SUPERVISOR DEBUG ==========")
        print(f"Current user message: {user_message}")
        print("Previous conversation:")
        print(conversation_history)
        print("======================================\n")

        prompt = f"""
You are the Supervisor Agent of an AI Multi-Agent Research System.

Classify the user's latest request and determine the correct standalone query.

PREVIOUS CONVERSATION:
{conversation_history}

LATEST USER MESSAGE:
{user_message}

UPLOADED DOCUMENTS AVAILABLE:
{documents_available}

AVAILABLE TASK TYPES:

1. normal_qa — General questions answerable without retrieval.
2. document_qa — Questions requiring the uploaded documents.
3. academic_research — Research questions requiring academic papers.
4. document_and_academic — Requires BOTH uploaded documents AND academic papers.

CONTEXT-RESOLUTION RULES:
1. Interpret latest message in context of previous conversation.
2. Resolve references (it, this, that, these, those, the topic, related research).
3. If user says "the latest research on it", identify the topic from context.
4. Do not send unresolved pronouns as the academic query when topic is known.
5. Do not invent topics when the reference cannot be resolved.
6. Preserve the user's intended research topic.
7. If the user explicitly changes topic, use the new topic.
8. Only classify as academic_research when the user explicitly wants papers,
   recent literature, scholarly studies, or a report.

TASK CLASSIFICATION RULES:
- document_qa when the user references an uploaded document.
- academic_research when the user wants papers / research / a report.
- document_and_academic when BOTH are explicitly needed.
- normal_qa for general questions.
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
    "requested_paper_count": 20
}}
"""

        try:
            response = llm.invoke([
                SystemMessage(content=(
                    "You are the Supervisor Agent. Use the previous conversation "
                    "to resolve follow-up references. Classify requests accurately. "
                    "Return only valid JSON."
                )),
                HumanMessage(content=prompt),
            ])
            decision = parse_decision(extract_response_text(response))
            task_type = decision.get("task_type", "normal_qa")
            query = str(decision.get("query") or user_message).strip()
            requested_paper_count = normalize_requested_paper_count(
                decision.get("requested_paper_count", 10)
            )
        except Exception as error:
            print(f"[SUPERVISOR ERROR] {error}")
            return {
                "error": f"Supervisor classification failed: {error}",
                "current_agent": "supervisor",
                "next_agent": END,
                "workflow_status": "failed",
            }

        allowed_tasks = {
            "normal_qa", "document_qa",
            "academic_research", "document_and_academic",
        }
        if task_type not in allowed_tasks:
            task_type = "normal_qa"
        if task_type == "document_qa" and not documents_available:
            task_type = "normal_qa"
        if task_type == "document_and_academic" and not documents_available:
            task_type = "academic_research"

        output_mode = (
            "report" if task_type in {"academic_research", "document_and_academic"}
            else "answer"
        )

        if task_type in {"academic_research", "document_and_academic"}:
            stripped = user_message.strip()
            word_count = len(stripped.split())
            lower = stripped.lower()
            is_short_question = (
                word_count < 15
                and (
                    stripped.endswith("?")
                    or any(lower.startswith(w) for w in
                           ["what ", "how ", "why ", "which "])
                )
            )
            report_keywords = (
                "report", "write a", "comprehensive", "detailed analysis",
                "literature review", "survey", "in-depth", "full analysis",
            )
            is_report = any(kw in lower for kw in report_keywords)
            if is_report:
                output_mode = "report"
            elif is_short_question:
                output_mode = "answer"

        if task_type == "normal_qa":
            next_agent = "combined_answer"
        elif task_type in {"document_qa", "document_and_academic"}:
            next_agent = "document_retrieval"
        else:
            next_agent = "freshness_agent"

        # Follow-up detection
        prior_selected = state.get("selected_papers") or []
        prior_ingested = bool(state.get("ingested_paper_chunks"))
        msg_lower = user_message.strip().lower()

        is_question = (
            user_message.strip().endswith("?")
            or any(msg_lower.startswith(w) for w in (
                "what ", "how ", "why ", "when ", "which ", "who ",
                "explain ", "tell me ", "summarize ", "describe ",
            ))
        )
        is_report_request = any(kw in msg_lower for kw in (
            "report", "write a", "comprehensive", "literature review",
            "survey", "in-depth", "full analysis", "detailed analysis",
            "research report",
        ))
        asks_new_papers = any(kw in msg_lower for kw in (
            "find ", "search ", "fetch ", "get me", "show me", "new papers",
            "more papers", "latest research", "recent papers", "additional papers",
        ))

        if (
            prior_selected
            and prior_ingested
            and is_question
            and not is_report_request
            and not asks_new_papers
        ):
            print("\n========== SUPERVISOR FOLLOW-UP DETECTED ==========")
            print(f"Prior papers: {len(prior_selected)}")
            return {
                "user_message": user_message,
                "query": query,
                "original_query": query,
                "requested_paper_count": requested_paper_count,
                "task_type": "academic_research",
                "output_mode": "answer",
                "current_agent": "supervisor",
                "next_agent": "retriever_agent",
                "workflow_status": "running",
                "error": "",
            }

        print("\n========== SUPERVISOR DECISION ==========")
        print(f"Task type: {task_type}")
        print(f"Original user message: {user_message}")
        print(f"Resolved query: {query}")
        print(f"Requested paper count: {requested_paper_count}")
        print(f"Output mode: {output_mode}")
        print(f"Next agent: {next_agent}")
        print("=========================================\n")

        return {
            "user_message": user_message,
            "query": query,
            "original_query": query,
            "requested_paper_count": requested_paper_count,
            "task_type": task_type,
            "output_mode": output_mode,
            "current_agent": "supervisor",
            "next_agent": next_agent,
            "workflow_status": "running",
            "error": "",
        }

    return supervisor_node


def route_from_supervisor(state):
    return state.get("next_agent", END)


def create_document_retrieval_node(llm):

    def document_retrieval_node(state):
        print("\n========== DOCUMENT RETRIEVAL STARTED ==========")
        query = (state.get("query") or state.get("user_message") or "").strip()
        task_type = state.get("task_type", "document_qa")

        if not query:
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

        document_ids = get_document_ids(state)

        try:
            result = search_uploaded_documents.invoke({
                "query": query,
                "document_ids": document_ids or None,
            })
            document_text = str(result or "").strip()
        except Exception as error:
            print(f"Document retrieval failed: {error}")
            document_text = ""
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

        if (
            not document_text
            or "no relevant uploaded document content found" in document_text.lower()
        ):
            document_text = ""

        updated_query = query

        if task_type == "document_and_academic" and document_text:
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
            try:
                response = llm.invoke([
                    SystemMessage(content="Refine academic queries. Return only the query."),
                    HumanMessage(content=refinement_prompt),
                ])
                refined = extract_response_text(response).strip()
                if refined:
                    updated_query = refined
            except Exception as error:
                print(f"Query refinement failed: {error}")
                updated_query = query

        next_agent = (
            "freshness_agent" if task_type == "document_and_academic"
            else "combined_answer"
        )

        print(f"Document evidence retrieved: {bool(document_text)}")
        print(f"Academic query prepared: {updated_query}")
        print("========== DOCUMENT RETRIEVAL FINISHED ==========\n")

        return {
            "uploaded_document_text": document_text,
            "query": updated_query,
            "original_query": updated_query,
            "current_agent": "document_retrieval",
            "next_agent": next_agent,
            "workflow_status": "document_retrieval_complete",
            "error": "",
        }

    return document_retrieval_node


def create_combined_answer_node(llm):

    def combined_answer_node(state):
        print("\n========== COMBINED ANSWER NODE ==========")

        document_evidence = str(state.get("uploaded_document_text", "")).strip()
        academic_evidence = str(state.get("retrieved_context", "")).strip()
        academic_chunks = state.get("retrieved_chunks", []) or []

        if not academic_evidence and academic_chunks:
            academic_evidence = "\n\n".join(
                str(c.get("content", "")).strip()
                for c in academic_chunks
                if isinstance(c, dict) and c.get("content")
            )

        combined_parts = []
        if document_evidence:
            combined_parts.append("UPLOADED DOCUMENT EVIDENCE:\n" + document_evidence)
        if academic_evidence:
            combined_parts.append("ACADEMIC RESEARCH EVIDENCE:\n" + academic_evidence)
        combined_context = "\n\n".join(combined_parts)

        output_mode = state.get("output_mode", "answer")
        task_type = state.get("task_type", "normal_qa")

        if output_mode == "report":
            if not academic_evidence.strip():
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
            return {
                "combined_evidence_context": combined_context,
                "source_evidence_chunks": academic_chunks,
                "current_agent": "combined_answer",
                "next_agent": "writer_agent",
                "workflow_status": "combined_evidence_ready",
                "error": "",
            }

        if task_type == "document_qa" and not document_evidence:
            msg = (
                "I could not find relevant information in the "
                "uploaded document for this question."
            )
            return {
                "answer": msg,
                "combined_evidence_context": "",
                "current_agent": "combined_answer",
                "next_agent": END,
                "workflow_status": "completed",
                "error": "",
                "messages": [AIMessage(content=msg)],
            }

        user_query = (
            state.get("user_message") or state.get("original_query")
            or state.get("query") or ""
        ).strip()

        if combined_context:
            answer_prompt = f"""
Answer the user's question using the evidence below.

USER QUESTION:
{user_query}

AVAILABLE EVIDENCE:
{combined_context}

RULES:
1. Use evidence when relevant.
2. Do not invent facts or citations.
3. Keep uploaded-document evidence distinct from academic evidence.
4. If evidence does not answer part of the question, state what's missing.
5. Provide a clear, direct, well-organized answer.
"""
        else:
            answer_prompt = f"""
Answer the user's question using your knowledge.

USER QUESTION:
{user_query}

No retrieval evidence was provided. Answer accurately.
"""

        try:
            response = llm.invoke([
                SystemMessage(content=(
                    "You are the CombinedAnswer component. "
                    "Answer clearly and accurately. Ground answers in evidence."
                )),
                HumanMessage(content=answer_prompt),
            ])
            answer = extract_response_text(response).strip()
            print(f"[COMBINED_ANSWER] LLM returned {len(answer)} chars")
            if not answer:
                raise ValueError("LLM returned empty answer.")
        except Exception as error:
            print(f"[COMBINED_ANSWER ERROR] {error}")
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

        return {
            "answer": answer,
            "combined_evidence_context": combined_context,
            "current_agent": "combined_answer",
            "next_agent": END,
            "workflow_status": "completed",
            "error": "",
            "messages": [AIMessage(content=answer)],
        }

    return combined_answer_node
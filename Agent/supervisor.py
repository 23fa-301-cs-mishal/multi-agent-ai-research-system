
from Agent.node import AgentNode, PauseController
import json
import re
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langgraph.graph import END

from Tools.agent_tools import search_uploaded_documents

class SupervisorAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("supervisor", llm=llm)

    def prepare_classification_context(self, state, max_messages=12):
        # Extract the latest user message, conversation history, candidate papers,
        # and prompt context in one pass before invoking the classifier.
        user_message = state.get("user_message", "")
        if user_message:
            user_message = str(user_message).strip()
        else:
            user_message = ""
            for message in reversed(state.get("messages", [])):
                if isinstance(message, HumanMessage):
                    user_message = self.extract_response_text(message.content).strip()
                    break
                if isinstance(message, dict) and message.get("role") == "user":
                    user_message = str(message.get("content", "")).strip()
                    break

        if not user_message:
            return {"user_message": ""}

        # Check for uploads before choosing a document task.
        documents_available = bool(
            state.get("processed_documents") or state.get("uploaded_documents")
        )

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
                content = self.extract_response_text(message.content)
            elif isinstance(message, AIMessage):
                role = "Assistant"
                content = self.extract_response_text(message.content)
            elif isinstance(message, dict):
                mr = str(message.get("role", "")).lower()
                if mr in {"user", "human"}:
                    role = "User"
                elif mr in {"assistant", "ai"}:
                    role = "Assistant"
                content = self.extract_response_text(message.get("content", ""))
            else:
                mt = getattr(message, "type", "")
                if mt == "human":
                    role = "User"
                elif mt == "ai":
                    role = "Assistant"
                if role:
                    content = self.extract_response_text(getattr(message, "content", ""))
            if not role or not content:
                continue
            content = content.strip()
            if not content:
                continue
            conversation.append({"role": role, "content": content})

        if (
            conversation
            and conversation[-1]["role"] == "User"
            and conversation[-1]["content"] == user_message
        ):
            conversation.pop()

        conversation = conversation[-max_messages:]
        if not conversation:
            conversation_history = "No previous conversation is available."
        else:
            formatted_history = []
            for m in conversation:
                content = m["content"]
                if len(content) > 2500:
                    content = content[:2500] + "... [truncated]"
                formatted_history.append(f'{m["role"]}: {content}')
            conversation_history = "\n\n".join(formatted_history)

        candidate_papers = state.get("research_papers") or []
        formatted_papers = []
        if isinstance(candidate_papers, list) and candidate_papers:
            for index, paper in enumerate(candidate_papers, start=1):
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
                formatted_papers.append(" | ".join(details))
        candidate_paper_context = (
            "\n".join(formatted_papers)
            or "No papers from an earlier search are available."
        )

        user_memory = str(state.get("user_memory") or "").strip()
        prior_report_context = str(
            state.get("prior_report_context") or ""
        ).strip()
        pending_paper_query = str(
            state.get("pending_paper_query") or ""
        ).strip()
        report_context_for_classification = prior_report_context[:4000]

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
12. For a report request that names particular paper numbers, default report_paper_scope to "requested_only" so the report uses those papers. Set it to "all_selected" when the user asks to update/continue the existing report, add papers to it, or combine earlier and new papers. Explicit "only"/"separate report" wording means "requested_only". If no particular papers are named, use "all_selected".
13. If the user refers to one or more papers in the earlier-search list, return their 1-based list numbers in referenced_paper_numbers. Do this even if their full text has not yet been processed.
14. Resolve paper references by meaning, not only exact words. Use the candidate list order, titles, authors, DOI, descriptions, and prior conversation to interpret natural references such as "the one at the end", "the paper by Zhao", or "the study about the missing global dimension".
15. Set paper_reference_confidence to "high" only when one candidate is clearly identified by the latest message or conversation context. If multiple candidates fit, or there is not enough context, return no paper numbers and use "low".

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
    "report_paper_scope": "all_selected",
    "referenced_paper_numbers": [],
    "paper_reference_confidence": "none"
}}
"""
        return {
            "user_message": user_message,
            "documents_available": documents_available,
            "conversation_history": conversation_history,
            "candidate_papers": candidate_papers,
            "candidate_paper_context": candidate_paper_context,
            "user_memory": user_memory,
            "prior_report_context": prior_report_context,
            "pending_paper_query": pending_paper_query,
            "prompt": prompt,
        }

    def parse_and_resolve_decision(
        self,
        response_text,
        user_message,
        candidate_papers,
        candidate_paper_context,
        pending_paper_query,
    ):
        # Accept fenced JSON, normalize parameters, and resolve candidate paper references.
        cleaned = response_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            decision = json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1:
                decision = json.loads(cleaned[start:end + 1])
            else:
                raise ValueError("Supervisor returned invalid JSON.")

        task_type = decision.get("task_type", "normal_qa")
        query = str(decision.get("query") or user_message).strip()

        # Limit paper counts to prevent oversized searches.
        raw_count = decision.get("requested_paper_count", 10)
        requested_paper_count = 10
        try:
            if not isinstance(raw_count, bool):
                if isinstance(raw_count, str):
                    stripped_count = raw_count.strip()
                    if stripped_count.isdigit():
                        count = int(stripped_count)
                        if count >= 1:
                            requested_paper_count = min(count, 50)
                else:
                    count = int(raw_count)
                    if count >= 1:
                        requested_paper_count = min(count, 50)
        except (TypeError, ValueError):
            requested_paper_count = 10

        reuse_prior_research = decision.get("reuse_prior_research") is True
        report_paper_scope = str(
            decision.get("report_paper_scope") or "all_selected"
        ).strip().lower()
        if report_paper_scope not in {"all_selected", "requested_only"}:
            report_paper_scope = "all_selected"

        paper_count = len(candidate_papers)
        raw_numbers = decision.get("referenced_paper_numbers")
        model_numbers = []
        if isinstance(raw_numbers, (list, tuple)):
            for value in raw_numbers:
                if isinstance(value, bool):
                    continue
                try:
                    number = int(value)
                except (TypeError, ValueError):
                    continue
                if 1 <= number <= paper_count and number not in model_numbers:
                    model_numbers.append(number)

        model_confidence = str(
            decision.get("paper_reference_confidence") or ""
        ).strip().lower()

        # Prefer identifiers the user actually supplied over a model's guess.
        explicit_numbers = []
        number_pattern = re.compile(
            r"\b(?:papers?|candidates?)\s*"
            r"(?:(?:numbers?|nos?\.?)\s*)?(?:#\s*)?"
            r"(\d+(?:(?:\s*,\s*|\s+and\s+|\s*&\s*|"
            r"\s*(?:to|through)\s*|\s*[-\u2013\u2014]\s*)#?\d+)*)",
            re.IGNORECASE,
        )
        number_token_pattern = re.compile(
            r"(\d+)(?:\s*(to|through|[-\u2013\u2014])\s*#?(\d+))?",
            re.IGNORECASE,
        )
        for match in number_pattern.finditer(user_message):
            for token in number_token_pattern.finditer(match.group(1)):
                start = int(token.group(1))
                end = int(token.group(3)) if token.group(3) else None
                if end is None:
                    numbers = [start]
                elif not 1 <= start <= paper_count or not 1 <= end <= paper_count:
                    numbers = [start, end]
                else:
                    step = 1 if end >= start else -1
                    numbers = list(range(start, end + step, step))
                for number in numbers:
                    if number not in explicit_numbers:
                        explicit_numbers.append(number)

        if pending_paper_query:
            clarification_reply = re.fullmatch(r"\s*(\d+)\s*\.?\s*", user_message)
            if clarification_reply:
                number = int(clarification_reply.group(1))
                if number not in explicit_numbers:
                    explicit_numbers.append(number)

        normalized_message = " ".join(
            re.sub(r"[^a-z0-9]+", " ", str(user_message or "").lower()).split()
        )
        title_numbers = []
        doi_numbers = []
        for index, paper in enumerate(candidate_papers, start=1):
            if not isinstance(paper, dict):
                continue
            metadata = paper.get("metadata")
            if not isinstance(metadata, dict):
                metadata = paper
            for field_name, target_list, min_words in (
                ("title", title_numbers, 2),
                ("doi", doi_numbers, 1),
            ):
                normalized_field = " ".join(
                    re.sub(
                        r"[^a-z0-9]+",
                        " ",
                        str(metadata.get(field_name) or "").lower(),
                    ).split()
                )
                if (
                    normalized_field
                    and len(normalized_field.split()) >= min_words
                    and normalized_field in normalized_message
                ):
                    target_list.append(index)

        direct_references = list(dict.fromkeys(title_numbers + doi_numbers))
        referenced_paper_numbers = []
        reference_error = ""
        if len(direct_references) > 1:
            reference_error = "The message matches more than one candidate paper."
        elif explicit_numbers:
            if any(number < 1 or number > paper_count for number in explicit_numbers):
                reference_error = (
                    "A paper number in the message is outside the candidate list."
                )
            elif direct_references and direct_references != explicit_numbers:
                reference_error = (
                    "The paper number and paper title in the message do not match."
                )
            else:
                referenced_paper_numbers = explicit_numbers
        elif direct_references:
            referenced_paper_numbers = direct_references
        elif model_numbers:
            if model_confidence == "high":
                referenced_paper_numbers = model_numbers
            else:
                reference_error = (
                    "I couldn't confidently determine which candidate paper you mean."
                )
        elif model_confidence in {"low", "medium"} and candidate_papers:
            reference_error = "The message does not identify a specific candidate paper."

        clarification = ""
        if reference_error:
            clarification = (
                f"{reference_error} Could you clarify which candidate you mean?\n\n"
                "Candidate papers:\n"
                f"{candidate_paper_context}"
            )
        elif referenced_paper_numbers:
            reuse_prior_research = True

        return {
            "task_type": task_type,
            "query": query,
            "requested_paper_count": requested_paper_count,
            "reuse_prior_research": reuse_prior_research,
            "report_paper_scope": report_paper_scope,
            "referenced_paper_numbers": referenced_paper_numbers,
            "clarification": clarification,
        }

    def resolve_routing_and_build_state(
        self,
        state,
        context,
        decision=None,
        error_message="",
    ):
        # Reset per-turn outputs and apply final supervisor routing rules.
        turn_state = {
            "answer": "",
            "report": "",
            "report_paper_scope": "all_selected",
            "report_content": "",
            "report_approved": False,
            "report_available": False,
            "report_status": "",
            "related_to_previous_research": False,
            "reuse_prior_papers": False,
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
            "current_agent": "supervisor",
            "next_agent": END,
            "workflow_status": "running",
        }

        if error_message:
            turn_state["error"] = error_message
            turn_state["workflow_status"] = "failed"
            return turn_state

        user_message = context["user_message"]
        documents_available = context["documents_available"]
        candidate_papers = context["candidate_papers"]
        prior_report_context = context["prior_report_context"]
        pending_paper_query = context["pending_paper_query"]

        clarification = decision.get("clarification", "")# type: ignore
        if clarification:
            turn_state.update({
                "user_message": user_message,
                "query": user_message,
                "original_query": user_message,
                "answer": clarification,
                "messages": [AIMessage(content=clarification)],
                "task_type": "normal_qa",
                "output_mode": "answer",
                "next_agent": END,
                "workflow_status": "paper_reference_clarification",
                "pending_paper_query": pending_paper_query or user_message,
                "error": "",
            })
            return turn_state

        task_type = decision["task_type"] # type: ignore
        query = decision["query"] # type: ignore
        requested_paper_count = decision["requested_paper_count"] # type: ignore
        reuse_prior_research = decision["reuse_prior_research"] # type: ignore
        report_paper_scope = decision["report_paper_scope"]# type: ignore
        referenced_paper_numbers = decision["referenced_paper_numbers"]# type: ignore

        # Replace unsupported task labels before routing.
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

        # Select report output for research tasks and answer output otherwise.
        output_mode = (
            "report" if task_type in {"academic_research", "document_and_academic"}
            else "answer"
        )

        # Route short questions to answers and explicit report requests to reports.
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

        # Select the first agent based on the classified task.
        if task_type == "normal_qa":
            next_agent = "combined_answer"
        elif task_type in {"document_qa", "document_and_academic"}:
            next_agent = "document_retrieval"
        else:
            next_agent = "freshness_agent"

        # Reuse papers already selected for follow-up questions.
        prior_selected = state.get("selected_papers") or []
        prior_ingested = bool(state.get("ingested_paper_chunks"))
        msg_lower = user_message.strip().lower()

        is_report_request = any(kw in msg_lower for kw in (
            "write a report", "generate a report", "create a report",
            "prepare a report", "make a report", "make its report",
            "make the report", "new report", "separate report",
            "standalone report", "give report", "give me report",
            "give a report", "give me a report",
            "provide a report", "provide me a report", "produce a report",
            "comprehensive report", "detailed report",
            "literature review", "survey", "in-depth analysis",
            "full analysis", "detailed analysis", "research report on",
        ))
        asks_new_papers = any(kw in msg_lower for kw in (
            "find ", "search ", "fetch ", "get me", "show me", "new papers",
            "more papers", "latest research", "recent papers", "additional papers",
        ))
        explicit_requested_only = bool(
            re.search(
                r"\b(only|just|solely|exclusively)\b.{0,40}\b(papers?|sources?)\b",
                msg_lower,
            )
            or re.search(
                r"\b(new|separate|standalone)\s+(report|draft)\b",
                msg_lower,
            )
        )
        explicit_cumulative_report = bool(
            re.search(
                r"\b(update|continue|revise|extend|append|combine|merge)\b"
                r".{0,70}\b(report|previous|prior|existing)\b",
                msg_lower,
            )
            or re.search(
                r"\b(add|include|incorporate|integrate|append)\b"
                r".{0,80}\b(report|previous|prior|existing)\b",
                msg_lower,
            )
            or re.search(
                r"\b(add|include|incorporate|integrate)\b.{0,60}"
                r"\b(previous|prior|existing|earlier)\b.{0,20}"
                r"\b(papers?|sources?)\b",
                msg_lower,
            )
            or re.search(
                r"\b(both|all)\b.{0,30}\b(previous|prior|earlier|old)\b"
                r".{0,20}\b(papers?|sources?)\b",
                msg_lower,
            )
        )
        if explicit_requested_only:
            report_paper_scope = "requested_only"
        elif explicit_cumulative_report:
            report_paper_scope = "all_selected"
        elif referenced_paper_numbers and is_report_request:
            report_paper_scope = "requested_only"

        report_update_intent = bool(
            re.search(
                r"\b(process|add|include|incorporate|integrate|use)\b"
                r".{0,80}\bpapers?\b",
                msg_lower,
            )
            or re.search(
                r"\b(update|revise|regenerate|rewrite|continue|extend|append|"
                r"add|include|incorporate|integrate|combine|merge)\b"
                r".{0,80}\breport\b",
                msg_lower,
            )
            or re.search(
                r"\breport\b.{0,60}"
                r"\b(update|revise|regenerate|rewrite|continue|extend)\b",
                msg_lower,
            )
        )
        continues_report = bool(
            prior_report_context
            and (
                referenced_paper_numbers
                or (prior_selected and prior_ingested)
            )
            and (is_report_request or report_update_intent)
        )
        if continues_report:
            reuse_prior_research = True

        report_from_referenced_papers = bool(
            is_report_request and referenced_paper_numbers
        )

        # Reuse indexed papers for follow-ups, report updates, and scoped reports.
        # Keep document-only requests routed to document_retrieval unless
        # explicit candidate papers were referenced.
        if (
            reuse_prior_research
            and (task_type != "document_qa" or bool(referenced_paper_numbers))
            and (
                referenced_paper_numbers
                or (prior_selected and prior_ingested)
            )
            and (
                continues_report
                or report_from_referenced_papers
                or (not is_report_request and not asks_new_papers)
            )
        ):
            print("\n========== SUPERVISOR FOLLOW-UP DETECTED ==========")
            print(f"Prior papers: {len(prior_selected)}")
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
            needs_uploaded_docs = (
                task_type == "document_and_academic" and documents_available
            )
            turn_state.update({
                "user_message": resolved_user_message,
                "query": resolved_query,
                "original_query": resolved_query,
                "requested_paper_count": requested_paper_count,
                "task_type": (
                    "document_and_academic"
                    if needs_uploaded_docs
                    else "academic_research"
                ),
                "output_mode": (
                    "report"
                    if continues_report or report_from_referenced_papers
                    else "answer"
                ),
                "report_paper_scope": report_paper_scope,
                "reuse_prior_papers": True,
                "next_agent": (
                    "document_retrieval"
                    if needs_uploaded_docs
                    else "retriever_agent"
                ),
                "workflow_status": "running",
                "related_to_previous_research": (
                    report_paper_scope != "requested_only"
                ),
                "prior_report_context": (
                    prior_report_context
                    if report_paper_scope != "requested_only" else ""
                ),
                "requested_paper_numbers": referenced_paper_numbers,
                "error": "",
            })
            return turn_state

        print("\n========== SUPERVISOR DECISION ==========")
        print(f"Task type: {task_type}")
        print(f"Original user message: {user_message}")
        print(f"Resolved query: {query}")
        print(f"Requested paper count: {requested_paper_count}")
        print(f"Output mode: {output_mode}")
        print(f"Next agent: {next_agent}")
        print("=========================================\n")

        turn_state.update({
            "user_message": user_message,
            "query": query,
            "original_query": query,
            "requested_paper_count": requested_paper_count,
            "task_type": task_type,
            "output_mode": output_mode,
            "report_paper_scope": report_paper_scope,
            "next_agent": next_agent,
            "workflow_status": "running",
            "related_to_previous_research": (
                reuse_prior_research and report_paper_scope != "requested_only"
            ),
            "prior_report_context": (
                prior_report_context
                if reuse_prior_research and report_paper_scope != "requested_only"
                else ""
            ),
            "requested_paper_numbers": (
                referenced_paper_numbers if reuse_prior_research else []
            ),
            "error": "",
        })
        return turn_state

    # Classify the request and return the route the graph should follow.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        context = self.prepare_classification_context(state)
        user_message = context["user_message"]
        if not user_message:
            return self.resolve_routing_and_build_state(
                state,
                context,
                error_message="No user message was provided.",
            )

        print("\n========== SUPERVISOR DEBUG ==========")
        print(f"Current user message: {user_message}")
        print("Previous conversation:")
        print(context["conversation_history"])
        print("======================================\n")

        try:
            response = PauseController.invoke_llm_with_pause(llm, [
                SystemMessage(content=(
                    "You are the Supervisor Agent. Use prior turns only when the "
                    "latest message clearly refers to them. Treat standalone questions "
                    "as new tasks. Return only valid JSON."
                )),
                HumanMessage(content=context["prompt"]),
            ])
            decision = self.parse_and_resolve_decision(
                self.extract_response_text(response),
                user_message=user_message,
                candidate_papers=context["candidate_papers"],
                candidate_paper_context=context["candidate_paper_context"],
                pending_paper_query=context["pending_paper_query"],
            )
        except Exception as error:
            print(f"[SUPERVISOR ERROR] {error}")
            return self.resolve_routing_and_build_state(
                state,
                context,
                error_message=f"Supervisor classification failed: {error}",
            )

        return self.resolve_routing_and_build_state(state, context, decision)

def create_supervisor_node(llm):
    return SupervisorAgent(llm)


def route_from_supervisor(state):
    # Use the supervisor's decision to choose the next agent.
    return state.get("next_agent", END)


class DocumentRetrievalAgent(AgentNode):
    def __init__(self, llm):
        super().__init__("document_retrieval", llm=llm)
    def get_document_ids(self, state):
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

    # Keep document search separate from paper discovery.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        # Mark the start of document-specific processing.
        print("\n========== DOCUMENT RETRIEVAL STARTED ==========")
        # Use the resolved query, falling back to the latest user wording.
        query = (state.get("query") or state.get("user_message") or "").strip()
        # Keep the original task to determine where results should go next.
        task_type = state.get("task_type", "document_qa")
        academic_next_agent = (
            "retriever_agent"
            if state.get("reuse_prior_papers")
            else "freshness_agent"
        )
        post_doc_next_agent = (
            academic_next_agent
            if task_type == "document_and_academic"
            else "combined_answer"
        )

        # An empty query cannot find relevant document text.
        if not query:
            # Return this branch result to the workflow graph.
            return {
                "uploaded_document_text": "",
                "error": "Document retrieval received empty query.",
                "current_agent": "document_retrieval",
                "next_agent": post_doc_next_agent,
                "workflow_status": "document_retrieval_failed",
            }

        # Restrict the search to this conversation's uploaded files.
        document_ids = self.get_document_ids(state)
        thread_id = str(state.get("thread_id") or "").strip() or None

        # Return retrieval errors so the caller can show what failed.
        try:
            # Search the uploaded-document index for relevant passages.
            result = PauseController.invoke_tool_with_pause(search_uploaded_documents, {
                "query": query,
                "document_ids": document_ids or None,
                "thread_id": thread_id,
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
                "next_agent": post_doc_next_agent,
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

        # Use document context to refine new academic searches for combined tasks.
        if (
            task_type == "document_and_academic"
            and document_text
            and not state.get("reuse_prior_papers")
        ):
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
                response = PauseController.invoke_llm_with_pause(llm, [
                    SystemMessage(content="Refine academic queries. Return only the query."),
                    HumanMessage(content=refinement_prompt),
                ])
                # Keep the refined query only when the model returns usable text.
                refined = self.extract_response_text(response).strip()
                # Check whether refined.
                if refined:
                    # Prepare updated_query for the next workflow step.
                    updated_query = refined
            except Exception as error:
                # Preserve the user's query if refinement fails.
                print(f"Query refinement failed: {error}")
                # Prepare updated_query for the next workflow step.
                updated_query = query

        # Send combined tasks to paper discovery/retrieval and document-only tasks to answering.
        next_agent = post_doc_next_agent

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
            response = PauseController.invoke_llm_with_pause(llm, [
                SystemMessage(content=(
                    "You are the CombinedAnswer component. Answer clearly and accurately. "
                    "Use saved user facts only when relevant. If a user asks about a "
                    "saved fact and none is available, say you do not have it. "
                    "Ground research answers in evidence. When related prior report "
                    "context is supplied, use it for the follow-up and do not claim "
                    "that the report is unavailable."
                )),
                HumanMessage(content=answer_prompt), # type: ignore
            ])
            # Normalize the model response to user-facing text.
            answer = self.extract_response_text(response).strip()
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
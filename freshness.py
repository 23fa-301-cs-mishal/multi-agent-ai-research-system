import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from agent_tools import (
    openALex_search,
    scrape_selected_papers,
    ingest_academic_papers,
)


def get_metadata(paper):
    return paper.get("metadata", paper)


def get_authors_text(authors):
    if isinstance(authors, list):
        return ", ".join(str(a) for a in authors)
    return str(authors or "N/A")


def normalize_pdf_urls(value):
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(url) for url in value if url]
    return []


def get_paper_identity(paper):
    metadata = get_metadata(paper)
    openalex_id = metadata.get("openalex_id")
    if openalex_id:
        return f"openalex:{str(openalex_id).strip().lower()}"
    doi = metadata.get("doi")
    if doi:
        doi = str(doi).strip().lower()
        doi = doi.replace("https://doi.org/", "").replace("http://doi.org/", "")
        return f"doi:{doi}"
    pdf_url = metadata.get("pdf_url")
    if pdf_url:
        return f"pdf:{str(pdf_url).strip().lower()}"
    return ""


def merge_unique_papers(existing_papers, new_papers):
    merged = []
    seen = set()
    for paper in (existing_papers or []) + (new_papers or []):
        if not isinstance(paper, dict):
            continue
        identity = get_paper_identity(paper)
        if identity:
            if identity in seen:
                continue
            seen.add(identity)
        merged.append(paper)
    return merged


def format_papers_for_user(papers, requested_count=None):
    if not papers:
        return "No suitable research papers were found."
    output = [f"I found **{len(papers)} unique research paper(s)**."]
    if requested_count is not None:
        if len(papers) < requested_count:
            output.append(
                f"I could not find all {requested_count} requested papers. "
                f"I found {len(papers)} suitable unique papers."
            )
        else:
            output.append(
                f"Your requested count of {requested_count} papers has been reached."
            )
    output.append("Please tell me which papers you want to use.")

    for index, paper in enumerate(papers, start=1):
        metadata = get_metadata(paper)
        title = metadata.get("title", "Unknown title")
        authors = get_authors_text(metadata.get("authors"))
        fields = [
            ("Authors", authors),
            ("Year", metadata.get("year")),
            ("Journal", metadata.get("journal")),
            ("DOI", metadata.get("doi")),
            ("Relevance score", metadata.get("relevance_score")),
        ]
        output.append(f"\n---\n### {index}. {title}")
        for label, value in fields:
            output.append(
                f"- **{label}:** {value if value is not None and value != '' else 'N/A'}"
            )
        pdf_url = metadata.get("pdf_url")
        if pdf_url:
            output.append(f"- **PDF:** [View PDF]({pdf_url})")

    output.append(
        "\n---\n**How to select papers:**\n"
        "- First and third\n"
        "- Paper number 2\n"
        "- All papers\n"
        "- All except paper 3\n"
        "- Search for more papers\n"
        "- Or just ask a question about the current topic"
    )
    return "\n".join(output)


def get_selection_context(papers):
    return [
        {"number": i, "metadata": get_metadata(p)}
        for i, p in enumerate(papers, start=1)
    ]


def extract_llm_text(response):
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def parse_json_response(response):
    text = extract_llm_text(response)
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    return {}


def normalize_selection_decision(decision, paper_count):
    if not isinstance(decision, dict):
        return {
            "action": "clarify",
            "selected_numbers": [],
            "message": "Please clarify which papers you want to use.",
        }

    action = str(decision.get("action", "")).strip().lower()

    def _validate(raw_numbers):
        if isinstance(raw_numbers, str):
            raw_numbers = re.findall(r"\d+", raw_numbers)
        elif isinstance(raw_numbers, (int, float)):
            raw_numbers = [raw_numbers]
        normalized = []
        if isinstance(raw_numbers, list):
            for item in raw_numbers:
                if isinstance(item, dict):
                    item = (
                        item.get("number") or item.get("paper_number")
                        or item.get("index")
                    )
                if item is None:
                    continue
                try:
                    number = int(item)
                except (ValueError, TypeError):
                    continue
                if 1 <= number <= paper_count and number not in normalized:
                    normalized.append(number)
        return normalized

    if action in {
        "answer_question", "question", "ask_question",
        "related_question", "follow_up", "ask",
    }:
        referred = decision.get(
            "selected_numbers",
            decision.get(
                "paper_numbers",
                decision.get("selected_indices", decision.get("selected_papers", [])),
            ),
        )
        return {
            "action": "answer_question",
            "selected_numbers": _validate(referred),
            "message": str(decision.get("message", "Let me look that up.")),
        }

    if action in {
        "new_query", "new_topic", "change_topic",
        "different_topic", "different_question", "switch_topic",
    }:
        return {
            "action": "new_query",
            "selected_numbers": [],
            "message": str(decision.get("message", "")),
        }

    if action in {"select_papers", "selection", "selected", "choose"}:
        action = "select"
    if action in {"more", "search", "find_more", "search_for_more"}:
        action = "search_more"

    if action == "search_more":
        return {
            "action": "search_more",
            "selected_numbers": [],
            "message": str(decision.get("message", "I will search for more papers.")),
        }

    selected_numbers = decision.get(
        "selected_numbers",
        decision.get(
            "paper_numbers",
            decision.get("selected_indices", decision.get("selected_papers", [])),
        ),
    )
    selected_numbers = _validate(selected_numbers)

    if selected_numbers and action not in {"clarify", "search_more"}:
        action = "select"

    if action == "select" and selected_numbers:
        return {
            "action": "select",
            "selected_numbers": selected_numbers,
            "message": str(decision.get("message", "Selected papers identified.")),
        }

    return {
        "action": "clarify",
        "selected_numbers": [],
        "message": str(decision.get(
            "message",
            "I couldn't identify your intended papers. Please clarify.",
        )),
    }


def search_openalex(topic, limit):
    if limit <= 0:
        return []
    print(f"[OPENALEX] searching topic={topic!r} limit={limit}")
    result = openALex_search.invoke({"topic": topic, "limit": limit})
    if not isinstance(result, list):
        raise TypeError("openALex_search did not return a list of papers.")
    papers = [paper for paper in result if isinstance(paper, dict)]
    print(f"[OPENALEX] got {len(papers)} raw paper(s) for {topic!r}")
    return papers


def create_freshness_search_node(query_expansion):
    def freshness_search_node(state):
        print("\n========== FRESHNESS SEARCH ==========")
        original_query = (
            state.get("original_query") or state.get("query")
            or state.get("user_message") or ""
        ).strip()
        print(f"[FRESHNESS] original_query={original_query!r}")
        print(f"[FRESHNESS] workflow_status(before)="
              f"{state.get('workflow_status')!r}")

        if not original_query:
            return {
                "workflow_status": "freshness_failed",
                "error": "Research query is empty.",
                "messages": [AIMessage(content="Please provide a research topic.")],
            }

        try:
            requested_count = int(state.get("requested_paper_count", 10))
            requested_count = max(1, min(requested_count, 50))
        except (ValueError, TypeError):
            requested_count = 10
        print(f"[FRESHNESS] requested_count={requested_count}")

        existing_papers = state.get("research_papers", []) or []
        previous_queries = list(state.get("search_queries", []) or [])
        expansion_attempts = int(state.get("expansion_attempts", 0) or 0)
        is_search_more = state.get("workflow_status") == "search_more_requested"
        print(f"[FRESHNESS] is_search_more={is_search_more}, "
              f"existing_papers={len(existing_papers)}")

        if is_search_more:
            target_count = len(existing_papers) + requested_count
            papers = list(existing_papers)
        else:
            target_count = requested_count
            papers = []
            previous_queries = []
            expansion_attempts = 0

        if not is_search_more:
            try:
                initial_results = search_openalex(
                    topic=original_query, limit=requested_count
                )
                papers = merge_unique_papers(papers, initial_results)
                if original_query not in previous_queries:
                    previous_queries.append(original_query)
                print(f"[FRESHNESS] after initial search: {len(papers)} paper(s)")
            except Exception as exc:
                print(f"[FRESHNESS ERROR] initial search failed: {exc}")
                return {
                    "workflow_status": "freshness_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=f"OpenAlex search failed: {str(exc)}")],
                }

        while len(papers) < target_count and expansion_attempts < 3:
            remaining_count = target_count - len(papers)
            print(f"[FRESHNESS] expanding: need {remaining_count} more, "
                  f"attempt {expansion_attempts + 1}/3")
            try:
                expanded_result = query_expansion.invoke({
                    "original_topic": original_query,
                    "previous_queries": previous_queries,
                })
                expanded_query = extract_llm_text(expanded_result).strip()
                print(f"[FRESHNESS] expanded_query={expanded_query!r}")
                if not expanded_query or expanded_query in previous_queries:
                    print("[FRESHNESS] no new expansion, stopping")
                    break
                previous_queries.append(expanded_query)
                expansion_attempts += 1
                new_results = search_openalex(
                    topic=expanded_query, limit=remaining_count
                )
                before = len(papers)
                papers = merge_unique_papers(papers, new_results)
                print(f"[FRESHNESS] expansion added {len(papers) - before} "
                      f"new paper(s), total={len(papers)}")
            except Exception as exc:
                print(f"[FRESHNESS] expansion error: {exc}")
                break

        if not papers:
            print("[FRESHNESS] no papers found — returning freshness_no_papers")
            return {
                "original_query": original_query,
                "query": original_query,
                "research_papers": [],
                "selected_papers": [],
                "search_queries": previous_queries,
                "expansion_attempts": expansion_attempts,
                "workflow_status": "freshness_no_papers",
                "messages": [AIMessage(content=(
                    "I couldn't find suitable research papers. "
                    "Try a different or broader query."
                ))],
            }

        paper_list_message = format_papers_for_user(
            papers, requested_count=target_count
        )
        print(f"[FRESHNESS] DONE — {len(papers)} paper(s), "
              f"status=awaiting_paper_selection")

        return {
            "original_query": original_query,
            "query": original_query,
            "research_papers": papers,
            "selected_papers": [],
            "search_queries": previous_queries,
            "expansion_attempts": expansion_attempts,
            "workflow_status": "awaiting_paper_selection",
            "messages": [AIMessage(content=paper_list_message)],
        }

    return freshness_search_node


def interpret_paper_selection(llm, papers, user_message):
    candidates = get_selection_context(papers)

    system_prompt = """
You are a paper-selection assistant.

Classify the user's message into exactly ONE action:

1. "select" — chose specific papers.
   Return: {"action": "select", "selected_numbers": [ints], "message": "..."}

2. "search_more" — wants more papers.
   Return: {"action": "search_more", "selected_numbers": [], "message": "..."}

3. "answer_question" — asking about the topic or a specific paper.
   If the question references SPECIFIC papers by number ("paper 2",
   "papers 1 and 4"), include those numbers in "selected_numbers".
   Return: {"action": "answer_question", "selected_numbers": [ints], "message": "..."}

4. "new_query" — changed topic completely.
   Return: {"action": "new_query", "selected_numbers": [], "message": "..."}

5. "clarify" — genuinely ambiguous.
   Return: {"action": "clarify", "selected_numbers": [], "message": "..."}

RULES:
- NEGATIVE SELECTION: "all except 3" → remaining numbers.
- Never invent paper numbers.
- Return only valid JSON.

EXAMPLES:

"3,1,4" → {"action": "select", "selected_numbers": [3,1,4], "message": "..."}
"the first and third" → {"action": "select", "selected_numbers": [1,3], "message": "..."}
"all except paper 3" → {"action": "select", "selected_numbers": [1,2,4,5,...], "message": "..."}
"search for more papers" → {"action": "search_more", "selected_numbers": [], "message": "..."}
"what does paper 2 say?" → {"action": "answer_question", "selected_numbers": [2], "message": "..."}
"explain transformers" → {"action": "answer_question", "selected_numbers": [], "message": "..."}
"forget these, search image classification" → {"action": "new_query", "selected_numbers": [], "message": "..."}
"""

    human_prompt = f"""
CANDIDATE PAPERS:

{json.dumps(candidates, ensure_ascii=False, default=str, indent=2)}

USER'S MESSAGE:

{user_message}

Classify and return JSON only.
"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ])
    raw_response = extract_llm_text(response)

    print("\n========== PAPER SELECTION INTERPRETATION ==========")
    print(f"User selection: {user_message}")
    print(f"LLM raw response: {raw_response}")
    print("=====================================================\n")

    decision = parse_json_response(raw_response)
    normalized = normalize_selection_decision(decision, paper_count=len(papers))
    print(f"[SELECTION] normalized decision: {normalized}")
    return normalized


def create_freshness_selection_node(llm, query_expansion):

    def freshness_selection_node(state):
        print("\n========== FRESHNESS SELECTION ==========")
        papers = state.get("research_papers", []) or []
        print(f"[SELECTION] {len(papers)} candidate paper(s)")
        if not papers:
            return {
                "workflow_status": "freshness_failed",
                "error": "No candidate papers are available.",
                "messages": [AIMessage(content="No papers available.")],
            }

        prev_status = state.get("workflow_status", "")
        if prev_status == "retrieval_insufficient":
            clarification_message = (
                "I couldn't find enough relevant content. Please select "
                "additional papers or say 'search for more papers'."
            )
        elif prev_status == "retrieval_failed":
            clarification_message = (
                "The previous selection didn't have enough content. "
                "Please review the papers below."
            )
        else:
            clarification_message = "Please tell me which papers you want to process."

        clarify_attempts = 0

        while True:
            print(f"[SELECTION] firing interrupt (attempt {clarify_attempts + 1})")
            user_message = interrupt({
                "type": "paper_selection",
                "message": clarification_message,
                "papers": get_selection_context(papers),
            })
            print(f"[SELECTION] interrupt resumed with: {user_message!r}")
            if not isinstance(user_message, str):
                user_message = str(user_message)

            try:
                decision = interpret_paper_selection(
                    llm=llm, papers=papers, user_message=user_message
                )
            except Exception as exc:
                print(f"[SELECTION] interpretation failed: {exc}")
                decision = {
                    "action": "clarify",
                    "selected_numbers": [],
                    "message": (
                        "I couldn't interpret that selection. Please describe which "
                        "papers you want using numbers, titles, authors, or topics."
                    ),
                }

            action = decision.get("action", "clarify")
            selected_numbers = decision.get("selected_numbers", [])
            message = decision.get("message", "Please clarify.")
            print(f"[SELECTION] action={action} numbers={selected_numbers}")

            if action == "search_more":
                return {
                    "workflow_status": "search_more_requested",
                    "messages": [AIMessage(content=message)],
                }

            if action == "answer_question":
                valid_referred_nums = []
                for num in (selected_numbers or []):
                    try:
                        n = int(num)
                    except (ValueError, TypeError):
                        continue
                    if 1 <= n <= len(papers) and n not in valid_referred_nums:
                        valid_referred_nums.append(n)

                if valid_referred_nums:
                    referred_papers = [papers[n - 1] for n in valid_referred_nums]
                    print(f"[SELECTION] answer_question referring to "
                          f"{len(referred_papers)} paper(s)")
                    existing_processed = state.get("processed_papers", []) or []
                    existing_selected = state.get("selected_papers", []) or []
                    existing_identities = {
                        get_paper_identity(p) for p in existing_processed
                        if get_paper_identity(p)
                    }
                    to_scrape = [
                        p for p in referred_papers
                        if get_paper_identity(p) not in existing_identities
                    ]

                    scraped_papers = []
                    if to_scrape:
                        try:
                            scrape_result = scrape_selected_papers.invoke(
                                {"papers": to_scrape}
                            )
                            if isinstance(scrape_result, dict):
                                scraped_papers = scrape_result.get(
                                    "scraped_papers", []
                                ) or []
                                print(f"[SELECTION] scraped "
                                      f"{len(scraped_papers)} referred paper(s)")
                        except Exception as exc:
                            print(f"[SELECTION] scrape failed: {exc}")

                    ingestion_result = {}
                    if scraped_papers:
                        try:
                            ingestion_result = ingest_academic_papers.invoke(
                                {"scraped_papers": scraped_papers}
                            )
                            if not isinstance(ingestion_result, dict):
                                ingestion_result = {}
                            print(f"[SELECTION] ingested chunks="
                                  f"{ingestion_result.get('chunks_inserted', 0)}")
                        except Exception as exc:
                            print(f"[SELECTION] ingestion failed: {exc}")

                    all_selected = merge_unique_papers(
                        existing_selected, referred_papers
                    )
                    all_processed = merge_unique_papers(
                        existing_processed, scraped_papers
                    )
                    existing_ingested = dict(
                        state.get("ingested_paper_chunks") or {}
                    )
                    existing_ingested.update(
                        ingestion_result.get("paper_chunk_counts") or {}
                    )

                    return {
                        "user_message": user_message,
                        "query": user_message,
                        "original_query": user_message,
                        "output_mode": "answer",
                        "workflow_status": "follow_up_question",
                        "next_agent": "retriever_agent",
                        "selected_papers": all_selected,
                        "processed_papers": all_processed,
                        "ingested_paper_chunks": existing_ingested,
                        "messages": [AIMessage(
                            content=message or "Looking up the referenced paper."
                        )],
                    }

                return {
                    "user_message": user_message,
                    "query": user_message,
                    "original_query": user_message,
                    "output_mode": "answer",
                    "workflow_status": "general_follow_up",
                    "next_agent": "combined_answer",
                    "retrieved_chunks": [],
                    "retrieved_context": "",
                    "academic_rag_statistics": {},
                    "messages": [AIMessage(content=message or "Let me answer that.")],
                }

            if action == "new_query":
                print("[SELECTION] new_query — bouncing back to supervisor")
                return {
                    "user_message": user_message,
                    "query": user_message,
                    "original_query": user_message,
                    "workflow_status": "new_query_handoff",
                    "next_agent": "supervisor",
                    "research_papers": [],
                    "selected_papers": [],
                    "processed_papers": [],
                    "messages": [AIMessage(content=message or "Okay, let me switch.")],
                }

            if action != "select":
                clarify_attempts += 1
                print(f"[SELECTION] clarify attempt {clarify_attempts}")
                if clarify_attempts >= 3:
                    return {
                        "workflow_status": "new_query_handoff",
                        "next_agent": "supervisor",
                        "messages": [AIMessage(content=(
                            "I wasn't able to interpret your selection. "
                            "Let me start over."
                        ))],
                    }
                clarification_message = message
                continue

            if not isinstance(selected_numbers, list):
                clarification_message = "Please clarify which papers."
                continue

            valid_numbers = []
            for number in selected_numbers:
                try:
                    number = int(number)
                except (ValueError, TypeError):
                    continue
                if 1 <= number <= len(papers) and number not in valid_numbers:
                    valid_numbers.append(number)

            if not valid_numbers:
                clarification_message = (
                    "I couldn't identify your intended papers. Please clarify."
                )
                continue

            selected_papers = [papers[number - 1] for number in valid_numbers]
            print(f"[SELECTION] selected papers: {valid_numbers}")
            break

        existing_processed = state.get("processed_papers", []) or []
        existing_selected = state.get("selected_papers", []) or []

        existing_identities = {
            get_paper_identity(p) for p in existing_processed
            if get_paper_identity(p)
        }
        to_scrape = [
            p for p in selected_papers
            if get_paper_identity(p) not in existing_identities
        ]
        print(f"[SELECTION] to_scrape={len(to_scrape)}")

        scraped_papers = []
        failed_papers = []
        scraped_count = 0
        failed_count = 0

        if to_scrape:
            try:
                scrape_result = scrape_selected_papers.invoke({"papers": to_scrape})
                if not isinstance(scrape_result, dict):
                    raise TypeError("scrape_selected_papers must return dict.")
                scraped_papers = scrape_result.get("scraped_papers", [])
                failed_papers = scrape_result.get("failed_papers", []) or []
                scraped_count = scrape_result.get("scraped_count", len(scraped_papers))
                failed_count = scrape_result.get("failed_count", len(failed_papers))
                if not isinstance(scraped_papers, list):
                    raise TypeError("scraped_papers must be a list.")
                print(f"[SELECTION] scraped={scraped_count} failed={failed_count}")
            except Exception as exc:
                print(f"[SELECTION] scraping failed: {exc}")
                return {
                    "selected_papers": selected_papers,
                    "workflow_status": "freshness_scraping_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=(
                        f"Scraping failed: {str(exc)}"
                    ))],
                }

            if not scraped_papers:
                print("[SELECTION] none scraped successfully")
                return {
                    "selected_papers": selected_papers,
                    "processed_papers": existing_processed,
                    "failed_papers": failed_papers,
                    "workflow_status": "freshness_scraping_failed",
                    "messages": [AIMessage(content=(
                        "None of the newly selected papers could be scraped. "
                        "You can select other papers or search for more."
                    ))],
                }

        ingestion_result = {}
        if scraped_papers:
            try:
                raw_ingestion = ingest_academic_papers.invoke(
                    {"scraped_papers": scraped_papers}
                )
                if isinstance(raw_ingestion, dict):
                    ingestion_result = raw_ingestion
                print(f"[SELECTION] ingested chunks="
                      f"{ingestion_result.get('chunks_inserted', 0)}")
            except Exception as exc:
                print(f"[SELECTION] ingestion failed: {exc}")
                return {
                    "selected_papers": selected_papers,
                    "processed_papers": merge_unique_papers(
                        existing_processed, scraped_papers
                    ),
                    "failed_papers": failed_papers,
                    "workflow_status": "freshness_ingestion_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=(
                        f"Ingestion failed: {str(exc)}"
                    ))],
                }

        all_selected = merge_unique_papers(existing_selected, selected_papers)
        all_processed = merge_unique_papers(existing_processed, scraped_papers)

        existing_ingested = dict(state.get("ingested_paper_chunks") or {})
        existing_ingested.update(
            ingestion_result.get("paper_chunk_counts") or {}
        )

        completion_message = (
            "### Paper preparation completed\n\n"
            f"- Newly selected papers: {len(selected_papers)}\n"
            f"- Total selected: {len(all_selected)}\n"
            f"- Newly scraped: {scraped_count}\n"
            f"- Failed scraping: {failed_count}\n"
            f"- Chunks inserted: {ingestion_result.get('chunks_inserted', 0)}\n\n"
            "Proceeding to retrieve relevant content."
        )

        print(f"[SELECTION] DONE — total selected={len(all_selected)}, "
              f"processed={len(all_processed)}")

        return {
            "selected_papers": all_selected,
            "processed_papers": all_processed,
            "failed_papers": failed_papers,
            "ingested_paper_chunks": existing_ingested,
            "workflow_status": "freshness_complete",
            "next_agent": "retriever_agent",
            "messages": [AIMessage(content=completion_message)],
        }

    return freshness_selection_node

from Agent.node import (
    AgentNode, PauseController,
)
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt

from Tools.agent_tools import (
    openALex_search,
    scrape_selected_papers,
    ingest_academic_papers,
)


class FreshnessAgent(AgentNode):
    """Share query-expansion dependency handling for freshness workflow steps."""

    def __init__(self, name, query_expansion, llm=None):
        dependencies = {"query_expansion": query_expansion}
        if llm is not None:
            dependencies["llm"] = llm
        super().__init__(name, **dependencies)




    def get_metadata(self, paper):
        # Handle both wrapped and flat metadata.
        return paper.get("metadata", paper)

    def get_paper_identity(self, paper):
        # Use stable IDs to avoid duplicate papers.
        metadata = self.get_metadata(paper)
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

    def merge_unique_papers(self, existing_papers, new_papers):
        # Keep earlier results without adding duplicates.
        merged = []
        seen = set()
        for paper in (existing_papers or []) + (new_papers or []):
            if not isinstance(paper, dict):
                continue
            identity = self.get_paper_identity(paper)
            if identity:
                if identity in seen:
                    continue
                seen.add(identity)
            merged.append(paper)
        return merged

    def extract_llm_text(self, response):
        # Handle different response formats before parsing.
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
class FreshnessSearchAgent(FreshnessAgent):
    def __init__(self, query_expansion):
        super().__init__("freshness_search", query_expansion)



    def get_authors_text(self, authors):
        # Format author lists for search results.
        if isinstance(authors, list):
            return ", ".join(str(a) for a in authors)
        return str(authors or "N/A")

    def format_papers_for_user(self, papers, requested_count=None):
        # Show paper details so users can choose what to read.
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
            metadata = self.get_metadata(paper)
            title = metadata.get("title", "Unknown title")
            authors = self.get_authors_text(metadata.get("authors"))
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

    def search_openalex(self, topic, limit):
        # Reject unexpected search results instead of silently using them.
        if limit <= 0:
            return []
        print(f"[OPENALEX] searching topic={topic!r} limit={limit}")
        result = openALex_search.invoke({"topic": topic, "limit": limit})
        if not isinstance(result, list):
            raise TypeError("openALex_search did not return a list of papers.")
        papers = [paper for paper in result if isinstance(paper, dict)]
        print(f"[OPENALEX] got {len(papers)} raw paper(s) for {topic!r}")
        return papers
    # Find candidate papers before asking the user which ones to process.
    def __call__(self, state):
        query_expansion = self._dependencies["query_expansion"]
        # Mark the start of paper discovery.
        print("\n========== FRESHNESS SEARCH ==========")
        # Use the resolved topic, with the original user message as a fallback.
        original_query = (
            state.get("original_query") or state.get("query")
            or state.get("user_message") or ""
        ).strip()
        # Log the topic and prior status for search troubleshooting.
        print(f"[FRESHNESS] original_query={original_query!r}")
        # Show the previous workflow state before starting search.
        print(f"[FRESHNESS] workflow_status(before)="
              f"{state.get('workflow_status')!r}")

        # A search needs a research topic.
        if not original_query:
            # Return a recoverable error instead of searching with an empty topic.
            return {
                "workflow_status": "freshness_failed",
                "error": "Research query is empty.",
                "messages": [AIMessage(content="Please provide a research topic.")],
            }

        # Normalize the requested count and keep it within the supported range.
        try:
            # Convert the requested count to an integer.
            requested_count = int(state.get("requested_paper_count", 10))
            # Keep the count between one and fifty.
            requested_count = max(1, min(requested_count, 50))
        except (ValueError, TypeError):
            # Use ten papers when the stored count is invalid.
            requested_count = 10
        # Log the final number of papers to search for.
        print(f"[FRESHNESS] requested_count={requested_count}")

        # Load prior candidates and search history for possible continuation.
        existing_papers = state.get("research_papers", []) or []
        # Copy prior queries so the current search can extend its history.
        previous_queries = list(state.get("search_queries", []) or [])
        # Restore the number of earlier query expansions.
        expansion_attempts = int(state.get("expansion_attempts", 0) or 0)
        # Continue discovery only when the previous state records a "search more" request.
        is_search_more = state.get("workflow_status") == "search_more_requested"
        # Show whether this search is extending an existing result list.
        print(f"[FRESHNESS] is_search_more={is_search_more}, "
              f"existing_papers={len(existing_papers)}")

        # Keep existing results only when the user asks for more.
        if is_search_more:
            # Add the requested amount to the current candidate count.
            target_count = len(existing_papers) + requested_count
            # Start with previous candidates so new searches extend the list.
            papers = list(existing_papers)
        else:
            # Start a new search with a clean candidate list and query history.
            target_count = requested_count
            # Start with no papers so old-topic results cannot carry over.
            papers = []
            # Clear query history before searching a new topic.
            previous_queries = []
            # Reset expansion count for the new search.
            expansion_attempts = 0

        # Clear old results when the user starts a new topic.
        if not is_search_more:
            # Handle errors from the initial OpenAlex search.
            try:
                # Search OpenAlex for the original topic first.
                initial_results = self.search_openalex(
                    topic=original_query, limit=requested_count
                )
                # Add distinct results and remember the search query.
                papers = self.merge_unique_papers(papers, initial_results)
                # Save the original query only once in the search history.
                if original_query not in previous_queries:
                    # Preserve the query to prevent duplicate expansions.
                    previous_queries.append(original_query)
                # Log the number of unique candidates found.
                print(f"[FRESHNESS] after initial search: {len(papers)} paper(s)")
            except Exception as exc:
                # Return the provider error so the workflow does not pretend search succeeded.
                print(f"[FRESHNESS ERROR] initial search failed: {exc}")
                # Return a failed search state so the graph can stop cleanly.
                return {
                    "workflow_status": "freshness_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=f"OpenAlex search failed: {str(exc)}")],
                }

        # Limit extra searches to avoid repeated provider calls.
        while len(papers) < target_count and expansion_attempts < 3:
            # Search only for the number of candidates still missing.
            remaining_count = target_count - len(papers)
            # Show how many additional papers are needed and the attempt number.
            print(f"[FRESHNESS] expanding: need {remaining_count} more, "
                  f"attempt {expansion_attempts + 1}/3")
            # Handle errors from query expansion and the additional search.
            try:
                # Generate a new query based on the topic and previous attempts.
                expanded_result = PauseController.invoke_tool_with_pause(query_expansion, {
                    "original_topic": original_query,
                    "previous_queries": previous_queries,
                })
                # Convert the expansion response into a query string.
                expanded_query = self.extract_llm_text(expanded_result).strip()
                # Show the query that will be searched.
                print(f"[FRESHNESS] expanded_query={expanded_query!r}")
                # Stop if expansion returned nothing new.
                if not expanded_query or expanded_query in previous_queries:
                    # Explain why expansion stopped.
                    print("[FRESHNESS] no new expansion, stopping")
                    # Stop this loop when no further result is available.
                    break
                # Record the query and count this expansion attempt.
                previous_queries.append(expanded_query)
                # Update expansion_attempts with the current result.
                expansion_attempts += 1
                # Search OpenAlex for additional candidates.
                new_results = self.search_openalex(
                    topic=expanded_query, limit=remaining_count
                )
                # Measure the additions after deduplicating the returned papers.
                before = len(papers)
                # Add unique results without duplicating earlier papers.
                papers = self.merge_unique_papers(papers, new_results)
                # Report how many papers this expansion added.
                print(f"[FRESHNESS] expansion added {len(papers) - before} "
                      f"new paper(s), total={len(papers)}")
            except Exception as exc:
                # Keep existing candidates when an optional expansion fails.
                print(f"[FRESHNESS] expansion error: {exc}")
                # Stop this loop when no further result is available.
                break

        # Stop cleanly when no papers are found.
        if not papers:
            # Return empty search state so later steps do not request a selection.
            print("[FRESHNESS] no papers found — returning freshness_no_papers")
            # Return the empty result so no paper-selection prompt is shown.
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

        # Prepare the candidate list shown to the user.
        paper_list_message = self.format_papers_for_user(
            papers, requested_count=target_count
        )
        # Log that discovery finished and a user choice is now needed.
        print(f"[FRESHNESS] DONE — {len(papers)} paper(s), "
              f"status=awaiting_paper_selection")

        # Save candidates and pause the workflow for paper selection.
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

def create_freshness_search_node(query_expansion):
    return FreshnessSearchAgent(query_expansion)




class FreshnessSelectionAgent(FreshnessAgent):
    def __init__(self, llm, query_expansion):
        super().__init__("freshness_selection", query_expansion, llm)






    def interpret_paper_selection(self, llm, papers, user_message):
        # Limit selections to papers shown to the user.
        candidates = [
            {"number": index, "metadata": paper.get("metadata", paper)}
            for index, paper in enumerate(papers, start=1)
        ]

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

        response = PauseController.invoke_llm_with_pause(llm, [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])
        raw_response = self.extract_llm_text(response)

        print("\n========== PAPER SELECTION INTERPRETATION ==========")
        print(f"User selection: {user_message}")
        print(f"LLM raw response: {raw_response}")
        print("=====================================================\n")

        fence = chr(96) * 3
        response_text = re.sub(
            r"^" + fence + r"(?:json)?\s*",
            "",
            raw_response.strip(),
            flags=re.IGNORECASE,
        )
        response_text = re.sub(r"\s*" + fence + r"$", "", response_text.strip())
        try:
            parsed_response = json.loads(response_text)
            decision = parsed_response if isinstance(parsed_response, dict) else {}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if match:
                try:
                    parsed_response = json.loads(match.group())
                    decision = parsed_response if isinstance(parsed_response, dict) else {}
                except json.JSONDecodeError:
                    decision = {}
            else:
                decision = {}

        paper_count = len(papers)
        if not isinstance(decision, dict):
            normalized = {
                "action": "clarify",
                "selected_numbers": [],
                "message": "Please clarify which papers you want to use.",
            }
        else:
            action = str(decision.get("action", "")).strip().lower()
            if action in {
                "answer_question", "question", "ask_question",
                "related_question", "follow_up", "ask",
            }:
                raw_numbers = decision.get(
                    "selected_numbers",
                    decision.get(
                        "paper_numbers",
                        decision.get(
                            "selected_indices", decision.get("selected_papers", [])
                        ),
                    ),
                )
                if isinstance(raw_numbers, str):
                    raw_numbers = re.findall(r"\d+", raw_numbers)
                elif isinstance(raw_numbers, (int, float)):
                    raw_numbers = [raw_numbers]
                selected_numbers = []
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
                        if 1 <= number <= paper_count and number not in selected_numbers:
                            selected_numbers.append(number)
                normalized = {
                    "action": "answer_question",
                    "selected_numbers": selected_numbers,
                    "message": str(decision.get("message", "Let me look that up.")),
                }
            elif action in {
                "new_query", "new_topic", "change_topic",
                "different_topic", "different_question", "switch_topic",
            }:
                normalized = {
                    "action": "new_query",
                    "selected_numbers": [],
                    "message": str(decision.get("message", "")),
                }
            else:
                if action in {"select_papers", "selection", "selected", "choose"}:
                    action = "select"
                if action in {"more", "search", "find_more", "search_for_more"}:
                    action = "search_more"

                if action == "search_more":
                    normalized = {
                        "action": "search_more",
                        "selected_numbers": [],
                        "message": str(
                            decision.get("message", "I will search for more papers.")
                        ),
                    }
                else:
                    raw_numbers = decision.get(
                        "selected_numbers",
                        decision.get(
                            "paper_numbers",
                            decision.get(
                                "selected_indices",
                                decision.get("selected_papers", []),
                            ),
                        ),
                    )
                    if isinstance(raw_numbers, str):
                        raw_numbers = re.findall(r"\d+", raw_numbers)
                    elif isinstance(raw_numbers, (int, float)):
                        raw_numbers = [raw_numbers]
                    selected_numbers = []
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
                            if 1 <= number <= paper_count and number not in selected_numbers:
                                selected_numbers.append(number)

                    if selected_numbers and action != "clarify":
                        action = "select"
                    if action == "select" and selected_numbers:
                        normalized = {
                            "action": "select",
                            "selected_numbers": selected_numbers,
                            "message": str(
                                decision.get("message", "Selected papers identified.")
                            ),
                        }
                    else:
                        normalized = {
                            "action": "clarify",
                            "selected_numbers": [],
                            "message": str(decision.get(
                                "message",
                                "I couldn't identify your intended papers. Please clarify.",
                            )),
                        }

        print(f"[SELECTION] normalized decision: {normalized}")
        return normalized
    # Wait for the user to choose papers before processing them.
    def __call__(self, state):
        llm = self._dependencies["llm"]
        # Mark the start of user paper selection.
        print("\n========== FRESHNESS SELECTION ==========")
        # Load the candidates produced by paper discovery.
        papers = state.get("research_papers", []) or []
        # Show how many candidates the user can choose from.
        print(f"[SELECTION] {len(papers)} candidate paper(s)")
        # There is nothing to select when no papers were found.
        if not papers:
            # Stop rather than asking the user to choose from an empty list.
            return {
                "workflow_status": "freshness_failed",
                "error": "No candidate papers are available.",
                "messages": [AIMessage(content="No papers available.")],
            }

        # Tailor clarification text to the previous retrieval outcome.
        prev_status = state.get("workflow_status", "")
        # Ask for more sources after retrieval found too little evidence.
        if prev_status == "retrieval_insufficient":
            # Tell the user they can add papers or search again.
            clarification_message = (
                "I couldn't find enough relevant content. Please select "
                "additional papers or say 'search for more papers'."
            )
        # Explain the failed selection when retrieval could not run.
        elif prev_status == "retrieval_failed":
            # Ask the user to review the available candidates.
            clarification_message = (
                "The previous selection didn't have enough content. "
                "Please review the papers below."
            )
        else:
            # Ask for an initial selection when there was no prior failure.
            clarification_message = "Please tell me which papers you want to process."

        # Count unclear replies so the workflow can eventually exit.
        clarify_attempts = 0

        # Ask again when the user's choice is unclear.
        while True:
            # Pause the graph and show the candidates with a selection prompt.
            print(f"[SELECTION] firing interrupt (attempt {clarify_attempts + 1})")
            # Pause until the user responds to the selection prompt.
            user_message = interrupt({
                "type": "paper_selection",
                "message": clarification_message,
                "papers": [
                    {"number": index, "metadata": paper.get("metadata", paper)}
                    for index, paper in enumerate(papers, start=1)
                ],
            })
            # Log the response received when the graph resumes.
            print(f"[SELECTION] interrupt resumed with: {user_message!r}")
            # Convert non-text replies to text before interpretation.
            if not isinstance(user_message, str):
                # Convert other response types to text before interpretation.
                user_message = str(user_message)

            # Handle errors while interpreting the user's selection.
            try:
                # Convert the user's natural-language reply into a selection action.
                decision = self.interpret_paper_selection(
                    llm=llm, papers=papers, user_message=user_message
                )
            except Exception as exc:
                # Ask for clarification if the model cannot interpret the reply.
                print(f"[SELECTION] interpretation failed: {exc}")
                # Default to clarification when selection interpretation fails.
                decision = {
                    "action": "clarify",
                    "selected_numbers": [],
                    "message": (
                        "I couldn't interpret that selection. Please describe which "
                        "papers you want using numbers, titles, authors, or topics."
                    ),
                }

            # Read the action, referenced paper numbers, and response message.
            action = decision.get("action", "clarify")
            # Read which candidate papers the user referred to.
            selected_numbers = decision.get("selected_numbers", [])
            # Read the message to return with the selected action.
            message = decision.get("message", "Please clarify.")
            # Log the normalized action before following its route.
            print(f"[SELECTION] action={action} numbers={selected_numbers}")

            # Handle each selection action on its own path.
            if action == "search_more":
                # Return to discovery when the user requests more candidates.
                return {
                    "workflow_status": "search_more_requested",
                    "messages": [AIMessage(content=message)],
                }

            # Handle questions that refer to the current topic or selected papers.
            if action == "answer_question":
                # Keep only valid, unique paper numbers referenced in the question.
                valid_referred_nums = []
                # Check every paper number mentioned in the follow-up.
                for num in (selected_numbers or []):
                    # Ignore references that cannot be converted to numbers.
                    try:
                        # Normalize each referenced number before checking its range.
                        n = int(num)
                    except (ValueError, TypeError):
                        # Skip this item and continue with the next one.
                        continue
                    # Ignore papers outside the displayed candidate list.
                    if 1 <= n <= len(papers) and n not in valid_referred_nums:
                        # Keep this paper number for follow-up retrieval.
                        valid_referred_nums.append(n)

                # Scrape only papers that have not already been processed.
                if valid_referred_nums:
                    # Resolve the selected indices to paper records.
                    referred_papers = [papers[n - 1] for n in valid_referred_nums]
                    # Show which papers the follow-up refers to.
                    print(f"[SELECTION] answer_question referring to "
                          f"{len(referred_papers)} paper(s)")
                    # Find which referenced papers are already available locally.
                    existing_processed = state.get("processed_papers", []) or []
                    # Load earlier selections so they are not lost on follow-up.
                    existing_selected = state.get("selected_papers", []) or []
                    # Build identities so repeated references do not trigger duplicate scraping.
                    existing_identities = {
                        self.get_paper_identity(p) for p in existing_processed
                        if self.get_paper_identity(p)
                    }
                    # Keep only papers that still need their content extracted.
                    to_scrape = [
                        p for p in referred_papers
                        if self.get_paper_identity(p) not in existing_identities
                    ]

                    # Collect successfully scraped papers for indexing.
                    scraped_papers = []
                    # Scrape only if at least one referenced paper is new.
                    if to_scrape:
                        # Handle scrape failures without losing the follow-up.
                        try:
                            # Scrape newly referenced papers before retrieval.
                            scrape_result = PauseController.invoke_tool_with_pause(scrape_selected_papers,
                                {"papers": to_scrape}
                            )
                            # Read successful scrape results from the tool response.
                            if isinstance(scrape_result, dict):
                                # Keep the papers returned by the scraper.
                                scraped_papers = scrape_result.get(
                                    "scraped_papers", []
                                ) or []
                                # Show how many referenced papers were scraped.
                                print(f"[SELECTION] scraped "
                                      f"{len(scraped_papers)} referred paper(s)")
                        except Exception as exc:
                            # Keep the follow-up usable even if scraping fails.
                            print(f"[SELECTION] scrape failed: {exc}")

                    # Prepare ingestion state in case no new papers were scraped.
                    ingestion_result = {}
                    # Index only when scraping produced paper text.
                    if scraped_papers:
                        # Handle indexing failures without losing the follow-up.
                        try:
                            # Index new paper text so retrieval can answer the follow-up.
                            ingestion_result = PauseController.invoke_tool_with_pause(ingest_academic_papers,
                                {"scraped_papers": scraped_papers}
                            )
                            # Ignore malformed tool output rather than storing the wrong shape.
                            if not isinstance(ingestion_result, dict):
                                # Clear malformed ingestion output before using it.
                                ingestion_result = {}
                            # Show how many chunks were indexed.
                            print(f"[SELECTION] ingested chunks="
                                  f"{ingestion_result.get('chunks_inserted', 0)}")
                        except Exception as exc:
                            # Preserve the question path even if optional ingestion fails.
                            print(f"[SELECTION] ingestion failed: {exc}")

                    # Keep both the prior selection and the newly referenced papers.
                    all_selected = self.merge_unique_papers(
                        existing_selected, referred_papers
                    )
                    # Keep the prior processed records and any newly scraped records.
                    all_processed = self.merge_unique_papers(
                        existing_processed, scraped_papers
                    )
                    # Merge chunk counts so existing ingestion details remain available.
                    existing_ingested = dict(
                        state.get("ingested_paper_chunks") or {}
                    )
                    # Add new paper chunk counts to the existing totals.
                    existing_ingested.update(
                        ingestion_result.get("paper_chunk_counts") or {}
                    )

                    # Route paper-specific questions back to retrieval.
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

                # Answer general follow-ups without requiring paper-specific retrieval.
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

            # Drop old candidates when the user changes topics.
            if action == "new_query":
                # Log the topic change before returning to classification.
                print("[SELECTION] new_query — bouncing back to supervisor")
                # Clear prior paper state so the new topic starts cleanly.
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

            # Limit retries so unclear choices do not loop forever.
            if action != "select":
                # Count the unclear response and report the retry.
                clarify_attempts += 1
                # Show how many clarification attempts have been made.
                print(f"[SELECTION] clarify attempt {clarify_attempts}")
                # Hand control back to the supervisor after too many unclear replies.
                if clarify_attempts >= 3:
                    # Return paper-specific follow-up state to academic retrieval.
                    return {
                        "workflow_status": "new_query_handoff",
                        "next_agent": "supervisor",
                        "messages": [AIMessage(content=(
                            "I wasn't able to interpret your selection. "
                            "Let me start over."
                        ))],
                    }
                # Use the model's clarification text for the next prompt.
                clarification_message = message
                # Skip this item and continue with the next one.
                continue

            # Reject unexpected selection data and ask the user to clarify.
            if not isinstance(selected_numbers, list):
                # Ask the user to clarify an invalid selection response.
                clarification_message = "Please clarify which papers."
                # Skip this item and continue with the next one.
                continue

            # Collect valid unique one-based indices from the response.
            valid_numbers = []
            # Check every index returned by the selection model.
            for number in selected_numbers:
                # Ignore values that are not valid integers.
                try:
                    # Convert numeric strings to indices.
                    number = int(number)
                except (ValueError, TypeError):
                    # Skip this item and continue with the next one.
                    continue
                # Ignore invalid or repeated indices.
                if 1 <= number <= len(papers) and number not in valid_numbers:
                    # Keep this valid paper number in the selection.
                    valid_numbers.append(number)

            # Ask again when no valid papers were selected.
            if not valid_numbers:
                # Ask the user to clarify when no valid numbers were supplied.
                clarification_message = (
                    "I couldn't identify your intended papers. Please clarify."
                )
                # Skip this item and continue with the next one.
                continue

            # Resolve selected indices to candidate paper records.
            selected_papers = [papers[number - 1] for number in valid_numbers]
            # Log the final selection before leaving the clarification loop.
            print(f"[SELECTION] selected papers: {valid_numbers}")
            # Stop this loop when no further result is available.
            break

        # Reuse processed papers to avoid scraping them again.
        # Load prior selections and processed papers for deduplication.
        existing_processed = state.get("processed_papers", []) or []
        # Load earlier selections so newly selected papers are added to them.
        existing_selected = state.get("selected_papers", []) or []

        # Build IDs for previously processed papers.
        existing_identities = {
            self.get_paper_identity(p) for p in existing_processed
            if self.get_paper_identity(p)
        }
        # Select only records that still need scraping.
        to_scrape = [
            p for p in selected_papers
            if self.get_paper_identity(p) not in existing_identities
        ]
        # Log how many new papers need extraction.
        print(f"[SELECTION] to_scrape={len(to_scrape)}")

        # Initialize scrape results so the later response always has consistent values.
        scraped_papers = []
        # Collect papers that the scraper could not process.
        failed_papers = []
        # Start the successful scrape count at zero.
        scraped_count = 0
        # Start the failed scrape count at zero.
        failed_count = 0

        # Report scraping failures because retrieval needs extracted text.
        if to_scrape:
            # Handle errors from scraping newly selected papers.
            try:
                # Extract text from newly selected papers.
                scrape_result = PauseController.invoke_tool_with_pause(
                    scrape_selected_papers, {"papers": to_scrape}
                )
                # Reject unexpected tool output rather than misreading its fields.
                if not isinstance(scrape_result, dict):
                    # Reject tool output that does not contain expected result fields.
                    raise TypeError("scrape_selected_papers must return dict.")
                # Store successful and failed scrape results for the workflow response.
                scraped_papers = scrape_result.get("scraped_papers", [])
                # Keep failed records so the user can see which sources were unavailable.
                failed_papers = scrape_result.get("failed_papers", []) or []
                # Use returned counts or derive them from result lists.
                scraped_count = scrape_result.get("scraped_count", len(scraped_papers))
                # Read the failed count or derive it from failed records.
                failed_count = scrape_result.get("failed_count", len(failed_papers))
                # Ensure successful records can be passed to the indexer.
                if not isinstance(scraped_papers, list):
                    # Reject results that cannot be passed to the indexer.
                    raise TypeError("scraped_papers must be a list.")
                # Report successful and failed scrape totals.
                print(f"[SELECTION] scraped={scraped_count} failed={failed_count}")
            except Exception as exc:
                # Return an explicit failure so retrieval does not use missing text.
                print(f"[SELECTION] scraping failed: {exc}")
                # Return the scraping error and keep the selected papers visible.
                return {
                    "selected_papers": selected_papers,
                    "workflow_status": "freshness_scraping_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=(
                        f"Scraping failed: {str(exc)}"
                    ))],
                }

            # Stop when no selected paper could be extracted.
            if not scraped_papers:
                # Explain that scraping produced no usable paper text.
                print("[SELECTION] none scraped successfully")
                # Return the failed paper list when none could be extracted.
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

        # Start with an empty result when no new papers need indexing.
        ingestion_result = {}
        # Add only successfully scraped papers to the index.
        if scraped_papers:
            # Handle errors from adding paper text to the retrieval index.
            try:
                # Add extracted paper text to the academic retrieval store.
                raw_ingestion = PauseController.invoke_tool_with_pause(ingest_academic_papers,
                    {"scraped_papers": scraped_papers}
                )
                # Keep only structured ingestion results.
                if isinstance(raw_ingestion, dict):
                    # Save the structured indexing result for later retrieval.
                    ingestion_result = raw_ingestion
                # Show how many chunks were added to the index.
                print(f"[SELECTION] ingested chunks="
                      f"{ingestion_result.get('chunks_inserted', 0)}")
            except Exception as exc:
                # Return an explicit error if indexing fails.
                print(f"[SELECTION] ingestion failed: {exc}")
                # Return the indexing failure so retrieval does not run on missing chunks.
                return {
                    "selected_papers": selected_papers,
                    "processed_papers": self.merge_unique_papers(
                        existing_processed, scraped_papers
                    ),
                    "failed_papers": failed_papers,
                    "workflow_status": "freshness_ingestion_failed",
                    "error": str(exc),
                    "messages": [AIMessage(content=(
                        f"Ingestion failed: {str(exc)}"
                    ))],
                }

        # Keep earlier paper choices when adding the new ones.
        # Combine old and new selections without duplicates.
        all_selected = self.merge_unique_papers(existing_selected, selected_papers)
        # Combine old and newly processed records without duplicates.
        all_processed = self.merge_unique_papers(existing_processed, scraped_papers)

        # Carry existing chunk counts forward and add counts from this ingestion.
        existing_ingested = dict(state.get("ingested_paper_chunks") or {})
        # Merge newly indexed chunk counts with the conversation's existing counts.
        existing_ingested.update(
            ingestion_result.get("paper_chunk_counts") or {}
        )

        # Summarize preparation results for the user.
        completion_message = (
            "### Paper preparation completed\n\n"
            f"- Newly selected papers: {len(selected_papers)}\n"
            f"- Total selected: {len(all_selected)}\n"
            f"- Newly scraped: {scraped_count}\n"
            f"- Failed scraping: {failed_count}\n"
            f"- Chunks inserted: {ingestion_result.get('chunks_inserted', 0)}\n\n"
            "Proceeding to retrieve relevant content."
        )

        # Log the final number of selected and processed papers.
        print(f"[SELECTION] DONE — total selected={len(all_selected)}, "
              f"processed={len(all_processed)}")

        # Save paper state and send the graph to academic retrieval.
        return {
            "selected_papers": all_selected,
            "processed_papers": all_processed,
            "failed_papers": failed_papers,
            "ingested_paper_chunks": existing_ingested,
            "workflow_status": "freshness_complete",
            "next_agent": "retriever_agent",
            "messages": [AIMessage(content=completion_message)],
        }

def create_freshness_selection_node(llm, query_expansion):
    return FreshnessSelectionAgent(llm, query_expansion)

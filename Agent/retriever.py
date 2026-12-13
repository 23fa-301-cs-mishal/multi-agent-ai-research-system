
from Agent.node import AgentNode, PauseController
import re

import Tools.academic_rag as academic_rag

from langchain_core.messages import AIMessage

from Tools.agent_tools import (
    selected_url_retriever,
    academic_rag_statistics,
    scrape_selected_papers,
    ingest_academic_papers,
)

from Tools.query_expansion import reset_query_expansion_count


class RetrieverAgent(AgentNode):
    def __init__(self, llm, query_expansion):
        super().__init__(
            "retriever", llm=llm, query_expansion=query_expansion
        )

    def get_paper_identity(self, paper):
        """Return a stable OpenAlex, DOI, paper-ID, or title key."""
        metadata = paper.get("metadata") or paper
        openalex_id = metadata.get("openalex_id")
        if openalex_id:
            return f"openalex:{str(openalex_id).strip().lower()}"
        doi = metadata.get("doi")
        if doi:
            doi = str(doi).strip().lower()
            for prefix in (
                "https://doi.org/", "http://doi.org/",
                "https://dx.doi.org/", "http://dx.doi.org/", "doi:",
            ):
                if doi.startswith(prefix):
                    doi = doi[len(prefix):]
                    break
            doi = doi.rstrip("/")
            if doi:
                return f"doi:{doi}"
        paper_id = metadata.get("paper_id")
        if paper_id:
            return str(paper_id)
        return str(metadata.get("title") or "").strip().lower()


    def prepare_requested_papers(self, state):
        requested_numbers = state.get("requested_paper_numbers") or []
        if not requested_numbers:
            return {}, ""

        candidates = state.get("research_papers") or []
        requested_papers = []
        for value in requested_numbers:
            if isinstance(value, bool):
                continue
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if 1 <= number <= len(candidates):
                paper = candidates[number - 1]
                if isinstance(paper, dict):
                    requested_papers.append(paper)

        unique_requested = []
        requested_ids = set()
        for paper in requested_papers:
            identity = self.get_paper_identity(paper)
            if identity and identity not in requested_ids:
                requested_ids.add(identity)
                unique_requested.append(paper)
        requested_papers = unique_requested
        if not requested_papers:
            return {}, (
                "I couldn't identify that paper in this conversation's earlier "
                "candidate list. Please provide its title or DOI."
            )

        processed_papers = state.get("processed_papers") or []
        processed_ids = {
            self.get_paper_identity(paper)
            for paper in processed_papers
            if isinstance(paper, dict)
        }
        to_scrape = [
            paper for paper in requested_papers
            if self.get_paper_identity(paper) not in processed_ids
        ]

        scraped_papers = []
        ingestion_result = {}
        if to_scrape:
            try:
                scrape_result = PauseController.invoke_tool_with_pause(scrape_selected_papers,
                    {"papers": to_scrape}
                )
            except Exception as error:
                return {}, (
                    "I couldn't retrieve the requested paper's full text, so I "
                    f"can't make a source-grounded comparison: {error}"
                )
            if not isinstance(scrape_result, dict):
                return {}, "Paper scraping returned an invalid result."

            scraped_papers = scrape_result.get("scraped_papers") or []
            failed_papers = scrape_result.get("failed_papers") or []
            if not isinstance(scraped_papers, list) or not isinstance(failed_papers, list):
                return {}, "Paper scraping returned an invalid result."

            if failed_papers or len(scraped_papers) != len(to_scrape):
                failed_titles = [
                    str(failure.get("title") or "Unknown paper")
                    for failure in failed_papers
                    if isinstance(failure, dict)
                ]
                if not failed_titles:
                    scraped_ids = {
                        self.get_paper_identity(paper)
                        for paper in scraped_papers
                        if isinstance(paper, dict)
                    }
                    failed_titles = [
                        str((paper.get("metadata") or paper).get("title") or "Unknown paper")
                        for paper in to_scrape
                        if self.get_paper_identity(paper) not in scraped_ids
                    ]
                titles = ", ".join(failed_titles) or "the requested paper"
                return {}, (
                    f"I couldn't extract full text for {titles}, so I can't "
                    "make a reliable comparison. Please choose another listed "
                    "paper or provide a readable PDF."
                )

            try:
                ingestion_result = PauseController.invoke_tool_with_pause(ingest_academic_papers,
                    {"scraped_papers": scraped_papers}
                )
            except Exception as error:
                return {}, (
                    "The requested paper was scraped but couldn't be added to "
                    f"retrieval, so I can't compare its evidence: {error}"
                )
            if not isinstance(ingestion_result, dict):
                return {}, "Paper ingestion returned an invalid result."

            try:
                failed_count = int(ingestion_result.get("failed", 0))
                skipped_count = int(ingestion_result.get("skipped", 0))
                processed_count = int(ingestion_result.get("processed", 0))
            except (TypeError, ValueError):
                return {}, "Paper ingestion returned invalid counts."
            if failed_count or not (processed_count or skipped_count):
                return {}, (
                    "The requested paper was scraped but its text could not be "
                    "indexed for comparison."
                )

        updated_selected = []
        selected_ids = set()
        for paper in (state.get("selected_papers") or []) + requested_papers:
            if not isinstance(paper, dict):
                continue
            identity = self.get_paper_identity(paper)
            if identity and identity not in selected_ids:
                selected_ids.add(identity)
                updated_selected.append(paper)

        updated_processed = []
        processed_seen = set()
        for paper in processed_papers + scraped_papers:
            if not isinstance(paper, dict):
                continue
            identity = self.get_paper_identity(paper)
            if identity and identity not in processed_seen:
                processed_seen.add(identity)
                updated_processed.append(paper)
        updated_ingested = dict(state.get("ingested_paper_chunks") or {})
        updated_ingested.update(
            ingestion_result.get("paper_chunk_counts") or {}
        )
        return {
            "selected_papers": updated_selected,
            "processed_papers": updated_processed,
            "ingested_paper_chunks": updated_ingested,
        }, ""


    def build_retrieval_result(
        self, state, retrieval_statistics, paper_statistics, chunk_statistics,
        thread_id, retrieval_query, original_query, retrieval_mode,
        selected_urls, statistics_report,
    ):
        """Build all paper/chunk metadata and retrieval statistics together."""
        metadata_map = {}
        for paper in (
            (state.get("selected_papers") or [])
            + (state.get("processed_papers") or [])
        ):
            if not isinstance(paper, dict):
                continue
            metadata = paper.get("metadata") or paper
            paper_id = self.get_paper_identity(metadata)
            if paper_id:
                metadata_map[paper_id] = dict(metadata)
            openalex_id = metadata.get("openalex_id")
            if openalex_id:
                metadata_map[
                    f"openalex:{str(openalex_id).strip().lower()}"
                ] = dict(metadata)

        retrieved_papers = []
        for paper in paper_statistics:
            paper_id = str(paper.get("paper_id") or "")
            original = dict(metadata_map.get(paper_id) or {})
            doi_identity = self.get_paper_identity({"doi": paper.get("doi")})
            if not original and doi_identity.startswith("doi:"):
                original = dict(metadata_map.get(doi_identity) or {})
            openalex_id = paper.get("openalex_id")
            if not original and openalex_id:
                key = f"openalex:{str(openalex_id).strip().lower()}"
                original = dict(metadata_map.get(key) or {})
            combined = dict(original)
            combined.update({
                "paper_id": paper.get("paper_id"),
                "average_relevance_score": paper.get(
                    "average_relevance_score", paper.get("average_score", 0.0)
                ),
                "total_retrieved_chunks": paper.get("total_retrieved_chunks", 0),
                "openalex_relevance_score": paper.get(
                    "openalex_relevance_score",
                    original.get("relevance_score", 0.0),
                ),
            })
            for key in (
                "title", "authors", "year", "journal", "volume", "doi",
                "source_url",
            ):
                if not combined.get(key):
                    combined[key] = paper.get(key)
            retrieved_papers.append(combined)

        papers_by_id = {
            str(paper.get("paper_id")): paper
            for paper in retrieved_papers if paper.get("paper_id")
        }
        retrieved_chunks = []
        for chunk in chunk_statistics:
            paper_id = str(chunk.get("paper_id") or "")
            retrieved_chunks.append({
                "content": chunk.get("chunk_text", ""),
                "metadata": {
                    "chunk_id": chunk.get("chunk_id"),
                    "source": chunk.get("source_url"),
                    "thread_id": thread_id,
                    "paper_metadata": dict(papers_by_id.get(paper_id, {})),
                    "raw_cross_encoder_score": chunk.get("raw_cross_encoder_score"),
                    "normalized_score": chunk.get("normalized_score"),
                },
                "relevance_score": float(chunk.get("normalized_score") or 0.0),
            })

        chunk_scores = []
        for chunk in chunk_statistics:
            try:
                chunk_scores.append(float(chunk.get("normalized_score") or 0.0))
            except (TypeError, ValueError):
                continue
        chunks_avg = sum(chunk_scores) / len(chunk_scores) if chunk_scores else 0.0
        try:
            expected_count = int(len(selected_urls) or 0)
        except (TypeError, ValueError):
            expected_count = 0
        paper_coverage = (
            min(len(retrieved_papers) / expected_count, 1.0)
            if expected_count > 0 else 0.0
        )
        years = []
        for paper in retrieved_papers:
            try:
                year = int(paper.get("year") or 0)
                if year > 0:
                    years.append(year)
            except (TypeError, ValueError):
                continue
        research_metrics = {
            "total_papers": len(retrieved_papers),
            "total_chunks": len(chunk_statistics),
            "chunks_avg": chunks_avg,
            "paper_coverage": paper_coverage,
            "quality_score": 10 * ((2 / 3) * chunks_avg + (1 / 3) * paper_coverage),
            "year_range": (
                f"{min(years)}-{max(years)}" if years else "Not available"
            ),
            "earliest_year": min(years) if years else None,
            "latest_year": max(years) if years else None,
        }

        collection_statistics = {
            "total_stored_chunks": None,
            "total_unique_stored_papers": None,
            "average_collection_openalex_score": None,
        }
        if isinstance(statistics_report, str):
            for key, pattern in {
                "total_stored_chunks": r"Total Stored Chunks:\s*(\d+)",
                "total_unique_stored_papers": r"Total Unique Stored Papers:\s*(\d+)",
                "average_collection_openalex_score": (
                    r"Average OpenAlex Relevance Score:\s*([\d.]+)"
                ),
            }.items():
                match = re.search(pattern, statistics_report)
                if match:
                    value = match.group(1)
                    collection_statistics[key] = ( # type: ignore
                        float(value)
                        if key == "average_collection_openalex_score"
                        else int(value)
                    )

        academic_statistics = {
            "query": retrieval_query,
            "original_query": original_query,
            "thread_id": thread_id,
            "retrieval_mode": retrieval_mode,
            "ann_count": retrieval_statistics.get("ann_count", 0),
            "bm25_count": retrieval_statistics.get("bm25_count", 0),
            "rrf_count": retrieval_statistics.get("rrf_count", 0),
            "final_count": retrieval_statistics.get("final_count", 0),
            **research_metrics,
            **collection_statistics,
            "papers": retrieved_papers,
            "chunks": retrieved_chunks,
            "statistics_report": statistics_report,
        }
        return retrieved_papers, retrieved_chunks, research_metrics, academic_statistics

    # Return status for the graph to choose the next step.
    def __call__(self, state):
        query_expansion = self._dependencies["query_expansion"]
        # Find the active question from the fields available in workflow state.
        original_query = (
            state.get("query") or state.get("original_query")
            or state.get("user_message") or ""
        ).strip()
        # Read conversation identity so statistics are tied to the correct request.
        thread_id = str(state.get("thread_id") or "")
        # Read the expected output style to choose strict or fallback behavior.
        output_mode = state.get("output_mode", "answer")

        # An empty query cannot produce useful results.
        if not original_query:
            # Return a failure state without calling retrieval tools.
            return {
                "workflow_status": "retrieval_failed",
                "error": "Research query is missing.",
                "next_agent": "freshness_selection",
                "messages": [AIMessage(content=(
                    "I couldn't retrieve research because the query is missing."
                ))],
            }

        paper_state_updates, requested_paper_error = self.prepare_requested_papers(
            state
        )
        if requested_paper_error:
            return {
                **paper_state_updates,
                "answer": requested_paper_error,
                "error": requested_paper_error,
                "workflow_status": "requested_paper_unavailable",
                "next_agent": "end",
                "messages": [AIMessage(content=requested_paper_error)],
            }

        # Load the papers the user approved for this search.
        selected_papers = (
            paper_state_updates.get("selected_papers")
            or state.get("selected_papers", [])
            or []
        )
        requested_paper_ids = set()
        if (
            state.get("report_paper_scope") == "requested_only"
            and state.get("requested_paper_numbers")
        ):
            candidates = state.get("research_papers") or []
            for value in state.get("requested_paper_numbers") or []:
                try:
                    number = int(value)
                except (TypeError, ValueError):
                    continue
                if 1 <= number <= len(candidates):
                    identity = self.get_paper_identity(candidates[number - 1])
                    if identity:
                        requested_paper_ids.add(identity)
            if requested_paper_ids:
                selected_papers = [
                    paper for paper in selected_papers
                    if isinstance(paper, dict)
                    and self.get_paper_identity(paper) in requested_paper_ids
                ]
        retrieval_state = {**state, **paper_state_updates}

        # Reports need selected sources; short answers can use general knowledge.
        if not selected_papers:
            # Request paper selection when a report has no approved sources.
            if output_mode == "report":
                # Send ordinary questions to answer generation without academic retrieval.
                return {
                    "workflow_status": "retrieval_failed",
                    "error": "No papers have been selected for report generation.",
                    "next_agent": "freshness_selection",
                    "messages": [AIMessage(content=(
                        "I need you to select papers first before I can "
                        "generate a report."
                    ))],
                }
            # Report a missing query so the graph can ask for usable input.
            return {
                "workflow_status": "retrieval_fallback",
                "next_agent": "combined_answer",
                "messages": [AIMessage(content=(
                    "Let me answer that from general knowledge."
                ))],
            }

        # Search only selected papers so citations match the user's choice.
        # Identify extraction links that belong to the selected papers.
        retrieval_mode = "selected_papers_only"
        # Collect unique extraction URLs from the selected papers.
        scoped_processed_papers = retrieval_state.get("processed_papers", []) or []
        if requested_paper_ids:
            scoped_processed_papers = [
                paper for paper in scoped_processed_papers
                if isinstance(paper, dict)
                and self.get_paper_identity(paper) in requested_paper_ids
            ]
        selected_urls = []
        for paper in scoped_processed_papers:
            metadata = paper.get("metadata") or paper
            url = metadata.get("extraction_pdf_url")
            if isinstance(url, str) and url.strip() and url.strip() not in selected_urls:
                selected_urls.append(url.strip())
        # Ask for more usable paper links if the selected set cannot be searched.
        if not selected_urls:
            # Ask for more selected papers when a report has no source list.
            return {
                **paper_state_updates,
                "workflow_status": "retrieval_failed",
                "error": "No extraction PDF URLs available.",
                "next_agent": "freshness_selection",
                "messages": [AIMessage(content=(
                    "I couldn't retrieve from your selected papers "
                    "because their extraction URLs are unavailable."
                ))],
            }
        # Use the selected-URL tool to keep retrieval within the approved sources.
        retrieval_tool = selected_url_retriever

        # Load previous query variants to avoid redundant expansion.
        previous_queries = list(state.get("search_queries") or [])
        # Expand the question before searching when a useful variant is available.
        selected_paper_titles = []
        for paper in selected_papers:
            if not isinstance(paper, dict):
                continue
            metadata = paper.get("metadata") or paper
            title = metadata.get("title") if isinstance(metadata, dict) else None
            if (
                isinstance(title, str)
                and title.strip()
                and title.strip() not in selected_paper_titles
            ):
                selected_paper_titles.append(title.strip())

        expansion_thread_id = str(thread_id or "default")
        reset_query_expansion_count(expansion_thread_id)
        previous_queries = list(previous_queries or [])
        if original_query and original_query not in previous_queries:
            previous_queries.append(original_query)
        retrieval_query = original_query
        expansion_ok = False
        try:
            response = PauseController.invoke_tool_with_pause(
                query_expansion,
                {
                    "original_topic": original_query,
                    "previous_queries": previous_queries,
                    "selected_paper_titles": selected_paper_titles,
                },
                config={"configurable": {"thread_id": expansion_thread_id}},
            )
            content = getattr(response, "content", response)
            if isinstance(content, str):
                expanded_text = content.strip()
            elif isinstance(content, list):
                expanded_text = "\n".join(
                    str(item["text"])
                    for item in content
                    if isinstance(item, dict) and item.get("text")
                ).strip()
            else:
                expanded_text = str(content).strip()
            expanded_text = expanded_text.strip().strip('"').strip("'")
            invalid_expansions = (
                "maximum of 3 query expansions",
                "unable to generate an improved query",
            )
            if expanded_text and not any(
                marker in expanded_text.lower()
                for marker in invalid_expansions
            ):
                retrieval_query = expanded_text
                expansion_ok = True
        except Exception as exc:
            print(f"[QUERY EXPANSION] invoke failed: {exc}")

        # Log the query that will be sent to retrieval.
        if expansion_ok and retrieval_query.strip() != original_query.strip():
            # Show the original topic before query expansion.
            print(f"[QUERY EXPANSION] original: {original_query!r}")
            # Show the expanded topic that will be searched.
            print(f"[QUERY EXPANSION] expanded: {retrieval_query!r}")
        else:
            # Explain that retrieval will use the unchanged user query.
            print(f"[QUERY EXPANSION] skipped — using original: {original_query!r}")
            # Keep the original query when expansion did not help.
            retrieval_query = original_query

        # Bundle search parameters with the current conversation identity.
        retrieval_args = {
            "query": retrieval_query,
            "selected_urls": selected_urls,
            "thread_id": thread_id,
        }

        # Preserve failures so the user can choose other papers.
        try:
            # Search the selected papers for relevant chunks.
            retrieval_result = PauseController.invoke_tool_with_pause(
                retrieval_tool, retrieval_args
            )
            # Normalize unusual tool output before storing it as context.
            if not isinstance(retrieval_result, str):
                # Convert non-text tool output before storing the context.
                retrieval_result = str(retrieval_result)
        except Exception as exc:
            # Return tool errors as workflow state rather than hiding them.
            return {
                **paper_state_updates,
                "workflow_status": "retrieval_failed",
                "error": str(exc),
                "next_agent": "freshness_selection",
                "messages": [AIMessage(content=(
                    f"Academic retrieval failed: {str(exc)}"
                ))],
            }

        # Fetch collection statistics for reporting and evaluation.
        try:
            # Fetch collection statistics for the retrieval summary.
            statistics_report = PauseController.invoke_tool_with_pause(academic_rag_statistics,
                {"thread_id": thread_id}
            )
            # Convert statistics output to text for later parsing.
            statistics_report = str(statistics_report)
        except Exception as exc:
            # Keep retrieval usable even if optional statistics are unavailable.
            statistics_report = f"Statistics failed: {exc}"

        # Load per-thread retrieval details only when they match this query.
        retrieval_statistics = academic_rag.academic_rag_service.get_retrieval_statistics(
            thread_id
        )
        if (
            not isinstance(retrieval_statistics, dict)
            or str(retrieval_statistics.get("query", "")).strip()
            != retrieval_query.strip()
        ):
            retrieval_statistics = {}

        # Log search parameters and the number of returned chunks.
        print("\n========== ACADEMIC RETRIEVAL DEBUG ==========")
        # Record the query as originally asked.
        print("[ORIGINAL QUERY]:", repr(original_query))
        # Record the final query sent to retrieval.
        print("[RETRIEVAL QUERY]:", repr(retrieval_query))
        # Identify the conversation whose retrieval data is being inspected.
        print("[THREAD ID]:", repr(thread_id))
        # Confirm that search was limited to user-selected papers.
        print("[RETRIEVAL MODE]:", retrieval_mode)
        # Show how many chunks are available for answer construction.
        print("[CHUNK STATISTICS COUNT]:", len(retrieval_statistics.get("chunks", [])))
        # Close the retrieval debug block.
        print("==============================================\n")

        # Separate chunk and paper records for metadata enrichment.
        chunk_statistics = retrieval_statistics.get("chunks", [])
        # Load paper-level scores for metadata enrichment.
        paper_statistics = retrieval_statistics.get("papers", [])

        # Reports need enough evidence; short answers may fall back to general knowledge.
        if not chunk_statistics:
            # Return an insufficient-evidence state so reports can request more papers.
            if output_mode == "report":
                # Fall back to a general answer when an ordinary question has no chunks.
                return {
                    **paper_state_updates,
                    "query": retrieval_query,
                    "retrieval_query": retrieval_query,
                    "retrieved_context": retrieval_result,
                    "retrieved_chunks": [],
                    "academic_rag_statistics": {
                        "query": retrieval_query,
                        "original_query": original_query,
                        "thread_id": thread_id,
                        "retrieval_mode": retrieval_mode,
                        "statistics_report": statistics_report,
                    },
                    "workflow_status": "retrieval_insufficient",
                    "next_agent": "freshness_selection",
                    "messages": [AIMessage(content=(
                        "I couldn't find enough relevant content to "
                        "generate the requested report. Please select "
                        "additional papers."
                    ))],
                }
            # Let reports request more evidence when no chunks were retrieved.
            return {
                **paper_state_updates,
                "query": retrieval_query,
                "retrieval_query": retrieval_query,
                "retrieved_context": retrieval_result,
                "retrieved_chunks": [],
                "academic_rag_statistics": {
                    "query": retrieval_query,
                    "original_query": original_query,
                    "thread_id": thread_id,
                    "retrieval_mode": retrieval_mode,
                    "statistics_report": statistics_report,
                },
                "workflow_status": "retrieval_fallback",
                "next_agent": "combined_answer",
                "messages": [AIMessage(content=(
                    "I couldn't find relevant content. "
                    "Let me answer from general knowledge."
                ))],
            }

        # Restore full paper metadata for sources present in retrieval statistics.
        (
            retrieved_papers,
            retrieved_chunks,
            research_metrics,
            academic_statistics,
        ) = self.build_retrieval_result(
            retrieval_state,
            retrieval_statistics,
            paper_statistics,
            chunk_statistics,
            thread_id,
            retrieval_query,
            original_query,
            retrieval_mode,
            selected_urls,
            statistics_report,
        )
        # Prepare a short status message for the user.
        summary = (
            "### Academic Retrieval Completed\n\n"
            f"- Retrieval mode: {retrieval_mode}\n"
            f"- Retrieved papers: {research_metrics['total_papers']}\n"
            f"- Retrieved chunks: {research_metrics['total_chunks']}\n"
            f"- Publication year range: {research_metrics['year_range']}\n"
            f"- Report quality: {research_metrics['quality_score']:.2f}/10\n"
        )

        # Log completion and result sizes for troubleshooting.
        print("\n[RETRIEVER FINAL STATUS]: retrieval_complete")
        # Show which agent will receive the retrieval result.
        print("[RETRIEVER NEXT AGENT]: combined_answer")
        # Report how many papers contributed evidence.
        print("[RETRIEVED PAPERS]:", len(retrieved_papers))
        # Report how many evidence chunks were retrieved.
        print("[RETRIEVED CHUNKS]:", len(retrieved_chunks))

        # Return retrieved text, source metadata, and scores to the next agent.
        return {
            **paper_state_updates,
            "query": retrieval_query,
            "retrieval_query": retrieval_query,
            "retrieved_context": retrieval_result,
            "retrieved_chunks": retrieved_chunks,
            "report_selected_papers": selected_papers,
            "academic_rag_statistics": academic_statistics,
            "chunks_avg": research_metrics["chunks_avg"],
            "paper_coverage": research_metrics["paper_coverage"],
            "quality_score": research_metrics["quality_score"],
            "workflow_status": "retrieval_complete",
            "next_agent": "combined_answer",
            "messages": [AIMessage(content=summary)],
        }
def create_retriever_node(llm, query_expansion):
    return RetrieverAgent(llm, query_expansion)
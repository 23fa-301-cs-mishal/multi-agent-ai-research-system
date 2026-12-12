
from Agent.node import AgentNode
import re
from typing import Any

import Tools.academic_rag as academic_rag

from langchain_core.messages import AIMessage

from Tools.agent_tools import (
    selected_url_retriever,
    academic_rag_statistics,
    scrape_selected_papers,
    ingest_academic_papers,
)

from Tools.query_expansion import reset_query_expansion_count


def get_metadata(paper):
    # Handle both wrapped and flat paper records.
    return paper.get("metadata") or paper


def normalize_doi(doi):
    # Normalize DOI values so records can be matched.
    if not doi:
        return ""
    doi = str(doi).strip().lower()
    for prefix in (
        "https://doi.org/", "http://doi.org/",
        "https://dx.doi.org/", "http://dx.doi.org/", "doi:",
    ):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.rstrip("/")


def get_paper_identity(metadata):
    # Use stable IDs to avoid duplicates when titles differ.
    openalex_id = metadata.get("openalex_id")
    if openalex_id:
        return f"openalex:{str(openalex_id).strip().lower()}"
    doi = normalize_doi(metadata.get("doi"))
    if doi:
        return f"doi:{doi}"
    paper_id = metadata.get("paper_id")
    if paper_id:
        return str(paper_id)
    return str(metadata.get("title") or "").strip().lower()


def build_original_metadata_map(state):
    # Keep search metadata when retrieval results only include IDs.
    metadata_map = {}
    papers = (
        (state.get("selected_papers") or [])
        + (state.get("processed_papers") or [])
    )
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        metadata = get_metadata(paper)
        identity = get_paper_identity(metadata)
        if identity:
            metadata_map[identity] = dict(metadata)
        doi = normalize_doi(metadata.get("doi"))
        if doi:
            metadata_map[f"doi:{doi}"] = dict(metadata)
        openalex_id = metadata.get("openalex_id")
        if openalex_id:
            metadata_map[
                f"openalex:{str(openalex_id).strip().lower()}"
            ] = dict(metadata)
    return metadata_map


def get_original_metadata(paper_statistics, metadata_map):
    # Try multiple IDs because stored records may omit some fields.
    paper_id = str(paper_statistics.get("paper_id") or "")
    if paper_id in metadata_map:
        return dict(metadata_map[paper_id])
    doi = normalize_doi(paper_statistics.get("doi"))
    if doi and f"doi:{doi}" in metadata_map:
        return dict(metadata_map[f"doi:{doi}"])
    openalex_id = paper_statistics.get("openalex_id")
    if openalex_id:
        key = f"openalex:{str(openalex_id).strip().lower()}"
        if key in metadata_map:
            return dict(metadata_map[key])
    return {}


def get_selected_extraction_urls(state):
    # Search only papers the user selected.
    processed_papers = state.get("processed_papers", []) or []
    urls = []
    for paper in processed_papers:
        metadata = get_metadata(paper)
        url = metadata.get("extraction_pdf_url")
        if url and isinstance(url, str):
            url = url.strip()
            if url and url not in urls:
                urls.append(url)
    return urls


def merge_unique_papers(existing, additions):
    merged = []
    seen = set()
    for paper in list(existing or []) + list(additions or []):
        if not isinstance(paper, dict):
            continue
        identity = get_paper_identity(get_metadata(paper))
        if not identity or identity in seen:
            continue
        seen.add(identity)
        merged.append(paper)
    return merged


def prepare_requested_papers(state):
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

    requested_papers = merge_unique_papers([], requested_papers)
    if not requested_papers:
        return {}, (
            "I couldn't identify that paper in this conversation's earlier "
            "candidate list. Please provide its title or DOI."
        )

    processed_papers = state.get("processed_papers") or []
    processed_ids = {
        get_paper_identity(get_metadata(paper))
        for paper in processed_papers
        if isinstance(paper, dict)
    }
    to_scrape = [
        paper for paper in requested_papers
        if get_paper_identity(get_metadata(paper)) not in processed_ids
    ]

    scraped_papers = []
    ingestion_result = {}
    if to_scrape:
        try:
            scrape_result = scrape_selected_papers.invoke(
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
                    get_paper_identity(get_metadata(paper))
                    for paper in scraped_papers
                    if isinstance(paper, dict)
                }
                failed_titles = [
                    str(get_metadata(paper).get("title") or "Unknown paper")
                    for paper in to_scrape
                    if get_paper_identity(get_metadata(paper)) not in scraped_ids
                ]
            titles = ", ".join(failed_titles) or "the requested paper"
            return {}, (
                f"I couldn't extract full text for {titles}, so I can't "
                "make a reliable comparison. Please choose another listed "
                "paper or provide a readable PDF."
            )

        try:
            ingestion_result = ingest_academic_papers.invoke(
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

    updated_selected = merge_unique_papers(
        state.get("selected_papers") or [], requested_papers
    )
    updated_processed = merge_unique_papers(
        processed_papers, scraped_papers
    )
    updated_ingested = dict(state.get("ingested_paper_chunks") or {})
    updated_ingested.update(
        ingestion_result.get("paper_chunk_counts") or {}
    )
    return {
        "selected_papers": updated_selected,
        "processed_papers": updated_processed,
        "ingested_paper_chunks": updated_ingested,
    }, ""


def get_current_retrieval_data(query, thread_id):
    # Ignore old statistics to keep concurrent conversations separate.
    statistics = academic_rag.CURRENT_RETRIEVAL_STATISTICS
    if not isinstance(statistics, dict):
        return {}
    thread_statistics = statistics.get(thread_id or "default", {})
    if not isinstance(thread_statistics, dict):
        return {}
    if str(thread_statistics.get("query", "")).strip() != query.strip():
        return {}
    return thread_statistics


def build_retrieved_papers(paper_statistics, metadata_map):
    # Keep paper details and retrieval scores together for citations.
    retrieved_papers = []
    for paper in paper_statistics:
        original_metadata = get_original_metadata(paper, metadata_map)
        combined_metadata = dict(original_metadata)
        combined_metadata.update({
            "paper_id": paper.get("paper_id"),
            "average_relevance_score": paper.get(
                "average_relevance_score", paper.get("average_score", 0.0)
            ),
            "total_retrieved_chunks": paper.get("total_retrieved_chunks", 0),
            "openalex_relevance_score": paper.get(
                "openalex_relevance_score",
                original_metadata.get("relevance_score", 0.0),
            ),
        })
        for key in ("title", "authors", "year", "journal",
                    "volume", "doi", "source_url"):
            if key not in combined_metadata or not combined_metadata[key]:
                combined_metadata[key] = paper.get(key)
        retrieved_papers.append(combined_metadata)
    return retrieved_papers


def build_retrieved_chunks(chunk_statistics, retrieved_papers, thread_id):
    # Keep each chunk linked to its paper and conversation.
    papers_by_id = {
        str(paper.get("paper_id")): paper
        for paper in retrieved_papers if paper.get("paper_id")
    }
    retrieved_chunks = []
    for chunk in chunk_statistics:
        paper_id = str(chunk.get("paper_id") or "")
        paper_metadata = papers_by_id.get(paper_id, {})
        chunk_metadata = {
            "chunk_id": chunk.get("chunk_id"),
            "source": chunk.get("source_url"),
            "thread_id": thread_id,
            "paper_metadata": dict(paper_metadata),
            "raw_cross_encoder_score": chunk.get("raw_cross_encoder_score"),
            "normalized_score": chunk.get("normalized_score"),
        }
        retrieved_chunks.append({
            "content": chunk.get("chunk_text", ""),
            "metadata": chunk_metadata,
            "relevance_score": float(chunk.get("normalized_score") or 0.0),
        })
    return retrieved_chunks


def calculate_research_metrics(papers, chunks):
    # Calculate quality metrics even when some source scores are missing.
    total_papers = len(papers)
    total_chunks = len(chunks)
    paper_scores = []
    for paper in papers:
        score = paper.get(
            "openalex_relevance_score", paper.get("relevance_score")
        )
        try:
            if score is not None:
                paper_scores.append(float(score))
        except (TypeError, ValueError):
            continue
    chunk_scores = []
    for chunk in chunks:
        try:
            chunk_scores.append(float(chunk.get("normalized_score") or 0.0))
        except (TypeError, ValueError):
            continue
    papers_avg = sum(paper_scores) / len(paper_scores) if paper_scores else 0.0
    chunks_avg = sum(chunk_scores) / len(chunk_scores) if chunk_scores else 0.0
    paper_coverage = min(total_papers / 10, 1.0)
    quality_score = 10 * (
        0.4 * papers_avg + 0.4 * chunks_avg + 0.2 * paper_coverage
    )
    years = []
    for paper in papers:
        try:
            year = int(paper.get("year") or 0)
            if year > 0:
                years.append(year)
        except (TypeError, ValueError):
            continue
    year_range = f"{min(years)}–{max(years)}" if years else "Not available"
    return {
        "total_papers": total_papers,
        "total_chunks": total_chunks,
        "papers_avg": papers_avg,
        "chunks_avg": chunks_avg,
        "paper_coverage": paper_coverage,
        "quality_score": quality_score,
        "year_range": year_range,
        "earliest_year": min(years) if years else None,
        "latest_year": max(years) if years else None,
    }


def parse_collection_statistics(report):
    # Read collection totals when the statistics report includes them.
    result = {
        "total_stored_chunks": None,
        "total_unique_stored_papers": None,
        "average_collection_openalex_score": None,
    }
    if not isinstance(report, str):
        return result
    patterns = {
        "total_stored_chunks": r"Total Stored Chunks:\s*(\d+)",
        "total_unique_stored_papers": r"Total Unique Stored Papers:\s*(\d+)",
        "average_collection_openalex_score": (
            r"Average OpenAlex Relevance Score:\s*([\d.]+)"
        ),
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, report)
        if match:
            value = match.group(1)
            if key == "average_collection_openalex_score":
                result[key] = float(value) # type: ignore
            else:
                result[key] = int(value) # type: ignore
    return result


def expand_query_for_retrieval(query_expansion, original_query, previous_queries):
    # Use an expanded query when available; otherwise keep the user's query.
    try:
        reset_query_expansion_count()
    except Exception:
        pass
    previous = list(previous_queries or [])
    if original_query and original_query not in previous:
        previous.append(original_query)
    try:
        response = query_expansion.invoke({
            "original_topic": original_query,
            "previous_queries": previous,
        })
    except Exception as exc:
        print(f"[QUERY EXPANSION] invoke failed: {exc}")
        return original_query, False
    content = getattr(response, "content", response)
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
        text = "\n".join(parts).strip()
    else:
        text = str(content).strip()
    text = text.strip().strip('"').strip("'")
    bad = ("maximum of 3 query expansions", "unable to generate an improved query")
    lower = text.lower()
    if not text or any(m in lower for m in bad):
        return original_query, False
    return text, True


class RetrieverAgent(AgentNode):
    def __init__(self, llm, query_expansion):
        super().__init__(
            "retriever", llm=llm, query_expansion=query_expansion
        )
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

        paper_state_updates, requested_paper_error = prepare_requested_papers(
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
        # Get selected_urls from get_selected_extraction_urls().
        selected_urls = get_selected_extraction_urls(retrieval_state)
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
        retrieval_query, expansion_ok = expand_query_for_retrieval(
            query_expansion=query_expansion,
            original_query=original_query,
            previous_queries=previous_queries,
        )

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
            retrieval_result = retrieval_tool.invoke(retrieval_args)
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
            statistics_report = academic_rag_statistics.invoke(
                {"thread_id": thread_id}
            )
            # Convert statistics output to text for later parsing.
            statistics_report = str(statistics_report)
        except Exception as exc:
            # Keep retrieval usable even if optional statistics are unavailable.
            statistics_report = f"Statistics failed: {exc}"

        # Load per-thread retrieval details only when they match this query.
        retrieval_statistics = get_current_retrieval_data(
            query=retrieval_query, thread_id=thread_id
        )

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
        metadata_map = build_original_metadata_map(retrieval_state)
        # Combine paper scores with their original search metadata.
        retrieved_papers = build_retrieved_papers(
            paper_statistics=paper_statistics, metadata_map=metadata_map,
        )
        # Attach paper details to each retrieved chunk for citations and traceability.
        retrieved_chunks = build_retrieved_chunks(
            chunk_statistics=chunk_statistics,
            retrieved_papers=retrieved_papers,
            thread_id=thread_id,
        )
        # Calculate retrieval quality values used by the report critic.
        research_metrics = calculate_research_metrics(
            papers=retrieved_papers, chunks=chunk_statistics,
        )
        # Read any saved collection totals for the final statistics.
        collection_statistics = parse_collection_statistics(statistics_report)

        # Combine query details, source records, and quality metrics in workflow state.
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
            "academic_rag_statistics": academic_statistics,
            "papers_avg": research_metrics["papers_avg"],
            "chunks_avg": research_metrics["chunks_avg"],
            "paper_coverage": research_metrics["paper_coverage"],
            "quality_score": research_metrics["quality_score"],
            "workflow_status": "retrieval_complete",
            "next_agent": "combined_answer",
            "messages": [AIMessage(content=summary)],
        }

def create_retriever_node(llm, query_expansion):
    return RetrieverAgent(llm, query_expansion)
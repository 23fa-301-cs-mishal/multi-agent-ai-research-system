import re
from typing import Any

import academic_rag

from langchain_core.messages import AIMessage

from agent_tools import (
    selected_url_retriever,
    academic_research_rag,
    academic_rag_statistics,
)

from query_expansion import reset_query_expansion_count


def get_metadata(paper):
    return paper.get("metadata") or paper


def normalize_doi(doi):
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


def user_selected_all_papers(state):
    all_papers = state.get("research_papers", []) or []
    selected_papers = state.get("selected_papers", []) or []
    if not all_papers or not selected_papers:
        return False
    if len(selected_papers) != len(all_papers):
        return False
    all_identities = {get_paper_identity(get_metadata(p)) for p in all_papers}
    selected_identities = {get_paper_identity(get_metadata(p)) for p in selected_papers}
    all_identities.discard("")
    selected_identities.discard("")
    return (
        all_identities == selected_identities
        and len(selected_identities) == len(selected_papers)
    )


def get_selected_extraction_urls(state):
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


def get_current_retrieval_data(query, thread_id):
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
                result[key] = float(value)
            else:
                result[key] = int(value)
    return result


def expand_query_for_retrieval(query_expansion, original_query, previous_queries):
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


def create_retriever_node(llm, query_expansion):

    def retriever_agent_node(state):
        original_query = (
            state.get("query") or state.get("original_query")
            or state.get("user_message") or ""
        ).strip()
        thread_id = str(state.get("thread_id") or "")
        output_mode = state.get("output_mode", "answer")

        if not original_query:
            return {
                "workflow_status": "retrieval_failed",
                "error": "Research query is missing.",
                "next_agent": "freshness_selection",
                "messages": [AIMessage(content=(
                    "I couldn't retrieve research because the query is missing."
                ))],
            }

        selected_papers = state.get("selected_papers", []) or []

        if not selected_papers:
            if output_mode == "report":
                return {
                    "workflow_status": "retrieval_failed",
                    "error": "No papers have been selected for report generation.",
                    "next_agent": "freshness_selection",
                    "messages": [AIMessage(content=(
                        "I need you to select papers first before I can "
                        "generate a report."
                    ))],
                }
            return {
                "workflow_status": "retrieval_fallback",
                "next_agent": "combined_answer",
                "messages": [AIMessage(content=(
                    "Let me answer that from general knowledge."
                ))],
            }

        all_selected = user_selected_all_papers(state)

        if all_selected:
            retrieval_mode = "all_academic_papers"
            retrieval_tool = academic_research_rag
        else:
            retrieval_mode = "selected_papers_only"
            selected_urls = get_selected_extraction_urls(state)
            if not selected_urls:
                return {
                    "workflow_status": "retrieval_failed",
                    "error": "No extraction PDF URLs available.",
                    "next_agent": "freshness_selection",
                    "messages": [AIMessage(content=(
                        "I couldn't retrieve from your selected papers "
                        "because their extraction URLs are unavailable."
                    ))],
                }
            retrieval_tool = selected_url_retriever

        previous_queries = list(state.get("search_queries") or [])
        retrieval_query, expansion_ok = expand_query_for_retrieval(
            query_expansion=query_expansion,
            original_query=original_query,
            previous_queries=previous_queries,
        )

        if expansion_ok and retrieval_query.strip() != original_query.strip():
            print(f"[QUERY EXPANSION] original: {original_query!r}")
            print(f"[QUERY EXPANSION] expanded: {retrieval_query!r}")
        else:
            print(f"[QUERY EXPANSION] skipped — using original: {original_query!r}")
            retrieval_query = original_query

        if all_selected:
            retrieval_args = {"query": retrieval_query, "thread_id": thread_id}
        else:
            retrieval_args = {
                "query": retrieval_query,
                "selected_urls": selected_urls,
                "thread_id": thread_id,
            }

        try:
            retrieval_result = retrieval_tool.invoke(retrieval_args)
            if not isinstance(retrieval_result, str):
                retrieval_result = str(retrieval_result)
        except Exception as exc:
            return {
                "workflow_status": "retrieval_failed",
                "error": str(exc),
                "next_agent": "freshness_selection",
                "messages": [AIMessage(content=(
                    f"Academic retrieval failed: {str(exc)}"
                ))],
            }

        try:
            statistics_report = academic_rag_statistics.invoke(
                {"thread_id": thread_id}
            )
            statistics_report = str(statistics_report)
        except Exception as exc:
            statistics_report = f"Statistics failed: {exc}"

        retrieval_statistics = get_current_retrieval_data(
            query=retrieval_query, thread_id=thread_id
        )

        print("\n========== ACADEMIC RETRIEVAL DEBUG ==========")
        print("[ORIGINAL QUERY]:", repr(original_query))
        print("[RETRIEVAL QUERY]:", repr(retrieval_query))
        print("[THREAD ID]:", repr(thread_id))
        print("[RETRIEVAL MODE]:", retrieval_mode)
        print("[CHUNK STATISTICS COUNT]:", len(retrieval_statistics.get("chunks", [])))
        print("==============================================\n")

        chunk_statistics = retrieval_statistics.get("chunks", [])
        paper_statistics = retrieval_statistics.get("papers", [])

        if not chunk_statistics:
            if output_mode == "report":
                return {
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
            return {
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

        metadata_map = build_original_metadata_map(state)
        retrieved_papers = build_retrieved_papers(
            paper_statistics=paper_statistics, metadata_map=metadata_map,
        )
        retrieved_chunks = build_retrieved_chunks(
            chunk_statistics=chunk_statistics,
            retrieved_papers=retrieved_papers,
            thread_id=thread_id,
        )
        research_metrics = calculate_research_metrics(
            papers=retrieved_papers, chunks=chunk_statistics,
        )
        collection_statistics = parse_collection_statistics(statistics_report)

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

        summary = (
            "### Academic Retrieval Completed\n\n"
            f"- Retrieval mode: {retrieval_mode}\n"
            f"- Retrieved papers: {research_metrics['total_papers']}\n"
            f"- Retrieved chunks: {research_metrics['total_chunks']}\n"
            f"- Publication year range: {research_metrics['year_range']}\n"
            f"- Report quality: {research_metrics['quality_score']:.2f}/10\n"
        )

        print("\n[RETRIEVER FINAL STATUS]: retrieval_complete")
        print("[RETRIEVER NEXT AGENT]: combined_answer")
        print("[RETRIEVED PAPERS]:", len(retrieved_papers))
        print("[RETRIEVED CHUNKS]:", len(retrieved_chunks))

        return {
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

    return retriever_agent_node
from dotenv import load_dotenv
from langchain_core.tools import tool
from pathlib import Path
from typing import List, Optional
import uuid

import database.Database as database_ops
from Tools.Search import search_research_papers
from Tools.scraper import download_and_extract_pdf
from Tools.Rag import document_rag_service
from Tools.query_expansion import get_current_thread_id

from Tools.academic_rag import academic_rag_service
from Agent.node import PauseController

load_dotenv(override=True)


@tool
def export_research_report(report_content: str, file_format: str) -> dict:
    """Prepare the generated research report for downloading."""
    file_format = file_format.lower().strip()
    if file_format not in ["md", "latex"]:
        raise ValueError("Choose md or latex format.")
    if not report_content.strip():
        raise ValueError("Report content is empty.")
    return {"report_content": report_content, "file_format": file_format}


@tool
def openALex_search(topic: str, limit: int = 10):
    """Search OpenAlex for research papers based on the user's topic."""
    return search_research_papers(topic=topic, limit=limit)


@tool
def search_uploaded_documents(
    query: str,
    document_ids: list[str] | None = None,
    thread_id: str | None = None,
) -> str:
    """Search uploaded documents. Optionally restrict to document IDs."""
    resolved_thread_id = str(thread_id or get_current_thread_id() or "default")
    if document_ids is None:
        return document_rag_service.retrieve_from_rag(
            query=query, thread_id=resolved_thread_id
        )
    return document_rag_service.retrieve_from_rag(
        query=query,
        thread_id=resolved_thread_id,
        document_ids=document_ids,
    )


@tool
def scraper(url: str) -> str:
    """Download a PDF from the given URL and extract its text."""
    result = download_and_extract_pdf(url)
    if not result:
        return "Unable to download or extract readable PDF content."
    return result["content"]


@tool
def scrape_selected_papers(papers: list[dict]) -> dict:
    """Scrape research papers selected by the user."""
    scraped_papers = []
    failed_papers = []

    for paper in papers:
        PauseController.pause_checkpoint()
        paper_metadata = paper.get("metadata") or paper
        title = paper_metadata.get("title", "Unknown paper")
        pdf_urls = paper_metadata.get("pdf_urls") or []

        if not pdf_urls:
            pdf_url = (
                paper_metadata.get("extraction_pdf_url")
                or paper_metadata.get("pdf_url")
            )
            if pdf_url:
                pdf_urls = [pdf_url]

        if isinstance(pdf_urls, str):
            pdf_urls = [pdf_urls]

        pdf_urls = list(dict.fromkeys(
            url for url in pdf_urls
            if isinstance(url, str) and url.strip()
        ))

        if not pdf_urls:
            failed_papers.append({
                "title": title, "reason": "No PDF URL available."
            })
            continue

        extracted_text = None
        successful_url = None
        errors = []

        for url in pdf_urls:
            PauseController.pause_checkpoint()
            try:
                result = PauseController.run_cached_operation(
                    lambda current_url=url: download_and_extract_pdf(current_url)
                )
                if not result:
                    errors.append(f"{url}: No readable text extracted.")
                    continue
                text = result.get("content")
                if not isinstance(text, str) or not text.strip():
                    errors.append(f"{url}: No readable text extracted.")
                    continue
                extracted_text = text
                successful_url = result.get("extraction_pdf_url") or url
                break
            except Exception as error:
                errors.append(f"{url}: {str(error)}")

        if not extracted_text:
            failed_papers.append({"title": title, "reason": errors})
            continue

        metadata = dict(paper_metadata)
        metadata["citation_pdf_url"] = (
            metadata.get("citation_pdf_url")
            or metadata.get("pdf_url")
            or successful_url
        )
        metadata["extraction_pdf_url"] = successful_url

        scraped_papers.append({
            "content": extracted_text,
            "metadata": metadata,
        })
        print(f"Successfully scraped: {title}")
        print(f"Extracted characters: {len(extracted_text)}")
        print(f"Extraction URL: {successful_url}")

    return {
        "scraped_papers": scraped_papers,
        "failed_papers": failed_papers,
        "scraped_count": len(scraped_papers),
        "failed_count": len(failed_papers),
    }


@tool
def selected_url_retriever(
    query: str, selected_urls: list[str], thread_id: str = ""
) -> str:
    """Retrieve academic chunks only from URLs selected by the user.

    K (final) and candidate_k (ANN + BM25) are auto-computed inside
    academic_rag from the number of selected papers that actually have
    stored chunks and their combined chunk count.
    """
    return academic_rag_service.retrieve_from_selected_urls(
        query=query,
        selected_urls=selected_urls,
        thread_id=thread_id,
    )


@tool
def ingest_academic_papers(scraped_papers: list[dict]) -> dict:
    """Store successfully scraped research papers in Academic ChromaDB."""
    if not scraped_papers:
        return {
            "processed": 0, "skipped": 0, "failed": 0,
            "chunks_inserted": 0, "paper_chunk_counts": {},
            "error": "No successfully scraped papers were provided.",
        }
    return academic_rag_service.add_academic_papers_to_rag(scraped_papers)


@tool
def academic_research_rag(query: str, thread_id: str = "") -> str:
    """Retrieve relevant research from Academic ChromaDB."""
    return academic_rag_service.retrieve_from_academic_rag(
        query=query, thread_id=thread_id, k=15, candidate_k=70
    )


@tool
def academic_rag_statistics(thread_id: str = "") -> str:
    """Return Academic ChromaDB retrieval statistics."""
    return str(
        academic_rag_service.get_academic_rag_statistics(thread_id=thread_id)
    )
def format_ieee_author(author):
    if isinstance(author, dict):
        author = (
            author.get("display_name") or author.get("name")
            or author.get("author", {}).get("display_name")
        )
    if not isinstance(author, str) or not author.strip():
        return ""
    author = author.strip()

    if "," in author:
        surname, given_names = [
            p.strip() for p in author.split(",", 1)
        ]
        name_parts = given_names.split()
    else:
        name_parts = author.split()
        if len(name_parts) == 1:
            return name_parts[0]
        surname = name_parts[-1]
        name_parts = name_parts[:-1]

    initials = []
    for name in name_parts:
        if len(name) == 2 and name.endswith("."):
            initials.append(name)
        else:
            initials.append(name[0].upper() + ".")
    return " ".join(initials) + " " + surname


def format_ieee_authors(authors):
    if not authors:
        return ""
    formatted_authors = []
    for author in authors:
        formatted = format_ieee_author(author)
        if formatted:
            formatted_authors.append(formatted)
    if not formatted_authors:
        return ""
    if len(formatted_authors) > 6:
        return formatted_authors[0] + " et al."
    if len(formatted_authors) == 1:
        return formatted_authors[0]
    if len(formatted_authors) == 2:
        return formatted_authors[0] + " and " + formatted_authors[1]
    return ", ".join(formatted_authors[:-1]) + ", and " + formatted_authors[-1]


def normalize_doi(doi):
    if not doi:
        return None
    doi = str(doi).strip()
    for prefix in (
        "https://doi.org/", "http://doi.org/",
        "https://dx.doi.org/", "http://dx.doi.org/", "doi:"
    ):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip() or None


def create_ieee_citation(paper, citation_number):
    metadata = paper.get("metadata") or paper
    title = metadata.get("title")
    year = metadata.get("year") or metadata.get("publication_year")
    journal = metadata.get("journal") or metadata.get("journal_name")
    volume = metadata.get("volume")
    issue = metadata.get("issue") or metadata.get("issue_number")
    pages = metadata.get("pages") or metadata.get("page_range")
    article_number = (
        metadata.get("article_number")
        or metadata.get("article_number_text")
    )
    doi = normalize_doi(metadata.get("doi"))
    authors = metadata.get("authors") or []
    author_text = format_ieee_authors(authors)

    citation = f"[{citation_number}] "
    if author_text:
        citation += author_text + ", "
    if title:
        citation += f'"{title}," '
    else:
        citation += '"Title unavailable," '
    if journal:
        citation += f"*{journal}*, "
    if volume:
        citation += f"vol. {volume}, "
    if issue:
        citation += f"no. {issue}, "
    if pages:
        citation += f"pp. {pages}, "
    elif article_number:
        citation += f"Art. no. {article_number}, "
    if year:
        citation += f"{year}, "
    if doi:
        citation += f"doi: {doi}. "
        citation += f"[Online]. Available: https://doi.org/{doi}"
    else:
        url = (
            metadata.get("url") or metadata.get("landing_page_url")
            or metadata.get("pdf_url")
            or metadata.get("citation_pdf_url")
        )
        if url:
            citation += f"[Online]. Available: {url}"
    return citation.rstrip(" ,")


@tool
def citation_maker(papers: list[dict]) -> str:
    """Generate numbered IEEE-style references for research papers."""
    if not papers:
        return "No paper metadata was provided."
    citations = []
    for index, paper in enumerate(papers, start=1):
        if not isinstance(paper, dict):
            continue
        citations.append(create_ieee_citation(paper, index))
    if not citations:
        return "No valid paper metadata was provided."
    return "\n\n".join(citations)


@tool
def remember_this(memory: str) -> str:
    """Save an important user preference or fact into long-term memory."""
    return database_ops.save_memory(
        thread_id=get_current_thread_id(), memory=memory
    )


@tool
def recall_memory(query: str) -> str:
    """Recall long-term memories about the user."""
    return database_ops.search_memory(
        thread_id=get_current_thread_id(), query=query
    )


tools = [
    openALex_search, search_uploaded_documents, scraper,
    export_research_report, remember_this, selected_url_retriever,
    recall_memory, citation_maker, scrape_selected_papers,
    ingest_academic_papers, academic_research_rag, academic_rag_statistics,
]

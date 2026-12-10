import os
import hashlib
from pathlib import Path
import math

from dotenv import load_dotenv

load_dotenv(override=True)

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

from sentence_transformers import CrossEncoder

BASE_DIR = Path(__file__).resolve().parent
ACADEMIC_DB_PATH = BASE_DIR / "academic_chroma_db"
ACADEMIC_DB_PATH.mkdir(parents=True, exist_ok=True)
ACADEMIC_COLLECTION_NAME = "academic_research_docs"
# ---------------------------------------------------------------------
# Dynamic retrieval budget.
#
# final_k  : how many chunks the writer receives AFTER full reranking.
#             Grows with the number of selected papers so each paper
#             can contribute ~FINAL_K_PER_URL chunks.
#
# candidate_k :tells how many chunks enter ANN and BM25. This is set to the
#                FULL pool of chunks for the selected URLs so NOTHING
#                is cut down before cross-encoder reranking. A hard
#                safety cap protects against pathological collections.
# ---------------------------------------------------------------------

# This is the smallest possible number of chunks the writer can get 
FINAL_K_MIN = 15
# FINAL_K_PER_URL is the bucket-size multiplier. final_k = num_urls * 10 so selecting more papers makes the total output bucket bigger 
# example 3 papers means 30 slots it only decides how big the bucket is.
FINAL_K_PER_URL = 10
# This is the biggest possible number of chunks the writer can get 
FINAL_K_MAX = 120
#this is the safety net for the reranking step. it lets the reranker look at every chunk so it can pick the best.
# But if 100 papers with 15000 chunks  reranker would take minutes or crash the machine. So we cap the reranking pool at 5000 chunks.
CANDIDATE_K_HARD_CAP = 8000



def compute_dynamic_retrieval_budget(num_urls: int, total_chunks: int):
    """Return (final_k, candidate_k) for the hybrid retriever."""
    #if no chunks or no URLs we have nothing to do so return 0
    if total_chunks <= 0 or num_urls <= 0:
        return 0, 0

    # final_k is the total number of chunks the writer will receive. it grows with the number of selected papers
    # The max() with FINAL_K_MIN ensures the bucket never drops below  15 even for a single paper
    final_k = max(FINAL_K_MIN, num_urls * FINAL_K_PER_URL)
    # we cap the bucket from the top. Two limits:
#   1. FINAL_K_MAX so big selections don't blow the llm context window 
#   2. total_chunks  as user can't retrieve more chunks than actually exist.
    final_k = min(final_k, FINAL_K_MAX, total_chunks)

    #this is the enitre chunk pool for the selected URLs. Nothing is cut before the cross-encoder sees it. The
    # hard cap exists only as an slowdown safety net for very large collections.
    candidate_k = min(total_chunks, CANDIDATE_K_HARD_CAP)

    return final_k, candidate_k

# Instantiate the bi-encoder. all-MiniLM-L6-v2 it is fast ,has 384-dim embeddings, 
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
     # forcing cpu makes the module deterministic across machines
    model_kwargs={"device": "cpu"},
    # makes the embedding model output unit-length vectors.
    # we have set  Chroma  to "cosine"  here both sides agree as cosine on unit vectors = dot product.
    encode_kwargs={"normalize_embeddings": True}
)
# Open the database if the folder already has data we connect to it. while If its empty chroma makes a new empty collection.
academic_vectorstore = Chroma(
    collection_name=ACADEMIC_COLLECTION_NAME,
    embedding_function=embedding_model,
    persist_directory=str(ACADEMIC_DB_PATH),
      #tell chroma to use cosine distance. If we didn't set this,chroma will use L2 (straight-line distance),
    collection_metadata={"hnsw:space": "cosine"}
)
# The reranker model. It takes (query, chunk) pairs and gives a score. ms-marco-MiniLM-L-6-v2 is a small model trained on MS MARCO
#  it fits our use case where queries are short and our chunks are 900 chars.
cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# this is here we store retrieval stats after each query. The retriever writes here, and the stats reporter reads it back later without
# re-running the whole pipeline. Keyed by thread_id so two users don't overwrite each other's stats.
CURRENT_RETRIEVAL_STATISTICS = {}
def save_retrieval_statistics(thread_id: str, statistics: dict):
    key = thread_id or "default"
     # Replace the old stats completely. We don't merge, because stats are a snapshot of the latest query
    CURRENT_RETRIEVAL_STATISTICS[key] = statistics

# The text splitter 900 chars is about 150-200 words
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150
)


def normalize_doi(doi):
    # if it's empty return None 
    if not doi:
        return None
    #else cnvert into string and lowercase it and remove extra spaces
    doi = str(doi).strip().lower()
     # Loop through all the messy prefixes scrapers might attach. 
    # We strip these so we don't end up storing "https://doi.org/11.112" and "11.112" as two separate duplicate papers.
    for prefix in (
        "https://doi.org/", "http://doi.org/",
        "https://dx.doi.org/", "http://dx.doi.org/", "doi:"
    ):
        if doi.startswith(prefix):
            doi = doi[len(prefix):]
      # Final cleanup: remove any trailing spaces or slashes.       
    doi = doi.strip().rstrip("/")
    return doi or None


def get_paper_id(paper: dict) -> str | None:
    metadata = paper.get("metadata") or paper
    doi = normalize_doi(metadata.get("doi"))
    if doi:
        return f"doi:{doi}"
    openalex_id = metadata.get("openalex_id")
    if openalex_id:
        return f"openalex:{str(openalex_id).strip()}"
    return None


def paper_already_exists(paper_id: str, doi=None) -> bool:
    result = academic_vectorstore.get(
        where={"paper_id": paper_id}, limit=1
    )
    if result["ids"]:
        return True
    normalized_doi = normalize_doi(doi)
    if normalized_doi:
        stored_data = academic_vectorstore.get(include=["metadatas"])
        for metadata in stored_data.get("metadatas") or []:
            if not metadata:
                continue
            stored_doi = normalize_doi(metadata.get("doi"))
            if stored_doi == normalized_doi:
                return True
    return False


def create_chunk_id(paper_id: str, chunk_number: int) -> str:
    unique_value = f"{paper_id}_{chunk_number}"
    return hashlib.sha1(unique_value.encode("utf-8")).hexdigest()


def prepare_academic_metadata(paper, paper_id, chunk_id):
    pdf_source = paper.get("pdf_source") or ""
    if isinstance(pdf_source, str):
        pdf_source_name = pdf_source
        pdf_source_publisher = ""
        pdf_source_type = ""
    elif isinstance(pdf_source, dict):
        pdf_source_name = pdf_source.get("name") or ""
        pdf_source_publisher = pdf_source.get("publisher") or ""
        pdf_source_type = pdf_source.get("type") or ""
    else:
        pdf_source_name = ""
        pdf_source_publisher = ""
        pdf_source_type = ""

    authors = paper.get("authors") or []
    if isinstance(authors, list):
        authors = ", ".join(str(a) for a in authors if a)

    citation_pdf_url = (
        paper.get("citation_pdf_url") or paper.get("pdf_url") or ""
    )
    doi = normalize_doi(paper.get("doi"))

    metadata = {
        "paper_id": paper_id,
        "openalex_id": str(paper.get("openalex_id") or ""),
        "title": str(paper.get("title") or ""),
        "authors": str(authors),
        "year": int(paper.get("year") or 0),
        "publication_date": str(paper.get("publication_date") or ""),
        "journal": str(paper.get("journal") or ""),
        "journal_publisher": str(paper.get("journal_publisher") or ""),
        "volume": str(paper.get("volume") or ""),
        "doi": doi or "",
        "cited_by_count": int(paper.get("cited_by_count") or 0),
        "paper_type": str(paper.get("paper_type") or ""),
        "open_access": bool(paper.get("open_access", False)),
        "citation_pdf_url": str(citation_pdf_url),
        "source_url": str(paper.get("extraction_pdf_url") or ""),
        "extraction_pdf_url": str(paper.get("extraction_pdf_url") or ""),
        "pdf_source_name": str(pdf_source_name),
        "pdf_source_publisher": str(pdf_source_publisher),
        "pdf_source_type": str(pdf_source_type),
        "chunk_id": chunk_id,
        "document_type": "academic",
    }

    relevance_score = paper.get("relevance_score")
    if relevance_score is not None:
        try:
            metadata["relevance_score"] = float(relevance_score)
        except (TypeError, ValueError):
            pass

    return metadata


def add_academic_papers_to_rag(papers: list[dict]) -> dict:
    new_documents = []
    new_ids = []
    processed = 0
    skipped = 0
    failed = 0
    seen_paper_ids = set()
    paper_chunk_counts = {}

    for scraped_paper in papers:
        try:
            extracted_text = scraped_paper.get("content")
            paper = scraped_paper.get("metadata") or {}

            if not isinstance(extracted_text, str):
                print("Skipping paper: Content must be a string.")
                failed += 1
                continue
            if not extracted_text.strip():
                print("Skipping paper: Empty extracted content.")
                failed += 1
                continue
            if not isinstance(paper, dict):
                print("Skipping paper: Invalid metadata.")
                failed += 1
                continue

            paper_id = get_paper_id(paper)
            if not paper_id:
                print("Skipping paper: No unique identifier.")
                failed += 1
                continue

            if paper_id in seen_paper_ids:
                print(f"Duplicate in current batch: {paper_id}")
                skipped += 1
                continue
            seen_paper_ids.add(paper_id)

            if paper_already_exists(paper_id, paper.get("doi")):
                print(f"Paper already exists: {paper_id}")
                skipped += 1
                continue

            print(f"\nProcessing scraped paper: {paper.get('title')}")

            chunks = text_splitter.split_text(extracted_text)
            if not chunks:
                print(f"No chunks generated: {paper_id}")
                failed += 1
                continue

            for chunk_number, chunk in enumerate(chunks):
                chunk_id = create_chunk_id(paper_id, chunk_number)
                metadata = prepare_academic_metadata(
                    paper, paper_id, chunk_id
                )
                new_documents.append(
                    Document(page_content=chunk, metadata=metadata)
                )
                new_ids.append(chunk_id)

            processed += 1
            paper_chunk_counts[paper_id] = len(chunks)
            print(
                f"Prepared paper: {paper.get('title')} "
                f"| Chunks: {len(chunks)}"
            )

        except Exception as e:
            print(
                f"Failed to process paper: "
                f"{scraped_paper.get('metadata', {}).get('title', 'Unknown')}: {e}"
            )
            failed += 1

    documents_to_add = []
    ids_to_add = []

    if new_ids:
        existing_chunks = academic_vectorstore.get(ids=new_ids)
        existing_ids = set(existing_chunks["ids"])
        for document, chunk_id in zip(new_documents, new_ids):
            if chunk_id not in existing_ids:
                documents_to_add.append(document)
                ids_to_add.append(chunk_id)

        if documents_to_add:
            academic_vectorstore.add_documents(
                documents=documents_to_add, ids=ids_to_add
            )
            print(
                f"\nInserted {len(documents_to_add)} "
                f"new academic chunks."
            )

    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "chunks_inserted": len(ids_to_add) if new_ids else 0,
        "paper_chunk_counts": paper_chunk_counts,
    }


def reciprocal_rank_fusion(rankings, rrf_k=60):
    rrf_scores = {}
    document_map = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            chunk_id = document.metadata.get("chunk_id")
            if not chunk_id:
                chunk_id = document.page_content
            rrf_scores[chunk_id] = (
                rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank)
            )
            document_map[chunk_id] = document
    sorted_ids = sorted(
        rrf_scores, key=lambda c: rrf_scores[c], reverse=True
    )
    return [document_map[c] for c in sorted_ids]


def _normalize_score(score):
    score = float(score)
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)


def retrieve_from_academic_rag(
    query: str, thread_id: str = "", k: int = 15, candidate_k: int = 70
) -> str:
    save_retrieval_statistics(thread_id, {})
    print("\n" + "=" * 65)
    print("ACADEMIC HYBRID RAG RETRIEVAL STARTED")
    print("=" * 65)

    stored_data = academic_vectorstore.get(
        include=["documents", "metadatas"]
    )
    stored_texts = stored_data.get("documents") or []
    stored_metadatas = stored_data.get("metadatas") or []

    if not stored_texts:
        return "No academic documents are stored in the collection."

    all_documents = [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(stored_texts, stored_metadatas)
    ]
    print(f"Total stored chunks: {len(all_documents)}")

    vector_results = academic_vectorstore.similarity_search_with_score(
        query, k=min(candidate_k, len(all_documents))
    )
    vector_documents = [doc for doc, _ in vector_results]
    ann_count = len(vector_documents)
    print(f"ANN retrieved: {ann_count}")

    bm25_retriever = BM25Retriever.from_documents(all_documents)
    bm25_retriever.k = min(candidate_k, len(all_documents))
    bm25_documents = bm25_retriever.invoke(query)
    bm25_count = len(bm25_documents)
    print(f"BM25 retrieved: {bm25_count}")

    fused_documents = reciprocal_rank_fusion(
        [vector_documents, bm25_documents]
    )
    rrf_count = len(fused_documents)
    print(f"After RRF: {rrf_count}")

    if not fused_documents:
        return "No relevant academic content found."

    pairs = [(query, d.page_content) for d in fused_documents]
    rerank_scores = cross_encoder.predict(pairs)
    ranked_results = sorted(
        zip(rerank_scores, fused_documents),
        key=lambda item: float(item[0]), reverse=True
    )
    final_results = ranked_results[:k]
    print(f"Final retrieved chunks: {len(final_results)}")

    chunk_statistics = []
    paper_statistics = {}
    context_parts = []

    for index, (raw_score, document) in enumerate(final_results, start=1):
        metadata = document.metadata or {}
        raw_score = float(raw_score)
        normalized_score = _normalize_score(raw_score)
        chunk_id = metadata.get("chunk_id", "Unknown")
        paper_id = metadata.get("paper_id")
        if not paper_id:
            doi = normalize_doi(metadata.get("doi"))
            paper_id = (
                f"doi:{doi}" if doi
                else metadata.get("openalex_id")
                or metadata.get("title")
                or "Unknown"
            )
        title = metadata.get("title", "Unknown")
        source_url = (
            metadata.get("source_url")
            or metadata.get("extraction_pdf_url")
            or metadata.get("citation_pdf_url")
            or "Not available"
        )

        chunk_info = {
            "chunk_id": chunk_id,
            "paper_id": paper_id,
            "chunk_text": document.page_content,
            "raw_cross_encoder_score": raw_score,
            "normalized_score": normalized_score,
            "source_url": source_url,
        }
        chunk_statistics.append(chunk_info)

        if paper_id not in paper_statistics:
            paper_statistics[paper_id] = {
                "paper_id": paper_id,
                "title": title,
                "authors": metadata.get("authors", ""),
                "year": metadata.get("year", 0),
                "journal": metadata.get("journal", ""),
                "volume": metadata.get("volume", ""),
                "doi": metadata.get("doi", ""),
                "source_url": source_url,
                "chunk_scores": [],
                "retrieved_chunks": [],
                "openalex_relevance_score": metadata.get(
                    "relevance_score", 0.0
                ),
            }

        paper_statistics[paper_id]["chunk_scores"].append(
            normalized_score
        )
        paper_statistics[paper_id]["retrieved_chunks"].append(chunk_info)

    for paper in paper_statistics.values():
        scores = paper["chunk_scores"]
        paper["average_relevance_score"] = (
            sum(scores) / len(scores) if scores else 0.0
        )
        paper["total_retrieved_chunks"] = len(scores)
        del paper["chunk_scores"]

    save_retrieval_statistics(thread_id, {
        "thread_id": thread_id,
        "query": query,
        "ann_count": ann_count,
        "bm25_count": bm25_count,
        "rrf_count": rrf_count,
        "final_count": len(final_results),
        "chunks": chunk_statistics,
        "papers": list(paper_statistics.values()),
    })

    for index, (raw_score, document) in enumerate(final_results, start=1):
        metadata = document.metadata
        chunk_id = metadata.get("chunk_id", "Unknown")
        normalized_score = _normalize_score(raw_score)
        context = f"""
ACADEMIC SOURCE {index}

Title: {metadata.get('title', 'Unknown')}
Authors: {metadata.get('authors', 'Unknown')}
Year: {metadata.get('year', 'Unknown')}
Journal: {metadata.get('journal', 'Unknown')}
DOI: {metadata.get('doi', 'Not available')}
Citations: {metadata.get('cited_by_count', 0)}
Citation PDF URL: {metadata.get('citation_pdf_url', 'Not available')}
Extraction PDF URL: {metadata.get('source_url', metadata.get('extraction_pdf_url', 'Not available'))}

Chunk ID: {chunk_id}
Raw CrossEncoder Score: {float(raw_score):.4f}
Normalized Score: {normalized_score:.4f}

Content:
{document.page_content}
"""
        context_parts.append(context)

    print("=" * 65)
    print("ACADEMIC HYBRID RAG RETRIEVAL COMPLETED")
    print("=" * 65)
    return "\n\n".join(context_parts)


def retrieve_from_selected_urls(
    query: str, selected_urls: list[str], thread_id: str = "",
    k: int | None = None, candidate_k: int | None = None
) -> str:
    """Retrieve from a user-supplied subset of URLs.

    When k / candidate_k are None, they are auto-computed:
      - final_k  scales with the number of selected papers
      - candidate_k equals the FULL chunk pool for the selected URLs
        so nothing is cut before cross-encoder reranking.
    """
    save_retrieval_statistics(thread_id, {})
    if not selected_urls:
        return "No selected URLs were provided."

    selected_urls = [
        url.strip().rstrip("/") for url in selected_urls
        if url and url.strip()
    ]
    if not selected_urls:
        return "No valid selected URLs were provided."

    collection_data = academic_vectorstore.get(
        include=["documents", "metadatas"]
    )
    all_documents = []
    matched_source_urls = []
    collection_documents = collection_data.get("documents") or []
    collection_metadatas = collection_data.get("metadatas") or []

    for content, metadata in zip(collection_documents, collection_metadatas):
        metadata = metadata or {}
        source_url = str(
            metadata.get("source_url")
            or metadata.get("extraction_pdf_url") or ""
        ).strip().rstrip("/")
        if source_url in selected_urls:
            all_documents.append(
                Document(page_content=content, metadata=metadata)
            )
            actual = metadata.get("source_url")
            if actual and actual not in matched_source_urls:
                matched_source_urls.append(actual)

    if not all_documents:
        return "No stored chunks found for the selected URLs."
    if not matched_source_urls:
        return "No matching source URLs found in the stored metadata."

    # Count distinct URLs that actually have chunks, and the total
    # number of chunks across those URLs. This is what feeds the
    # dynamic budget.
    unique_urls = set()
    for doc in all_documents:
        u = str(
            doc.metadata.get("source_url")
            or doc.metadata.get("extraction_pdf_url") or ""
        ).strip().rstrip("/")
        if u:
            unique_urls.add(u)
    num_urls = len(unique_urls)
    total_chunks = len(all_documents)

    auto_k, auto_candidate_k = compute_dynamic_retrieval_budget(
        num_urls=num_urls, total_chunks=total_chunks
    )
    final_k = int(k) if k else auto_k
    candidate_k_final = int(candidate_k) if candidate_k else auto_candidate_k

    print("\n" + "=" * 65)
    print("SELECTED-URL RETRIEVAL")
    print("=" * 65)
    print(
        f"[DYNAMIC BUDGET] urls_with_chunks={num_urls}  "
        f"total_chunks={total_chunks}  "
        f"final_k={final_k}  candidate_k={candidate_k_final}"
    )

    # ANN: pull as many candidates as the pool has (capped only by
    # the safety limit). This guarantees the cross-encoder sees every
    # chunk for the selected URLs, not just the top candidate_k_final.
    n_ann = min(candidate_k_final, total_chunks)
    vector_results = academic_vectorstore._collection.query(
        query_texts=[query],
        n_results=n_ann,
        where={"source_url": {"$in": matched_source_urls}},
        include=["documents", "metadatas", "distances"],
    )

    documents = vector_results.get("documents") or [[]]
    metadatas = vector_results.get("metadatas") or [[]]
    retrieved_contents = documents[0] if documents else []
    retrieved_metadatas = metadatas[0] if metadatas else []

    vector_documents = [
        Document(page_content=c, metadata=m or {})
        for c, m in zip(retrieved_contents, retrieved_metadatas)
        if c is not None
    ]
    ann_count = len(vector_documents)

    # BM25: full pool.
    bm25_retriever = BM25Retriever.from_documents(all_documents)
    bm25_retriever.k = min(candidate_k_final, total_chunks)
    bm25_documents = bm25_retriever.invoke(query)
    bm25_count = len(bm25_documents)

    print(f"ANN retrieved: {ann_count}")
    print(f"BM25 retrieved: {bm25_count}")

    fused_documents = reciprocal_rank_fusion(
        [vector_documents, bm25_documents]
    )
    rrf_count = len(fused_documents)
    print(f"After RRF: {rrf_count}")

    if not fused_documents:
        return "No relevant chunks were retrieved for the selected URLs."

    # Cross-encode every fused candidate, THEN truncate to final_k.
    pairs = [(query, d.page_content) for d in fused_documents]
    rerank_scores = cross_encoder.predict(pairs)
    ranked_results = sorted(
        zip(rerank_scores, fused_documents),
        key=lambda item: float(item[0]), reverse=True
    )
    final_results = ranked_results[:final_k]
    print(f"Final retrieved chunks (post-rerank): {len(final_results)}")

    chunk_statistics = []
    paper_statistics = {}

    for raw_score, document in final_results:
        metadata = document.metadata
        normalized_score = _normalize_score(raw_score)
        paper_id = metadata.get("paper_id", "unknown")
        chunk_info = {
            "chunk_id": metadata.get("chunk_id"),
            "paper_id": paper_id,
            "chunk_text": document.page_content,
            "raw_cross_encoder_score": float(raw_score),
            "normalized_score": normalized_score,
            "source_url": metadata.get("source_url"),
        }
        chunk_statistics.append(chunk_info)

        if paper_id not in paper_statistics:
            paper_statistics[paper_id] = {
                "paper_id": paper_id,
                "title": metadata.get("title", "Unknown"),
                "authors": metadata.get("authors", "Unknown"),
                "year": metadata.get("year"),
                "journal": metadata.get("journal"),
                "volume": metadata.get("volume"),
                "doi": metadata.get("doi"),
                "source_url": metadata.get("source_url"),
                "chunk_scores": [],
                "retrieved_chunks": [],
                "openalex_relevance_score": metadata.get(
                    "relevance_score", 0.0
                ),
            }
        paper_statistics[paper_id]["chunk_scores"].append(
            normalized_score
        )
        paper_statistics[paper_id]["retrieved_chunks"].append(chunk_info)

    for paper in paper_statistics.values():
        scores = paper["chunk_scores"]
        paper["average_relevance_score"] = (
            sum(scores) / len(scores) if scores else 0.0
        )
        paper["total_retrieved_chunks"] = len(scores)
        del paper["chunk_scores"]

    save_retrieval_statistics(thread_id, {
        "thread_id": thread_id,
        "query": query,
        "ann_count": ann_count,
        "bm25_count": bm25_count,
        "rrf_count": rrf_count,
        "final_count": len(final_results),
        "k_final": final_k,
        "candidate_k": candidate_k_final,
        "num_urls": num_urls,
        "total_chunks_for_urls": total_chunks,
        "chunks": chunk_statistics,
        "papers": list(paper_statistics.values()),
    })

    context_parts = []
    for index, (raw_score, document) in enumerate(final_results, 1):
        metadata = document.metadata
        context_parts.append(f"""
ACADEMIC SOURCE {index}

Title: {metadata.get("title", "Unknown")}
Authors: {metadata.get("authors", "Unknown")}
Year: {metadata.get("year", "Unknown")}
Journal: {metadata.get("journal", "Unknown")}
DOI: {metadata.get("doi", "N/A")}
Citations: {metadata.get("cited_by_count", "N/A")}
Citation PDF URL: {metadata.get("citation_pdf_url", "N/A")}
Extraction PDF URL: {metadata.get("extraction_pdf_url", "N/A")}

Chunk ID: {metadata.get("chunk_id", "N/A")}
Raw CrossEncoder Score: {float(raw_score):.4f}
Normalized Score: {_normalize_score(raw_score):.4f}

Content:
{document.page_content}
""")
    return "\n\n".join(context_parts)


def get_academic_rag_statistics(thread_id: str = "") -> str:
    stored_data = academic_vectorstore.get(include=["metadatas"])
    metadatas = stored_data.get("metadatas") or []
    unique_papers = {}

    for metadata in metadatas:
        if not metadata:
            continue
        doi = normalize_doi(metadata.get("doi"))
        paper_id = f"doi:{doi}" if doi else metadata.get("paper_id")
        if not paper_id:
            continue
        if paper_id not in unique_papers:
            unique_papers[paper_id] = {
                "title": metadata.get("title"),
                "doi": doi,
                "relevance_score": metadata.get("relevance_score"),
                "source_url": metadata.get("source_url"),
            }
        elif (
            unique_papers[paper_id]["relevance_score"] is None
            and metadata.get("relevance_score") is not None
        ):
            unique_papers[paper_id]["relevance_score"] = metadata[
                "relevance_score"
            ]

    openalex_scores = [
        float(p["relevance_score"]) for p in unique_papers.values()
        if p["relevance_score"] is not None
    ]
    average_openalex_score = (
        sum(openalex_scores) / len(openalex_scores)
        if openalex_scores else 0.0
    )

    stats = CURRENT_RETRIEVAL_STATISTICS.get(thread_id or "default", {})
    if not stats:
        return (
            "No current retrieval statistics available. "
            "Run an academic research query first."
        )

    papers = stats.get("papers", [])
    chunks = stats.get("chunks", [])
    total_papers = len(papers)
    paper_scores = [
        float(p.get("openalex_relevance_score") or 0.0) for p in papers
    ]
    chunk_scores = [
        float(c["normalized_score"]) for c in chunks
    ]
    papers_avg = (
        sum(paper_scores) / total_papers if total_papers else 0.0
    )
    chunks_avg = (
        sum(chunk_scores) / len(chunk_scores) if chunk_scores else 0.0
    )

    years = []
    for p in papers:
        try:
            y = int(p.get("year") or 0)
            if y > 0:
                years.append(y)
        except (TypeError, ValueError):
            continue
    years_range = f"{min(years)}–{max(years)}" if years else "Not available"

    paper_coverage = min(total_papers / 10, 1.0)
    quality_score = 10 * (
        0.4 * papers_avg + 0.4 * chunks_avg + 0.2 * paper_coverage
    )

    report = []
    report.append("=" * 65)
    report.append("          ACADEMIC RAG STATISTICS REPORT")
    report.append("=" * 65)

    if "k_final" in stats or "candidate_k" in stats:
        report.append("\nDYNAMIC RETRIEVAL BUDGET")
        report.append("-" * 65)
        report.append(
            f"Selected URLs With Chunks: {stats.get('num_urls', 'N/A')}"
        )
        report.append(
            f"Total Chunks For Selected URLs: "
            f"{stats.get('total_chunks_for_urls', 'N/A')}"
        )
        report.append(f"Final K: {stats.get('k_final', 'N/A')}")
        report.append(
            f"Candidate K (ANN/BM25): {stats.get('candidate_k', 'N/A')}"
        )

    report.append("\nRETRIEVAL PIPELINE")
    report.append("-" * 65)
    report.append(f"BM25 Retrieved Count: {stats['bm25_count']}")
    report.append(f"ANN Retrieved Count: {stats['ann_count']}")
    report.append(f"After RRF: {stats['rrf_count']}")
    report.append(f"Final Retrieved Chunks: {stats['final_count']}")
    report.append("\nFINAL STATISTICS")
    report.append("-" * 65)
    report.append(f"Papers Average: {papers_avg:.4f}")
    report.append(f"Chunks Average: {chunks_avg:.4f}")
    report.append(f"Total Papers: {total_papers}")
    report.append(f"Publication Years Range: {years_range}")
    report.append(f"Report Quality: {quality_score:.2f}/10")
    report.append(
        "\nQuality Formula: 10 x (0.4 x Papers Average + "
        "0.4 x Chunks Average + 0.2 x Paper Coverage)"
    )
    report.append("Paper Coverage = min(Total Papers / 10, 1)")
    report.append("\nCOLLECTION STATISTICS")
    report.append("-" * 65)
    report.append(f"Total Stored Chunks: {len(metadatas)}")
    report.append(f"Total Unique Stored Papers: {len(unique_papers)}")
    report.append(
        f"Average OpenAlex Relevance Score: {average_openalex_score:.4f}"
    )

    report.append("\n" + "=" * 65)
    report.append("             END OF STATISTICS REPORT")
    report.append("=" * 65)
    return "\n".join(report)
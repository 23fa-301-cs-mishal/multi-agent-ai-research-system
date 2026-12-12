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

BASE_DIR = Path(__file__).resolve().parent    # Folder of this file
ACADEMIC_DB_PATH = BASE_DIR / "academic_chroma_db" # Where Chroma saves data
ACADEMIC_DB_PATH.mkdir(parents=True, exist_ok=True)# Create folder if missing
ACADEMIC_COLLECTION_NAME = "academic_research_docs" # Collection name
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
class AcademicRAGService:
    """Own academic retrieval models, vector data, and per-thread statistics."""
      # Encapsulates all heavy state: models + vectorstore + splitter + stats cache.

    def __init__(self):
        self._embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",    # Small, fast bi-encoder: 384-dim embeddings, runs well on CPU.
            model_kwargs={"device": "cpu"},   # Pin to CPU so it works everywhere 
            encode_kwargs={"normalize_embeddings": True}  # L2-normalize makes unit vectors so cosine distance == dot product (Chroma uses cosine below).
        )
        self._vectorstore = Chroma(
            collection_name=ACADEMIC_COLLECTION_NAME, # Collection name
            embedding_function=self._embedding_model, #telling tit how to embed
            persist_directory=str(ACADEMIC_DB_PATH),   # Save on disk
            collection_metadata={"hnsw:space": "cosine"} # Cosine distance
        )
        self._cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"    # Reranker model
        )
        self._retrieval_statistics = {} # Per-thread stats
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=900,  # 900 chars/chunk
            chunk_overlap=150 #150 overlap
        )

    #Service Methods (public)
    def save_statistics(self, thread_id: str, statistics: dict):
         # Treat an empty thread_id as a single shared "default" slot.
        key = thread_id or "default"
        # Overwrite with the latest retrieval run for this thread.
        self._retrieval_statistics[key] = statistics

    def add_papers(self, papers: list[dict]) -> dict:
         # call add_academic_papers_to rag ingestion function.
        return add_academic_papers_to_rag(papers)

    def retrieve(self, query: str, thread_id: str = "", k: int = 15, candidate_k: int = 70) -> str:
        # call retrieve_from_academic_rag function.
        return retrieve_from_academic_rag(query, thread_id, k, candidate_k)

    def retrieve_from_selected_urls(self, query: str, selected_urls: list[str], thread_id: str = "") -> str:
         # Hand off to the search function that only looks at chosen papers.
        return retrieve_from_selected_urls(query, selected_urls, thread_id)

    def get_statistics(self, thread_id: str = "") -> str:
         # Hand off to the stats report function.
        return get_academic_rag_statistics(thread_id)

# Create One global instance.
academic_rag_service = AcademicRAGService()
#will give the embedding model name
embedding_model = academic_rag_service._embedding_model
#will give the vectorSpace
academic_vectorstore = academic_rag_service._vectorstore
#will give the reranker model
cross_encoder = academic_rag_service._cross_encoder
#will give the statistics of report
CURRENT_RETRIEVAL_STATISTICS = academic_rag_service._retrieval_statistics
#will give the text splitter
text_splitter = academic_rag_service._text_splitter


def save_retrieval_statistics(thread_id: str, statistics: dict):
      # Saves the retrieval stats for this thread by calling the service's save method.
    return academic_rag_service.save_statistics(thread_id, statistics)


#DOI helpers
def normalize_doi(doi):
    # The goal is to  make "https://doi.org/10.x" and "10.x" look the same so we don't add the same paper twice.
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
    # We try DOI first (most reliable), then OpenAlex ID.
    metadata = paper.get("metadata") or paper
       # Get the metadata. If it's missing, just use the whole paper dict.
    doi = normalize_doi(metadata.get("doi"))
    if doi:
        return f"doi:{doi}"  # Make a DOI-based ID.
    openalex_id = metadata.get("openalex_id")
    if openalex_id:  # Fall back to OpenAlex ID.
        return f"openalex:{str(openalex_id).strip()}"
     # No ID means we cannot use this paper.
    return None


def paper_already_exists(paper_id: str, doi=None) -> bool:
     # Two check first is  fast ID lookup, then slow DOI scan.
      # We only need to know if one match exists.
    result = academic_rag_service._vectorstore.get(
        where={"paper_id": paper_id}, limit=1
    )
    if result["ids"]:
        return True  # Found by exact ID.
    normalized_doi = normalize_doi(doi)
    if normalized_doi:
         # Pull all metadata to look at DOIs.
        stored_data = academic_rag_service._vectorstore.get(include=["metadatas"])
        for metadata in stored_data.get("metadatas") or []:
            if not metadata:
                continue  # Skip empty rows.
            stored_doi = normalize_doi(metadata.get("doi"))
            if stored_doi == normalized_doi:
                # if doi matches then return true
                return True
            #else return false
    return False


def create_chunk_id(paper_id: str, chunk_number: int) -> str:
     # Build a stable ID for one chunk. Same paper + same chunk number
    # always gives the same ID, so re-adding the same paper is safe.
    unique_value = f"{paper_id}_{chunk_number}"  # Combine the paper ID and the chunk number into one string.
      # Turn that string into a short 40-character hash and return it.
    return hashlib.sha1(unique_value.encode("utf-8")).hexdigest()
    


def prepare_academic_metadata(paper, paper_id, chunk_id):
     # Build the metadata dict for One chunk of a paper. A paper is split into many chunks; each chunk gets its own metadata.
    # Paper-level info (title, authors, DOI...) is copied onto every chunk so we can still cite the paper when we retrieve a single chunk later.
    # Chroma only stores simple values (string, int, float, bool), so we have to flatten and clean everything here.

    # Read the pdf_source field if its missing  default to empty 
    pdf_source = paper.get("pdf_source") or ""
    # check if its just a name string with no publisher and sourcetype if yes then only set pdfSource keep rest ""
    if isinstance(pdf_source, str):
        pdf_source_name = pdf_source
        pdf_source_publisher = ""
        pdf_source_type = ""
    # check if its just a dict if yes then get name,publisher and sourceType and set it   
    elif isinstance(pdf_source, dict):
        pdf_source_name = pdf_source.get("name") or ""
        pdf_source_publisher = pdf_source.get("publisher") or ""
        pdf_source_type = pdf_source.get("type") or ""
    else:
        pdf_source_name = ""
        pdf_source_publisher = ""
        pdf_source_type = ""
     # Read the authors field if its missing  default to empty 
    authors = paper.get("authors") or []
    # check if its  a list if yes then join al authors into a string
    if isinstance(authors, list):
        authors = ", ".join(str(a) for a in authors if a)
    #pick the best pdf url if nothing then ""
    citation_pdf_url = (
        paper.get("citation_pdf_url") or paper.get("pdf_url") or ""
    )
    #clean the doi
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
        "source_url": str(paper.get("extraction_pdf_url") or ""), #we filter papers by this field later when the user picks specific URLs.
        "extraction_pdf_url": str(paper.get("extraction_pdf_url") or ""), 
        "pdf_source_name": str(pdf_source_name),
        "pdf_source_publisher": str(pdf_source_publisher),
        "pdf_source_type": str(pdf_source_type),
        "chunk_id": chunk_id,
        "document_type": "academic",  # tag so we can tell academic chunks apart
    }
    #add relevance_score only if it's a real number
    relevance_score = paper.get("relevance_score")
    if relevance_score is not None:
        try:
            metadata["relevance_score"] = float(relevance_score)
        except (TypeError, ValueError):
            pass

    return metadata    # Final flat dict ready to be saved with this chunk.


def add_academic_papers_to_rag(papers: list[dict]) -> dict:
    # Take a list of scraped papers, clean them, split them into chunks,
    # and save the new chunks to the vector database.
    # Returns a small report: how many were added, skipped, or failed.
    new_documents = []   # The chunks we plan to save.
    new_ids = []     # The IDs that go with those chunks.
    processed = 0   # Papers added successfully
    skipped = 0  # Papers skipped because they were duplicates.
    failed = 0  # Papers that had bad input or errors.
    seen_paper_ids = set()   # Papers we already saw in this batch (so we don't add the same one twice).
    paper_chunk_counts = {}  # For each paper, how many chunks it made (used in the report).
    #loop through eaach pppr one by one
    for scraped_paper in papers:
        try:
            extracted_text = scraped_paper.get("content")  # The full text of the paper.
            paper = scraped_paper.get("metadata") or {}  # The paper's info (title, authors, etc).
            # if content is not a string then failed+=1
            if not isinstance(extracted_text, str):
                print("Skipping paper: Content must be a string.")
                failed += 1
                continue
            # if content is empty then failed+=1
            if not extracted_text.strip():
                print("Skipping paper: Empty extracted content.")
                failed += 1
                continue
             # Metadata is not a dict -> skip.
            if not isinstance(paper, dict):
                print("Skipping paper: Invalid metadata.")
                failed += 1
                continue
            # No ID means we can't dedupe or cite it -> skip.
            paper_id = get_paper_id(paper)
            if not paper_id:
                print("Skipping paper: No unique identifier.")
                failed += 1
                continue
            # skip if the ppr is already seen in this batch.
            if paper_id in seen_paper_ids:
                print(f"Duplicate in current batch: {paper_id}")
                skipped += 1
                continue
            # if not means new ppr then add it to seen list for future checking that its duplicte doesnt come
            seen_paper_ids.add(paper_id)
            # if ppr already in database then skip.
            if paper_already_exists(paper_id, paper.get("doi")):
                print(f"Paper already exists: {paper_id}")
                skipped += 1
                continue

            print(f"\nProcessing scraped paper: {paper.get('title')}")
            #Split the paper text into chunks
            chunks = academic_rag_service._text_splitter.split_text(extracted_text)
            if not chunks:
                print(f"No chunks generated: {paper_id}")
                failed += 1
                continue

            for chunk_number, chunk in enumerate(chunks):
                 # A stable ID for this chunk.
                chunk_id = create_chunk_id(paper_id, chunk_number)
                 # The cleaned metadata for this chunk.
                metadata = prepare_academic_metadata(
                    paper, paper_id, chunk_id
                )
                 # Collect all chunks with thier ids and metadata for a single bulk save later.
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
             # If one paper breaks, skip it and keep going with the rest
            print(
                f"Failed to process paper: "
                f"{scraped_paper.get('metadata', {}).get('title', 'Unknown')}: {e}"
            )
            failed += 1
     # --- Save only the chunks that are not already in the database ---
    documents_to_add = []
    ids_to_add = []

    if new_ids:
        # Ask the database which of these IDs already exist.
        existing_chunks = academic_rag_service._vectorstore.get(ids=new_ids)
        existing_ids = set(existing_chunks["ids"])
        for document, chunk_id in zip(new_documents, new_ids):
             # Keep only the chunks that are actually new.
            if chunk_id not in existing_ids:
                documents_to_add.append(document)
                ids_to_add.append(chunk_id)

        if documents_to_add:
             # Save all new chunks in one call (fast).
            academic_rag_service._vectorstore.add_documents(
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
      # rankings = a list of ranked lists, e.g. [vector_results, bm25_results]
    # rrf_k = smoothing constant (60 is the standard default)

     #We start with an empty `rrf_scores = {}` and `document_map = {}`,
        #  then loop over each list with `for ranking in rankings` ( vector list and  BM25 ), 
        # and inside each list we do  `for rank, document in enumerate(ranking, start=1)` gives us each document with its position number;
        #  for each one we grab `chunk_id` from metadata (or use the text if missing) and do `rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (rrf_k + rank)`
        #  — meaning "take the old score (0 if new), add the points this rank is worth, save it back" — so `Doc_A` at rank 1 in list 1 gets `0.0164`,
        #  and when it shows up again at rank 2 in list 2 it becomes `0.0164 + 0.0161 = 0.0325`, while a one-time doc like `Doc_D` just gets `0.0159`; we also save `document_map[chunk_id] = document`
        #  so we can find the real document later; after both lists the scoreboard holds `{"A": 0.0325, "B": 0.0325, "C": 0.0159, "D": 0.0159}` with A and B on top because they appeared in both lists, then `sorted_ids = sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True)`
        #  puts them in order `["A", "B", "C", "D"]`, and `return [document_map[c] for c in sorted_ids]` gives back `[Doc_A, Doc_B, Doc_C, Doc_D]` — the merged list where docs that ranked high in many lists float to the top.
    rrf_scores = {}  # it Will hold chunk_id → total RRF score across all lists
    document_map = {}  # Will hold the chunk_id → the actual Document object /chunk content
    for ranking in rankings:   # For every list (vector list, keyword list, ...) e.g pass 1 = vector results, pass 2 = BM25 results.
        
   
           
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
# we would get reslus like this below
             # rrf_scores = { "abc123": 0.032,"def456": 0.016, "ghi789": 0.015,  } 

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

    stored_data = academic_rag_service._vectorstore.get(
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

    vector_results = academic_rag_service._vectorstore.similarity_search_with_score(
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
    rerank_scores = academic_rag_service._cross_encoder.predict(pairs)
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

    collection_data = academic_rag_service._vectorstore.get(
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
    vector_results = academic_rag_service._vectorstore._collection.query(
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
    rerank_scores = academic_rag_service._cross_encoder.predict(pairs)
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
    stored_data = academic_rag_service._vectorstore.get(include=["metadatas"])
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

    stats = academic_rag_service._retrieval_statistics.get(thread_id or "default", {})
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
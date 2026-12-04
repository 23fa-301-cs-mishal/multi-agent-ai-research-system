
from Search import search_research_papers
from scraper import download_and_extract_pdf
from academic_rag import (
    add_academic_papers_to_rag,
    retrieve_from_academic_rag,
    get_academic_rag_statistics
)


def test_search(topic, limit=5):

    print("\n" + "=" * 65)
    print("STEP 1: OPENALEX ACADEMIC SEARCH")
    print("=" * 65)

    papers = search_research_papers(
        topic=topic,
        limit=limit
    )

    if not papers:
        print("No valid papers found.")
        return []

    print(f"\nPapers found: {len(papers)}")

    for i, paper in enumerate(papers, start=1):

        metadata = paper.get("metadata", {})

        print(f"\nPaper {i}: {metadata.get('title')}")
        print(f"Year: {metadata.get('year')}")
        print(f"DOI: {metadata.get('doi')}")
        print(f"PDF URL: {metadata.get('pdf_url')}")

    return papers


def test_scraping(papers):

    print("\n" + "=" * 65)
    print("STEP 2: PDF DOWNLOADING AND TEXT EXTRACTION")
    print("=" * 65)

    scraped_papers = []
    failed_papers = []

    for i, paper in enumerate(papers, start=1):

        metadata = paper.get("metadata") or paper
        title = metadata.get("title", "Unknown paper")

        pdf_urls = metadata.get("pdf_urls") or []

        if not pdf_urls:
            pdf_url = (
                metadata.get("extraction_pdf_url")
                or metadata.get("pdf_url")
            )

            if pdf_url:
                pdf_urls = [pdf_url]

        if isinstance(pdf_urls, str):
            pdf_urls = [pdf_urls]

        print(f"\nScraping paper {i}: {title}")

        extracted_text = None
        successful_url = None

        for url in pdf_urls:

            try:
                result = download_and_extract_pdf(url)

                if not result:
                    continue

                content = result.get("content")
                extraction_url = result.get("extraction_pdf_url")

                if isinstance(content, str) and content.strip():
                    extracted_text = content
                    successful_url = extraction_url or url
                    break

            except Exception as error:
                print(f"PDF error: {error}")

        if not extracted_text:

            print("FAILED: Could not extract PDF text.")

            failed_papers.append({
                "title": title,
                "reason": "PDF download or extraction failed."
            })

            continue

        metadata = dict(metadata)

        metadata["citation_pdf_url"] = (
            metadata.get("citation_pdf_url")
            or metadata.get("pdf_url")
            or successful_url
        )

        metadata["extraction_pdf_url"] = successful_url

        scraped_papers.append({
            "content": extracted_text,
            "metadata": metadata
        })

        print("SUCCESS: PDF extracted.")
        print(f"Extracted characters: {len(extracted_text)}")
        print(f"Extraction URL: {successful_url}")
        print("\nContent preview:")
        print(extracted_text[:500])

    print("\nScraping summary:")
    print(f"Successful: {len(scraped_papers)}")
    print(f"Failed: {len(failed_papers)}")

    return scraped_papers



def test_academic_rag(scraped_papers, topic):

    print("\n" + "=" * 65)
    print("STEP 3: ACADEMIC RAG INGESTION")
    print("=" * 65)

    if not scraped_papers:
        print("No extracted papers available for ingestion.")
        return

    result = add_academic_papers_to_rag(scraped_papers)

    print("\nIngestion result:")
    print(result)

    # -----------------------------------------------------
    # STEP 4: ACADEMIC RAG RETRIEVAL
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("STEP 4: ACADEMIC RAG RETRIEVAL")
    print("=" * 65)

    question = input(
        "\nEnter a question to retrieve information from the papers: "
    ).strip()

    if not question:
        question = topic

    retrieved_content = retrieve_from_academic_rag(
        query=question,
        k=18,
        candidate_k=70
    )

    print("\nRetrieved academic information:")
    print("-" * 65)
    print(retrieved_content)

    # -----------------------------------------------------
    # STEP 5: ACADEMIC RAG STATISTICS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("STEP 5: ACADEMIC RAG STATISTICS")
    print("=" * 65)

    stats = get_academic_rag_statistics()

    print(stats)



def main():

    print("\n")
    print("*" * 65)
    print("     COMPLETE ACADEMIC RESEARCH PIPELINE TEST")
    print("*" * 65)

    topic = input("\nEnter your research topic: ").strip()

    if not topic:
        print("Please enter a research topic.")
        return

    limit_input = input("Number of papers to search (default 5): ").strip()

    limit = int(limit_input) if limit_input else 5

    # STEP 1: Search OpenAlex
    papers = test_search(topic, limit)

    if not papers:
        return

    # STEP 2: Download PDFs and extract text
    scraped_papers = test_scraping(papers)

    if not scraped_papers:
        print("\nPipeline stopped: No papers were successfully scraped.")
        return

    # STEP 3, 4, 5: Ingest, check statistics and retrieve
    test_academic_rag(scraped_papers, topic)

    print("\n" + "*" * 65)
    print("COMPLETE PIPELINE TEST FINISHED")
    print("*" * 65)


if __name__ == "__main__":
    main()

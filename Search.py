
import os
import time
import requests

from datetime import date
from urllib.parse import urlsplit
from dotenv import load_dotenv


load_dotenv()


# =========================================================
# CONFIGURATION
# =========================================================

OPENALEX_URL = "https://api.openalex.org/works"

OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")

MAX_PDF_SIZE = 50 * 1024 * 1024  # 50 MB

MAX_SEMANTIC_RESULTS = 50

HEADERS = {
    "User-Agent": "MultiAgentResearchSystem/1.0",
    "Accept": "application/pdf, application/octet-stream, */*"
}


# =========================================================
# OPENALEX REQUEST WITH RATE-LIMIT HANDLING
# =========================================================

def fetch_openalex(params, max_retries=5):

    for attempt in range(max_retries):

        try:
            response = requests.get(
                OPENALEX_URL,
                params=params,
                headers=HEADERS,
                timeout=50
            )

            if response.status_code == 429:

                retry_after = response.headers.get("Retry-After")

                try:
                    wait_time = float(retry_after)
                except (TypeError, ValueError):
                    wait_time = min(2 ** (attempt + 1), 60)

                print(
                    f"OpenAlex rate limit reached. "
                    f"Waiting {wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            if response.status_code in (500, 502, 503, 504):

                wait_time = min(2 ** (attempt + 1), 60)

                print(
                    f"OpenAlex server error "
                    f"({response.status_code}). "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)
                continue

            response.raise_for_status()

            return response.json()

        except requests.exceptions.Timeout:
            print("OpenAlex request timed out.")

        except requests.exceptions.ConnectionError:
            print("OpenAlex connection failed.")

        except requests.exceptions.HTTPError:
            raise

        if attempt < max_retries - 1:
            time.sleep(min(2 ** (attempt + 1), 60))

    raise RuntimeError(
        "OpenAlex request failed after multiple retries. "
        "Check your API key and available API budget."
    )


# =========================================================
# GET DIRECT PDF URLS FROM LOCATIONS
# =========================================================

def get_direct_pdf_urls(paper):

    pdf_urls = []

    locations = paper.get("locations") or []

    if not isinstance(locations, list):
        return pdf_urls

    for location in locations:

        if not isinstance(location, dict):
            continue

        pdf_url = location.get("pdf_url")

        if not isinstance(pdf_url, str) or not pdf_url.strip():
            continue

        pdf_url = pdf_url.strip()

        # Only accept URLs whose path ends in .pdf.
        url_path = urlsplit(pdf_url).path.lower()

        if not url_path.endswith(".pdf"):
            continue

        if pdf_url not in pdf_urls:
            pdf_urls.append(pdf_url)

    return pdf_urls


# =========================================================
# CHECK WHETHER PDF URL IS DOWNLOADABLE
# =========================================================

def check_pdf_url(pdf_url):
    """
    Check whether a PDF URL is accessible and returns
    actual PDF data.

    Does not download the complete PDF or extract text.
    """

    try:

        with requests.get(
            pdf_url,
            headers=HEADERS,
            timeout=(15, 30),
            stream=True,
            allow_redirects=True
        ) as response:

            response.raise_for_status()

            content_length = response.headers.get("Content-Length")

            if content_length:

                try:
                    if int(content_length) > MAX_PDF_SIZE:
                        print("Rejected: PDF exceeds 50 MB.")
                        return False

                except ValueError:
                    pass

            # Read only the beginning of the response.
            first_chunk = next(
                response.iter_content(chunk_size=1024),
                b""
            )

            # Verify actual PDF signature.
            if not first_chunk.lstrip().startswith(b"%PDF-"):
                print("Rejected: URL did not return a valid PDF.")
                return False

            return True

    except requests.exceptions.RequestException as error:

        print(f"PDF URL verification failed: {error}")
        return False


# =========================================================
# BUILD PAPER METADATA
# =========================================================

def build_metadata(paper, pdf_url):

    primary_location = paper.get("primary_location") or {}

    if not isinstance(primary_location, dict):
        primary_location = {}

    source = primary_location.get("source") or {}

    if not isinstance(source, dict):
        source = {}

    biblio = paper.get("biblio") or {}

    if not isinstance(biblio, dict):
        biblio = {}

    open_access = paper.get("open_access") or {}

    if not isinstance(open_access, dict):
        open_access = {}

    authors = []

    for authorship in paper.get("authorships") or []:

        if not isinstance(authorship, dict):
            continue

        author = authorship.get("author") or {}

        if not isinstance(author, dict):
            continue

        name = author.get("display_name")

        if isinstance(name, str) and name.strip():
            authors.append(name.strip())

    # Find the source associated with the working PDF.
    pdf_source = None

    for location in paper.get("locations") or []:

        if not isinstance(location, dict):
            continue

        if location.get("pdf_url") == pdf_url:

            location_source = location.get("source") or {}

            if isinstance(location_source, dict):

                pdf_source = {
                    "name": location_source.get("display_name"),
                    "publisher": location_source.get(
                        "host_organization_name"
                    ),
                    "type": location_source.get("type")
                }

            break

    return {
        "openalex_id": paper.get("id"),
        "title": paper.get("title"),
        "year": paper.get("publication_year"),
        "publication_date": paper.get("publication_date"),
        "journal": source.get("display_name"),
        "journal_publisher": source.get("host_organization_name"),
        "volume": biblio.get("volume"),
        "cited_by_count": paper.get("cited_by_count", 0),
        "doi": paper.get("doi"),
        "authors": authors,
        "paper_type": paper.get("type"),
        "open_access": open_access.get("is_oa"),
        "pdf_url": pdf_url,
        "pdf_urls": [pdf_url],
        "pdf_source": pdf_source,
        "relevance_score": paper.get("relevance_score")
    }


# =========================================================
# SEARCH RESEARCH PAPERS USING SEMANTIC SEARCH
# =========================================================

def search_research_papers(topic, limit=10):

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("Research topic cannot be empty.")

    if len(topic) > 2000:
        raise ValueError(
            "OpenAlex semantic search supports a maximum "
            "query length of 2000 characters."
        )

    current_date = date.today()

    start_date = current_date.replace(
        year=current_date.year - 10
    )

    limit = max(1, min(int(limit), MAX_SEMANTIC_RESULTS))

    params = {
        "search.semantic": topic.strip(),
        "filter": (
            f"publication_year:{start_date.year}-{current_date.year},"
            "is_oa:true,"
            "type:article,"
            "is_retracted:false,"
            "has_abstract:true"
        ),
        "per_page": MAX_SEMANTIC_RESULTS,
        "page": 1
    }

    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY

    papers = []
    seen_ids = set()

    rejected_count = 0
    checked_count = 0

    print("\n========== SEMANTIC SEARCH STARTED ==========")
    print(f"Search topic: {topic}")
    print(f"Date range: {start_date} to {current_date}")
    print("Search method: OpenAlex Semantic Search")
    print(f"Requested paper limit: {limit}")
    print("Maximum semantic candidates: 50")
    print("PDF source: locations[].pdf_url")
    print("PDF verification: URL accessibility + PDF signature")
    print("PDF extraction: Handled separately by scraper.py")
    print("==============================================")

    # 1. Execute semantic search.
    try:
        data = fetch_openalex(params)

    except Exception as error:
        print(f"\nSemantic search failed: {error}")
        return []

    results = data.get("results") or []

    print(f"\nSemantic candidates retrieved: {len(results)}")

    # 2. Process candidates until requested limit is reached.
    for paper in results:

        if len(papers) >= limit:
            break

        paper_id = paper.get("id")

        if not isinstance(paper_id, str) or not paper_id:
            rejected_count += 1
            continue

        if paper_id in seen_ids:
            continue

        seen_ids.add(paper_id)

        # Check exact publication date.
        publication_date = paper.get("publication_date")

        try:
            if not isinstance(publication_date, str):
                rejected_count += 1
                continue

            published = date.fromisoformat(publication_date)

            if not (start_date <= published <= current_date):
                rejected_count += 1
                continue

        except (ValueError, TypeError):
            rejected_count += 1
            continue

        # Check OpenAlex cached PDF availability.
        has_content = paper.get("has_content") or {}

        if (
            not isinstance(has_content, dict)
            or has_content.get("pdf") is not True
        ):
            rejected_count += 1
            continue

        # Get direct PDF URLs.
        pdf_urls = get_direct_pdf_urls(paper)

        if not pdf_urls:
            rejected_count += 1
            continue

        verified_pdf_url = None

        # Try every available URL until one passes verification.
        for pdf_url in pdf_urls:

            checked_count += 1

            if check_pdf_url(pdf_url):
                verified_pdf_url = pdf_url
                break

        # Reject paper if none of its URLs passed.
        if not verified_pdf_url:
            rejected_count += 1
            continue

        # Build metadata using the verified URL.
        metadata = build_metadata(
            paper,
            verified_pdf_url
        )

        metadata["extraction_pdf_url"] = verified_pdf_url

        # Return metadata only. No PDF content is extracted here.
        papers.append({
            "metadata": metadata
        })

        print("\n----------------------------------------------")
        print(f"ACCEPTED PAPER {len(papers)}")
        print("----------------------------------------------")
        print(f"Title: {metadata.get('title')}")
        print(f"Year: {metadata.get('year')}")
        print(f"Authors: {metadata.get('authors')}")
        print(f"Journal: {metadata.get('journal')}")
        print(f"DOI: {metadata.get('doi')}")
        print(f"Verified PDF URL: {verified_pdf_url}")
        print(
            f"Semantic relevance score: "
            f"{metadata.get('relevance_score')}"
        )

    # 3. Final summary.
    returned_count = len(papers)
    limit_fulfilled = returned_count >= limit

    print("\n========== SEMANTIC SEARCH SUMMARY ==========")
    print(f"Search topic: {topic}")
    print(f"Date range: {start_date} to {current_date}")
    print(f"Semantic candidates: {len(results)}")
    print(f"Requested limit: {limit}")
    print(f"Accepted papers: {returned_count}")
    print(f"Rejected papers: {rejected_count}")
    print(f"PDF URLs checked: {checked_count}")

    print(
        f"Limit fulfilled: {'YES' if limit_fulfilled else 'NO'}"
    )

    if not limit_fulfilled:
        print(f"Missing papers: {limit - returned_count}")

    print("==============================================")

    return papers


# =========================================================
# TEST SEARCH.PY
# =========================================================

if __name__ == "__main__":

    query = input("\nEnter your research query: ").strip()

    results = search_research_papers(
        query,
        limit=10
    )

    for index, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print("\n" + "=" * 60)
        print(f"PAPER {index}")
        print("=" * 60)

        print("Title:", metadata.get("title"))
        print("Year:", metadata.get("year"))
        print("Authors:", metadata.get("authors"))
        print("Journal:", metadata.get("journal"))
        print("DOI:", metadata.get("doi"))
        print("PDF URL:", metadata.get("pdf_url"))

        print(
            "Semantic relevance score:",
            metadata.get("relevance_score")
        )


import os
import time
import requests

from datetime import date
from urllib.parse import urlsplit
from dotenv import load_dotenv
from Agent.node import PauseController


# load environment variables from a .env file  Then os.getenv("KEY_name") returns key
load_dotenv()

# configuration
#------------------------------------------------
OPENALEX_URL = "https://api.openalex.org/works"
OPENALEX_API_KEY = os.getenv("OPENALEX_API_KEY")
MAX_PDF_SIZE = 50 * 1024 * 1024  # 50 MB
#openAlex semantic search returns at most 50 results so use this as our candidate pool size
MAX_SEMANTIC_RESULTS = 50
# Headers sent with every request.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

def _pause_aware_sleep(seconds):
    """Wait in short intervals so a workflow pause is observed promptly."""
    deadline = time.monotonic() + max(0, seconds)
    while True:
        PauseController.pause_checkpoint()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.2, remaining))


#open ALex with rate limit handling
#-------------------------------------------------------
def fetch_openalex(params, max_retries=5):
    for attempt in range(max_retries):
        PauseController.pause_checkpoint()
        try:
            # timeout=50 stops will stop program waiting foreve without timeout a dead server freezes the whole script and we get an error after 50 seconds and move on.
            response = requests.get(
                OPENALEX_URL,
                params=params,
                headers=HEADERS,
                timeout=(5, 5)
            )
            # if you get 429 means too many requests
            if response.status_code == 429:
                 #  if server tell us how many seconds to wait we convert into float and keep it in wait_time
                retry_after = response.headers.get("Retry-After")
                try:
                    wait_time = float(retry_after)
                 #if no number was given we wait in powers of 2  meannig like 2,4,8 but it is capped at 60   
                except (TypeError, ValueError):
                    wait_time = min(2 ** (attempt + 1), 60)
                print(
                    f"OpenAlex rate limit reached. "
                    f"Waiting {wait_time} seconds..."
                )
                _pause_aware_sleep(wait_time)
                continue
            # means if issue from sever
            if response.status_code in (500, 502, 503, 504):
                #wait 
                wait_time = min(2 ** (attempt + 1), 60)

                print(
                    f"OpenAlex server error "
                    f"({response.status_code}). "
                    f"Retrying in {wait_time} seconds..."
                )
                _pause_aware_sleep(wait_time)
                continue
             # Any other bad status e.g 404 will stop here.   
            response.raise_for_status()
            PauseController.pause_checkpoint()
            payload = response.json()
            PauseController.pause_checkpoint()
            return payload
        except requests.exceptions.Timeout:
            print("OpenAlex request timed out.")
        except requests.exceptions.ConnectionError:
            print("OpenAlex connection failed.")
        # we do not retry a bad request
        except requests.exceptions.HTTPError:
            raise
        # Wait before the next try.   
        if attempt < max_retries - 1:
            _pause_aware_sleep(min(2 ** (attempt + 1), 60))
    raise RuntimeError(
        "OpenAlex request failed after multiple retries. "
        "Check your API key and available API budget."
    )


#get direct urls from locations
#------------------------------------------
def get_direct_pdf_urls(paper):
    pdf_urls = []#start with an empty list 
    # some papers may have no locations or wrong type means not a list so we check before using
    locations = paper.get("locations") or []# if locations is none it becomes []
    # if locations is not a list retutn the empty list
    if not isinstance(locations, list):
        return pdf_urls
    # else go through each location in locations list  one by one
    for location in locations:
        PauseController.pause_checkpoint()
         # each location must be a dict if it is none or a string we skip it
        # paper = {
        #     "locations": [
        #         None, -> we skip this
        #         {"pdf_url": "https://example.com/.pdf"} -> we keep this
        #     ]
        # }
        if not isinstance(location, dict):
            continue
        # try to get the pdf_url field from this location if its missing we get none
        pdf_url = location.get("pdf_url")
         # kip if url is not a string or is empty or only spaces
        if not isinstance(pdf_url, str) or not pdf_url.strip():
            continue
        # else remove spaces from start and end and get the url
        pdf_url = pdf_url.strip()
        # only accept urls whose path ends in .pdf
        # urlsplit takes the URL apart while path gives only the path part and lower makes it lowercase so PDF is also acceptable
        url_path = urlsplit(pdf_url).path.lower()
          # if path does not end in pdf we skip this link
        if not url_path.endswith(".pdf"):
            continue
         # Do not add the same link twice not in checks if link is already in the list
        if pdf_url not in pdf_urls:
            pdf_urls.append(pdf_url)
    return pdf_urls


# check wether url is downloadable
#----------------------------------------------

def check_pdf_url(pdf_url):
    """
    Check whether a PDF URL is accessible and returns
    actual PDF data.

    Does not download the complete PDF or extract text.
    """
    try:
        PauseController.pause_checkpoint()
        # stream means we dont download the full file only read the start
        with requests.get(
            pdf_url,
            headers=HEADERS,
            timeout=(5, 5),# short read timeout allows pause checks between network waits
            stream=True,
            allow_redirects=True # means if a link moves to another link folow it 
        ) as response:  
            # If the server says 404 or 403 we give error og bad status
            response.raise_for_status()
            # try to read the file size from the header and if its missing we get none
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    # Reject the pdf if its size is greater than 50 MB.
                    if int(content_length) > MAX_PDF_SIZE:
                        print("Rejected: PDF exceeds 50 MB.")
                        return False

                except ValueError:
                      # the size is not a number so we just skip
                    pass
            # read only the beginning of the response. here be means empty bytes if nothing comes
            PauseController.pause_checkpoint()
            first_chunk = next(
                response.iter_content(chunk_size=1024),
                b""
            )
            PauseController.pause_checkpoint()
            # verify actual pdf signature lstrip removes spaces at the start and startswith checks if its starts with %PDF-
            if not first_chunk.lstrip().startswith(b"%PDF-"):
                print("Rejected: URL did not return a valid PDF.")
                return False
            #everything is fine return true
            return True

    except requests.exceptions.RequestException as error:
         # Any network problem like timeout ,connection fail etc
        print(f"PDF URL verification failed: {error}")
        return False

# build paper metadata
#---------------------------------------------------------
def build_metadata(paper, pdf_url):
    #get primary_location if emtpy we do {}
    primary_location = paper.get("primary_location") or {}
    # check if its a dict if not set it empty {}
    if not isinstance(primary_location, dict):
        primary_location = {}
    # source is inside primary_location and  it gives us journal name and publisher
    source = primary_location.get("source") or {}
    #check source type if not dict set to {}
    if not isinstance(source, dict):
        source = {}
    # biblio holds volume, issue, first page, last page
    biblio = paper.get("biblio") or {}
    #check if bilbio type if not dict set to {}
    if not isinstance(biblio, dict):
        biblio = {}
    # open_access holds is_oa which is true or false .true means the paper is free to read
    open_access = paper.get("open_access") or {}

    if not isinstance(open_access, dict):
        open_access = {}
    #initialize the author list as empty
    authors = []
    # loop through authorships list if mepty use []
    for authorship in paper.get("authorships") or []:
        #    authorships = [
        #       {"author": {"display_name": "Ali"}},    
        #       {"author": {"display_name": "Sara"}},  
        #   ]
        # inisde authorship we have dictionaries like this above so if authorship not dict skip it
        if not isinstance(authorship, dict):
            continue
        # read the author field if missing use {}
        author = authorship.get("author") or {}
        #author is not a dict  skip it
        if not isinstance(author, dict):
            continue
        #get name of author
        name = author.get("display_name")
        #if name is string so remove the spaces and append in authors list
        if isinstance(name, str) and name.strip():
            authors.append(name.strip())

    # find where the pdf came from like which source
    pdf_source = None

    for location in paper.get("locations") or []:
        # if location is not a dict so skip it
        if not isinstance(location, dict):
            continue
         # this is the link we verified
        if location.get("pdf_url") == pdf_url:
              # read source inside this location if missing use{}
            location_source = location.get("source") or {}
            # if location_source is a dict
            if isinstance(location_source, dict):
                #get name ,publisher and type
                pdf_source = {
                    "name": location_source.get("display_name"),
                    "publisher": location_source.get(
                        "host_organization_name"
                    ),
                    "type": location_source.get("type")
                }
            # as soon as the match is found break the loop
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


# search resrach papers using semantic search
#------------------------------------------------------------
def search_research_papers(topic, limit=10):
    #topic must be text and not only spaces
    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("Research topic cannot be empty.")
    #openAlex only accepts topics up to 2000 characters
    if len(topic) > 2000:
        raise ValueError(
            "OpenAlex semantic search supports a maximum "
            "query length of 2000 characters."
        )
    # We only want papers from the last 10 years
    current_date = date.today()
    start_date = current_date.replace(
        year=current_date.year - 10
    )
    # OpenAlex max is 50 results in semantic search so keep within that limit
    limit = max(1, min(int(limit), MAX_SEMANTIC_RESULTS))
    #build the request
    params = {
        "search.semantic": topic.strip(),
        "filter": (
            f"publication_year:{start_date.year}-{current_date.year},"
            "is_oa:true,"
            "type:article,"# no books or datasets 
            "is_retracted:false,"# no retracted papers
            "has_abstract:true"
        ),
        "per_page": MAX_SEMANTIC_RESULTS,
        "page": 1
    }
    #add api key
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY    
    papers = []# final good papers we return
    seen_ids = set() # those ids we already saw so thst no dupliccation is made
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
    #get the results list
    results = data.get("results") or []
    print(f"\nSemantic candidates retrieved: {len(results)}")
    # 2. Process candidates until requested limit is reached.
    for paper in results:
        PauseController.pause_checkpoint()
        #checks if we already have enough papeprs then we stop
        if len(papers) >= limit:
            break
        # check if paper_id is valid if not then reject+=1
        paper_id = paper.get("id")
        if not isinstance(paper_id, str) or not paper_id:
            rejected_count += 1
            continue
        # check if this id is already not seen before if not then add it for the next time 
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)
        # Check exact publication date.
        publication_date = paper.get("publication_date")
        try:
            # if date not valid reject+=1
            if not isinstance(publication_date, str):
                rejected_count += 1
                continue
            # convert e.g "2023-05-14" to a real date object
            published = date.fromisoformat(publication_date)
            # must be inside the 10 yrs
            if not (start_date <= published <= current_date):
                rejected_count += 1
                continue
        except (ValueError, TypeError):
            #bad date format reject+=1
            rejected_count += 1
            continue
        # true here means openALex has it
        has_content = paper.get("has_content") or {}
        if (
            #check if not a dict or {pdf:false} reject+=1 
            not isinstance(has_content, dict)
            or has_content.get("pdf") is not True
        ):
            rejected_count += 1
            continue
        # get direct PDF URLs.
        pdf_urls = get_direct_pdf_urls(paper)
        if not pdf_urls:
            rejected_count += 1
            continue
        verified_pdf_url = None
        # Try every available URL in the list until one passes verification.
        for pdf_url in pdf_urls:
            PauseController.pause_checkpoint()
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




if __name__ == "__main__":

    query = input("\nEnter your research query: ").strip()

    results = search_research_papers(
        query,
        limit=10
    )

    for index, result in enumerate(results, start=1):
        PauseController.pause_checkpoint()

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

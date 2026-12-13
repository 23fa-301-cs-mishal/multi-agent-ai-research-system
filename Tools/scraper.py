
import requests
import pymupdf
import re

from Agent.node import PauseController

# here max  pdf file size allowed is 50MB
MAX_PDF_SIZE = 50 * 1024 * 1024

# we use http headers  when requesting  the pdf files as these  request appear similar to a browser request.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def remove_references(text):
    """Remove the references/bibliography section."""
# Possible headings that can be for the references section of a paper
    reference_headings = [
        r"references",
        r"bibliography",
        r"works cited",
        r"literature cited",
        r"references and notes",
        r"references cited",
        r"Refrences",
    ]

     # this is kind of a regular expression where you find reference headings, including headings with section numbers.
    # The search ignores uppercase and lowercase differences
    pattern = re.compile(
        r"(?im)^[ \t]*(?:\d+(?:\.\d+)*[.)]?\s+)?(?:"
        + "|".join(reference_headings)
        + r")[ \t]*:?[ \t]*$"
    )
    # Only look for the references heading in the last 45% of the paper because thsts mostly where the refrences are 
    minimum_position = int(len(text) * 0.55)
     # Search for a references heading in the paper
    for match in pattern.finditer(text):
        # checks if the references heading is found in the last 45% of the paper foe r.g if the paper had 10000 characters and the search start from position 5500
        # so if the references heading was found at position 7000 the condition becomes true 7000 > 5500
        if match.start() >= minimum_position:
            print("References section detected and removed.")
            return text[:match.start()].rstrip()
    # If no references heading is found, return the original text
    print("No references heading detected.")

    return text


def download_and_extract_pdf(pdf_url: str) -> dict | None:
    """
    Download PDF, verify it, extract text,
    remove references, and return cleaned content with pdf_url.
    """

    try:
        # send a get request to download the pdf from the given url. here streaming will avoid loading the whole file into memory before checking the size
        PauseController.pause_checkpoint()
        with requests.get(
            pdf_url,
            headers=HEADERS,
            timeout=(5, 5),
            stream=True,
            allow_redirects=True
        ) as response:
            
             # Raise an exception if the server returns an unsuccessful hhtp status code
            response.raise_for_status()
             # Get the  file size if the server provides it.
            content_length = response.headers.get("Content-Length")

            if content_length:
                try:
                     # Reject if its size is greater than 50 MB
                    if int(content_length) > MAX_PDF_SIZE:
                        print("Rejected: PDF exceeds 50 MB.")
                        return None
                except ValueError:
                    pass
            # store the downloaded pdf in bytearray.       
            pdf_bytes = bytearray()
             # now download the pdf in small parts.
            for chunk in response.iter_content(chunk_size=8192):
                PauseController.pause_checkpoint()
                # Ignore empty chunks if they come
                if not chunk:
                    continue
                # Append the downloaded chunk to the PDF data.   
                pdf_bytes.extend(chunk)
                 # check the actual downloaded size because what if the content_length leader was missing or inncorect
                if len(pdf_bytes) > MAX_PDF_SIZE:
                    print("Rejected: PDF exceeds 50 MB.")
                    return None

            PauseController.pause_checkpoint()
            # now verify that the downloaded file is actually a PDF
            # The PDF signature should begin with %PDF-
            if not bytes(pdf_bytes[:1024]).lstrip().startswith(b"%PDF-"):
                print("Rejected: URL did not return a PDF.")
                return None
            # Initialize the document variable 
            document = None

            try:
                # Open the downloaded pdf directly from memory without saving it to a temporary file
                document = pymupdf.open(
                    stream=bytes(pdf_bytes),
                    filetype="pdf"
                )
                 # Reject pdf that contain no pages.
                if document.page_count == 0:
                    return None
                 # else store the extracted text of individual pages
                extracted_pages = []
                # now iterate through every page in the pdf
                for page in document:
                    PauseController.pause_checkpoint()
                     # extract plain text from the current page
                    page_text = page.get_text("text")
                    # Only keep valid non-empty page content
                    if (
                        isinstance(page_text, str)
                        and page_text.strip()
                    ):
                        extracted_pages.append(page_text.strip())
                # now combine all extracted page content into one string  "\n\n" for miaintaing the seaperation b/w pages
                extracted_text = "\n\n".join(
                    extracted_pages
                ).strip()
                # Reject pdfs that do not contain extractable text
                if not extracted_text:
                    print("Rejected: PDF has no extractable text.")
                    return None

                # Remove the references section after getting the complete document content inside
                cleaned_text = remove_references(extracted_text)
                # ensure that some meaningful content remains after we remove the refrences section
                if not cleaned_text.strip():
                    print("Rejected: No content remaining after cleaning.")
                    return None
                 # return the cleaned research paper content and the final URL after any http redirects.
                return {
                     "content": cleaned_text,
                     "extraction_pdf_url": response.url
                    }

            finally:
                 # close the pdf document to release resources even if extraction fails.
                if document is not None:
                    document.close()
    # handle errors related to http requests and pdf downloads.
    except requests.exceptions.RequestException as error:

        print(f"PDF download failed: {error}")
        return None
    # handle unexpected errors e.g during pdf opening, text extraction, or content cleaning.
    except Exception as error:

        print(f"PDF extraction failed: {error}")
        return None

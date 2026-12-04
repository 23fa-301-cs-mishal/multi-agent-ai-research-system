
import requests
import pymupdf
import re

MAX_PDF_SIZE = 50 * 1024 * 1024

HEADERS = {
    "User-Agent": "MultiAgentResearchSystem/1.0",
    "Accept": "application/pdf, application/octet-stream, */*"
}


def remove_references(text):
    """Remove the references/bibliography section."""

    reference_headings = [
        r"references",
        r"bibliography",
        r"works cited",
        r"literature cited",
        r"references and notes",
        r"references cited",
    ]

    pattern = re.compile(
        r"(?im)^[ \t]*(?:\d+(?:\.\d+)*[.)]?\s+)?(?:"
        + "|".join(reference_headings)
        + r")[ \t]*:?[ \t]*$"
    )

    minimum_position = int(len(text) * 0.55)

    for match in pattern.finditer(text):

        if match.start() >= minimum_position:
            print("References section detected and removed.")
            return text[:match.start()].rstrip()

    print("No references heading detected.")

    return text


def download_and_extract_pdf(pdf_url: str) -> dict | None:
    """
    Download PDF, verify it, extract text,
    remove references, and return cleaned content with pdf_url.
    """

    try:

        with requests.get(
            pdf_url,
            headers=HEADERS,
            timeout=(15, 90),
            stream=True,
            allow_redirects=True
        ) as response:

            response.raise_for_status()

            content_length = response.headers.get("Content-Length")

            if content_length:
                try:
                    if int(content_length) > MAX_PDF_SIZE:
                        print("Rejected: PDF exceeds 50 MB.")
                        return None
                except ValueError:
                    pass

            pdf_bytes = bytearray()

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                pdf_bytes.extend(chunk)

                if len(pdf_bytes) > MAX_PDF_SIZE:
                    print("Rejected: PDF exceeds 50 MB.")
                    return None

            # Verify actual PDF signature.
            if not bytes(pdf_bytes[:1024]).lstrip().startswith(b"%PDF-"):
                print("Rejected: URL did not return a PDF.")
                return None

            document = None

            try:

                document = pymupdf.open(
                    stream=bytes(pdf_bytes),
                    filetype="pdf"
                )

                if document.page_count == 0:
                    return None

                extracted_pages = []

                for page in document:

                    page_text = page.get_text("text")

                    if (
                        isinstance(page_text, str)
                        and page_text.strip()
                    ):
                        extracted_pages.append(page_text.strip())

                extracted_text = "\n\n".join(
                    extracted_pages
                ).strip()

                if not extracted_text:
                    print("Rejected: PDF has no extractable text.")
                    return None

                # Remove references after complete extraction.
                cleaned_text = remove_references(extracted_text)

                if not cleaned_text.strip():
                    print("Rejected: No content remaining after cleaning.")
                    return None

                return {
                     "content": cleaned_text,
                     "extraction_pdf_url": response.url
                    }

            finally:

                if document is not None:
                    document.close()

    except requests.exceptions.RequestException as error:

        print(f"PDF download failed: {error}")
        return None

    except Exception as error:

        print(f"PDF extraction failed: {error}")
        return None

import pymupdf
from pathlib import Path


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers
    and source metadata.
    """

    if not file_path or not str(file_path).strip():
        raise ValueError("PDF file path cannot be empty.")

    pdf_path = Path(file_path).expanduser()

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not pdf_path.is_file():
        raise ValueError("The provided path is not a file.")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    documents = []
    total_pages = 0
    empty_pages = 0

    try:

        with pymupdf.open(pdf_path) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    "This PDF is password-protected."
                )

            total_pages = len(pdf)

            if total_pages == 0:
                raise ValueError("The PDF contains no pages.")

            for page_number, page in enumerate(pdf, start=1):

                text = page.get_text("text").strip()

                if not text:
                    empty_pages += 1
                    continue

                documents.append({
                    "text": text,
                    "page": page_number,
                    "source": pdf_path.name
                })

    except (ValueError, FileNotFoundError):
        raise

    except pymupdf.FileDataError as error:
        raise ValueError(
            f"Unable to read PDF file: {error}"
        ) from error

    if not documents:
        raise ValueError(
            "No extractable text found in this PDF. "
            "It may be a scanned document requiring OCR."
        )

    print("\nPDF extraction completed.")
    print(f"Source: {pdf_path.name}")
    print(f"Total PDF pages: {total_pages}")
    print(f"Pages extracted: {len(documents)}")
    print(f"Empty pages skipped: {empty_pages}")

    return documents


if __name__ == "__main__":

    pdf_path = input(
        "Enter research paper PDF path: "
    ).strip().strip('"')

    try:

        pages = load_pdf(pdf_path)

        print("\nFirst page preview:")
        print(pages[0]["text"][:1000])

    except Exception as error:
        print(f"\nPDF extraction failed: {error}")

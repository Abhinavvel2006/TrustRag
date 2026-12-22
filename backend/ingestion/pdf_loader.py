import pymupdf
from pathlib import Path


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    documents = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append({
                "text": text,
                "page": page_number,
                "source": pdf_path.name
            })

    return documents


if __name__ == "__main__":
    pdf_path = input("Enter research paper PDF path: ").strip().strip('"')

    pages = load_pdf(pdf_path)

    print(f"\nPDF loaded successfully!")
    print(f"Total pages extracted: {len(pages)}")

    if pages:
        print("\nFirst page preview:")
        print(pages[0]["text"][:1000])

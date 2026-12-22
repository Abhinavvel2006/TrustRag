from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    pages = load_pdf(pdf_path)
    chunks = create_chunks(pages)

    print("\nChunking completed!")
    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))

    if chunks:
        print("\nFirst chunk:")
        print("Chunk ID:", chunks[0]["chunk_id"])
        print("Page:", chunks[0]["page"])
        print("Source:", chunks[0]["source"])
        print("Text:", chunks[0]["text"][:500])


if __name__ == "__main__":
    main()

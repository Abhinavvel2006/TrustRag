from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks
from backend.retrieval.bm25_store import BM25Store


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    pages = load_pdf(pdf_path)
    chunks = create_chunks(pages)

    store = BM25Store()

    total = store.build_index(chunks)

    print("\nBM25 index created successfully!")
    print("Indexed chunks:", total)

    query = input("\nEnter your research question: ")

    results = store.search(query, top_k=5)

    print("\nBM25 retrieved passages:")

    for result in results:
        print("\nPage:", result["page"])
        print("Score:", round(result["bm25_score"], 4))
        print("Text:", result["text"][:400])


if __name__ == "__main__":
    main()

from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks
from backend.retrieval.vector_store import VectorStore


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    pages = load_pdf(pdf_path)
    chunks = create_chunks(pages)

    store = VectorStore()

    total = store.build_index(chunks)
    store.save()

    print(f"\nFAISS index created successfully!")
    print(f"Indexed chunks: {total}")

    query = input("\nEnter your research question: ")

    results = store.search(query, top_k=5)

    print("\nRetrieved passages:")

    for result in results:
        print("\nPage:", result["page"])
        print("Score:", round(result["similarity_score"], 4))
        print("Text:", result["text"][:400])


if __name__ == "__main__":
    main()

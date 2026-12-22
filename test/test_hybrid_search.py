from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks
from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.hybrid_search import HybridSearch


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    # Load and chunk document
    pages = load_pdf(pdf_path)
    chunks = create_chunks(pages)

    # Build dense retrieval index
    vector_store = VectorStore()
    vector_store.build_index(chunks)

    # Build BM25 index
    bm25_store = BM25Store()
    bm25_store.build_index(chunks)

    # Initialize hybrid search
    hybrid = HybridSearch(vector_store, bm25_store)

    query = input("\nEnter your research question: ")

    results = hybrid.search(query, top_k=5)

    print("\nHybrid Search Results (RRF):")

    for result in results:
        print("\nChunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("RRF Score:", round(result["rrf_score"], 5))
        print("Text:", result["text"][:400])


if __name__ == "__main__":
    main()

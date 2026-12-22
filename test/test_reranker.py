from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks
from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.hybrid_search import HybridSearch
from backend.retrieval.reranker import Reranker


def main():
    pdf_path = input("Enter PDF path: ").strip().strip('"')

    # Load document and create chunks
    pages = load_pdf(pdf_path)
    chunks = create_chunks(pages)

    # Build retrieval indexes
    vector_store = VectorStore()
    vector_store.build_index(chunks)

    bm25_store = BM25Store()
    bm25_store.build_index(chunks)

    # Perform hybrid retrieval
    hybrid = HybridSearch(vector_store, bm25_store)

    query = input("\nEnter your research question: ")

    hybrid_results = hybrid.search(query, top_k=10)

    print("\nHybrid retrieval completed.")

    # Perform Cross-Encoder reranking
    reranker = Reranker()

    reranked_results = reranker.rerank(
        query,
        hybrid_results,
        top_k=5
    )

    print("\nCross-Encoder Reranking Results:")

    for rank, result in enumerate(reranked_results, start=1):
        print("\nRank:", rank)
        print("Chunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("Reranker Score:", round(result["reranker_score"], 4))
        print("Text:", result["text"][:400])


if __name__ == "__main__":
    main()

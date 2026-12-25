from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks
from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.hybrid_search import HybridSearch
from backend.retrieval.reranker import Reranker
from backend.generation.qwen_generator import QwenGenerator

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

        # Generate evidence-grounded answer using Qwen
    print("\nGenerating answer with TrustRAG Qwen...")

    generator = QwenGenerator(
    embedding_model=vector_store.model,
    citation_threshold=0.55
    )  

    result = generator.generate(
        question=query,
        retrieved_chunks=reranked_results
    )

    print("\n========== TRUST RAG ANSWER ==========")
    print(result["answer"])

    print("\n========== EVIDENCE REFERENCES ==========")

    for citation in result["citations"]:
        print(
            f"[{citation['evidence_id']}] "
            f"Source: {citation['source']} | "
            f"Page: {citation['page']} | "
            f"Chunk: {citation['chunk_id']}"
        )

    print("\nEvidence count:", result["evidence_count"])

if __name__ == "__main__":
    main()

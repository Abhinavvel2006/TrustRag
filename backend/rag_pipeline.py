from pathlib import Path

from backend.config import (
    DENSE_TOP_K,
    BM25_TOP_K,
    FINAL_TOP_K,
)

from backend.ingestion.pdf_loader import load_pdf
from backend.ingestion.chunker import create_chunks

from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_store import BM25Store
from backend.retrieval.hybrid_search import HybridSearch
from backend.retrieval.reranker import Reranker

from backend.generation.qwen_generator import QwenGenerator


class RAGPipeline:
    """
    Central orchestrator for the TrustRAG system.

    Coordinates:
    PDF ingestion -> Chunking -> Dense/BM25 indexing
    -> Hybrid retrieval -> Reranking
    -> Qwen generation -> Citation verification
    """

    def __init__(self):

        print("\nInitializing TrustRAG pipeline...")

        # Initialize dense retrieval and embedding model.
        self.vector_store = VectorStore()

        # Initialize keyword retrieval.
        self.bm25_store = BM25Store()

        # Initialize hybrid retrieval.
        self.hybrid_search = HybridSearch(
            vector_store=self.vector_store,
            bm25_store=self.bm25_store
        )

        # Load reranker only when first needed.
        self.reranker = None

        # Initialize Qwen generator and citation matcher.
        self.generator = QwenGenerator(
            embedding_model=self.vector_store.model,
            citation_threshold=0.55
        )

        self.is_indexed = False
        self.current_source = None
        self.total_chunks = 0

        print("TrustRAG pipeline initialized.")

    
    def ingest_pdf(self, file_path: str) -> dict:
        """
        Ingest a PDF and build dense and sparse indexes.

        Preserve the previous working indexes if ingestion fails.
        """

        if not file_path or not str(file_path).strip():
            raise ValueError("PDF path cannot be empty.")

        pdf_path = Path(file_path).expanduser()

        print("\n========== PDF INGESTION ==========")

        # Step 1: Extract PDF text.
        pages = load_pdf(str(pdf_path))

        print(f"Extracted pages: {len(pages)}")

        # Step 2: Create chunks.
        chunks = create_chunks(pages)

        if not chunks:
            raise ValueError("No text chunks were created.")

        print(f"Created chunks: {len(chunks)}")

        # Preserve the previous working indexes.
        previous_vector_state = (
            self.vector_store.index,
            self.vector_store.chunks,
            self.vector_store.dimension,
        )

        previous_bm25_state = (
            self.bm25_store.index,
            self.bm25_store.chunks,
        )

        try:
            # Step 3: Build dense index.
            print("\nBuilding dense vector index...")

            dense_count = self.vector_store.build_index(chunks)

            # Step 4: Build BM25 index.
            print("\nBuilding BM25 index...")

            bm25_count = self.bm25_store.build_index(chunks)

            if dense_count != bm25_count:
                raise RuntimeError(
                    "Dense and BM25 index sizes do not match."
                )

        except Exception:
            # Restore the previous working indexes.
            (
                self.vector_store.index,
                self.vector_store.chunks,
                self.vector_store.dimension,
            ) = previous_vector_state

            (
                self.bm25_store.index,
                self.bm25_store.chunks,
            ) = previous_bm25_state

            raise

        # Update pipeline metadata only after successful indexing.
        self.is_indexed = True
        self.current_source = pdf_path.name
        self.total_chunks = dense_count

        print("\nPDF ingestion completed successfully.")

        return {
            "status": "success",
            "source": self.current_source,
            "pages_extracted": len(pages),
            "chunks_created": dense_count,
            "dense_index_count": dense_count,
            "bm25_index_count": bm25_count,
        }

    def _load_reranker(self):
        """
        Load the Cross-Encoder once and reuse it.
        """

        if self.reranker is None:
            self.reranker = Reranker()

        return self.reranker


    def retrieve(
        self,
        question: str,
        dense_top_k=DENSE_TOP_K,
        bm25_top_k=BM25_TOP_K,
        final_top_k=FINAL_TOP_K
    ) -> list[dict]:
        """
        Retrieve evidence using hybrid search and cross-encoder reranking.

        Preserve one additional hybrid candidate when the reranker
        excludes it, improving evidence coverage.
        """

        if not self.is_indexed:
            raise RuntimeError(
                "No document indexed. Call ingest_pdf() first."
            )

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Research question cannot be empty.")

        if not all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value > 0
            for value in (dense_top_k, bm25_top_k, final_top_k)
        ):
            raise ValueError("Retrieval limits must be positive integers.")

        # Step 1: Hybrid retrieval.
        hybrid_results = self.hybrid_search.search(
            query=question,
            top_k=dense_top_k + bm25_top_k,
            dense_top_k=dense_top_k,
            bm25_top_k=bm25_top_k
        )

        if not hybrid_results:
            return []

        print("\n========== HYBRID CANDIDATES ==========")

        for i, item in enumerate(hybrid_results, start=1):
            print(
                f"Candidate {i}: "
                f"Page={item.get('page')}, "
                f"Chunk={item.get('chunk_id')}"
            )

        # Step 2: Cross-encoder reranking.
        reranker = self._load_reranker()

        reranked_results = reranker.rerank(
            query=question,
            retrieved_chunks=hybrid_results,
            top_k=final_top_k
        )

        if not reranked_results:
            return []

        # Step 3: Identify passages consistently.
        def chunk_identity(item):
            source = item.get("source")
            page = item.get("page")
            chunk_id = item.get("chunk_id")

            if (
                source is not None
                and page is not None
                and chunk_id is not None
            ):
                return ("metadata", source, page, chunk_id)

            return ("text", item.get("text", ""))

        # Step 4: Keep the strongest reranked passages.
        # Reserve one slot for an independently retrieved candidate.
        if final_top_k > 1:
            selected_results = [
                dict(item)
                for item in reranked_results[:final_top_k - 1]
            ]
        else:
            selected_results = [
                dict(item)
                for item in reranked_results[:final_top_k]
            ]

        selected_ids = {
            chunk_identity(item)
            for item in selected_results
        }

        # Step 5: Preserve the highest-ranked hybrid candidate
        # that was excluded by the cross-encoder.
        if len(selected_results) < final_top_k:
            for candidate in hybrid_results:
                candidate_id = chunk_identity(candidate)

                if candidate_id not in selected_ids:
                    fallback_candidate = dict(candidate)
                    fallback_candidate["selection_reason"] = (
                        "hybrid_retrieval_coverage"
                    )

                    selected_results.append(fallback_candidate)
                    break

        # Mark the reranked selections for diagnostics.
        for item in selected_results:
            if "selection_reason" not in item:
                item["selection_reason"] = "cross_encoder_reranking"

        print("\n========== FINAL EVIDENCE SELECTION ==========")

        for i, item in enumerate(selected_results, start=1):
            print(
                f"Evidence {i}: "
                f"Page={item.get('page')}, "
                f"Chunk={item.get('chunk_id')}, "
                f"Reason={item.get('selection_reason')}"
            )

        print("========== END EVIDENCE SELECTION ==========\n")

        return selected_results


    def ask(self, question: str) -> dict:
        """
        Complete TrustRAG question-answering workflow.
        """

        if not self.is_indexed:
            raise RuntimeError(
                "Please ingest a research PDF before asking questions."
            )

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Research question cannot be empty.")

        print("\n========== TRUST RAG QUERY ==========")
        print(f"Question: {question}")

        # Step 1: Hybrid retrieval and reranking.
        retrieved_chunks = self.retrieve(question)

        if not retrieved_chunks:
            return {
                "question": question,
                "answer": "The available evidence is insufficient.",
                "citations": [],
                "evidence_count": 0,
                "verification_status": "insufficient_evidence",
                "retrieved_chunks": 0,
            }

        print(
            f"\nRelevant passages selected: "
            f"{len(retrieved_chunks)}"
        )

        # temporary diagnostic print statements
        print("\n========== RAG DEBUG ==========")
        print("Question:", question)
        print("Retrieved chunks:", len(retrieved_chunks))

        for i, chunk in enumerate(retrieved_chunks, start=1):
            print(f"\n--- Evidence {i} ---")
            print("Page:", chunk.get("page"))
            print("Text:", chunk.get("text", "")[:1000])

        # Step 2: Qwen generation and citation verification.
        result = self.generator.generate(
            question=question,
            retrieved_chunks=retrieved_chunks
        )

        # Step 3: Return structured result.
        return {
            "question": question,
            "answer": result["answer"],
            "citations": result["citations"],
            "evidence_count": result["evidence_count"],
            "verification_status": result["verification_status"],
            "retrieved_chunks": len(retrieved_chunks),
            "source": self.current_source,
        }

from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_store import BM25Store


class HybridSearch:

    def __init__(self, vector_store, bm25_store, rrf_k=60):
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k

    def search(self, query: str, top_k=5):

        dense_results = self.vector_store.search(
            query, top_k=10
        )

        bm25_results = self.bm25_store.search(
            query, top_k=10
        )

        fused_scores = {}
        chunk_lookup = {}

        for results in [dense_results, bm25_results]:

            for rank, chunk in enumerate(results, start=1):

                chunk_id = chunk["chunk_id"]

                score = 1 / (self.rrf_k + rank)

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0) + score
                )

                chunk_lookup[chunk_id] = chunk

        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        final_results = []

        for chunk_id in ranked_ids[:top_k]:

            result = chunk_lookup[chunk_id].copy()
            result["rrf_score"] = fused_scores[chunk_id]

            final_results.append(result)

        return final_results

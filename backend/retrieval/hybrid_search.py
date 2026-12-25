class HybridSearch:

    def __init__(
        self,
        vector_store,
        bm25_store,
        rrf_k=60,
        candidate_k=10
    ):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be greater than zero.")

        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k

    @staticmethod
    def _chunk_identity(chunk):
        """
        Generate a stable identity for a retrieved chunk.
        """

        source = chunk.get("source")
        page = chunk.get("page")
        chunk_id = chunk.get("chunk_id")

        if source is not None and page is not None and chunk_id is not None:
            return ("metadata", source, page, chunk_id)

        # Fallback for chunks with incomplete metadata.
        return ("text", chunk.get("text", ""))

    def search(
        self,
        query: str,
        top_k=5,
        dense_top_k=None,
        bm25_top_k=None
    ):
        """
        Perform dense and sparse retrieval independently,
        then combine results using Reciprocal Rank Fusion.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        dense_limit = (
            self.candidate_k
            if dense_top_k is None
            else dense_top_k
        )

        bm25_limit = (
            self.candidate_k
            if bm25_top_k is None
            else bm25_top_k
        )

        if dense_limit <= 0 or bm25_limit <= 0:
            raise ValueError("Retrieval limits must be positive.")

        query = query.strip()

        # 1. Dense semantic retrieval.
        dense_results = self.vector_store.search(
            query,
            top_k=dense_limit
        )

        # 2. Sparse keyword retrieval.
        bm25_results = self.bm25_store.search(
            query,
            top_k=bm25_limit
        )

        fused_scores = {}
        chunk_lookup = {}
        retrieval_sources = {}

        # 3. Reciprocal Rank Fusion.
        retrieval_lists = [
            ("dense", dense_results),
            ("bm25", bm25_results)
        ]

        for retrieval_type, results in retrieval_lists:

            seen_in_list = set()

            for rank, chunk in enumerate(results, start=1):

                identity = self._chunk_identity(chunk)

                # Avoid duplicate contributions within one retriever.
                if identity in seen_in_list:
                    continue

                seen_in_list.add(identity)

                rrf_score = 1.0 / (self.rrf_k + rank)

                fused_scores[identity] = (
                    fused_scores.get(identity, 0.0)
                    + rrf_score
                )

                chunk_lookup[identity] = chunk.copy()

                retrieval_sources.setdefault(
                    identity, set()
                ).add(retrieval_type)

        # 4. Rank by combined RRF score.
        ranked_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        # 5. Return the highest-ranked chunks.
        final_results = []

        for rank, identity in enumerate(
            ranked_ids[:top_k],
            start=1
        ):

            result = chunk_lookup[identity].copy()

            result["rrf_score"] = fused_scores[identity]
            result["retrieval_rank"] = rank
            result["retrieved_by"] = sorted(
                retrieval_sources[identity]
            )

            final_results.append(result)

        return final_results

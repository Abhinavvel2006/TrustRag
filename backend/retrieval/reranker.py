from sentence_transformers import CrossEncoder

class Reranker:

    def __init__(self, model_name="BAAI/bge-reranker-base"):
        print("Loading Cross-Encoder reranking model...")

        self.model = CrossEncoder(
            model_name,
            max_length=512,
            device="cpu"
        )

        print("Reranker model loaded successfully!")

    def rerank(self, query: str, retrieved_chunks: list[dict], top_k=5):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_chunks:
            return []

        # Create query-passage pairs
        pairs = [
            (query, chunk["text"])
            for chunk in retrieved_chunks
        ]

        # Calculate relevance scores
        scores = self.model.predict(
            pairs,
            show_progress_bar=False
        )

        # Attach scores to retrieved chunks
        reranked_results = []

        for chunk, score in zip(retrieved_chunks, scores):
            result = chunk.copy()
            result["reranker_score"] = float(score)
            reranked_results.append(result)

        # Sort by relevance score
        reranked_results.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked_results[:top_k]

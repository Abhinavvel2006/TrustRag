from sentence_transformers import CrossEncoder
import math

class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=4
    ):

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        print("Loading Cross-Encoder reranking model...")

        self.model = CrossEncoder(
            model_name,
            max_length=512,
            device="cpu"
        )

        self.batch_size = batch_size

        print("Reranker model loaded successfully!")

    def rerank(
        self,
        query: str,
        retrieved_chunks: list[dict],
        top_k=5
    ):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not retrieved_chunks:
            return []

        # Keep only valid chunks while preserving metadata.
        valid_chunks = []

        for chunk in retrieved_chunks:

            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            valid_chunks.append(chunk)

        if not valid_chunks:
            return []

        # Prepare query-passage pairs.
        pairs = [
            (query.strip(), chunk["text"])
            for chunk in valid_chunks
        ]

        # Calculate Cross-Encoder relevance scores.
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        reranked_results = []

        for chunk, score in zip(valid_chunks, scores):

            score = float(score)

            if not math.isfinite(score):
                continue

            result = chunk.copy()
            result["reranker_score"] = score

            reranked_results.append(result)

        # Highest relevance score first.
        reranked_results.sort(
            key=lambda item: item["reranker_score"],
            reverse=True
        )

        return reranked_results[:top_k]

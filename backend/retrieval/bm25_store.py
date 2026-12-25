import re
import math
from rank_bm25 import BM25Okapi

class BM25Store:

    def __init__(self):

        self.chunks = []
        self.index = None

    @staticmethod
    def tokenize(text: str) -> list[str]:

        if not isinstance(text, str):
            return []

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def build_index(self, chunks: list[dict]):

        if not chunks:
            raise ValueError("No chunks provided.")

        valid_chunks = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            tokens = self.tokenize(text)

            if not tokens:
                continue

            valid_chunks.append(chunk.copy())

        if not valid_chunks:
            raise ValueError("No valid text chunks found.")

        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in valid_chunks
        ]

        self.index = BM25Okapi(tokenized_documents)
        self.chunks = valid_chunks

        print(
            f"BM25 index created successfully: "
            f"{len(valid_chunks)} documents."
        )

        return len(valid_chunks)

    def search(self, query: str, top_k=5):

        if self.index is None:
            raise ValueError("Build the BM25 index first.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)

        # Sort by BM25 relevance score.
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (
                math.isfinite(float(scores[i])),
                float(scores[i])
                if math.isfinite(float(scores[i]))
                else float("-inf")
            ),
            reverse=True
        )[:top_k]

        results = []

        for index_id in ranked_indices:

            score = float(scores[index_id])

            if not math.isfinite(score):
                continue

            result = self.chunks[index_id].copy()
            result["bm25_score"] = score

            results.append(result)

        return results

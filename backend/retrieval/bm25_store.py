import re
from rank_bm25 import BM25Okapi

class BM25Store:
    def __init__(self):
        self.chunks = []
        self.index = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())

    def build_index(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No chunks provided.")

        self.chunks = chunks

        tokenized_documents = [
            self.tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.index = BM25Okapi(tokenized_documents)

        return len(chunks)

    def search(self, query: str, top_k=5):
        if self.index is None:
            raise ValueError("Build the BM25 index first.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        query_tokens = self.tokenize(query)
        scores = self.index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []

        for index_id in ranked_indices:
            result = self.chunks[index_id].copy()
            result["bm25_score"] = float(scores[index_id])
            results.append(result)

        return results

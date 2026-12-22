import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL, MODEL_DIR


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.index = None
        self.chunks = []

    def build_index(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No chunks provided for indexing.")

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.chunks = chunks

        return len(chunks)

    def save(self, name="trustrag_index"):
        if self.index is None:
            raise ValueError("Build the index before saving.")

        index_path = MODEL_DIR / f"{name}.faiss"
        metadata_path = MODEL_DIR / f"{name}.json"

        faiss.write_index(self.index, str(index_path))

        with open(metadata_path, "w", encoding="utf-8") as file:
            json.dump(self.chunks, file, ensure_ascii=False, indent=2)

        return index_path, metadata_path

    def load(self, name="trustrag_index"):
        index_path = MODEL_DIR / f"{name}.faiss"
        metadata_path = MODEL_DIR / f"{name}.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("Saved FAISS index or metadata not found.")

        self.index = faiss.read_index(str(index_path))

        with open(metadata_path, "r", encoding="utf-8") as file:
            self.chunks = json.load(file)

        if self.index.ntotal != len(self.chunks):
            raise ValueError("Index and metadata sizes do not match.")

    def search(self, query: str, top_k=5):
        if self.index is None:
            raise ValueError("Load or build an index first.")

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, k)

        results = []

        for score, index_id in zip(scores[0], indices[0]):
            if index_id == -1:
                continue

            result = self.chunks[index_id].copy()
            result["similarity_score"] = float(score)

            results.append(result)

        return results

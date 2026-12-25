import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL, MODEL_DIR


class VectorStore:

    def __init__(self, model_name=EMBEDDING_MODEL):

        self.model = SentenceTransformer(model_name)

        self.index = None
        self.chunks = []
        self.dimension = None

    def build_index(self, chunks: list[dict]):

        if not chunks:
            raise ValueError("No chunks provided for indexing.")

        valid_chunks = []

        for chunk in chunks:

            if not isinstance(chunk, dict):
                continue

            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            valid_chunks.append(chunk.copy())

        if not valid_chunks:
            raise ValueError("No valid text chunks found.")

        texts = [
            chunk["text"]
            for chunk in valid_chunks
        ]

        print(f"Creating embeddings for {len(texts)} chunks...")

        embeddings = self.model.encode(
            texts,
            batch_size=8,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
            raise ValueError("Invalid embedding matrix generated.")

        dimension = embeddings.shape[1]

        # FAISS inner-product index.
        # Normalized vectors make this cosine similarity.
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        self.index = index
        self.chunks = valid_chunks
        self.dimension = dimension

        print("FAISS index created successfully!")

        return len(valid_chunks)

    def save(self, name="trustrag_index"):

        if self.index is None:
            raise ValueError("Build the index before saving.")

        if not name or Path(name).name != name:
            raise ValueError("Invalid index name.")

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        index_path = MODEL_DIR / f"{name}.faiss"
        metadata_path = MODEL_DIR / f"{name}.json"

        faiss.write_index(
            self.index,
            str(index_path)
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=2
            )

        print("Vector index and metadata saved successfully.")

        return index_path, metadata_path

    def load(self, name="trustrag_index"):

        if not name or Path(name).name != name:
            raise ValueError("Invalid index name.")

        index_path = MODEL_DIR / f"{name}.faiss"
        metadata_path = MODEL_DIR / f"{name}.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Saved FAISS index or metadata not found."
            )

        index = faiss.read_index(str(index_path))

        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            chunks = json.load(file)

        if not isinstance(chunks, list):
            raise ValueError("Invalid vector metadata format.")

        if index.ntotal != len(chunks):
            raise ValueError(
                "Index and metadata sizes do not match."
            )

        if index.d != self.model.get_sentence_embedding_dimension():
            raise ValueError(
                "Saved index dimension does not match embedding model."
            )

        self.index = index
        self.chunks = chunks
        self.dimension = index.d

        print(
            f"FAISS index loaded successfully: {index.ntotal} vectors."
        )

        return index.ntotal

    def search(self, query: str, top_k=5):

        if self.index is None:
            raise ValueError("Load or build an index first.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal == 0:
            return []

        query_embedding = self.model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        if query_embedding.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match FAISS index."
            )

        k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, index_id in zip(scores[0], indices[0]):

            if index_id < 0:
                continue

            result = self.chunks[index_id].copy()

            result["similarity_score"] = float(score)

            results.append(result)

        return results

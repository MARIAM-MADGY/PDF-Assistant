"""Semantic retrieval using Sentence Transformers and a vector index.

FAISS is used when installed; a NumPy cosine-similarity fallback keeps the
project runnable on platforms where FAISS wheels are unavailable (notably some
Windows/Python combinations).
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

try:
    import faiss
except ImportError:  # Optional platform-dependent acceleration.
    faiss = None


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingRetriever:
    def __init__(self, chunks: list[dict], model: SentenceTransformer):
        if not chunks:
            raise ValueError("No text chunks were created from this PDF.")
        self.chunks = chunks
        self.model = model
        texts = [chunk["text"] for chunk in chunks]
        self.vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        self.index = None
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)

    def top_k(self, question: str, k: int = 6) -> list[dict]:
        query_vector = self.model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        count = min(k, len(self.chunks))
        if self.index is not None:
            scores, indices = self.index.search(query_vector, count)
            ranked = zip(scores[0], indices[0])
        else:
            scores = (self.vectors @ query_vector[0]).ravel()
            indices = np.argsort(scores)[::-1][:count]
            ranked = ((scores[index], index) for index in indices)

        results = []
        for score, index in ranked:
            if index >= 0:
                item = dict(self.chunks[int(index)])
                item["score"] = float(score)
                results.append(item)
        return results

"""
vector_store.py
---------------
Toy in-memory vector store replacing ChromaDB/FAISS.
Uses numpy cosine similarity for retrieval.
"""

import numpy as np
import math
from typing import List, Dict, Tuple, Optional


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class ToyVectorStore:
    """
    In-memory vector store with cosine similarity retrieval.
    Mimics the interface of ChromaDB/FAISS but runs on CPU with pure numpy.

    Paper context: In REFRAG, passages are pre-encoded by the encoder (RoBERTa)
    and stored in a vector DB. At query time, the k-nearest neighbors are
    retrieved and their chunk embeddings are fed to the decoder.
    """

    def __init__(self, embed_dim: int = 64, name: str = "refrag_store"):
        self.embed_dim = embed_dim
        self.name = name
        self.passages: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.metadata: List[Dict] = []
        self._id_counter = 0

    def add(self, passages: List[str], embeddings: List[np.ndarray],
            metadata: Optional[List[Dict]] = None):
        """Add passages with their pre-computed embeddings."""
        if metadata is None:
            metadata = [{} for _ in passages]
        for passage, emb, meta in zip(passages, embeddings, metadata):
            self.passages.append(passage)
            self.embeddings.append(emb.copy())
            meta["id"] = self._id_counter
            self.metadata.append(meta)
            self._id_counter += 1
        print(f"[VectorStore] Added {len(passages)} passages. Total: {len(self.passages)}")

    def query(self, query_embedding: np.ndarray, top_k: int = 5,
              verbose: bool = True) -> List[Dict]:
        """
        Retrieve top-k passages by cosine similarity.
        Returns list of dicts with passage, score, metadata.
        """
        if not self.passages:
            return []

        scores = [cosine_similarity(query_embedding, emb)
                  for emb in self.embeddings]
        ranked_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(ranked_indices):
            result = {
                "rank": rank + 1,
                "passage": self.passages[idx],
                "score": scores[idx],
                "metadata": self.metadata[idx],
                "embedding": self.embeddings[idx],
            }
            results.append(result)
            if verbose:
                print(f"  [Rank {rank+1}] score={scores[idx]:.4f} | "
                      f"{self.passages[idx][:60]}...")

        return results

    def __len__(self):
        return len(self.passages)

    def __repr__(self):
        return f"ToyVectorStore(name={self.name!r}, n_passages={len(self)}, dim={self.embed_dim})"

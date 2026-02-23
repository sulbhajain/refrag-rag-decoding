"""
toy_encoder.py
--------------
Toy encoder replacing RoBERTa.
Uses TF-IDF bag-of-words + random projection to produce dense embeddings.

Paper context: REFRAG uses a lightweight encoder (RoBERTa-base/large) to
compress k tokens into a single chunk embedding. The encoder output is then
projected (2-layer MLP) to match the decoder's hidden size.

Our toy version:
  - encoder_embed(text) → dense vector via TF-IDF + random projection
  - chunk_compress(tokens, k) → one embedding per k tokens  (the core REFRAG op)
  - project(embedding) → decoder-space embedding
"""

import numpy as np
import math
import re
from typing import List, Dict, Optional


def _tokenize(text: str) -> List[str]:
    """Simple whitespace+punct tokenizer."""
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class ToyVocab:
    """Build vocabulary from a corpus."""

    def __init__(self):
        self.word2id: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

    def fit(self, corpus: List[str]):
        """Compute vocabulary and IDF weights."""
        doc_freq: Dict[str, int] = {}
        n_docs = len(corpus)
        for doc in corpus:
            words = set(_tokenize(doc))
            for w in words:
                doc_freq[w] = doc_freq.get(w, 0) + 1
        # Filter rare words
        words_sorted = sorted(doc_freq.keys())
        self.word2id = {w: i for i, w in enumerate(words_sorted)}
        self.idf = {
            w: math.log((n_docs + 1) / (df + 1)) + 1.0
            for w, df in doc_freq.items()
        }
        return self

    def tfidf(self, text: str) -> np.ndarray:
        """Sparse TF-IDF vector."""
        tokens = _tokenize(text)
        vec = np.zeros(len(self.word2id), dtype=np.float32)
        tf: Dict[str, int] = {}
        for t in tokens:
            if t in self.word2id:
                tf[t] = tf.get(t, 0) + 1
        n = len(tokens) + 1e-9
        for w, count in tf.items():
            vec[self.word2id[w]] = (count / n) * self.idf.get(w, 1.0)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec


class ToyEncoder:
    """
    Mimics RoBERTa encoder behavior:
      - Accepts text chunks
      - Produces fixed-size dense embeddings (embed_dim)
    
    Implementation: TF-IDF → random projection → tanh activation
    This is equivalent in interface, not in power.
    """

    def __init__(self, embed_dim: int = 64, seed: int = 42):
        self.embed_dim = embed_dim
        self.seed = seed
        self.vocab: Optional[ToyVocab] = None
        self._proj: Optional[np.ndarray] = None

    def fit(self, corpus: List[str]):
        """Train on corpus (equivalent to loading pretrained RoBERTa)."""
        self.vocab = ToyVocab().fit(corpus)
        vocab_size = len(self.vocab.word2id)
        rng = np.random.RandomState(self.seed)
        # Random projection matrix (vocab_size → embed_dim)
        scale = 1.0 / math.sqrt(self.embed_dim)
        self._proj = rng.randn(vocab_size, self.embed_dim).astype(np.float32) * scale
        print(f"[ToyEncoder] Fitted. vocab_size={vocab_size}, embed_dim={self.embed_dim}")
        return self

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text chunk → embed_dim vector."""
        assert self.vocab is not None, "Call .fit() first"
        tfidf_vec = self.vocab.tfidf(text)
        # Project to dense
        dense = tfidf_vec @ self._proj
        # Non-linearity
        dense = np.tanh(dense)
        # L2 normalize
        norm = np.linalg.norm(dense)
        if norm > 0:
            dense /= norm
        return dense

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """Encode multiple texts → (n, embed_dim) matrix."""
        return np.stack([self.encode(t) for t in texts], axis=0)


class ChunkCompressor:
    """
    Core REFRAG compression operation.
    
    Paper: context tokens are split into L chunks of k tokens each.
    The encoder processes each chunk → chunk embedding c_i = Menc(C_i)
    Then a projection layer ϕ maps c_i → decoder space.

    Our toy: 
      - Splits token list into chunks of size k
      - Encodes each chunk with ToyEncoder
      - Projects via a learned linear layer (simulated)
    """

    def __init__(self, encoder: ToyEncoder, decoder_dim: int = 64, seed: int = 0):
        self.encoder = encoder
        self.decoder_dim = decoder_dim
        rng = np.random.RandomState(seed + 99)
        # Projection layer ϕ: encoder_dim → decoder_dim
        scale = 1.0 / math.sqrt(decoder_dim)
        self._W = rng.randn(encoder.embed_dim, decoder_dim).astype(np.float32) * scale
        self._b = np.zeros(decoder_dim, dtype=np.float32)

    def project(self, embedding: np.ndarray) -> np.ndarray:
        """ϕ: encoder embedding → decoder token space."""
        out = embedding @ self._W + self._b
        return np.tanh(out)

    def compress_context(self, context_tokens: List[str], k: int,
                         verbose: bool = False) -> Dict:
        """
        Split context into L = len(context_tokens)/k chunks,
        encode each, project to decoder space.
        
        Returns dict with:
          - chunk_texts: list of L chunk strings
          - chunk_embeddings: (L, encoder_dim) raw encoder embeddings (cacheable!)
          - chunk_projected: (L, decoder_dim) projected embeddings for decoder
          - compression_ratio: k
          - n_tokens_original: len(context_tokens)
          - n_tokens_compressed: L  (one per chunk)
        """
        n = len(context_tokens)
        L = max(1, n // k)
        chunks = []
        for i in range(L):
            chunk = context_tokens[i * k: (i + 1) * k]
            chunks.append(" ".join(chunk))
        # Handle remainder
        remainder = context_tokens[L * k:]
        if remainder:
            chunks.append(" ".join(remainder))
            L += 1

        # Encode chunks (this is the "precomputable" step in the paper)
        raw_embeddings = self.encoder.encode_batch(chunks)
        projected = np.stack([self.project(e) for e in raw_embeddings], axis=0)

        if verbose:
            print(f"[ChunkCompressor] k={k} | original tokens={n} | "
                  f"chunks={L} | compression={n/L:.1f}x")
            for i, chunk in enumerate(chunks):
                print(f"  Chunk {i}: '{chunk[:50]}...' → "
                      f"emb_norm={np.linalg.norm(raw_embeddings[i]):.3f}")

        return {
            "chunk_texts": chunks,
            "chunk_embeddings": raw_embeddings,   # cacheable!
            "chunk_projected": projected,
            "compression_ratio": k,
            "n_tokens_original": n,
            "n_tokens_compressed": L,
        }

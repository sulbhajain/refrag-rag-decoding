"""
refrag_system.py
----------------
Full REFRAG pipeline combining all components.

This module orchestrates the complete REFRAG workflow:
1. Encode passages → chunk embeddings (precomputable)
2. Retrieve relevant passages for a query
3. Compress context with chunk embeddings
4. Optionally apply RL selective expansion
5. Measure perplexity / downstream accuracy

Paper: "REFRAG compresses, senses, and expands to improve latency in RAG"
"""

import numpy as np
import math
import time
from typing import List, Dict, Optional, Tuple

from vector_store import ToyVectorStore
from toy_encoder import ToyEncoder, ChunkCompressor
from toy_decoder import ToyDecoder, ToyBigramLM
from rl_policy import ToyRLPolicy, select_random, select_by_perplexity


class REFRAGSystem:
    """
    Full REFRAG system.
    
    Architecture (matching Figure 1 of paper):
    
    Query → [Encoder] → query_embedding
                              ↓
    Context passages → [Encoder] (precomputable) → chunk_embeddings
                              ↓
    [RL Policy] → which chunks to expand?
                              ↓
    [Decoder] ← question_embeddings + chunk_embeddings (compressed/expanded)
                              ↓
                         Answer + Perplexity
    """

    def __init__(
        self,
        embed_dim: int = 64,
        decoder_dim: int = 64,
        compression_k: int = 8,
        seed: int = 42,
    ):
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.compression_k = compression_k
        self.seed = seed

        # Components (initialized via .setup())
        self.encoder: Optional[ToyEncoder] = None
        self.compressor: Optional[ChunkCompressor] = None
        self.vector_store: Optional[ToyVectorStore] = None
        self.lm: Optional[ToyBigramLM] = None
        self.decoder: Optional[ToyDecoder] = None
        self.rl_policy: Optional[ToyRLPolicy] = None

        # Cache for precomputed chunk embeddings
        self._embedding_cache: Dict[str, np.ndarray] = {}

    def setup(self, corpus: List[str], answer_corpus: List[str],
              verbose: bool = True):
        """
        Initialize all components with the corpus.
        This mirrors the REFRAG pretraining/setup phase.
        """
        print("=" * 60)
        print("REFRAG SYSTEM SETUP")
        print("=" * 60)

        # 1. Train encoder on passage corpus
        print("\n[1/5] Training toy encoder (TF-IDF + random projection)...")
        self.encoder = ToyEncoder(embed_dim=self.embed_dim, seed=self.seed)
        self.encoder.fit(corpus + answer_corpus)

        # 2. Build chunk compressor (encoder + projection layer)
        print("\n[2/5] Building chunk compressor (encoder + projection ϕ)...")
        self.compressor = ChunkCompressor(
            self.encoder, decoder_dim=self.decoder_dim, seed=self.seed
        )

        # 3. Build vector store and index all passages
        print("\n[3/5] Building vector store and indexing passages...")
        self.vector_store = ToyVectorStore(embed_dim=self.embed_dim)
        embeddings = [self.encoder.encode(p) for p in corpus]
        self.vector_store.add(corpus, embeddings)

        # 4. Train bigram LM on answers (toy decoder)
        print("\n[4/5] Training toy decoder (bigram LM)...")
        self.lm = ToyBigramLM(smoothing=0.3)
        self.lm.fit(answer_corpus + corpus)
        self.decoder = ToyDecoder(self.lm, boost_factor=4.0)

        # 5. Initialize RL policy
        print("\n[5/5] Initializing RL policy network...")
        self.rl_policy = ToyRLPolicy(embed_dim=self.embed_dim, seed=self.seed)

        if verbose:
            print(f"\n✓ REFRAG system ready.")
            print(f"  Encoder dim: {self.embed_dim}")
            print(f"  Vector store: {len(self.vector_store)} passages")
            print(f"  Compression k: {self.compression_k}")
        print("=" * 60)

    def precompute_embeddings(self, passages: List[str]) -> Dict[str, np.ndarray]:
        """
        Precompute and cache chunk embeddings for a set of passages.
        
        Paper: "chunk embeddings are precomputable for efficient reuse"
        This is a key advantage — embeddings computed once, reused many times.
        """
        for p in passages:
            if p not in self._embedding_cache:
                self._embedding_cache[p] = self.encoder.encode(p)
        return {p: self._embedding_cache[p] for p in passages}

    def retrieve(self, question: str, top_k: int = 5) -> List[Dict]:
        """Retrieve top-k passages from vector store."""
        q_emb = self.encoder.encode(question)
        return self.vector_store.query(q_emb, top_k=top_k, verbose=False)

    def compress_context(self, retrieved_passages: List[str],
                          k: Optional[int] = None,
                          verbose: bool = False) -> Dict:
        """
        Compress retrieved passages into chunk embeddings.
        
        Paper: context tokens are chunked into k-sized groups,
        each encoded to a single chunk embedding.
        """
        k = k or self.compression_k
        # Treat each retrieved passage as a "token sequence"
        # In our toy: words are tokens
        all_tokens = []
        for p in retrieved_passages:
            all_tokens.extend(p.split())

        compressed = self.compressor.compress_context(all_tokens, k=k, verbose=verbose)
        return compressed

    def run_baseline(self, question: str, reference_answer: str,
                     top_k: int = 5) -> Dict:
        """
        Baseline: LLaMA-FT style — no compression, full token input.
        All retrieved passage tokens go directly to decoder.
        """
        results = self.retrieve(question, top_k=top_k)
        passages = [r["passage"] for r in results]
        context_words = set()
        for p in passages:
            context_words.update(p.lower().split())

        log_ppl = self.lm.log_perplexity(
            reference_answer,
            context_words=context_words,
            boost_factor=self.decoder.boost_factor,
        )
        ppl = float(math.exp(min(log_ppl, 80.0))) if np.isfinite(log_ppl) else float("inf")

        n_tokens = sum(len(p.split()) for p in passages)
        return {
            "method": "Baseline (Full Token)",
            "perplexity": ppl,
            "log_perplexity": float(log_ppl),
            "n_tokens_decoder": n_tokens,
            "ttft_acceleration": 1.0,
            "passages_used": len(passages),
        }

    def run_refrag(self, question: str, reference_answer: str,
                   top_k: int = 5, k: Optional[int] = None,
                   verbose: bool = True) -> Dict:
        """
        Full REFRAG: compress all chunks uniformly.
        """
        k = k or self.compression_k
        results = self.retrieve(question, top_k=top_k)
        passages = [r["passage"] for r in results]

        # Precompute embeddings (paper: this step is cacheable)
        t_start = time.time()
        self.precompute_embeddings(passages)
        t_encode = time.time() - t_start

        # Compress context
        compressed = self.compress_context(passages, k=k, verbose=verbose)

        # Decode
        dec_result = self.decoder.perplexity_with_compression(
            question, reference_answer, compressed,
            expanded_indices=None, verbose=verbose
        )

        return {
            "method": f"REFRAG (k={k})",
            "perplexity": dec_result["perplexity"],
            "log_perplexity": dec_result["log_perplexity"],
            "n_tokens_decoder": dec_result["n_effective_tokens"],
            "ttft_acceleration": dec_result["ttft_acceleration"],
            "passages_used": len(passages),
            "n_chunks": compressed["n_tokens_compressed"],
            "encode_time": t_encode,
        }

    def run_refrag_rl(self, question: str, reference_answer: str,
                      top_k: int = 5, k: Optional[int] = None,
                      expand_fraction: float = 0.3,
                      verbose: bool = True) -> Dict:
        """
        REFRAG with RL selective compression.
        
        Paper: RL policy selects T' = p*L chunks to keep uncompressed.
        The policy is guided by next-paragraph prediction perplexity.
        """
        k = k or self.compression_k
        results = self.retrieve(question, top_k=top_k)
        passages = [r["passage"] for r in results]

        compressed = self.compress_context(passages, k=k, verbose=False)
        chunk_embs = compressed["chunk_embeddings"]
        L = len(chunk_embs)
        n_expand = max(1, int(expand_fraction * L))

        # RL policy selects which chunks to expand
        expanded_indices = self.rl_policy.select_chunks(
            chunk_embs, n_expand=n_expand, temperature=0.8, seed=self.seed
        )

        if verbose:
            print(f"  [RL Policy] L={L} chunks, expanding {n_expand} "
                  f"(p={expand_fraction:.1f}): {expanded_indices}")

        dec_result = self.decoder.perplexity_with_compression(
            question, reference_answer, compressed,
            expanded_indices=expanded_indices, verbose=verbose
        )

        return {
            "method": f"REFRAG+RL (k={k}, p={expand_fraction:.1f})",
            "perplexity": dec_result["perplexity"],
            "log_perplexity": dec_result["log_perplexity"],
            "n_tokens_decoder": dec_result["n_effective_tokens"],
            "ttft_acceleration": dec_result["ttft_acceleration"],
            "passages_used": len(passages),
            "n_chunks": L,
            "n_expanded": n_expand,
            "expanded_indices": expanded_indices,
        }

    def train_rl_policy(self, train_data: List[Dict], n_epochs: int = 5,
                        top_k: int = 5, k: Optional[int] = None,
                        expand_fraction: float = 0.3, verbose: bool = True) -> List[float]:
        """
        Train the RL policy on training data.
        
        Paper: Policy trained with GRPO to maximize -log_perplexity reward.
        """
        k = k or self.compression_k
        reward_history = []

        print(f"\n{'='*50}")
        print(f"RL POLICY TRAINING: {n_epochs} epochs, k={k}, p={expand_fraction:.1f}")
        print(f"{'='*50}")

        for epoch in range(n_epochs):
            epoch_rewards = []
            for item_idx, item in enumerate(train_data):
                q = item["question"]
                ref = item["answer"]
                results = self.retrieve(q, top_k=top_k)
                passages = [r["passage"] for r in results]
                compressed = self.compress_context(passages, k=k, verbose=False)
                chunk_embs = compressed["chunk_embeddings"]
                L = len(chunk_embs)
                n_expand = max(1, int(expand_fraction * L))

                def reward_fn(selected_indices: List[int]) -> float:
                    dec_result = self.decoder.perplexity_with_compression(
                        q, ref, compressed,
                        expanded_indices=selected_indices, verbose=False
                    )
                    return -dec_result["log_perplexity"]  # reward = -log_perplexity

                episode_seed = self.seed + epoch * 10007 + item_idx * 97
                result = self.rl_policy.train_episode(
                    chunk_embs, n_expand, reward_fn, n_samples=4, seed=episode_seed
                )
                epoch_rewards.append(result["mean_reward"])

            mean_reward = float(np.mean(epoch_rewards))
            reward_history.append(mean_reward)
            if verbose:
                print(f"  Epoch {epoch+1}/{n_epochs}: mean_reward={mean_reward:.4f} "
                      f"(mean_log_ppl={-mean_reward:.4f})")

        return reward_history

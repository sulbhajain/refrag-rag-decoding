"""
rl_policy.py
------------
Toy RL-based selective compression policy.

Paper context (Section 3, Appendix A.1):
  REFRAG trains a policy network πθ that:
    1. Takes chunk embeddings {c_i}
    2. Sequentially selects T' chunks to keep uncompressed
    3. Is trained with GRPO (grouped reward, PPO-style clipping)
    4. Reward = -log_perplexity of the predicted output

Our toy policy:
  - Policy network = linear scorer over chunk embeddings
  - Training = simplified REINFORCE with baseline
  - Selection = sequential greedy with masking (matching the paper's formulation)
  - Reward = negative perplexity (matching the paper)

We compare against baselines from Figure 3:
  - Random selection
  - Perplexity-desc (compress low-perplexity chunks first)
  - Perplexity-asc (compress high-perplexity chunks first) 
  - RL policy (ours)
"""

import numpy as np
import math
from typing import List, Dict, Optional, Tuple
from collections import defaultdict


class ToyRLPolicy:
    """
    Policy network πθ that selects which chunks to expand (keep uncompressed).
    
    Architecture: 2-layer linear network over chunk embeddings
    (Paper uses a 2-layer transformer, we use linear for CPU speed)
    
    Training: REINFORCE with mean baseline (simplified GRPO)
    """

    def __init__(self, embed_dim: int = 64, seed: int = 42):
        self.embed_dim = embed_dim
        rng = np.random.RandomState(seed)
        # Scorer: embed_dim → scalar
        self._W1 = rng.randn(embed_dim, 32).astype(np.float32) * 0.1
        self._W2 = rng.randn(32, 1).astype(np.float32) * 0.1
        self.lr = 0.003
        self.training_history: List[Dict] = []

    @staticmethod
    def _safe_softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically safe softmax with a uniform fallback."""
        x = np.asarray(logits, dtype=np.float64)
        x = np.nan_to_num(x, nan=-1e9, posinf=1e9, neginf=-1e9)
        x = x - np.max(x)
        x = np.clip(x, -60.0, 60.0)
        probs = np.exp(x)
        total = probs.sum()
        if (not np.isfinite(total)) or total <= 0:
            return np.ones(len(x), dtype=np.float64) / max(1, len(x))
        probs /= total
        if not np.all(np.isfinite(probs)):
            return np.ones(len(x), dtype=np.float64) / max(1, len(x))
        return probs

    def score_chunks(self, chunk_embeddings: np.ndarray) -> np.ndarray:
        """Score each chunk. Higher score = more likely to be expanded."""
        emb = np.nan_to_num(chunk_embeddings.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        h = np.tanh(emb @ self._W1)   # (L, 32)
        scores = (h @ self._W2).squeeze(-1)         # (L,)
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
        return scores

    def select_chunks(self, chunk_embeddings: np.ndarray, n_expand: int,
                      temperature: float = 1.0, seed: int = 0) -> List[int]:
        """
        Sequentially select n_expand chunk indices to keep uncompressed.
        Uses softmax sampling with masking (matching paper's pointer network).
        """
        rng = np.random.RandomState(seed)
        L = len(chunk_embeddings)
        n_expand = min(n_expand, L)
        scores = self.score_chunks(chunk_embeddings)

        selected = []
        available = list(range(L))

        for step in range(n_expand):
            if not available:
                break
            # Softmax over available chunks
            avail_scores = np.array([scores[i] for i in available]) / temperature
            probs = self._safe_softmax(avail_scores)

            # Sample
            chosen_idx = rng.choice(len(available), p=probs)
            chosen = available[chosen_idx]
            selected.append(chosen)
            available.remove(chosen)

        return sorted(selected)

    def update(self, chunk_embeddings: np.ndarray, selected: List[int],
               reward: float, baseline: float = 0.0):
        """
        REINFORCE update step.
        Advantage A = reward - baseline (GRPO uses group mean as baseline).
        """
        advantage = reward - baseline
        if not np.isfinite(advantage):
            return
        scores = self.score_chunks(chunk_embeddings)
        L = len(chunk_embeddings)

        # Compute gradients for selected indices (simplified)
        # ∇ log π(a) ∝ advantage * (1 - softmax_prob_of_selected)
        softmax_scores = self._safe_softmax(scores)

        for idx in selected:
            if idx < 0 or idx >= L:
                continue
            # Gradient of log prob w.r.t. score of selected chunk
            grad_score = advantage * (1.0 - softmax_scores[idx])
            grad_score = float(np.clip(grad_score, -5.0, 5.0))
            # Backprop through scorer
            emb = np.nan_to_num(chunk_embeddings[idx], nan=0.0, posinf=0.0, neginf=0.0)
            h = np.tanh(emb @ self._W1)  # (32,)
            # W2 gradient
            w2_vec = self._W2.squeeze().copy()
            self._W2 += self.lr * grad_score * h.reshape(-1, 1)
            # W1 gradient
            d_h = (1 - h ** 2)  # tanh derivative
            self._W1 += self.lr * grad_score * np.outer(
                emb,
                d_h * w2_vec
            )

        self._W1 = np.clip(self._W1, -5.0, 5.0)
        self._W2 = np.clip(self._W2, -5.0, 5.0)

    def train_episode(self, chunk_embeddings: np.ndarray, n_expand: int,
                      reward_fn, n_samples: int = 8, seed: int = 0) -> Dict:
        """
        GRPO-style training: sample G action sequences, compute advantages.
        
        Paper: "for each x we randomly select G number of length T' action
        sequences {l^(i)}^G_{i=1}"
        """
        rewards = []
        action_sequences = []

        # Sample G sequences
        for g in range(n_samples):
            selected = self.select_chunks(chunk_embeddings, n_expand,
                                          temperature=1.0, seed=seed + g)
            r = float(reward_fn(selected))
            if not np.isfinite(r):
                r = -1e6
            rewards.append(r)
            action_sequences.append(selected)

        # GRPO baseline = mean reward
        mean_r = float(np.mean(rewards)) if rewards else -1e6
        std_r = float(np.std(rewards)) if rewards else 1.0
        if (not np.isfinite(std_r)) or std_r < 1e-8:
            std_r = 1.0

        # Update policy using advantages
        for selected, r in zip(action_sequences, rewards):
            advantage = (r - mean_r) / std_r
            if not np.isfinite(advantage):
                continue
            self.update(chunk_embeddings, selected, advantage, baseline=0.0)

        best_idx = int(np.argmax(rewards))
        result = {
            "mean_reward": float(mean_r),
            "best_reward": float(max(rewards)),
            "std_reward": float(std_r),
            "best_selection": action_sequences[best_idx],
        }
        self.training_history.append(result)
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Baseline selection strategies (Figure 3 comparisons)
# ─────────────────────────────────────────────────────────────────────────────

def select_random(chunk_embeddings: np.ndarray, n_expand: int,
                  seed: int = 0) -> List[int]:
    """Random baseline: select chunks to expand at random."""
    rng = np.random.RandomState(seed)
    L = len(chunk_embeddings)
    n_expand = min(n_expand, L)
    return sorted(rng.choice(L, size=n_expand, replace=False).tolist())


def select_by_perplexity(chunk_texts: List[str], lm,
                          n_expand: int, ascending: bool = False) -> List[int]:
    """
    Heuristic: expand chunks by their individual perplexity.
    
    Perplexity-desc: expand LOW-perplexity chunks last (compress them).
    Intuition: low-perplexity chunks are "easy" and compress well.
    
    Perplexity-asc: expand HIGH-perplexity chunks (keep them uncompressed).
    Intuition: hard chunks need full tokens to preserve meaning.
    
    Paper: perplexity-desc outperforms random but not RL.
    """
    import re
    from toy_decoder import _tokenize
    
    perplexities = []
    for text in chunk_texts:
        ppl = lm.perplexity(text, context_words=None)
        perplexities.append(ppl)

    # Sort by perplexity
    ranked = sorted(range(len(chunk_texts)), key=lambda i: perplexities[i],
                    reverse=not ascending)
    n_expand = min(n_expand, len(chunk_texts))
    return sorted(ranked[:n_expand])

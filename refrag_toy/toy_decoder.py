"""
toy_decoder.py
--------------
Toy decoder replacing LLaMA.
Uses a bigram/trigram language model with context conditioning.

Paper context: REFRAG feeds the decoder:
  - Token embeddings for the question: e_1, ..., e_q
  - Chunk embeddings for context: e^cnk_1, ..., e^cnk_L  (or raw tokens if expanded)
The decoder generates the answer autoregressively.

Our toy:
  - Decoder is a bigram LM trained on HotpotQA answers
  - "Conditioning" on context = boosting probabilities of words that appear in context
  - We measure "perplexity" as our quality metric (lower = better)
  - Context compression trade-off is visible: more context → lower perplexity
"""

import numpy as np
import math
import re
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class ToyBigramLM:
    """
    Bigram language model with context conditioning.
    
    Conditioning mechanism (mimics attention to chunk embeddings):
    Words that appear in retrieved context get probability boost.
    This simulates the decoder attending to useful chunk embeddings.
    """

    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing
        self.unigrams: Dict[str, int] = defaultdict(int)
        self.bigrams: Dict[Tuple[str, str], int] = defaultdict(int)
        self.vocab: List[str] = []
        self.vocab_set: set = set()

    def fit(self, corpus: List[str]):
        """Train bigram LM on corpus."""
        for text in corpus:
            tokens = ["<s>"] + _tokenize(text) + ["</s>"]
            for tok in tokens:
                self.unigrams[tok] += 1
            for i in range(len(tokens) - 1):
                self.bigrams[(tokens[i], tokens[i + 1])] += 1

        self.vocab = list(self.unigrams.keys())
        self.vocab_set = set(self.vocab)
        V = len(self.vocab)
        print(f"[ToyBigramLM] Fitted. vocab={V}, "
              f"unigrams={len(self.unigrams)}, bigrams={len(self.bigrams)}")
        return self

    def log_prob(self, prev_word: str, word: str,
                 context_boost: Optional[set] = None,
                 boost_factor: float = 2.0) -> float:
        """
        P(word | prev_word) with Laplace smoothing + optional context boost.
        
        context_boost: set of words from retrieved passages.
        If word is in context_boost, multiply its probability by boost_factor.
        This simulates the decoder benefiting from relevant chunk embeddings.
        """
        V = len(self.vocab)
        count_prev = self.unigrams.get(prev_word, 0)
        count_bigram = self.bigrams.get((prev_word, word), 0)
        # Laplace smoothed bigram probability
        prob = (count_bigram + self.smoothing) / (count_prev + self.smoothing * V + 1e-9)

        # Context conditioning (simulates attention to chunk embeddings)
        if context_boost and word in context_boost:
            prob *= boost_factor

        # Normalize (approximate)
        prob = max(prob, 1e-10)
        return math.log(prob)

    def log_perplexity(self, text: str,
                       context_words: Optional[set] = None,
                       boost_factor: float = 2.0) -> float:
        """
        Compute log-perplexity of text given context.
        Lower log-perplexity = model is less surprised = better context helped.

        Paper: perplexity on x_{s+1:s+o} is the main eval metric for CPT.
        """
        tokens = _tokenize(text)
        if len(tokens) == 0:
            return float("inf")

        tokens = ["<s>"] + tokens
        log_probs = []
        for i in range(1, len(tokens)):
            lp = self.log_prob(tokens[i - 1], tokens[i],
                               context_boost=context_words,
                               boost_factor=boost_factor)
            log_probs.append(lp)

        avg_neg_log_prob = -sum(log_probs) / len(log_probs)
        return float(avg_neg_log_prob)

    def perplexity(self, text: str,
                   context_words: Optional[set] = None,
                   boost_factor: float = 2.0) -> float:
        """
        Compute perplexity of text given context.
        Lower perplexity = model is less surprised = better context helped.
        """
        log_ppl = self.log_perplexity(
            text,
            context_words=context_words,
            boost_factor=boost_factor,
        )
        if not np.isfinite(log_ppl):
            return float("inf")
        # Prevent overflow in exp while preserving ranking.
        return float(math.exp(min(log_ppl, 80.0)))

    def generate(self, prompt: str, context_words: Optional[set] = None,
                 max_tokens: int = 20, boost_factor: float = 2.0,
                 temperature: float = 0.8, seed: int = 0) -> str:
        """
        Generate text autoregressively given prompt and context.
        """
        rng = np.random.RandomState(seed)
        tokens = _tokenize(prompt)
        if not tokens:
            tokens = ["<s>"]
        prev = tokens[-1]
        generated = list(tokens)

        for _ in range(max_tokens):
            if not self.vocab:
                break
            # Compute scores for all vocab words
            scores = []
            for w in self.vocab:
                lp = self.log_prob(prev, w,
                                   context_boost=context_words,
                                   boost_factor=boost_factor)
                scores.append(lp / temperature)

            # Softmax
            scores = np.array(scores)
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()

            # Sample
            idx = rng.choice(len(self.vocab), p=probs)
            word = self.vocab[idx]

            if word == "</s>":
                break
            generated.append(word)
            prev = word

        return " ".join(generated[len(tokens):])


class ToyDecoder:
    """
    Full REFRAG-style decoder wrapper.

    Accepts:
      - question token embeddings (q tokens)
      - compressed chunk embeddings OR raw token strings (context)
    
    Outputs:
      - generated answer
      - perplexity of a reference answer given context
    """

    def __init__(self, lm: ToyBigramLM, boost_factor: float = 3.0):
        self.lm = lm
        self.boost_factor = boost_factor

    def _extract_context_words(self, chunk_texts: List[str],
                               expanded_indices: Optional[List[int]] = None,
                               all_texts: Optional[List[str]] = None) -> set:
        """
        Extract vocabulary words from context chunks.
        If expanded_indices given, only those chunks are in full-token form.
        Others are "compressed" (treated as lower-quality signal).
        """
        words = set()
        texts = chunk_texts if all_texts is None else all_texts
        for i, text in enumerate(texts):
            # Paper: expanded chunks contribute fully; compressed contribute partially
            if expanded_indices is None or i in expanded_indices:
                # Full token access: extract all words
                words.update(_tokenize(text))
            else:
                # Compressed: only extract high-frequency words (simulate info loss)
                chunk_words = _tokenize(text)
                # Keep only words with length > 4 (heuristic for important words)
                words.update(w for w in chunk_words if len(w) > 4)
        return words

    def perplexity_with_compression(
        self,
        question: str,
        reference_answer: str,
        compressed_result: Dict,
        expanded_indices: Optional[List[int]] = None,
        verbose: bool = True,
    ) -> Dict:
        """
        Compute perplexity of reference_answer given compressed context.
        
        This is the core metric from the paper: lower perplexity → better compression.
        
        expanded_indices: which chunks are kept in full-token form (RL policy output)
        """
        chunk_texts = compressed_result["chunk_texts"]
        n_orig = compressed_result["n_tokens_original"]
        n_comp = compressed_result["n_tokens_compressed"]
        k = compressed_result["compression_ratio"]

        context_words = self._extract_context_words(
            chunk_texts, expanded_indices=expanded_indices
        )

        log_ppl = self.lm.log_perplexity(
            reference_answer,
            context_words=context_words,
            boost_factor=self.boost_factor,
        )
        ppl = float(math.exp(min(log_ppl, 80.0))) if np.isfinite(log_ppl) else float("inf")

        effective_tokens = (
            n_comp if expanded_indices is None
            else n_comp + k * len(expanded_indices) - len(expanded_indices)
        )
        # Acceleration ratio (simplified from Table 6)
        ttft_accel = n_orig / max(effective_tokens, 1)

        result = {
            "perplexity": ppl,
            "log_perplexity": float(log_ppl),
            "n_context_words_available": len(context_words),
            "n_original_tokens": n_orig,
            "n_effective_tokens": effective_tokens,
            "ttft_acceleration": ttft_accel,
            "expanded_chunks": len(expanded_indices) if expanded_indices else 0,
        }

        if verbose:
            exp_str = str(expanded_indices) if expanded_indices else "none"
            print(f"  [Decoder] ppl={ppl:.3f} | log_ppl={log_ppl:.3f} | "
                  f"context_words={len(context_words)} | "
                  f"effective_tokens={effective_tokens} | "
                  f"ttft_accel={ttft_accel:.1f}x | expanded={exp_str}")

        return result

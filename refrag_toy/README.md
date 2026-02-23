# REFRAG Toy Implementation — Merged Guide

This folder contains a toy, reproducible implementation of **REFRAG: Rethinking RAG based Decoding**.

- Paper: Lin et al., 2025 — arXiv:2509.01092
- Main notebook: `REFRAG_Toy_Implementation.ipynb`

## Quick start

From this folder:

```bash
uv sync
uv run jupyter notebook REFRAG_Toy_Implementation.ipynb
```

## What to run

Run the notebook top-to-bottom.

- **Cell 1** initializes imports, seed, and `OUTPUT_DIR`.
- **Cells 2–8** build intuition and initialize the full REFRAG pipeline.
- **Cells 9–15** run RL, compression, and latency/quality experiments.
- **Cell 16** summarizes the outcomes for the current run.

## Where insights appear

| Cell | What to watch for |
|---|---|
| **Cell 2** | Block-diagonal attention heatmap (why RAG attention can be wasteful) |
| **Cell 6** | Compression table (`tokens → chunk embeddings`) |
| **Cell 8** | Full retrieve → precompute → compress → decode pipeline walkthrough |
| **Cell 9-10** | RL training + method comparison across expansion fractions |
| **Cell 11** | TTFT acceleration table (short-context vs long-context behavior) |
| **Cell 13** | Quality vs latency tradeoff visualization |
| **Cell 14** | Curriculum-learning ablation trend |
| **Cell 15** | Context extension experiment |

## Generated outputs

All plots are saved to `outputs/`:

- `outputs/fig1_block_diagonal_attention.png`
- `outputs/fig2_rl_training.png`
- `outputs/fig3_compression_vs_perplexity.png`
- `outputs/fig4_ttft_acceleration.png`
- `outputs/fig5_quality_vs_latency.png`
- `outputs/fig6_curriculum_ablation.png`
- `outputs/fig7_context_extension.png`

## Runtime

- Typical total runtime: ~1–2 minutes on CPU.
- RL and full experiment sections dominate runtime.

## Project files

- `refrag_system.py`: end-to-end REFRAG orchestration
- `toy_encoder.py`: chunk encoder + compression support
- `toy_decoder.py`: toy decoder and perplexity/log-perplexity metrics
- `rl_policy.py`: selective expansion policy
- `vector_store.py`: retrieval backend
- `dataset.py`: built-in HotpotQA-style samples

## Upgrading to real components

The module interfaces are intentionally drop-in replaceable:

- Encoder: `sentence-transformers`
- Vector store: `chromadb` / `faiss`
- Decoder: local LLM serving (for example, via Ollama)
- Dataset: `datasets.load_dataset('hotpot_qa', 'distractor')`

## Key concepts

1. **Chunk embedding**: compresses `k` tokens into one vector signal.
2. **Precomputable context**: passage embeddings can be cached and reused.
3. **TTFT acceleration**: compression reduces decoder input footprint significantly.
4. **Selective expansion**: policy keeps a subset of chunks uncompressed.
5. **Curriculum learning**: helps reconstruction behavior in the toy setup.

## Notes

- This is a toy implementation that preserves algorithmic structure, not model scale.
- Results vary between runs due to stochastic RL behavior.
- If notebook state is inconsistent, restart kernel and rerun from Cell 1.

## Known deviations vs paper

- Model scale: paper evaluates larger models and broader benchmarks.
- Metrics here are toy metrics for trend-checking, not exact paper replication.
- RL ordering is not guaranteed every run in this toy setup; additional tuning may be needed.
- Compression/quality curves can be flatter or noisier due to simplified components.

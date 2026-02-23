# REFRAG Toy Reproduction (Rethinking RAG-based Decoding)

This repository contains a toy, CPU-friendly implementation of the paper **REFRAG: Rethinking RAG based Decoding** (arXiv:2509.01092v2), with a single end-to-end notebook and modular Python components.

- Paper PDF in this repo: [2509.01092v2.pdf](2509.01092v2.pdf)
- Main implementation notebook: [refrag_toy/REFRAG_Toy_Implementation.ipynb](refrag_toy/REFRAG_Toy_Implementation.ipynb)

## What this project implements

The notebook follows the paper’s decoding idea with toy substitutions that preserve control flow:

- **Compress**: convert retrieved passage chunks into compact embeddings.
- **Sense**: learn/select informative chunks for selective expansion.
- **Expand**: keep a subset of chunks uncompressed for better answer quality.

Paper motivation (from arXiv abstract): in RAG, retrieved passages often form near block-diagonal attention patterns, so much cross-passage decoding compute can be reduced with limited quality loss.

## Repository structure

- [refrag_toy/REFRAG_Toy_Implementation.ipynb](refrag_toy/REFRAG_Toy_Implementation.ipynb): full walkthrough and experiments
- [refrag_toy/refrag_system.py](refrag_toy/refrag_system.py): end-to-end pipeline orchestration
- [refrag_toy/toy_encoder.py](refrag_toy/toy_encoder.py): chunk encoder + projection
- [refrag_toy/toy_decoder.py](refrag_toy/toy_decoder.py): toy decoder and perplexity utilities
- [refrag_toy/rl_policy.py](refrag_toy/rl_policy.py): RL selective expansion policy
- [refrag_toy/vector_store.py](refrag_toy/vector_store.py): toy vector retrieval
- [refrag_toy/dataset.py](refrag_toy/dataset.py): built-in HotpotQA-style samples
- [refrag_toy/outputs](refrag_toy/outputs): generated plots/artifacts

## Setup (uv)

From [refrag_toy](refrag_toy):

```bash
uv sync
uv run jupyter notebook REFRAG_Toy_Implementation.ipynb
```

This project uses:

- [refrag_toy/pyproject.toml](refrag_toy/pyproject.toml)
- [refrag_toy/uv.lock](refrag_toy/uv.lock)

## Notebook coverage

The notebook includes:

1. Block-diagonal attention simulation for RAG context structure
2. Retrieval + chunk compression pipeline
3. Baseline vs REFRAG experiments across compression rates
4. RL-based selective expansion experiments
5. TTFT acceleration analysis and quality-latency tradeoffs
6. Curriculum learning ablation and context extension experiments

## Latest executed run (from notebook outputs)

From the latest run in the notebook:

- **Baseline (full token)**: log-ppl ≈ 3.9072, TTFT accel 1.0×
- **REFRAG (k=4/8/16/32)**: log-ppl ≈ 3.8749 with TTFT accel ≈ 3.9× / 7.4× / 14.2× / 27.1×
- **REFRAG+RL (k=8, p=0.3)**: log-ppl ≈ 4.1013, TTFT accel ≈ 2.7×

Interpretation for this toy run:

- Uniform REFRAG compression gave the best latency-quality tradeoff.
- RL selective expansion did **not** outperform baseline in this specific run (likely sensitive to toy policy capacity/hyperparameters and stochastic training).

## Notes on paper alignment

This implementation is intentionally lightweight and not a direct reproduction of full-scale model training. It mirrors the paper’s algorithmic structure while replacing heavy components with toy stand-ins.

- The paper reports strong speedups and broad long-context validation (RAG, multi-turn, summarization).
- This repository focuses on interpretability, fast iteration, and interface-level fidelity.

## Citation

If you use this project, please cite the original paper:

- Xiaoqiang Lin, Aritra Ghosh, Bryan Kian Hsiang Low, Anshumali Shrivastava, Vijai Mohan. *REFRAG: Rethinking RAG based Decoding*. arXiv:2509.01092.
- arXiv page: https://arxiv.org/abs/2509.01092
- DOI: https://doi.org/10.48550/arXiv.2509.01092

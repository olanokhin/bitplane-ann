# Bitplane-ANN: Progressive Vector Search Research Artifact

This repository contains the Bitplane-ANN research artifact: paper, Python reference experiments, compact result summaries, and reproducible figures for progressive approximate nearest-neighbor search.

**Research summary.** Bitplane-ANN proposes a Resolution Capacity metric for progressive ANN retrieval, showing why Hadamard rotation preserves rank signal while PCA collapses on anisotropic LLM embeddings (+19--35 pp recall). The work develops 8-bit progressive bit-plane pruning, validates early rank signal and beam retention in Python reference experiments, and reports later Rust-backed scale validation with 100% top-10 beam retention on 1M-scale datasets before reranking.

## What Is Included

- `paper/` - LaTeX source, compiled PDF, generated figures, and figure source CSVs.
- `experiments/python_reference/` - original Python reference experiments for Hadamard/PCA, early exit, portable CAQ-style baseline, and Resolution Capacity.
- `experiments/EXPERIMENT_REPORT_PYTHON.md` - chronological Python experiment journal.
- `experiments/RUST_ACCELERATION_REPORT.md` - later Rust-backed acceleration and reviewer-grade validation summary.
- `experiments/results/` - compact public CSV/JSON summaries supporting the paper and README claims.
- `docs/provenance.md` - timeline and attribution notes.

## What This Repo Is Not

- It is not a production ANN package.
- It is not a vendored Rust fork.
- It does not claim that direct prefix top-10 beats high-recall official SAQ. The paper explicitly separates direct prefix retrieval from beam-retention plus rerank.

## Reproduce Figures and Paper

```bash
uv run paper/make_figures.py
cd paper
tectonic main.tex
```

The generated figure PDFs are tracked under `paper/figures/`, together with compact source CSVs so the paper can be rebuilt without large raw experiment folders.

## Key Results

- Hadamard vs PCA on anisotropic embeddings: +19--35 pp Recall@8 in the Python reference experiments.
- Resolution Capacity / occupancy explains PCA failure: PCA creates crowded marginal cells and lower progressive recall.
- 1M-scale Rust-backed validation: SIFT1M, BGE@1M, and GIST1M retain 100% of exact top-10 neighbors in a 0.39% depth-8 beam before reranking.
- Official SAQ artifact was evaluated separately on AVX-512; high-recall SAQ remains stronger for direct top-10, while Bitplane-ANN's high-recall path is candidate generation plus rerank.

## Citation

Preprint source is in `paper/main.tex`; compiled PDF is `paper/main.pdf`.

## License

Apache-2.0. See `LICENSE`.

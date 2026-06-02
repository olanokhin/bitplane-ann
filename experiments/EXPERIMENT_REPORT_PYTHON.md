# Bitplane-ANN Python Reference Experiments Report

Original report date: 2026-05-11.

Public artifact note: this report documents the original Python reference experiment sequence. It predates the later Rust-backed acceleration, official SAQ artifact benchmark, and R6 beam+rerank pipeline reported in `paper/main.pdf` and `experiments/RUST_ACCELERATION_REPORT.md`.

## Executive Summary

The Python reference experiments established the research claim that progressive prefix-bit distances can preserve useful nearest-neighbor rank signal before full-precision reranking. Global Hadamard rotation plus Lloyd-Max scalar quantization produced balanced bit-planes and high true-neighbor retention on GloVe, BGE-small, and E5-small.

PCA consistently failed as a rotation for progressive bit-plane search on anisotropic embedding models. It concentrated variance into a small number of coordinates, overloaded prefix bins, and lost 19-35 percentage points of Recall@8 versus Hadamard on BGE-small and E5-small.

The simple Voronoi-local Hadamard variant was a useful negative result. Local bit-1 Spearman improved modestly, but not enough to validate the reviewer target of +0.10, and nearest-centroid routing introduced a boundary problem.

The early-exit experiments found an Oracle Gap: true top-k neighbors are often retained very early, but practical stopping rules require several more bits. This is a stopping-confidence problem, not primarily a geometry problem.

Experiment 8 introduced the search-oriented capacity view used in the paper: Marginal Bin Load and Resolution Capacity explain why PCA loses progressive recall despite being a reconstruction-oriented rotation.

Tracked compact artifacts are stored under `experiments/results/python_reference/`.

---

## Experiment 0: GloVe Prefix Rank Signal

**Goal.** Check whether MSB/prefix distances over Hadamard/Lloyd-Max codes correlate with exact cosine rank.

**Configuration.**

- Dataset: `olanokhin/glove-6b-200d-vectors`
- Corpus: 25,000
- Queries: 500
- Dimension: 200
- Hadamard padded dimension: 256
- Top-k: 10

| Bits | Spearman mean | Spearman std |
|---:|---:|---:|
| 1 | 0.7214 | 0.0324 |
| 2 | 0.8413 | 0.0213 |
| 3 | 0.8825 | 0.0168 |
| 4 | 0.8952 | 0.0155 |
| 5 | 0.8986 | 0.0151 |
| 6 | 0.8994 | 0.0150 |
| 7 | 0.8996 | 0.0150 |
| 8 | 0.8997 | 0.0150 |

**Conclusion.** One bit already gives a strong rank signal. Spearman correlation nearly saturates after 3-4 bits, so early prefix bits carry most of the useful rank information.

**Artifacts.**

- `experiments/results/python_reference/experiment0_spearman.csv`
- `experiments/results/python_reference/experiment0_summary.json`

---

## Experiment 1: GloVe Bit Balance

**Goal.** Verify that Hadamard plus Lloyd-Max does not produce highly skewed bit-planes.

| Bit position | P(bit=1) | Balanced |
|---:|---:|:---|
| 1 | 0.4996 | true |
| 2 | 0.5001 | true |
| 3 | 0.5016 | true |
| 4 | 0.4988 | true |
| 5 | 0.5006 | true |
| 6 | 0.4984 | true |
| 7 | 0.4998 | true |
| 8 | 0.5000 | true |

**Conclusion.** Hadamard rotation plus Lloyd-Max quantization produced nearly balanced bit-planes. This supports progressive pruning because each additional bit partitions the candidate set instead of adding a nearly empty feature.

**Artifact.**

- `experiments/results/python_reference/experiment0_bit_balance.csv`

---

## Experiment 2: GloVe Deterministic Beam Pruning

**Goal.** Measure how aggressively candidates can be pruned after each prefix depth without losing exact top-10 neighbors.

| Bits | Avg survivors | Corpus coverage | True Top-10 retention |
|---:|---:|---:|---:|
| 1 | 12,500 | 50.000% | 100.0% |
| 2 | 6,250 | 25.000% | 100.0% |
| 3 | 3,125 | 12.500% | 100.0% |
| 4 | 1,562 | 6.248% | 100.0% |
| 5 | 781 | 3.124% | 100.0% |
| 6 | 390 | 1.560% | 100.0% |
| 7 | 195 | 0.780% | 100.0% |
| 8 | 97 | 0.388% | 100.0% |

**Conclusion.** On this 25k GloVe setup, depth 8 reduced the candidate set to 0.388% of the corpus while retaining all true top-10 neighbors in the measured pruning queries.

**Artifact.**

- `experiments/results/python_reference/experiment0_pruning.csv`

---

## Experiment 3: BGE-Small Rotation Stress Test

**Goal.** Test the effect on a modern anisotropic embedding model and compare rotations: none, random, PCA, Hadamard.

**Configuration.**

- Model: `BAAI/bge-small-en-v1.5`
- Source text: `wikimedia/wikipedia/20231101.en`
- Corpus: 25,000
- Queries: 500
- Dimension: 384
- Hadamard padded dimension: 512

| Rotation | Enc dim | Bit-1 rho | Bit-4 rho | Bit-8 rho | Bit-1 balance | TopK@8 retained | Exit median |
|:---|---:|---:|---:|---:|---:|---:|---:|
| none | 384 | 0.6922 | 0.9116 | 0.9147 | 0.5000 | 99.75% | 5.0 |
| random | 384 | 0.7181 | 0.9312 | 0.9361 | 0.5020 | 100.00% | 5.0 |
| PCA | 384 | 0.4138 | 0.5910 | 0.5970 | 0.5011 | 80.85% | 6.0 |
| Hadamard | 512 | 0.7607 | 0.9469 | 0.9507 | 0.5015 | 99.95% | 6.0 |

**Conclusion.** PCA performed poorly for progressive bit-plane search on BGE-small. Hadamard gave the best bit-1 rank signal and near-perfect TopK@8 retention.

**Artifacts.**

- `experiments/results/python_reference/phase2a_bge_results.json`
- `experiments/results/python_reference/phase2a_bge_summary.csv`

---

## Experiment 4: E5 Reproducibility and OPQ/PQ Baseline

**Goal.** Check a second embedding family and test whether OPQ/PQ invalidates the Hadamard result.

**Configuration.**

- Model: `intfloat/e5-small-v2`
- Source text: `wikimedia/wikipedia/20231101.en`
- Corpus: 25,000
- Queries: 500
- Dimension: 384
- Hadamard padded dimension: 512
- OPQ/PQ in the original run: `M=48`, `8 bits/subquantizer`, 48 bytes/vector
- Paper equal-budget OPQ/PQ diagnostic: `M=d=384`, `8 bits/subquantizer`

| Method | Kind | Enc dim | Bit-1 rho | Bit-4 rho | Bit-8 / OPQ rho | TopK@8 / Recall | Exit median |
|:---|:---|---:|---:|---:|---:|---:|---:|
| none | rotation | 384 | 0.5713 | 0.9135 | 0.9238 | 99.00% | 6.0 |
| random | rotation | 384 | 0.6041 | 0.9116 | 0.9209 | 98.90% | 7.0 |
| PCA | rotation | 384 | 0.3740 | 0.5572 | 0.5625 | 64.35% | 6.0 |
| Hadamard | rotation | 512 | 0.6294 | 0.9306 | 0.9389 | 99.60% | 6.0 |
| FAISS OPQ/PQ | baseline | 384 | n/a | n/a | 0.9135 | 51.60% | n/a |

**Conclusion.** E5 reproduced the BGE result: PCA was much weaker than random/Hadamard for progressive prefix ranking. OPQ/PQ did not overturn the result; despite good reconstructed-distance rank correlation, recall was substantially lower than Hadamard prefix retention in the measured setup.

**Artifacts.**

- `experiments/results/python_reference/phase2b_e5_opq_results.json`
- `experiments/results/python_reference/phase2b_e5_opq_summary.csv`

---

## Experiment 5: Voronoi-Local Hadamard

**Goal.** Test whether local Voronoi residual coding improves bit-1 rank signal enough to justify a cell-routed architecture.

**Method.**

- Train FAISS k-means over the corpus.
- Encode residuals `x - centroid` inside each cell.
- Use local Hadamard sign patterns and local Lloyd-Max codebooks.
- Route each query to its nearest `M` centroids and run local prefix pruning.

### Fixed Voronoi v1

| Config | Global Bit-1 rho | Local Bit-1 rho | Local Bit-4 rho | Coarse recall | Recall@8 |
|:---|---:|---:|---:|---:|---:|
| k100 M4 shift2 | 0.6294 | 0.6699 | 0.8930 | 59.50% | 55.00% |
| k100 M16 shift2 | 0.6294 | 0.6622 | 0.8839 | 87.80% | 82.05% |
| k100 M32 shift0 | 0.6294 | 0.6485 | 0.8752 | 95.80% | 92.65% |
| k100 M64 shift0 | 0.6294 | 0.6358 | 0.8659 | 99.50% | 96.35% |
| k50 M32 shift0 | 0.6294 | 0.6322 | 0.8702 | 99.55% | 94.55% |

### Reviewer Grid

| k | M | Global Bit-1 rho | Local Bit-1 rho | Delta | Coarse recall | Recall@8 |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 0.6294 | 0.6912 | +0.0618 | 27.55% | 24.35% |
| 128 | 4 | 0.6294 | 0.6755 | +0.0461 | 57.50% | 52.70% |
| 256 | 1 | 0.6294 | 0.6740 | +0.0446 | 20.25% | 17.40% |
| 256 | 4 | 0.6294 | 0.6798 | +0.0504 | 47.55% | 42.90% |
| 512 | 1 | 0.6294 | 0.6699 | +0.0406 | 20.10% | 17.00% |
| 512 | 4 | 0.6294 | 0.6685 | +0.0391 | 39.80% | 35.10% |

**Conclusion.** The target +0.10 bit-1 rho improvement was not reached. Increasing `k` made cells smaller but worsened boundary recall. Increasing `M` helped boundaries but diluted locality. The result supports a flat global Hadamard index for this artifact and leaves adaptive multi-probe / cell-bound routing as future work.

**Artifact.**

- `experiments/results/python_reference/experiment5_grid/summary.csv`

---

## Experiment 6: Query-Adaptive Early Exit

**Goal.** Measure when prefix Top-K stabilizes and whether query difficulty is bimodal.

**Definitions.**

- `stability`: first bit where Top-K matches the previous depth.
- `final_stable`: first bit from which Top-K matches depth 8 until the end.
- `true_topk`: oracle depth where the beam still contains the exact Top-K.

**Conclusion.** Oracle retention happened very early, typically around 1.00-1.07 bits for the Hadamard settings. Practical stopping needed more bits and did not produce the hoped-for bimodal distribution. This became the Oracle Gap result in the paper.

**Artifact.**

- `experiments/results/python_reference/experiment6_early_exit/exp6_early_exit_summary.csv`

---

## Experiment 6B: Soft Overlap Early Exit

**Goal.** Test whether exact set stability was too strict by allowing overlap thresholds.

**Definitions.**

- `prev_overlap@tau`: exit when `TopK_b` overlaps with `TopK_(b-1)` by at least `tau`.
- `final_overlap@tau`: diagnostic oracle-like version using the final `TopK_8`.

| Dataset / Rotation | Practical mean bits at tau=0.9 | Savings range |
|:---|---:|:---|
| GloVe Hadamard | 3.70 | 36-54% overall range |
| BGE Hadamard | 4.10 | 36-54% overall range |
| E5 Hadamard | 5.08 | 36-54% overall range |

**Conclusion.** Soft overlap improved compute savings, but still did not reveal a deployable bimodal exit distribution. The practical problem is confidence estimation without oracle knowledge.

**Artifact.**

- `experiments/results/python_reference/experiment6_soft_exit/exp6b_soft_exit_summary.csv`

---

## Experiment 7: Portable SAQ/CAQ-Style Baseline

**Goal.** Check whether the Hadamard result is already explained by a PCA scalar quantization baseline.

**Important limitation.** This was not the official SAQ artifact. It was a portable PCA/uniform-scalar competitor baseline. The official SAQ C++ artifact was measured later and is documented in `experiments/RUST_ACCELERATION_REPORT.md` and `experiments/results/official_saq/`.

| Dataset | Hadamard bit-1 rho | CAQ-style bit-1 rho | Delta | Hadamard Recall@8 | CAQ-style Recall@8 |
|:---|---:|---:|---:|---:|---:|
| BGE | 0.7607 | 0.3218 | +0.4389 | 99.95% | 80.85% |
| E5 | 0.6294 | 0.3134 | +0.3160 | 99.60% | 64.35% |

**Conclusion.** Hadamard strongly beat this PCA/uniform-scalar baseline under equal `dim * 8` storage. The result should not be phrased as beating official SAQ.

**Artifact.**

- `experiments/results/python_reference/experiment7_saq_comparison/exp7_saq_comparison_summary.csv`

---

## Experiment 8: Marginal Bin Load and Resolution Capacity

**Goal.** Replace reconstruction MSE with a search-oriented diagnostic: how crowded are prefix bins, and how does that correlate with progressive recall?

**Metrics.**

- Marginal 1D occupancy across scalar prefix bins.
- Joint sketch occupancy across sampled dimensions as a tractable diagnostic.
- Final Recall@8 after progressive pruning.

| Dataset | Rotation | Marginal load | Max occupancy | Gini | Joint sketch mean | Final Recall@8 |
|:---|:---|---:|---:|---:|---:|---:|
| BGE | PCA | 190.11 | 653.0 | 0.6054 | 391 | 79.45% |
| BGE | Hadamard | 100.18 | 304.8 | 0.3588 | 463 | 99.80% |
| E5 | PCA | 382.02 | 1573.0 | 0.7323 | 388 | 66.10% |
| E5 | Hadamard | 123.95 | 401.8 | 0.4104 | 462 | 99.55% |

**Conclusion.** PCA failure is visible as a resolution failure: crowded marginal bins correlate with sharply lower progressive recall. Hadamard does not need to win every raw occupancy metric against every non-PCA rotation; the paper-safe claim is that Hadamard avoids PCA-style occupancy collapse while preserving near-perfect pruning recall.

**Artifacts.**

- `experiments/results/python_reference/experiment8_density/exp8_density_summary.csv`
- `experiments/results/python_reference/experiment8_density/exp8_bge_summary.csv`
- `experiments/results/python_reference/experiment8_density/exp8_e5_summary.csv`
- `experiments/results/python_reference/experiment8_density/exp8_glove_summary.csv`

---

## Experiment 8B: Recall vs Occupancy Stress Test

**Goal.** Vary corpus size to create occupancy pressure and inspect recall degradation.

**Configuration.**

- Datasets: BGE, E5
- Corpus sizes: 500 to 25,000
- Rotations: Hadamard and PCA
- Candidate budget: fixed top-100 diagnostic

**Conclusion.** The curves were not a universal monotonic degradation law. PCA showed a low-recall valley, while Hadamard stayed near 100% across the sweep. This supports the capacity narrative, but thresholds should be treated as empirical and mode-specific, not universal.

**Artifact.**

- `experiments/results/python_reference/experiment8_density/exp8b_knee_summary.csv`

---

## Experiment 8C: Fixed-Sketch Prefix-Cell Saturation

**Goal.** Keep `N=25,000` fixed and vary only prefix depth to measure whether true neighbors co-locate with the query inside a fixed sketch prefix cell.

**Important methodological note.** A 12-dimensional exact joint sketch was too sparse for an 8-bit sweep at 25k. The stable diagnostic used a lower-dimensional sketch so the curve remained meaningful.

| Dataset | Bits | Hadamard neighbor recall in cell | PCA neighbor recall in cell |
|:---|---:|---:|---:|
| BGE | 2 | 28.22% | 13.24% |
| E5 | 2 | 58.34% | 11.30% |

**Conclusion.** Hadamard consistently co-located more true neighbors with the query than PCA at the same prefix depth. The strongest metric was true-neighbor co-location / recall inside the query prefix cell, not raw precision.

**Artifact.**

- `experiments/results/python_reference/experiment8_density/exp8c_voxel_saturation_summary.csv`

---

## Hypothesis Status

| Hypothesis | Status | Evidence |
|:---|:---|:---|
| Global Hadamard + Lloyd-Max gives useful early prefix signal | validated | GloVe bit-1 rho 0.7214; BGE 0.7607; E5 0.6294 |
| Bit-plane pruning can sharply reduce candidates | validated | GloVe retained 100% Top-10 at 0.388% corpus coverage |
| PCA loses on anisotropic embeddings | validated | BGE PCA Recall@8 80.85%; E5 PCA Recall@8 64.35% |
| OPQ/PQ overturns the Hadamard result | not supported | E5 OPQ/PQ Recall@10 51.60% vs Hadamard 99.60% |
| Simple Voronoi-local Hadamard gives +0.10 bit-1 rho | not validated | Best observed delta +0.0618 |
| Practical early exit is bimodal | not validated | Exact and soft overlap stopping were not bimodal |
| Oracle retention happens very early | supported | Hadamard true-topk mean bits near 1.00-1.07 |
| Reconstruction MSE is sufficient for progressive search | not supported | PCA shows crowded bins and lower recall despite reconstruction-oriented motivation |

## Reproducibility Notes

Install figure dependencies:

```bash
uv sync
```

Install experiment dependencies:

```bash
uv sync --extra experiments
```

Run a small smoke test:

```bash
uv run --extra experiments python experiments/python_reference/experiment0_bitplanes.py \
  --corpus-size 1000 \
  --queries 50 \
  --sample-queries 5 \
  --prune-queries 10 \
  --out-dir experiments/results/python_reference_smoke
```

Some scripts require optional FAISS support:

```bash
uv sync --extra experiments --extra faiss
```

Full BGE/E5 runs may download Hugging Face datasets and sentence-transformer models. Large `.npy` vector caches are intentionally excluded from the public artifact.

# Rust-Backed Acceleration and Reviewer-Grade Validation Report

Report start date: 2026-05-27.

Public artifact note: the method and metrics were first developed in the Python reference experiments (`EXPERIMENT_REPORT_PYTHON.md`). This report documents later Rust-backed acceleration, 1M-scale validation, official SAQ artifact measurements, and the R6 end-to-end beam+rerank pipeline. The production Rust package is not vendored in this repository; only compact results and reproducibility context are included.

Tracked compact artifacts are stored under:

- `experiments/results/rust_acceleration/`
- `experiments/results/official_saq/`

## Executive Summary

The Rust-backed phase validated that the prefix-L1 metric can be searched without materializing a dense `Q x N` score matrix. The fast path preserves the same prefix-L1 ranking as the dense Rust reference up to a constant score scale:

```text
fast_score = dense_prefix_score * (1 << (8 - depth))
```

At 25k scale, the Rust SIMD byte-SAD fast path was 41-45x faster than dense prefix-score materialization while preserving top-k parity.

At 1M scale, direct prefix top-k is a coarse filter rather than a complete high-recall ANN engine. Depth-8 direct prefix recall reaches 71.5% on SIFT1M, 85.0% on BGE@1M, and 74.3% on GIST1M. However, the depth-8 beam contains all exact top-10 neighbors in the R1-R3 beam-retention diagnostics.

R6 closes the prior caveat by measuring the full beam scan plus float32 rerank pipeline. At depth 8, the full pipeline reaches 99.80-99.94% Recall@10 at 2.87-15.10 ms/query across SIFT1M, BGE@1M, and GIST1M.

HNSW remains the stronger complete high-recall ANN latency baseline. The Bitplane-ANN contribution is the compact graph-free candidate-generation path, the Resolution Capacity analysis, and the ability to operate from a single 8-bit-per-dimension storage layout.

---

## Relationship to the Python Journal

The Python journal established the research hypothesis: MSB/prefix distances carry useful rank signal, balanced bit-planes preserve true neighbors, and deterministic beam pruning can drastically reduce candidate count.

The Rust journal checks whether the same prefix-L1 idea can be implemented efficiently enough to support 25k and 1M-scale validation.

| Dataset | Source | Bit-1 rho | Bit-4 rho | Bit-8 rho | TopK@8 retained |
|:---|:---|---:|---:|---:|---:|
| GloVe | Python journal | 0.7214 | 0.8952 | 0.8997 | 100.00% |
| GloVe | Rust-core final run | 0.6566 | 0.8772 | 0.8864 | 99.96% |
| BGE | Python journal Hadamard | 0.7607 | 0.9469 | 0.9507 | 99.95% |
| BGE | Rust-core final run | 0.6742 | 0.9355 | 0.9407 | 99.98% |
| E5 | Python journal Hadamard | 0.6294 | 0.9306 | 0.9389 | 99.60% |
| E5 | Rust-core final run | 0.6215 | 0.9326 | 0.9377 | 99.92% |

The absolute rho values are not byte-for-byte repeats of the Python pipeline because the Rust backend uses its own encoder, calibration path, and rotation implementation. The compatibility claim is metric-level: the fast Rust search path preserves its dense Rust prefix-L1 reference.

---

## R0: Final Prefix-L1 25k + 500

**Goal.** Verify that Rust SIMD byte-SAD top-k search preserves prefix-L1 ranking and avoids dense score materialization.

**Configuration.**

- Datasets: GloVe, BGE, E5
- Corpus: 25,000
- Queries: 500
- Top-k: 10
- Depths: 1..8
- Fast repeats: 3
- Metric: prefix-L1, not XNOR/popcount

**Artifacts.**

- `experiments/results/rust_acceleration/final_prefix_l1_25k_500_speed.csv`
- `experiments/results/rust_acceleration/final_prefix_l1_25k_500_quality.csv`

### Parity

| Dataset | Depths | Top-k parity vs dense `prefix_scores()` | Scaled-score parity |
|:---|:---:|:---:|:---:|
| GloVe | 1..8 | true | true |
| BGE | 1..8 | true | true |
| E5 | 1..8 | true | true |

### Speed

Depth-8 headline:

| Dataset | Dim | Dense `prefix_scores()` | Fast `search_prefix_l1()` | Speedup |
|:---|---:|---:|---:|---:|
| GloVe | 200 | 56.436 s | 1.241 s | 45.5x |
| BGE | 384 | 109.852 s | 2.680 s | 41.0x |
| E5 | 384 | 109.485 s | 2.669 s | 41.0x |

### Quality Snapshot

| Dataset | Bit-1 rho | Bit-4 rho | Bit-8 rho | Bit-8 survivors | Bit-8 Top-10 retained |
|:---|---:|---:|---:|---:|---:|
| GloVe | 0.6566 | 0.8772 | 0.8864 | 97 / 25,000 | 99.96% |
| BGE | 0.6742 | 0.9355 | 0.9407 | 97 / 25,000 | 99.98% |
| E5 | 0.6215 | 0.9326 | 0.9377 | 97 / 25,000 | 99.92% |

---

## R1: SIFT1M

**Goal.** Validate Rust 8-bit prefix-L1 at 1M scale on SIFT1M.

**Configuration.**

- Corpus: 1,000,000
- Queries: 500
- Dimension: 128
- Top-k: 10
- Exact baseline: normalized cosine/IP via FAISS `IndexFlatIP`

**Artifacts.**

- `experiments/results/rust_acceleration/r1_sift1m_speed.csv`
- `experiments/results/rust_acceleration/r1_sift1m_quality.csv`

| Depth | Top-k parity | Spearman | Direct Prefix Recall@10 | Beam width | Beam Recall@10 |
|---:|:---:|---:|---:|---:|---:|
| 1 | true | 0.9143 | 16.72% | 500,000 | 100.00% |
| 4 | true | 0.9688 | 66.60% | 62,500 | 100.00% |
| 8 | true | 0.9703 | 71.50% | 3,906 | 100.00% |

Depth-8 prefix search median latency was 0.584 s for 500 queries, while dense `prefix_scores()` took 21.449 s.

---

## R2: GIST1M

**Goal.** Validate Rust 8-bit prefix-L1 on a high-dimensional vision dataset.

**Configuration.**

- Corpus: 1,000,000
- Queries: 500
- Dimension: 960
- Top-k: 10
- Exact baseline: normalized cosine/IP via FAISS `IndexFlatIP`

**Artifacts.**

- `experiments/results/rust_acceleration/r2_gist1m_speed.csv`
- `experiments/results/rust_acceleration/r2_gist1m_quality.csv`

| Depth | Top-k parity | Spearman | Direct Prefix Recall@10 | Beam width | Beam Recall@10 |
|---:|:---:|---:|---:|---:|---:|
| 1 | true | 0.6840 | 18.64% | 500,000 | 100.00% |
| 4 | true | 0.9900 | 72.52% | 62,500 | 100.00% |
| 8 | true | 0.9908 | 74.26% | 3,906 | 100.00% |

Depth-8 prefix search median latency was 4.391 s for 500 queries, while dense `prefix_scores()` took 439.483 s.

---

## R3: BGE@1M MS MARCO

**Goal.** Validate prefix-L1 on RAG-like text embeddings at 1M scale.

**Configuration.**

- Dataset: MS MARCO passage stream embedded with `BAAI/bge-small-en-v1.5`
- Corpus: 1,000,000
- Queries: 500
- Dimension: 384
- Top-k: 10
- Exact baseline: normalized cosine/IP via FAISS `IndexFlatIP`

**Artifacts.**

- `experiments/results/rust_acceleration/r3_bge_1m_speed.csv`
- `experiments/results/rust_acceleration/r3_bge_1m_quality.csv`

| Depth | Top-k parity | Spearman | Direct Prefix Recall@10 | Beam width | Beam Recall@10 |
|---:|:---:|---:|---:|---:|---:|
| 1 | true | 0.7124 | 54.56% | 500,000 | 100.00% |
| 4 | true | 0.9423 | 83.54% | 62,500 | 100.00% |
| 8 | true | 0.9469 | 84.98% | 3,906 | 100.00% |

Depth-8 prefix search median latency was 1.636 s for 500 queries, while dense `prefix_scores()` took 95.144 s.

---

## R4: FAISS ANN and Compression Baselines

**Goal.** Compare against complete FAISS Flat, HNSW, and IVFPQ baselines on the same 1M tasks.

**Configuration.**

- Exact ground truth: FAISS `IndexFlatIP`, normalized cosine/IP, `k=10`
- HNSW: `M=32`, `efConstruction=200`, `efSearch in [16, 32, 64, 128, 256]`
- IVFPQ: `nlist=1024`, `M_pq=dim//4`, `nbits=8`, `nprobe in [8, 16, 32, 64, 128]`
- IVFPQ storage rows report PQ code bytes only and exclude centroid/codebook/list overhead.

**Artifact.**

- `experiments/results/rust_acceleration/r4_ann_recall.csv`

| Dataset | Exact Flat ms/query | Best HNSW recall / ms/query | Best IVFPQ recall / ms/query | Best direct prefix recall / ms/query | Beam upper-bound |
|:---|---:|:---|:---|:---|:---|
| SIFT1M | 5.293 | 99.76% / 0.154 | 44.50% / 0.155 | 71.52% / 1.185 | 100.00% at depth 8 beam 3,906 |
| BGE@1M | 1.038 | 99.64% / 0.277 | 78.68% / 0.520 | 85.06% / 3.323 | 100.00% at depth 8 beam 3,906 |
| GIST1M | 2.256 | 97.00% / 0.980 | 56.62% / 3.295 | 74.42% / 8.307 | 100.00% at depth 8 beam 3,906 |

**Conclusion.** HNSW is the strong high-recall speed baseline. IVFPQ is the compressed FAISS baseline. Direct prefix top-k is not competitive as a standalone ANN search path, while beam retention remains strong candidate-generation evidence.

---

## R5: Official SAQ Artifact vs Rust Direct Prefix

**Goal.** Compare against the official `howarlii/SAQ` C++ artifact on AVX-512 hardware.

**Configuration.**

- Machine: Azure `Standard_D4ds_v5`, AVX-512 VBMI present
- SAQ commit: `2163ebc`
- Datasets: BGE/E5 cached 25k corpus + 500 queries, dimension 384
- SAQ preprocessing: official IVF/PCA scripts, `K=4096`, `B in {1, 8}`, `nprobe in {8, 32, 128, 512}`, 4 threads
- Rust rows: 8-bit direct prefix top-10 via `search_prefix_l1`, 5 repeats

**Artifacts.**

- `experiments/results/official_saq/r5_saq_manifest.csv`
- `experiments/results/official_saq/r5_turbovec_quality.csv`
- `experiments/results/official_saq/qps_*_ivf4096_*.csv`

### Official SAQ Sweep

| Dataset | B | nprobe | Recall@10 | ms/query |
|:---|---:|---:|---:|---:|
| BGE | 1 | 8 | 25.14% | 10.06 |
| BGE | 1 | 32 | 50.62% | 13.95 |
| BGE | 1 | 128 | 69.31% | 29.66 |
| BGE | 1 | 512 | 75.43% | 92.20 |
| BGE | 8 | 8 | 25.14% | 10.07 |
| BGE | 8 | 32 | 51.51% | 14.26 |
| BGE | 8 | 128 | 79.54% | 30.90 |
| BGE | 8 | 512 | 96.28% | 95.81 |
| E5 | 1 | 8 | 19.43% | 10.03 |
| E5 | 1 | 32 | 41.50% | 14.01 |
| E5 | 1 | 128 | 60.83% | 29.66 |
| E5 | 1 | 512 | 68.20% | 91.78 |
| E5 | 8 | 8 | 19.43% | 10.13 |
| E5 | 8 | 32 | 42.15% | 14.45 |
| E5 | 8 | 128 | 71.45% | 30.98 |
| E5 | 8 | 512 | 93.29% | 96.29 |

### Rust Direct Prefix Top-10

| Dataset | Depth | Spearman rho | Direct Recall@10 | ms/query |
|:---|---:|---:|---:|---:|
| BGE | 1 | 0.6739 | 38.32% | 13.38 |
| BGE | 8 | 0.9414 | 76.14% | 13.36 |
| E5 | 1 | 0.6187 | 32.52% | 13.55 |
| E5 | 8 | 0.9368 | 70.86% | 13.42 |

**Conclusion.** SAQ reaches the higher direct-retrieval recall regime with `B=8,nprobe=512`. Rust direct prefix is lower-latency but does not reach high recall without beam+rerank. The paper-safe statement is that the methods occupy different operating regimes.

---

## R6: End-to-End Beam+Rerank Pipeline

**Source.**

- Source workspace: `bitplane-infer`
- Source branch: `codex/turbovec-foundation`
- Source commit: `ab9980f`
- Generated at: `2026-06-02 19:48:24 UTC`

**Goal.** Measure the full pipeline: Rust prefix-L1 beam scan followed by float32 rerank of beam survivors.

**Configuration.**

- Command source: `experiments/r6_beam_rerank_pipeline.py --datasets sift,bge,gist --depths 4,6,8 --repeats 5 --query-batch-size 50`
- Corpus: 1,000,000
- Queries: 500
- Top-k: 10
- Depths: 4, 6, 8
- Repeats: 5
- Rerank chunk size: 65,536

**Artifacts copied into this repository.**

- `experiments/results/rust_acceleration/r6_results.json`
- `experiments/results/rust_acceleration/r6_pipeline_latency.csv`
- `experiments/results/rust_acceleration/r6_recall_vs_depth.csv`
- `experiments/results/rust_acceleration/r6_pareto.csv`
- `experiments/results/rust_acceleration/r6_journal.md`

| Dataset | Depth | Beam width | Recall@10 | Scan ms/q | Rerank ms/q | Total ms/q | HNSW best from R4 |
|:---|---:|---:|---:|---:|---:|---:|:---|
| sift1m | 4 | 62,500 | 99.92% | 4.135 | 8.658 | 12.847 | 99.76% / 0.154 ms |
| sift1m | 6 | 15,625 | 99.92% | 2.277 | 3.101 | 5.432 | 99.76% / 0.154 ms |
| sift1m | 8 | 3,906 | 99.94% | 1.707 | 1.154 | 2.867 | 99.76% / 0.154 ms |
| bge_msmarco_1m | 4 | 62,500 | 99.76% | 8.104 | 10.584 | 18.607 | 99.64% / 0.277 ms |
| bge_msmarco_1m | 6 | 15,625 | 99.80% | 5.621 | 3.668 | 9.338 | 99.64% / 0.277 ms |
| bge_msmarco_1m | 8 | 3,906 | 99.80% | 4.512 | 1.087 | 5.599 | 99.64% / 0.277 ms |
| gist1m | 4 | 62,500 | 99.84% | 16.746 | 15.319 | 32.151 | 97.00% / 0.980 ms |
| gist1m | 6 | 15,625 | 99.88% | 15.574 | 7.028 | 22.602 | 97.00% / 0.980 ms |
| gist1m | 8 | 3,906 | 99.84% | 12.374 | 2.804 | 15.104 | 97.00% / 0.980 ms |

**Conclusion.** R6 closes the previous "beam retention only" caveat: the measured full pipeline reaches high recall after float32 rerank. It is still slower than HNSW, but it operates from compact 8-bit-per-dimension codes without graph storage.

## Reproducibility Notes

This repository archives compact R0-R6 result artifacts. Re-running R6 requires the external `bitplane-infer` workspace, its Rust/Python backend, and local 1M datasets. Those implementation and data directories are intentionally not vendored into this Zenodo artifact.

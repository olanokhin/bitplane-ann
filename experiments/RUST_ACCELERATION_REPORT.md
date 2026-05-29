# Rust-Backed Acceleration and Reviewer-Grade Validation Report

Public artifact note: the method and metrics were first developed in the Python reference experiments (`EXPERIMENT_REPORT_PYTHON.md`). This report documents later Rust-backed acceleration and scale validation. The production Rust package is not vendored in this repository; only compact results and reproducibility context are included.

Дата начала журнала: 2026-05-27

Этот документ является вторым экспериментальным журналом проекта. Первый журнал
`<local-path-redacted>`
фиксировал чисто Python/research-ветку Progressive Bit-Plane Search. Этот журнал
фиксирует перенос той же идеи на Rust-core `turbovec`: API, parity с исходной
prefix-L1 метрикой, скорость SIMD byte-SAD пути и дальнейшие эксперименты на
ядре, которое ближе к production implementation.

## Общий вывод на старте Rust-журнала

Rust-core path поднят и validated на реальном масштабе `25,000` corpus +
`500` queries для GloVe, BGE и E5. Новый `search_prefix_l1()` не меняет
исходную prefix-L1 метрику: для всех датасетов и всех depths `1..8` top-k
совпадает с dense `prefix_scores()`, а score отличается только постоянным
множителем `1 << (8 - depth)`.

Главный практический результат: streaming SIMD byte-SAD search сохраняет
качество prefix-L1 и убирает необходимость материализовать dense `Q x N`
score matrix. На финальном прогоне depth-8 ускорение составило `41-45x`
против dense `prefix_scores()`.

XNOR/popcount в этом прогоне намеренно не тестировался: цель была сохранить
исходное качество prefix-L1, а не проверить новый Hamming metric.

---

## Связь с первым Python-журналом

Первый журнал доказал research-гипотезу: progressive MSB/prefix distance дает
полезный ранговый сигнал, биты сбалансированы, а deterministic beam pruning
сохраняет почти весь true Top-K при резком сокращении coverage.

Rust-журнал начинается не с новой гипотезы, а с production-oriented проверки:
можно ли взять ту же prefix-L1 идею, реализовать ее через Rust SIMD byte-SAD и
получить тот же ranking без dense матрицы.

### Сравнение стартовых метрик

| Dataset | Source | Bit-1 rho | Bit-4 rho | Bit-8 rho | TopK@8 retained |
|:---|:---|---:|---:|---:|---:|
| GloVe | Python journal | 0.7214 | 0.8952 | 0.8997 | 100.00% |
| GloVe | Rust-core final run | 0.6566 | 0.8772 | 0.8864 | 99.96% |
| BGE | Python journal Hadamard | 0.7607 | 0.9469 | 0.9507 | 99.95% |
| BGE | Rust-core final run | 0.6742 | 0.9355 | 0.9407 | 99.98% |
| E5 | Python journal Hadamard | 0.6294 | 0.9306 | 0.9389 | 99.60% |
| E5 | Rust-core final run | 0.6215 | 0.9326 | 0.9377 | 99.92% |

Интерпретация:

- Rust-core воспроизводит главный качественный вывод: prefix-L1 быстро
  насыщается по Spearman к 4-8 битам и сохраняет почти весь true Top-10 в
  deterministic beam.
- Абсолютные rho не следует трактовать как byte-for-byte повтор старого Python
  Hadamard pipeline: Rust-core использует текущий `turbovec` encoder,
  calibration и internal rotation path. Сравнение показывает совместимость
  narrative и качества, а parity claim проверяется относительно dense
  `prefix_scores()` внутри самого Rust-core.
- Сильнейший новый факт Rust-журнала: fast path дает тот же top-k, что dense
  Rust prefix-L1, но за секунды вместо минут.

---

## Эксперимент R0: Final Prefix-L1 25k+500

**Цель:** финально проверить, что Rust SIMD byte-SAD top-k search сохраняет
исходную prefix-L1 метрику и ускоряет поиск без materialized `Q x N` matrix.

**Конфигурация:**

- Datasets: GloVe, BGE, E5
- Corpus: `25,000`
- Queries: `500`
- Top-k: `10`
- Depths: `1..8`
- Fast repeats: `3`
- Metric: original prefix-L1, not XNOR/popcount

**Public compact artifacts:**

- `experiments/results/rust_acceleration/final_prefix_l1_25k_500_speed.csv`
- `experiments/results/rust_acceleration/final_prefix_l1_25k_500_quality.csv`

### R0.1 Parity

| Dataset | Depths | Top-k parity vs dense `prefix_scores()` | Scaled-score parity |
|:---|:---:|:---:|:---:|
| GloVe | 1..8 | true | true |
| BGE | 1..8 | true | true |
| E5 | 1..8 | true | true |

Вывод: `search_prefix_l1()` ranking identical / tie-equivalent к dense
`prefix_scores()`. Score scale:

```text
fast_score = dense_prefix_score * (1 << (8 - depth))
```

Это означает, что SIMD path сохраняет исходную prefix-L1 метрику up to a
constant scale, а не вводит новый ranking objective.

### R0.2 Speed

Depth-8 headline:

| Dataset | Dim | Dense `prefix_scores()` | Fast `search_prefix_l1()` | Speedup |
|:---|---:|---:|---:|---:|
| GloVe | 200 | 56.436s | 1.241s | 45.5x |
| BGE | 384 | 109.852s | 2.680s | 41.0x |
| E5 | 384 | 109.485s | 2.669s | 41.0x |

Результат объясняется двумя изменениями:

- database codes unpacked/cache once into byte layout;
- search streams top-k directly in Rust instead of materializing dense
  `500 x 25,000` score matrix per depth.

### R0.3 Quality Snapshot

| Dataset | Bit-1 rho | Bit-4 rho | Bit-8 rho | Bit-8 survivors | Bit-8 Top-10 retained |
|:---|---:|---:|---:|---:|---:|
| GloVe | 0.6566 | 0.8772 | 0.8864 | 97 / 25,000 | 99.96% |
| BGE | 0.6742 | 0.9355 | 0.9407 | 97 / 25,000 | 99.98% |
| E5 | 0.6215 | 0.9326 | 0.9377 | 97 / 25,000 | 99.92% |

Вывод: Rust-core result сохраняет основную research-картину первого журнала:
ранние bits дают сильный ранговый сигнал, 4-8 bits почти насыщают Spearman,
и даже beam `97` candidates на depth 8 сохраняет практически весь true Top-10.

---

## Текущее состояние Rust-core ветки

Validated:

- `search_prefix_l1(queries, k, depth)` для 8-bit indexes.
- `search_progressive_l1(queries, k, beam_schedule)` как progressive beam API.
- Cached byte-code layout invalidated on `add` and `swap_remove`.
- NEON byte abs-diff path on ARM.
- AVX2 SAD path on x86_64.
- Scalar fallback for non-SIMD platforms.

Preflight для R0:

- `maturin develop`
- Rust `prefix_l1` test passed
- Rust `progressive_l1` test passed
- Python `test_index.py`: `31 passed`

Known notes:

- `experiments/results/` is git-ignored; final artifacts are present locally
  but need force-add if they should enter version control.
- Existing unrelated Rust warnings remain in `turbovec/src/search.rs` for
  unused `n_groups`.

---

## Next Rust-core directions

1. Progressive beam benchmark:
   - use `search_progressive_l1()` with schedules such as
     `[(1, 12500), (2, 6250), ..., (8, 97)]`;
   - compare runtime and retention against dense beam analysis.

2. Streaming quality without dense matrix:
   - replace dense `prefix_scores()`-based experiment scripts with top-k and
     beam APIs where possible;
   - keep dense path only as validation/reference.

3. XNOR/popcount optional branch:
   - test Hamming metric as a cheaper coarse filter;
   - report separately because it changes the metric and may change quality.

4. Report continuation:
   - append each Rust-core experiment here as `R1`, `R2`, etc.;
   - keep the first Python journal as the research baseline and this file as
     the production/Rust validation log.

---

## R1 — SIFT1M

**Цель:** production-scale проверка Rust-core 8-bit prefix-L1 на SIFT1M с exact cosine/IP baseline.

**Конфигурация:**

- Dataset: SIFT1M
- Corpus: `1000000`
- Queries: `500`
- Dim: `128`
- Top-k: `10`
- Depths: `1..8`
- Primary quality: normalized exact cosine/IP via FAISS `IndexFlatIP`
- TexMex `.ivecs` L2 groundtruth: diagnostic only, not primary

**Public compact artifacts:**

- `experiments/results/rust_acceleration/r1_sift1m_speed.csv`
- `experiments/results/rust_acceleration/r1_sift1m_quality.csv`

### R1.1 Storage Accounting

| System | Bytes/vector | Note |
|:---|---:|:---|
| TurboVec 8-bit prefix codes | 128 | `d * 1 byte` |
| FAISS `IndexFlatIP` float32 | 512 | exact brute-force baseline, not equal-storage compression |

Future PQ/OPQ comparisons must use separate rows and explicit storage labels. Equal 8-bit-per-dim PQ/OPQ budget requires `M=d`.

### R1.2 Parity And Quality

| Depth | Top-k parity vs dense `prefix_scores()` | Scaled-score parity | Spearman | Prefix Top-10 retained | Beam width | Beam Top-10 retained |
|---:|:---:|:---:|---:|---:|---:|---:|
| 1 | True | True | 0.9143 | 16.72% | 500000 | 100.00% |
| 4 | True | True | 0.9688 | 66.60% | 62500 | 100.00% |
| 8 | True | True | 0.9703 | 71.50% | 3906 | 100.00% |

### R1.3 Speed

| Path | Median seconds |
|:---|---:|
| FAISS exact `IndexFlatIP.search(q, 10)` | 2.581 |
| Rust `search_prefix_l1`, depth 1 | 0.604 |
| Dense Rust `prefix_scores`, depth 1 | 21.405 |
| Dense-vs-fast speedup, depth 1 | 35.4x |
| Rust `search_prefix_l1`, depth 4 | 0.686 |
| Dense Rust `prefix_scores`, depth 4 | 21.303 |
| Dense-vs-fast speedup, depth 4 | 31.1x |
| Rust `search_prefix_l1`, depth 8 | 0.584 |
| Dense Rust `prefix_scores`, depth 8 | 21.449 |
| Dense-vs-fast speedup, depth 8 | 36.8x |

Вывод: FAISS exact baseline здесь используется для production credibility и exact cosine Top-K. Это не equal-storage comparison: FAISS Flat хранит `float32`, а TurboVec prefix codes хранят 8-bit-per-dim byte codes.

---

## R2 — GIST1M

**Цель:** проверить Rust-core 8-bit prefix-L1 на GIST1M как втором vision dataset с высокой размерностью.

**Конфигурация:**

- Dataset: GIST1M
- Corpus: `1000000`
- Queries: `500`
- Dim: `960`
- Top-k: `10`
- Depths: `1..8`
- Spearman: over all candidates for sampled queries, not beam survivors
- Primary quality: normalized exact cosine/IP via FAISS `IndexFlatIP`
- TexMex `.ivecs` L2 groundtruth: diagnostic only, not primary

**Public compact artifacts:**

- `experiments/results/rust_acceleration/r2_gist1m_speed.csv`
- `experiments/results/rust_acceleration/r2_gist1m_quality.csv`

### R2.1 Storage Accounting

| System | Bytes/vector | Note |
|:---|---:|:---|
| TurboVec 8-bit prefix codes | 960 | `d * 1 byte` |
| FAISS `IndexFlatIP` float32 | 3840 | exact brute-force baseline, not equal-storage compression |

### R2.2 Parity And Quality

| Depth | Top-k parity vs dense `prefix_scores()` | Scaled-score parity | Spearman | Prefix Top-10 retained | Beam width | Beam Top-10 retained |
|---:|:---:|:---:|---:|---:|---:|---:|
| 1 | True | True | 0.6840 | 18.64% | 500000 | 100.00% |
| 4 | True | True | 0.9900 | 72.52% | 62500 | 100.00% |
| 8 | True | True | 0.9908 | 74.26% | 3906 | 100.00% |

### R2.3 Speed

| Path | Median seconds |
|:---|---:|
| FAISS exact `IndexFlatIP.search(q, 10)` | 0.849 |
| Rust `search_prefix_l1`, depth 1 | 4.606 |
| Dense Rust `prefix_scores`, depth 1 | 448.100 |
| Dense-vs-fast speedup, depth 1 | 97.3x |
| Rust `search_prefix_l1`, depth 4 | 4.492 |
| Dense Rust `prefix_scores`, depth 4 | 439.730 |
| Dense-vs-fast speedup, depth 4 | 97.9x |
| Rust `search_prefix_l1`, depth 8 | 4.391 |
| Dense Rust `prefix_scores`, depth 8 | 439.483 |
| Dense-vs-fast speedup, depth 8 | 100.1x |

---

## R3 — BGE@1M MS MARCO

**Цель:** проверить prefix-L1 на RAG-like text embeddings, где R1/R2 vision datasets могут быть слишком благоприятными.

**Конфигурация:**

- Dataset: MS MARCO passage stream embedded with `BAAI/bge-small-en-v1.5`
- Corpus: `1000000`
- Queries: `500`
- Dim: `384`
- Top-k: `10`
- Depths: `1..8`
- Spearman: over all candidates for sampled queries, not beam survivors
- Primary quality: normalized exact cosine/IP via FAISS `IndexFlatIP`

### R3.1 Storage Accounting

| System | Bytes/vector | Note |
|:---|---:|:---|
| TurboVec 8-bit prefix codes | 384 | `d * 1 byte` |
| FAISS `IndexFlatIP` float32 | 1536 | exact brute-force baseline, not equal-storage compression |

### R3.2 Parity And Quality

| Depth | Top-k parity vs dense `prefix_scores()` | Scaled-score parity | Spearman | Prefix Top-10 retained | Beam width | Beam Top-10 retained |
|---:|:---:|:---:|---:|---:|---:|---:|
| 1 | True | True | 0.7124 | 54.56% | 500000 | 100.00% |
| 4 | True | True | 0.9423 | 83.54% | 62500 | 100.00% |
| 8 | True | True | 0.9469 | 84.98% | 3906 | 100.00% |

### R3.3 Speed

| Path | Median seconds |
|:---|---:|
| FAISS exact `IndexFlatIP.search(q, 10)` | 0.374 |
| Rust `search_prefix_l1`, depth 1 | 1.669 |
| Dense Rust `prefix_scores`, depth 1 | 95.104 |
| Dense-vs-fast speedup, depth 1 | 57.0x |
| Rust `search_prefix_l1`, depth 4 | 1.655 |
| Dense Rust `prefix_scores`, depth 4 | 95.515 |
| Dense-vs-fast speedup, depth 4 | 57.7x |
| Rust `search_prefix_l1`, depth 8 | 1.636 |
| Dense Rust `prefix_scores`, depth 8 | 95.144 |
| Dense-vs-fast speedup, depth 8 | 58.2x |

---

## R4 — FAISS ANN/Compression Baselines

**Цель:** добавить честный small-sweep baseline для FAISS HNSW и IVFPQ на тех же SIFT1M, BGE@1M и GIST1M задачах.

**Конфигурация:**

- Exact ground truth: FAISS `IndexFlatIP`, normalized cosine/IP, `k=10`
- HNSW: `M=32`, `efConstruction=200`, `efSearch in [16, 32, 64, 128, 256]`
- IVFPQ: `nlist=1024`, `M_pq=dim//4`, `nbits=8`, `nprobe in [8, 16, 32, 64, 128]`
- IVFPQ storage rows report PQ code bytes only and exclude coarse centroid/codebook/list overhead.
- Turbovec beam rows are pruning-retention upper bounds reused from R1/R2/R3, not end-to-end rerank latency.

Public compact artifact:

- `experiments/results/rust_acceleration/r4_ann_recall.csv`

### R4.1 Best Sweep Points

| Dataset | Exact Flat ms/query | Best HNSW recall / ms/query | Best IVFPQ recall / ms/query | Best Turbovec prefix recall / ms/query | Beam upper-bound |
|:---|---:|:---|:---|:---|:---|
| SIFT1M | 5.293 | 99.76% / 0.154 | 44.50% / 0.155 | 71.52% / 1.185 | 100.00% at depth 8 beam 3906 |
| BGE@1M | 1.038 | 99.64% / 0.277 | 78.68% / 0.520 | 85.06% / 3.323 | 100.00% at depth 8 beam 3906 |
| GIST1M | 2.256 | 97.00% / 0.980 | 56.62% / 3.295 | 74.42% / 8.307 | 100.00% at depth 8 beam 3906 |

### R4.2 Interpretation

HNSW is the strong high-recall speed baseline across all three datasets. IVFPQ gives an explicit compressed FAISS baseline under the planned `dim//4` PQ-code budget, but its recall is materially lower on SIFT and GIST in this configuration. Turbovec prefix top-k is not competitive as a standalone ANN top-k search path, while the beam-retention rows remain strong pruning evidence and should be treated as a separate candidate-generation story until an end-to-end beam plus rerank path is implemented.

---

## R5 — Official SAQ Artifact vs Rust TurboVec

**Цель:** закрыть closest-prior-work gap: сравнить текущий Rust-backed `search_prefix_l1()` с официальным `howarlii/SAQ` C++ artifact на AVX-512 VM, а не с portable Python CAQ/SAQ-style reimplementation.

**Конфигурация:**

- Machine: Azure `Standard_D4ds_v5`, AVX-512 VBMI present.
- SAQ commit: `2163ebc`.
- Datasets: BGE/E5 cached Finding-5 vectors, `25000` corpus + `500` queries, dim `384`.
- SAQ preprocessing: official IVF/PCA scripts, `K=4096`, `B in {1, 8}`, `nprobe in {8, 32, 128, 512}`, `4` threads.
- TurboVec: current Rust-backed Python binding, 8-bit direct prefix search via `search_prefix_l1`, `5` repeats.
- Important metric note: TurboVec rows here are **direct prefix top-10** vs exact top-10. They are not the older beam-retention metric from Finding 5 / R1-R3.

Public compact artifacts:

- `experiments/results/official_saq/r5_saq_manifest.csv`
- `experiments/results/official_saq/r5_turbovec_quality.csv`
- `experiments/results/official_saq/qps_*_ivf4096_*.csv`

### R5.1 Official SAQ Sweep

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

### R5.2 Rust TurboVec Direct Prefix Top-10

| Dataset | Depth | Spearman rho | Direct Recall@10 | ms/query |
|:---|---:|---:|---:|---:|
| BGE | 1 | 0.6739 | 38.32% | 13.38 |
| BGE | 8 | 0.9414 | 76.14% | 13.36 |
| E5 | 1 | 0.6187 | 32.52% | 13.55 |
| E5 | 8 | 0.9368 | 70.86% | 13.42 |

### R5.3 Interpretation

Official SAQ needs large `nprobe` under `K=4096` on the 25k corpora. The high-recall SAQ points are `B=8,nprobe=512`: BGE reaches `96.28%` at `95.81 ms/query`, and E5 reaches `93.29%` at `96.29 ms/query`. At the latency-nearby `nprobe=32` points, SAQ recall is roughly `51.51%` on BGE and `42.15%` on E5.

Rust TurboVec direct prefix top-10 is much faster than high-recall SAQ but does not match the old beam-retention headline: BGE depth-8 direct recall is `76.14%`, E5 depth-8 direct recall is `70.86%`. The paper-safe statement is therefore not "direct prefix top-10 beats official SAQ at high recall"; it is "the Rust prefix metric has stronger early rank correlation and low-latency direct prefix retrieval, while high-recall operation still needs the beam-retention plus rerank path to be evaluated end-to-end."

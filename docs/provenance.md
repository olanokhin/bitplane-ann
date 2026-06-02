# Provenance and Attribution

Bitplane-ANN is a research artifact for progressive approximate nearest-neighbor search.

DOI: `10.5281/zenodo.20517605`

## Timeline

1. **Python reference phase.** The original experiments implemented Hadamard rotation, PCA rotation, Lloyd-Max scalar quantization, prefix bit-plane distances, deterministic beam pruning, early-exit diagnostics, Voronoi-local negative results, a portable CAQ-style baseline, and Marginal Bin Load / Resolution Capacity analysis.
2. **Rust-backed acceleration phase.** A separate Rust/Python backend in `bitplane-infer` was used for faster prefix-L1 search and 1M-scale validation. This repository keeps compact result artifacts and reports, not the production backend.
3. **Official SAQ phase.** The official SAQ C++ artifact was run separately on AVX-512 hardware and is reported as the closest progressive scalar baseline. Direct prefix top-k is framed as a diagnostic, not as a high-recall SAQ replacement.
4. **R6 beam+rerank phase.** The full beam scan plus float32 rerank pipeline was measured in `bitplane-infer` and archived here as compact R6 CSV/JSON artifacts.
5. **Zenodo cleanup phase.** The paper, README, reports, compact results, and reproducibility instructions were aligned for a repository-plus-PDF research release.

## R6 Source

- Source workspace: `bitplane-infer`
- Source branch: `codex/turbovec-foundation`
- Source commit: `ab9980f`
- Generated at: `2026-06-02 19:48:24 UTC`
- Copied artifacts:
  - `experiments/results/rust_acceleration/r6_results.json`
  - `experiments/results/rust_acceleration/r6_pipeline_latency.csv`
  - `experiments/results/rust_acceleration/r6_recall_vs_depth.csv`
  - `experiments/results/rust_acceleration/r6_pareto.csv`
  - `experiments/results/rust_acceleration/r6_journal.md`

## Attribution

- The Python reference experiments and Resolution Capacity framing are part of this public research artifact.
- TurboQuant / Hadamard-Lloyd-Max quantization is related prior work and is cited in the paper.
- Rust-backed measurements are reported as implementation and scale validation only. This repository intentionally does not vendor or rebrand the separate Rust backend.
- Large datasets, local model caches, build outputs, and generated vector caches are excluded from the artifact.

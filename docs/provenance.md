# Provenance and Attribution

Bitplane-ANN is a research artifact for progressive vector search.

## Timeline

1. **Python reference phase.** The original experiments implemented Hadamard rotation, PCA rotation, Lloyd-Max scalar quantization, prefix bit-plane distances, beam pruning, early-exit diagnostics, and Resolution Capacity / occupancy analysis in Python.
2. **Metric and evidence phase.** The Python experiments established the central result: Hadamard preserves early rank signal while PCA collapses on anisotropic LLM embeddings. Negative results, including simple Voronoi-local Hadamard and non-monotonic occupancy curves, are preserved in the public report.
3. **Rust-backed acceleration phase.** A Rust Hadamard/Lloyd-Max codebase was extended/used for faster 8-bit prefix search and 1M-scale validation. The production Rust package is not vendored in this repository.
4. **Reviewer-grade SAQ phase.** The official SAQ artifact was run separately on AVX-512 hardware and is reported as closest-prior evidence. The result is framed carefully: direct prefix top-10 does not beat high-recall SAQ; high-recall Bitplane-ANN operation requires beam retention plus rerank.

## Attribution

- The original Python reference experiments and Resolution Capacity framing are part of this research artifact.
- TurboQuant/Hadamard-Lloyd-Max quantization is related prior work and is cited in the paper.
- Rust-backed measurements are reported as implementation and scale validation only; this repository intentionally does not vendor or rebrand the production Rust package.

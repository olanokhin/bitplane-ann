# paper/

Canonical LaTeX source for:

**Resolution Capacity: Beyond Reconstruction MSE for Progressive Approximate Nearest-Neighbor Search**

DOI: `10.5281/zenodo.20517605`

## Compile

```bash
tectonic main.tex
```

Or with a standard LaTeX installation:

```bash
pdflatex main.tex
pdflatex main.tex
```

Or with `latexmk`:

```bash
latexmk -pdf main.tex
```

## Structure

```text
paper/
├── main.tex        <- canonical paper source
├── main.pdf        <- compiled paper PDF
├── make_figures.py <- rebuilds figure PDFs from compact result artifacts
└── figures/        <- generated figures and source CSVs
```

## Figures

Generated with:

```bash
uv run python paper/make_figures.py
```

Current figures:

- `figures/fig_recall_curves.pdf` - BGE 25k Hadamard/PCA pruning and official SAQ/direct-prefix diagnostic.
- `figures/fig_scale_rust.pdf` - 25k-to-1M direct-prefix scaling and Rust fast-path speedup.

## License

The paper source, compiled PDF, and paper figures are licensed under CC BY 4.0.
See `../LICENSE-PAPER.md`.

## How to Cite

```bibtex
@misc{bitplane-ann2026,
  author       = {Anokhin, Oleksandr},
  title        = {Resolution Capacity: Beyond Reconstruction MSE for Progressive Approximate Nearest-Neighbor Search},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.20517605},
  url          = {https://doi.org/10.5281/zenodo.20517605}
}
```

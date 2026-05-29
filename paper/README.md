# paper/

LaTeX source for:
**Resolution Capacity: Why Hadamard Rotation Outperforms PCA
for Progressive Approximate Nearest-Neighbor Search**

## Compile

```bash
tectonic main.tex
```

Or with a standard LaTeX installation:
```bash
pdflatex main.tex
pdflatex main.tex   # second pass for references
```

## Requirements

Standard LaTeX packages (all included in TeX Live / MiKTeX):
- amsmath, amssymb, amsthm
- array, booktabs, caption, enumitem, geometry, graphicx, hyperref
- inputenc, fontenc, lmodern, mathtools, microtype, multirow, parskip
- algorithm, algpseudocode
- natbib, subcaption, xcolor

## Structure

```text
paper/
├── main.tex        <- full paper (single file, arXiv ready)
└── README.md       <- this file
```

## Figures

Generated with:

```bash
uv run paper/make_figures.py
```

Current figures:
- `figures/fig_recall_curves.pdf` - 25k BGE Hadamard/PCA pruning and SAQ/Rust direct recall
- `figures/fig_scale_rust.pdf`    - 25k-to-1M scaling and Rust fast-path speedup

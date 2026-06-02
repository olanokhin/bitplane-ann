"""
Experiment 8B: R_b Recall-Degradation Sweep
===========================================

Controlled Marginal Bin Load R_b -> Recall@10 curves.

This script varies corpus size while holding rotation/codebook construction fixed.
Larger N increases vectors-per-occupied-prefix-bin pressure, so R_b becomes the
x-axis and progressive-pruning recall becomes the y-axis.

Default:
    uv run --extra experiments python experiments/python_reference/experiment8b_knee.py

Smoke:
    uv run --extra experiments python experiments/python_reference/experiment8b_knee.py --configs e5 --corpus-sizes 500,1000,2000 --queries 50 --out-dir experiments/results/python_reference/experiment8b_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from phase2b_e5_opq import (
    BITS,
    hadamard_rotate,
    l2_normalize,
    lloyd_max_1d,
    next_power_of_2,
    pca_rotation_matrix,
    prefix_codes,
    prefix_l1_distance,
    quantize_codes,
    topk_indices_from_distance,
)


ROTATIONS = ["hadamard", "pca"]
DEFAULT_SIZES = [500, 1000, 2000, 3000, 5000, 8000, 12000, 16000, 20000, 25000]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recall degradation vs Marginal Bin Load R_b sweep.")
    parser.add_argument("--configs", default="bge,e5", help="Comma-separated datasets: bge,e5")
    parser.add_argument("--corpus-sizes", default=",".join(str(n) for n in DEFAULT_SIZES))
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--candidate-budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--occupancy-dims", type=int, default=64)
    parser.add_argument("--bge-cache", default="experiments/results/python_reference/phase2a_bge_vectors.npy")
    parser.add_argument("--e5-cache", default="experiments/results/python_reference/phase2b_e5_vectors.npy")
    parser.add_argument("--out-dir", default="experiments/results/python_reference/experiment8_density")
    return parser.parse_args()


def parse_csv_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_sizes(text: str) -> List[int]:
    sizes = [int(item.strip()) for item in text.split(",") if item.strip()]
    if any(size <= 0 for size in sizes):
        raise ValueError(f"Corpus sizes must be positive: {sizes}")
    return sizes


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_vectors(dataset: str, args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    path = Path(args.bge_cache if dataset == "bge" else args.e5_cache)
    if not path.exists():
        raise FileNotFoundError(f"{dataset} cache not found: {path}")
    vectors = np.load(path).astype(np.float32)
    needed = max(parse_sizes(args.corpus_sizes)) + args.queries
    if len(vectors) < needed:
        raise ValueError(f"{dataset} cache has {len(vectors)} rows; need {needed}.")
    print(f"Loaded {dataset.upper()} cache: {path} shape={vectors.shape}")
    return vectors, f"local-cache:{path}"


def conditional_mean(codes: np.ndarray, bits: int, dims: np.ndarray) -> float:
    prefixes = prefix_codes(codes[:, dims], bits)
    n_levels = 2**bits
    means = []
    for dim in range(prefixes.shape[1]):
        counts = np.bincount(prefixes[:, dim].astype(np.int32), minlength=n_levels)
        non_empty = counts[counts > 0]
        if len(non_empty):
            means.append(float(non_empty.mean()))
    return float(np.mean(means)) if means else 0.0


def max_occupancy(codes: np.ndarray, bits: int, dims: np.ndarray) -> float:
    prefixes = prefix_codes(codes[:, dims], bits)
    n_levels = 2**bits
    maxima = []
    for dim in range(prefixes.shape[1]):
        counts = np.bincount(prefixes[:, dim].astype(np.int32), minlength=n_levels)
        maxima.append(float(counts.max()))
    return float(np.mean(maxima)) if maxima else 0.0


def fit_codebook_and_quantize(
    rotated_corpus: np.ndarray,
    rotated_queries: np.ndarray,
    sample_size: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    flat = rotated_corpus.reshape(-1)
    sample = rng.choice(flat, size=min(sample_size, len(flat)), replace=False)
    codebook = lloyd_max_1d(sample, bits=8)
    codes_c = quantize_codes(rotated_corpus, codebook)
    codes_q = quantize_codes(rotated_queries, codebook)
    return codes_c, codes_q, codebook


def beam_recall(
    corpus: np.ndarray,
    queries: np.ndarray,
    codes_c: np.ndarray,
    codes_q: np.ndarray,
    k: int,
) -> Tuple[float, Dict[int, float]]:
    n = len(corpus)
    corpus_prefixes = {bits: prefix_codes(codes_c, bits) for bits in BITS}
    query_prefixes = {bits: prefix_codes(codes_q, bits) for bits in BITS}
    retained = {bits: [] for bits in BITS}

    for qi in range(len(queries)):
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        candidates = np.arange(n)
        for bits in BITS:
            beam_width = max(k, n // (2**bits))
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits][candidates])
            if len(candidates) > beam_width:
                local_top = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[local_top]
            retained[bits].append(len(true_topk & set(candidates.tolist())) / k)

    recall_by_bit = {bits: float(np.mean(values)) for bits, values in retained.items()}
    return recall_by_bit[8], recall_by_bit


def fixed_budget_recall(
    corpus: np.ndarray,
    queries: np.ndarray,
    codes_c: np.ndarray,
    codes_q: np.ndarray,
    k: int,
    budget: int,
) -> float:
    kept = []
    corpus_prefix = prefix_codes(codes_c, 8)
    query_prefix = prefix_codes(codes_q, 8)
    candidate_budget = max(k, min(budget, len(corpus)))
    for qi in range(len(queries)):
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        approx = prefix_l1_distance(query_prefix[qi], corpus_prefix)
        candidates = np.argpartition(approx, kth=candidate_budget - 1)[:candidate_budget]
        kept.append(len(true_topk & set(candidates.tolist())) / k)
    return float(np.mean(kept))


def find_knee(points: List[Dict[str, object]]) -> Dict[str, object]:
    if len(points) < 3:
        return {"occupancy": None, "recall": None, "n": None, "strength": 0.0}
    x = np.asarray([p["conditional_mean"] for p in points], dtype=np.float64)
    y = np.asarray([p["recall"] for p in points], dtype=np.float64)
    if np.ptp(x) <= 1e-12 or np.ptp(y) <= 1e-12:
        return {"occupancy": None, "recall": None, "n": None, "strength": 0.0}

    x_n = (x - x.min()) / (x.max() - x.min())
    y_n = (y - y.min()) / (y.max() - y.min())
    dx = x_n[-1] - x_n[0]
    dy = y_n[-1] - y_n[0]
    denom = np.sqrt(dx * dx + dy * dy) + 1e-12
    distances = np.abs(dy * (x_n - x_n[0]) - dx * (y_n - y_n[0])) / denom
    idx = int(np.argmax(distances))
    return {
        "occupancy": float(x[idx]),
        "recall": float(y[idx]),
        "n": int(points[idx]["n"]),
        "strength": float(distances[idx]),
    }


def run_sweep(dataset: str, vectors: np.ndarray, source: str, args: argparse.Namespace) -> Dict[str, object]:
    sizes = parse_sizes(args.corpus_sizes)
    max_n = max(sizes)
    if len(vectors) < max_n + args.queries:
        raise ValueError(f"Need {max_n + args.queries} vectors, got {len(vectors)}.")

    full_corpus = l2_normalize(vectors[:max_n].astype(np.float32))
    queries = l2_normalize(vectors[max_n : max_n + args.queries].astype(np.float32))
    dim = full_corpus.shape[1]
    pad_dim = next_power_of_2(dim)

    rng = np.random.default_rng(args.seed)
    signs = rng.choice([-1.0, 1.0], size=pad_dim).astype(np.float32)
    q_pca = pca_rotation_matrix(full_corpus)
    q_hadamard_queries = hadamard_rotate(queries, signs)
    q_pca_queries = (queries @ q_pca).astype(np.float32)

    occ_dims = np.sort(rng.choice(dim, size=min(args.occupancy_dims, dim), replace=False)).astype(np.int32)
    results = {rotation: [] for rotation in ROTATIONS}

    print("\n" + "=" * 78)
    print(f"Experiment 8B dataset={dataset} | queries={len(queries)}")
    print("=" * 78)

    print("Fitting fixed rotation/codebook on max corpus for controlled occupancy sweep...")
    rotated_full = {
        "hadamard": hadamard_rotate(full_corpus, signs),
        "pca": (full_corpus @ q_pca).astype(np.float32),
    }
    rotated_queries = {
        "hadamard": q_hadamard_queries,
        "pca": q_pca_queries,
    }
    encoded = {}
    for rotation in ROTATIONS:
        codes_full, codes_q, codebook = fit_codebook_and_quantize(
            rotated_full[rotation],
            rotated_queries[rotation],
            args.codebook_sample,
            seed=args.seed + (0 if rotation == "hadamard" else 10_000),
        )
        encoded[rotation] = {"codes_full": codes_full, "codes_q": codes_q, "codebook": codebook}

    for n in sizes:
        corpus = full_corpus[:n]
        print(f"\nCorpus size: {n}")
        for rotation in ROTATIONS:
            codes_c = encoded[rotation]["codes_full"][:n]
            codes_q = encoded[rotation]["codes_q"]
            codebook = encoded[rotation]["codebook"]
            cond = conditional_mean(codes_c, 8, occ_dims)
            max_occ = max_occupancy(codes_c, 8, occ_dims)
            proportional_recall, recall_by_bit = beam_recall(corpus, queries, codes_c, codes_q, args.top_k)
            fixed_recall = fixed_budget_recall(corpus, queries, codes_c, codes_q, args.top_k, args.candidate_budget)
            result = {
                "n": int(n),
                "conditional_mean": cond,
                "max_occupancy": max_occ,
                "recall": fixed_recall,
                "fixed_budget_recall": fixed_recall,
                "proportional_beam_recall": proportional_recall,
                "recall_by_bit": {str(bits): value for bits, value in recall_by_bit.items()},
                "codebook_min": float(codebook.min()),
                "codebook_max": float(codebook.max()),
            }
            results[rotation].append(result)
            print(
                f"  {rotation:>8}: cond_mean={cond:>7.2f} max_occ={max_occ:>7.1f} "
                f"fixed@{args.candidate_budget}={fixed_recall:.4f} prop={proportional_recall:.4f}"
            )

    knees = {rotation: find_knee(results[rotation]) for rotation in ROTATIONS}
    return {
        "dataset": dataset,
        "source": source,
        "config": {
            "corpus_sizes": sizes,
            "queries": args.queries,
            "top_k": args.top_k,
            "candidate_budget": args.candidate_budget,
            "seed": args.seed,
            "codebook_sample": args.codebook_sample,
            "occupancy_dims": int(len(occ_dims)),
        },
        "method_note": (
            "Corpus-size sweep creates controlled Marginal Bin Load R_b pressure. Rotation and scalar codebook "
            "are fitted once on the maximum corpus size, then prefix subsets vary N while keeping "
            "the quantizer fixed. "
            "Primary recall is fixed-candidate-budget Recall@K using top candidates by 8-bit prefix L1 distance. "
            "Proportional beam recall is retained as a diagnostic but is not the degradation curve because "
            "its final candidate count grows with N. Knee is estimated by maximum normalized distance from the first-to-last curve chord; "
            "flat curves report no knee when recall range is effectively zero."
        ),
        "occupancy_dim_ids": occ_dims.tolist(),
        "results": results,
        "knees": knees,
    }


def save_dataset_csv(path: Path, payload: Dict[str, object]) -> None:
    rows = []
    dataset = payload["dataset"]
    for rotation, points in payload["results"].items():
        knee = payload["knees"][rotation]
        for point in points:
            rows.append(
                {
                    "dataset": dataset,
                    "rotation": rotation,
                    "n": point["n"],
                    "conditional_mean": point["conditional_mean"],
                    "max_occupancy": point["max_occupancy"],
                    "recall": point["recall"],
                    "fixed_budget_recall": point["fixed_budget_recall"],
                    "proportional_beam_recall": point["proportional_beam_recall"],
                    "knee_occupancy": knee["occupancy"],
                    "knee_recall": knee["recall"],
                    "knee_n": knee["n"],
                    "knee_strength": knee["strength"],
                }
            )
    write_csv(path, rows)


def plot_knee_curve(path: Path, payloads: Dict[str, Dict[str, object]]) -> None:
    colors = {
        ("bge", "hadamard"): "#16a34a",
        ("bge", "pca"): "#dc2626",
        ("e5", "hadamard"): "#2563eb",
        ("e5", "pca"): "#f97316",
    }
    styles = {"hadamard": "o-", "pca": "s--"}
    fig, axes = plt.subplots(1, len(payloads), figsize=(7 * len(payloads), 5.5), squeeze=False)
    axes = axes[0]
    fig.suptitle("Experiment 8B - Recall Degradation vs Conditional Occupancy", fontsize=14, fontweight="bold")

    for ax, (dataset, payload) in zip(axes, payloads.items()):
        for rotation in ROTATIONS:
            points = payload["results"][rotation]
            x = [p["conditional_mean"] for p in points]
            y = [p["recall"] for p in points]
            ns = [p["n"] for p in points]
            color = colors.get((dataset, rotation), "#64748b")
            ax.plot(x, y, styles[rotation], color=color, linewidth=2, markersize=6, label=rotation)

            for xi, yi, ni in zip(x, y, ns):
                if ni in {1000, 5000, 25000}:
                    ax.annotate(f"{ni // 1000}k", (xi, yi), textcoords="offset points", xytext=(5, 5), fontsize=7, color=color)

            knee = payload["knees"][rotation]
            if knee["occupancy"] is not None:
                ax.scatter([knee["occupancy"]], [knee["recall"]], color=color, marker="*", s=180, zorder=5)
                ax.axvline(knee["occupancy"], color=color, linestyle=":", alpha=0.45)

        had_last = payload["results"]["hadamard"][-1]
        pca_last = payload["results"]["pca"][-1]
        gap = had_last["recall"] - pca_last["recall"]
        ax.annotate(
            f"Gap at {had_last['n'] // 1000}k: +{gap:.1%}",
            xy=(pca_last["conditional_mean"], pca_last["recall"]),
            xytext=(pca_last["conditional_mean"] * 0.75, min(1.0, pca_last["recall"] + 0.16)),
            arrowprops={"arrowstyle": "->", "color": "#111827", "lw": 1},
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef3c7", "alpha": 0.85, "edgecolor": "#f59e0b"},
        )
        ax.axhline(0.95, color="#64748b", linestyle="--", alpha=0.45, linewidth=1)
        ax.set_title(dataset.upper())
        ax.set_xlabel("Marginal Bin Load R_b\n(non-empty 8-bit scalar bins)")
        budget = payload["config"]["candidate_budget"]
        ax.set_ylabel(f"Recall@10 within fixed top-{budget} candidates")
        ax.set_ylim(0.35, 1.04)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads: Dict[str, Dict[str, object]] = {}
    combined_rows = []

    for dataset in parse_csv_list(args.configs):
        if dataset not in {"bge", "e5"}:
            raise ValueError(f"Exp 8B supports bge,e5; got {dataset}")
        vectors, source = load_vectors(dataset, args)
        payload = run_sweep(dataset, vectors, source, args)
        payloads[dataset] = payload
        json_path = out_dir / f"exp8b_{dataset}_knee.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        save_dataset_csv(out_dir / f"exp8b_{dataset}_knee.csv", payload)
        for rotation, points in payload["results"].items():
            knee = payload["knees"][rotation]
            for point in points:
                combined_rows.append(
                    {
                        "dataset": dataset,
                        "rotation": rotation,
                        "n": point["n"],
                        "conditional_mean": point["conditional_mean"],
                        "max_occupancy": point["max_occupancy"],
                        "recall": point["recall"],
                        "fixed_budget_recall": point["fixed_budget_recall"],
                        "proportional_beam_recall": point["proportional_beam_recall"],
                        "knee_occupancy": knee["occupancy"],
                        "knee_recall": knee["recall"],
                        "knee_n": knee["n"],
                        "knee_strength": knee["strength"],
                    }
                )

    write_csv(out_dir / "exp8b_knee_summary.csv", combined_rows)
    plot_knee_curve(out_dir / "exp8b_recall_vs_occupancy_knee.png", payloads)

    print("\n" + "=" * 78)
    print("EXPERIMENT 8B KNEE SUMMARY")
    print("=" * 78)
    for dataset, payload in payloads.items():
        for rotation in ROTATIONS:
            knee = payload["knees"][rotation]
            last = payload["results"][rotation][-1]
            knee_text = "N/A" if knee["occupancy"] is None else f"{knee['occupancy']:.1f} @ recall {knee['recall']:.3f}, N={knee['n']}"
            print(
                f"{dataset:>4} / {rotation:>8}: "
                f"knee={knee_text}; "
                f"final cond={last['conditional_mean']:.1f}, final recall={last['recall']:.3f}"
            )
    print(f"Saved figure -> {out_dir / 'exp8b_recall_vs_occupancy_knee.png'}")


if __name__ == "__main__":
    main()

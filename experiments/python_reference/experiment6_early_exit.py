"""
Experiment 6: Query-Adaptive Early Exit Distribution
====================================================

Measures how many prefix bits each query needs before its top-K stabilizes.
Together with Experiment 6B, this supports the paper's Oracle Gap finding:
optimal oracle exits occur near 1.00-1.07 bits, while practical stopping rules
need substantially more bits.

Datasets / rotations:
    - GloVe: Hadamard
    - BGE-small: Hadamard, PCA
    - E5-small: Hadamard, PCA

Outputs:
    - per-config JSON stats for stability, final-stable, and true-topk exits
    - combined CSV summary
    - histogram + CDF comparison figure

Default:
    uv run --extra experiments python experiments/python_reference/experiment6_early_exit.py
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HOME", "/private/tmp/hf-home")
os.environ.setdefault("TRANSFORMERS_CACHE", "/private/tmp/hf-transformers")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset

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


ROTATION_ORDER = [
    ("glove", "hadamard"),
    ("bge", "hadamard"),
    ("e5", "hadamard"),
    ("bge", "pca"),
    ("e5", "pca"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query-adaptive early-exit experiment for the Oracle Gap analysis.")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--stability-window", type=int, default=1)
    parser.add_argument("--out-dir", default="experiments/results/python_reference/experiment6_early_exit")
    parser.add_argument("--glove-dataset", default="olanokhin/glove-6b-200d-vectors")
    parser.add_argument("--glove-column", default="vector")
    parser.add_argument("--glove-cache", default="experiments/results/python_reference/experiment6_glove_vectors.npy")
    parser.add_argument("--bge-cache", default="experiments/results/python_reference/phase2a_bge_vectors.npy")
    parser.add_argument("--e5-cache", default="experiments/results/python_reference/phase2b_e5_vectors.npy")
    parser.add_argument(
        "--configs",
        default="glove:hadamard,bge:hadamard,e5:hadamard,bge:pca,e5:pca",
        help="Comma-separated dataset:rotation list.",
    )
    return parser.parse_args()


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_configs(config_text: str) -> List[Tuple[str, str]]:
    configs = []
    for item in config_text.split(","):
        dataset, rotation = item.strip().split(":", 1)
        configs.append((dataset, rotation))
    return configs


def load_glove_vectors(args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    total = args.corpus_size + args.queries
    cache_path = Path(args.glove_cache)
    if cache_path.exists():
        vectors = np.load(cache_path)
        if len(vectors) >= total:
            print(f"Loaded local GloVe cache: {cache_path} shape={vectors.shape}")
            return vectors[:total].astype(np.float32), f"local-cache:{cache_path}"
        print(f"Local GloVe cache has {len(vectors)} rows; need {total}. Ignoring cache.")

    print(f"Loading {args.glove_dataset}:train column={args.glove_column} ...")
    ds = load_dataset(args.glove_dataset, split="train")
    if args.glove_column not in ds.column_names:
        raise ValueError(f"Column {args.glove_column!r} not found. Available: {ds.column_names}")
    if len(ds) < total:
        raise ValueError(f"Need {total} rows, dataset has {len(ds)}.")
    vectors = np.asarray(ds.select(range(total))[args.glove_column], dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    print(f"Saved local GloVe cache: {cache_path}")
    return vectors, args.glove_dataset


def load_cached_vectors(path_text: str, total: int, label: str) -> Tuple[np.ndarray, str]:
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"{label} vector cache not found: {path}")
    vectors = np.load(path)
    if len(vectors) < total:
        raise ValueError(f"{label} cache has {len(vectors)} rows; need {total}.")
    print(f"Loaded local {label} cache: {path} shape={vectors.shape}")
    return vectors[:total].astype(np.float32), f"local-cache:{path}"


def load_dataset_vectors(dataset: str, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, str]:
    total = args.corpus_size + args.queries
    if dataset == "glove":
        vectors, source = load_glove_vectors(args)
        vectors = vectors[:, :200]
    elif dataset == "bge":
        vectors, source = load_cached_vectors(args.bge_cache, total, "BGE")
    elif dataset == "e5":
        vectors, source = load_cached_vectors(args.e5_cache, total, "E5")
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : total].astype(np.float32))
    return corpus, queries, source


def rotate_vectors(
    dataset: str,
    rotation: str,
    corpus: np.ndarray,
    queries: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    dim = corpus.shape[1]
    if rotation == "hadamard":
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=next_power_of_2(dim)).astype(np.float32)
        return hadamard_rotate(corpus, signs), hadamard_rotate(queries, signs)
    if rotation == "pca":
        q_pca = pca_rotation_matrix(corpus)
        return (corpus @ q_pca).astype(np.float32), (queries @ q_pca).astype(np.float32)
    raise ValueError(f"Unsupported rotation for {dataset}: {rotation}")


def build_codes(
    rotated_corpus: np.ndarray,
    rotated_queries: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    rng = np.random.default_rng(args.seed)
    flat = rotated_corpus.reshape(-1)
    sample_size = min(args.codebook_sample, len(flat))
    sample = rng.choice(flat, size=sample_size, replace=False)
    codebook = lloyd_max_1d(sample, bits=8)
    codes_c = quantize_codes(rotated_corpus, codebook)
    codes_q = quantize_codes(rotated_queries, codebook)
    corpus_prefixes = {bits: prefix_codes(codes_c, bits) for bits in BITS}
    query_prefixes = {bits: prefix_codes(codes_q, bits) for bits in BITS}
    return codes_c, codes_q, corpus_prefixes, query_prefixes


def topk_sets_by_bit(corpus_prefixes: Dict[int, np.ndarray], query_prefixes: Dict[int, np.ndarray], qi: int, k: int) -> Dict[int, set]:
    sets = {}
    for bits in BITS:
        approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
        sets[bits] = set(topk_indices_from_distance(approx, k).tolist())
    return sets


def measure_stability_exit(
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    k: int,
    stability_window: int,
) -> np.ndarray:
    nq = len(query_prefixes[1])
    exit_bits = np.full(nq, 8, dtype=int)
    for qi in range(nq):
        prev_topk = None
        stable_count = 0
        for bits in BITS:
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            curr_topk = set(topk_indices_from_distance(approx, k).tolist())
            if prev_topk is not None and curr_topk == prev_topk:
                stable_count += 1
                if stable_count >= stability_window:
                    exit_bits[qi] = bits
                    break
            else:
                stable_count = 0
            prev_topk = curr_topk
        if qi % 100 == 0:
            print(f"  stability query {qi}/{nq}...")
    return exit_bits


def measure_final_stable_exit(
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    k: int,
) -> np.ndarray:
    nq = len(query_prefixes[1])
    exit_bits = np.full(nq, 8, dtype=int)
    for qi in range(nq):
        bit_sets = topk_sets_by_bit(corpus_prefixes, query_prefixes, qi, k)
        final_topk = bit_sets[8]
        for bits in BITS:
            if all(bit_sets[later] == final_topk for later in range(bits, 9)):
                exit_bits[qi] = bits
                break
        if qi % 100 == 0:
            print(f"  final-stable query {qi}/{nq}...")
    return exit_bits


def measure_true_topk_exit(
    corpus: np.ndarray,
    queries: np.ndarray,
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    k: int,
) -> np.ndarray:
    n = len(corpus)
    nq = len(queries)
    exit_bits = np.full(nq, 8, dtype=int)
    for qi in range(nq):
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        candidates = np.arange(n)
        for bits in BITS:
            beam_width = max(k, n // (2**bits))
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits][candidates])
            if len(candidates) > beam_width:
                local_top = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[local_top]
            if true_topk.issubset(set(candidates.tolist())):
                exit_bits[qi] = bits
                break
        if qi % 100 == 0:
            print(f"  true-topk query {qi}/{nq}...")
    return exit_bits


def analyze_exit_bits(exit_bits: np.ndarray, dataset: str, rotation: str, definition: str) -> Dict[str, object]:
    n = len(exit_bits)
    stats = {
        "dataset": dataset,
        "rotation": rotation,
        "definition": definition,
        "n_queries": n,
        "mean": float(np.mean(exit_bits)),
        "median": float(np.median(exit_bits)),
        "p25": float(np.percentile(exit_bits, 25)),
        "p75": float(np.percentile(exit_bits, 75)),
        "p90": float(np.percentile(exit_bits, 90)),
        "p99": float(np.percentile(exit_bits, 99)),
        "compute_savings_pct": float((1.0 - np.mean(exit_bits) / 8.0) * 100),
        "distribution": {str(bits): int(np.sum(exit_bits == bits)) for bits in BITS},
        "cdf": {str(bits): float(np.mean(exit_bits <= bits)) for bits in BITS},
    }
    dist = [stats["distribution"][str(bits)] for bits in BITS]
    peak1 = int(np.argmax(dist[:4]) + 1)
    peak2 = int(np.argmax(dist[4:]) + 5)
    bimodal_signal = dist[peak1 - 1] > n * 0.1 and dist[peak2 - 1] > n * 0.1 and abs(peak1 - peak2) >= 3
    stats["bimodal"] = bool(bimodal_signal)
    stats["early_peak"] = peak1
    stats["late_peak"] = peak2
    return stats


def safe_name(dataset: str, rotation: str, definition: str) -> str:
    return f"exp6_{dataset}_{rotation}_{definition}_exit.json"


def print_stats(stats: Dict[str, object]) -> None:
    print(f"\n  {stats['dataset']} / {stats['rotation']} / {stats['definition']}:")
    print(
        f"    mean={stats['mean']:.2f} median={stats['median']:.1f} "
        f"p90={stats['p90']:.1f} p99={stats['p99']:.1f} "
        f"savings={stats['compute_savings_pct']:.1f}%"
    )
    print("    CDF: " + " ".join(f"bit{bits}={stats['cdf'][str(bits)]:.2f}" for bits in [2, 3, 4, 5, 6, 7, 8]))
    print(
        f"    Bimodal signal: {'YES' if stats['bimodal'] else 'no'} "
        f"(peaks at bit {stats['early_peak']} and {stats['late_peak']})"
    )


def plot_comparison(all_stats: List[Dict[str, object]], out_path: Path, definition: str) -> None:
    stats_for_plot = [s for s in all_stats if s["definition"] == definition]
    colors = {
        ("glove", "hadamard"): "#16a34a",
        ("bge", "hadamard"): "#2563eb",
        ("e5", "hadamard"): "#f97316",
        ("bge", "pca"): "#dc2626",
        ("e5", "pca"): "#9333ea",
    }
    bits = list(BITS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Experiment 6 - Query-Adaptive Early Exit ({definition})", fontsize=13, fontweight="bold")

    ax = axes[0]
    width = min(0.14, 0.75 / max(1, len(stats_for_plot)))
    offsets = np.linspace(-0.32, 0.32, len(stats_for_plot))
    for i, stats in enumerate(stats_for_plot):
        key = (stats["dataset"], stats["rotation"])
        counts = [stats["distribution"][str(bits)] for bits in BITS]
        xs = np.asarray(bits, dtype=float) + offsets[i]
        ax.bar(xs, counts, width=width, color=colors.get(key, "#64748b"), alpha=0.82, label=f"{key[0]} / {key[1]}")
    ax.axvline(4.5, color="#6b7280", linestyle="--", alpha=0.45)
    ax.set_xlabel("Bits needed")
    ax.set_ylabel("Query count")
    ax.set_title("Exit histogram")
    ax.set_xticks(bits)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for stats in stats_for_plot:
        key = (stats["dataset"], stats["rotation"])
        cdf_y = [stats["cdf"][str(bits)] for bits in BITS]
        ax.plot(bits, cdf_y, "o-", color=colors.get(key, "#64748b"), linewidth=2, label=f"{key[0]} / {key[1]}")
    ax.axhline(0.50, color="#6b7280", linestyle=":", alpha=0.5)
    ax.axhline(0.90, color="#6b7280", linestyle="--", alpha=0.5)
    ax.axhline(0.99, color="#6b7280", linestyle="-.", alpha=0.5)
    ax.set_xlabel("Bits budget")
    ax.set_ylabel("Fraction of queries resolved")
    ax.set_title("CDF")
    ax.set_xticks(bits)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_row(stats: Dict[str, object]) -> Dict[str, object]:
    return {
        "dataset": stats["dataset"],
        "rotation": stats["rotation"],
        "definition": stats["definition"],
        "mean": stats["mean"],
        "median": stats["median"],
        "p25": stats["p25"],
        "p75": stats["p75"],
        "p90": stats["p90"],
        "p99": stats["p99"],
        "compute_savings_pct": stats["compute_savings_pct"],
        "bimodal": stats["bimodal"],
        "early_peak": stats["early_peak"],
        "late_peak": stats["late_peak"],
        **{f"count_bit_{bits}": stats["distribution"][str(bits)] for bits in BITS},
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = parse_configs(args.configs)
    all_stats: List[Dict[str, object]] = []
    loaded: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}

    for dataset, rotation in configs:
        print(f"\n=== {dataset} / {rotation} ===")
        if dataset not in loaded:
            loaded[dataset] = load_dataset_vectors(dataset, args)
        corpus, queries, source = loaded[dataset]
        print(f"source={source}")
        print(f"corpus={len(corpus)}, queries={len(queries)}, dim={corpus.shape[1]}")

        rotated_corpus, rotated_queries = rotate_vectors(dataset, rotation, corpus, queries, args.seed)
        print(f"rotated_dim={rotated_corpus.shape[1]} | fitting codebook and quantizing...")
        _, _, corpus_prefixes, query_prefixes = build_codes(rotated_corpus, rotated_queries, args)

        print("Measuring stability-based exit...")
        exit_stability = measure_stability_exit(corpus_prefixes, query_prefixes, args.top_k, args.stability_window)
        stats = analyze_exit_bits(exit_stability, dataset, rotation, "stability")
        print_stats(stats)
        all_stats.append(stats)
        with (out_dir / safe_name(dataset, rotation, "stability")).open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)

        print("Measuring final-stable exit...")
        exit_final = measure_final_stable_exit(corpus_prefixes, query_prefixes, args.top_k)
        stats = analyze_exit_bits(exit_final, dataset, rotation, "final_stable")
        print_stats(stats)
        all_stats.append(stats)
        with (out_dir / safe_name(dataset, rotation, "final_stable")).open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)

        print("Measuring true-topk beam exit...")
        exit_true = measure_true_topk_exit(corpus, queries, corpus_prefixes, query_prefixes, args.top_k)
        stats = analyze_exit_bits(exit_true, dataset, rotation, "true_topk")
        print_stats(stats)
        all_stats.append(stats)
        with (out_dir / safe_name(dataset, rotation, "true_topk")).open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)

    write_csv(out_dir / "exp6_early_exit_summary.csv", [summary_row(stats) for stats in all_stats])
    plot_comparison(all_stats, out_dir / "exp6_early_exit_stability_comparison.png", "stability")
    plot_comparison(all_stats, out_dir / "exp6_early_exit_final_stable_comparison.png", "final_stable")
    plot_comparison(all_stats, out_dir / "exp6_early_exit_true_topk_comparison.png", "true_topk")

    print("\n" + "=" * 74)
    print("ADAPTIVE COMPUTE SAVINGS SUMMARY")
    print("=" * 74)
    print(f"{'Config':>18} {'definition':>14} {'mean bits':>10} {'savings':>10} {'bimodal':>9}")
    print("-" * 74)
    for stats in all_stats:
        config = f"{stats['dataset']}/{stats['rotation']}"
        print(
            f"{config:>18} {stats['definition']:>14} "
            f"{stats['mean']:>10.2f} {stats['compute_savings_pct']:>9.1f}% "
            f"{'yes' if stats['bimodal'] else 'no':>9}"
        )
    print(f"\nSaved summary -> {out_dir / 'exp6_early_exit_summary.csv'}")
    print(f"Saved figures -> {out_dir}")


if __name__ == "__main__":
    main()

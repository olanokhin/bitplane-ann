"""
Experiment 6B: Soft Overlap Early Exit + Oracle Gap Narrative
=============================================================

Follow-up to Experiment 6. Exact top-K set stability did not produce a
bimodal practical early-exit distribution, so this experiment tests softer
overlap-based stopping rules. The paper summarizes this as the Oracle Gap:
optimal oracle exit is much earlier than practical confidence-based exit.

    prev_overlap@tau:
        exit at bit b when TopK_b overlaps TopK_(b-1) by at least tau.

    final_overlap@tau:
        diagnostic-only exit at bit b when TopK_b overlaps final TopK_8 by at
        least tau. This is not deployable because it peeks at the final 8-bit
        prefix ranking, but it shows whether a softer stability notion exists.

Default:
    uv run --extra experiments python experiments/python_reference/experiment6b_soft_exit.py

Smoke:
    uv run --extra experiments python experiments/python_reference/experiment6b_soft_exit.py --corpus-size 1000 --queries 50 --configs e5:hadamard --out-dir experiments/results/python_reference/experiment6b_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HOME", "/private/tmp/hf-home")
os.environ.setdefault("TRANSFORMERS_CACHE", "/private/tmp/hf-transformers")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from experiment6_early_exit import (
    BITS,
    build_codes,
    load_dataset_vectors,
    parse_configs,
    rotate_vectors,
    topk_indices_from_distance,
)
from phase2b_e5_opq import prefix_l1_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Soft-overlap early-exit experiment for the Oracle Gap analysis.")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--out-dir", default="experiments/results/python_reference/experiment6_soft_exit")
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
    parser.add_argument("--thresholds", default="0.8,0.9,1.0", help="Comma-separated overlap thresholds.")
    return parser.parse_args()


def parse_thresholds(text: str) -> List[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def topk_trajectory(corpus_prefixes: Dict[int, np.ndarray], query_prefixes: Dict[int, np.ndarray], k: int) -> List[Dict[int, set]]:
    nq = len(query_prefixes[1])
    trajectories: List[Dict[int, set]] = []
    for qi in range(nq):
        per_bit = {}
        for bits in BITS:
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            per_bit[bits] = set(topk_indices_from_distance(approx, k).tolist())
        trajectories.append(per_bit)
        if qi % 100 == 0:
            print(f"  trajectory query {qi}/{nq}...")
    return trajectories


def overlap(a: set, b: set, k: int) -> float:
    return len(a & b) / k


def measure_prev_overlap_exit(trajectories: Sequence[Dict[int, set]], threshold: float, k: int) -> Tuple[np.ndarray, np.ndarray]:
    exit_bits = np.full(len(trajectories), 8, dtype=int)
    exit_overlaps = np.ones(len(trajectories), dtype=np.float32)
    for qi, per_bit in enumerate(trajectories):
        best_overlap = 0.0
        for bits in range(2, 9):
            ov = overlap(per_bit[bits], per_bit[bits - 1], k)
            best_overlap = max(best_overlap, ov)
            if ov >= threshold:
                exit_bits[qi] = bits
                exit_overlaps[qi] = ov
                break
        else:
            exit_overlaps[qi] = best_overlap
    return exit_bits, exit_overlaps


def measure_final_overlap_exit(trajectories: Sequence[Dict[int, set]], threshold: float, k: int) -> Tuple[np.ndarray, np.ndarray]:
    exit_bits = np.full(len(trajectories), 8, dtype=int)
    exit_overlaps = np.ones(len(trajectories), dtype=np.float32)
    for qi, per_bit in enumerate(trajectories):
        final_topk = per_bit[8]
        best_overlap = 0.0
        for bits in BITS:
            ov = overlap(per_bit[bits], final_topk, k)
            best_overlap = max(best_overlap, ov)
            if ov >= threshold:
                exit_bits[qi] = bits
                exit_overlaps[qi] = ov
                break
        else:
            exit_overlaps[qi] = best_overlap
    return exit_bits, exit_overlaps


def analyze_exit_bits(
    exit_bits: np.ndarray,
    exit_overlaps: np.ndarray,
    dataset: str,
    rotation: str,
    definition: str,
    threshold: float,
) -> Dict[str, object]:
    n = len(exit_bits)
    distribution = {str(bits): int(np.sum(exit_bits == bits)) for bits in BITS}
    cdf = {str(bits): float(np.mean(exit_bits <= bits)) for bits in BITS}
    dist = [distribution[str(bits)] for bits in BITS]
    peak1 = int(np.argmax(dist[:4]) + 1)
    peak2 = int(np.argmax(dist[4:]) + 5)
    bimodal = dist[peak1 - 1] > n * 0.1 and dist[peak2 - 1] > n * 0.1 and abs(peak1 - peak2) >= 3
    return {
        "dataset": dataset,
        "rotation": rotation,
        "definition": definition,
        "threshold": threshold,
        "n_queries": n,
        "mean": float(np.mean(exit_bits)),
        "median": float(np.median(exit_bits)),
        "p25": float(np.percentile(exit_bits, 25)),
        "p75": float(np.percentile(exit_bits, 75)),
        "p90": float(np.percentile(exit_bits, 90)),
        "p99": float(np.percentile(exit_bits, 99)),
        "compute_savings_pct": float((1.0 - np.mean(exit_bits) / 8.0) * 100),
        "avg_overlap_at_exit": float(np.mean(exit_overlaps)),
        "min_overlap_at_exit": float(np.min(exit_overlaps)),
        "distribution": distribution,
        "cdf": cdf,
        "bimodal": bool(bimodal),
        "early_peak": peak1,
        "late_peak": peak2,
    }


def print_stats(stats: Dict[str, object]) -> None:
    print(f"\n  {stats['dataset']} / {stats['rotation']} / {stats['definition']}@{stats['threshold']:.1f}:")
    print(
        f"    mean={stats['mean']:.2f} median={stats['median']:.1f} "
        f"p90={stats['p90']:.1f} p99={stats['p99']:.1f} "
        f"savings={stats['compute_savings_pct']:.1f}% "
        f"avg_overlap={stats['avg_overlap_at_exit']:.3f}"
    )
    print("    CDF: " + " ".join(f"bit{bits}={stats['cdf'][str(bits)]:.2f}" for bits in [2, 3, 4, 5, 6, 7, 8]))
    print(
        f"    Bimodal signal: {'YES' if stats['bimodal'] else 'no'} "
        f"(peaks at bit {stats['early_peak']} and {stats['late_peak']})"
    )


def safe_name(dataset: str, rotation: str, definition: str, threshold: float) -> str:
    tau = str(threshold).replace(".", "p")
    return f"exp6b_{dataset}_{rotation}_{definition}_tau{tau}.json"


def summary_row(stats: Dict[str, object]) -> Dict[str, object]:
    return {
        "dataset": stats["dataset"],
        "rotation": stats["rotation"],
        "definition": stats["definition"],
        "threshold": stats["threshold"],
        "mean": stats["mean"],
        "median": stats["median"],
        "p25": stats["p25"],
        "p75": stats["p75"],
        "p90": stats["p90"],
        "p99": stats["p99"],
        "compute_savings_pct": stats["compute_savings_pct"],
        "avg_overlap_at_exit": stats["avg_overlap_at_exit"],
        "min_overlap_at_exit": stats["min_overlap_at_exit"],
        "bimodal": stats["bimodal"],
        "early_peak": stats["early_peak"],
        "late_peak": stats["late_peak"],
        **{f"count_bit_{bits}": stats["distribution"][str(bits)] for bits in BITS},
    }


def plot_comparison(all_stats: List[Dict[str, object]], out_path: Path, definition: str, threshold: float) -> None:
    stats_for_plot = [s for s in all_stats if s["definition"] == definition and abs(s["threshold"] - threshold) < 1e-9]
    colors = {
        ("glove", "hadamard"): "#16a34a",
        ("bge", "hadamard"): "#2563eb",
        ("e5", "hadamard"): "#f97316",
        ("bge", "pca"): "#dc2626",
        ("e5", "pca"): "#9333ea",
    }
    bits = list(BITS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Experiment 6B - {definition}@{threshold:.1f} Soft Early Exit", fontsize=13, fontweight="bold")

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


def run_config(dataset: str, rotation: str, args: argparse.Namespace, thresholds: Sequence[float]) -> List[Dict[str, object]]:
    corpus, queries, source = load_dataset_vectors(dataset, args)
    print(f"source={source}")
    print(f"corpus={len(corpus)}, queries={len(queries)}, dim={corpus.shape[1]}")
    rotated_corpus, rotated_queries = rotate_vectors(dataset, rotation, corpus, queries, args.seed)
    print(f"rotated_dim={rotated_corpus.shape[1]} | fitting codebook and quantizing...")
    _, _, corpus_prefixes, query_prefixes = build_codes(rotated_corpus, rotated_queries, args)
    print("Computing Top-K prefix trajectories...")
    trajectories = topk_trajectory(corpus_prefixes, query_prefixes, args.top_k)

    stats_list = []
    for threshold in thresholds:
        exit_bits, exit_overlaps = measure_prev_overlap_exit(trajectories, threshold, args.top_k)
        stats = analyze_exit_bits(exit_bits, exit_overlaps, dataset, rotation, "prev_overlap", threshold)
        print_stats(stats)
        stats_list.append(stats)

        exit_bits, exit_overlaps = measure_final_overlap_exit(trajectories, threshold, args.top_k)
        stats = analyze_exit_bits(exit_bits, exit_overlaps, dataset, rotation, "final_overlap", threshold)
        print_stats(stats)
        stats_list.append(stats)
    return stats_list


def main() -> None:
    args = parse_args()
    thresholds = parse_thresholds(args.thresholds)
    configs = parse_configs(args.configs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_stats = []
    for dataset, rotation in configs:
        print(f"\n=== {dataset} / {rotation} ===")
        stats_list = run_config(dataset, rotation, args, thresholds)
        for stats in stats_list:
            all_stats.append(stats)
            with (out_dir / safe_name(stats["dataset"], stats["rotation"], stats["definition"], stats["threshold"])).open(
                "w", encoding="utf-8"
            ) as handle:
                json.dump(stats, handle, indent=2)

    write_csv(out_dir / "exp6b_soft_exit_summary.csv", [summary_row(stats) for stats in all_stats])
    for definition in ["prev_overlap", "final_overlap"]:
        for threshold in thresholds:
            if threshold < 1.0:
                tau = str(threshold).replace(".", "p")
                plot_comparison(all_stats, out_dir / f"exp6b_{definition}_tau{tau}_comparison.png", definition, threshold)

    print("\n" + "=" * 82)
    print("SOFT OVERLAP EARLY EXIT SUMMARY")
    print("=" * 82)
    print(f"{'Config':>18} {'definition':>14} {'tau':>5} {'mean bits':>10} {'savings':>10} {'overlap':>9} {'bimodal':>9}")
    print("-" * 82)
    for stats in all_stats:
        config = f"{stats['dataset']}/{stats['rotation']}"
        print(
            f"{config:>18} {stats['definition']:>14} {stats['threshold']:>5.1f} "
            f"{stats['mean']:>10.2f} {stats['compute_savings_pct']:>9.1f}% "
            f"{stats['avg_overlap_at_exit']:>9.3f} {'yes' if stats['bimodal'] else 'no':>9}"
        )
    print(f"\nSaved summary -> {out_dir / 'exp6b_soft_exit_summary.csv'}")
    print(f"Saved figures -> {out_dir}")


if __name__ == "__main__":
    main()

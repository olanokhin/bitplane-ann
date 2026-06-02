"""
Experiment 8: Marginal Bin Load and Resolution Capacity
=======================================================

SAQ/CAQ-style quantizers optimize reconstruction fidelity. This experiment
measures search-oriented capacity diagnostics instead: how uniformly each
rotation uses scalar prefix bins and how much candidate ambiguity remains as
more bits are read.

The script reports two complementary views:
  1. Marginal Bin Load R_b and Marginal Resolution Capacity eta_b across
     scalar prefix bins.
  2. Joint sketch occupancy across sampled dimensions, which is a tractable
     diagnostic for high-dimensional prefix-cell crowding.

Default:
    uv run --extra experiments python experiments/python_reference/experiment8_density.py

Smoke:
    uv run --extra experiments python experiments/python_reference/experiment8_density.py --configs e5 --corpus-size 1000 --queries 50 --prune-queries 25 --codebook-sample 50000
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
    random_rotation_matrix,
    topk_indices_from_distance,
)


ROTATIONS = ["none", "random", "pca", "hadamard"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Marginal Bin Load and Resolution Capacity experiment.")
    parser.add_argument("--configs", default="glove,bge,e5", help="Comma-separated datasets: glove,bge,e5")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--prune-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--sketch-dims", type=int, default=12)
    parser.add_argument("--local-dims", type=int, default=32)
    parser.add_argument("--local-radius", type=int, default=1)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--glove-cache", default="experiments/results/python_reference/experiment6_glove_vectors.npy")
    parser.add_argument("--bge-cache", default="experiments/results/python_reference/phase2a_bge_vectors.npy")
    parser.add_argument("--e5-cache", default="experiments/results/python_reference/phase2b_e5_vectors.npy")
    parser.add_argument("--out-dir", default="experiments/results/python_reference/experiment8_density")
    return parser.parse_args()


def parse_configs(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def gini(counts: np.ndarray) -> float:
    counts = np.sort(counts.astype(np.float64))
    total = counts.sum()
    if total <= 0:
        return 0.0
    n = len(counts)
    weighted = np.sum(np.arange(1, n + 1, dtype=np.float64) * counts)
    return float((2.0 * weighted) / (n * total) - (n + 1.0) / n)


def load_cached_vectors(path_text: str, total: int, label: str) -> Tuple[np.ndarray, str]:
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"{label} cache not found: {path}")
    vectors = np.load(path)
    if len(vectors) < total:
        raise ValueError(f"{label} cache has {len(vectors)} rows; need {total}.")
    print(f"Loaded {label} cache: {path} shape={vectors.shape}")
    return vectors[:total].astype(np.float32), f"local-cache:{path}"


def load_dataset_vectors(dataset: str, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, str]:
    total = args.corpus_size + args.queries
    if dataset == "glove":
        vectors, source = load_cached_vectors(args.glove_cache, total, "GloVe")
    elif dataset == "bge":
        vectors, source = load_cached_vectors(args.bge_cache, total, "BGE")
    elif dataset == "e5":
        vectors, source = load_cached_vectors(args.e5_cache, total, "E5")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : total].astype(np.float32))
    return corpus, queries, source


def prepare_rotations(corpus: np.ndarray, queries: np.ndarray, seed: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    dim = corpus.shape[1]
    encoded_dim = next_power_of_2(dim)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=encoded_dim).astype(np.float32)
    q_random = random_rotation_matrix(dim, seed=seed + 57)
    q_pca = pca_rotation_matrix(corpus)
    return {
        "none": (corpus.copy(), queries.copy()),
        "random": ((corpus @ q_random).astype(np.float32), (queries @ q_random).astype(np.float32)),
        "pca": ((corpus @ q_pca).astype(np.float32), (queries @ q_pca).astype(np.float32)),
        "hadamard": (hadamard_rotate(corpus, signs), hadamard_rotate(queries, signs)),
    }


def marginal_occupancy_metrics(codes: np.ndarray, prefix_bits: int) -> Dict[str, object]:
    prefixes = prefix_codes(codes, prefix_bits)
    corpus_size = int(codes.shape[0])
    n_levels = 2**prefix_bits
    r_uniform = corpus_size / n_levels
    per_dim = []
    for dim in range(prefixes.shape[1]):
        counts = np.bincount(prefixes[:, dim].astype(np.int32), minlength=n_levels)
        non_empty = counts[counts > 0]
        conditional_mean = float(non_empty.mean()) if len(non_empty) else 0.0
        per_dim.append(
            {
                "max_occupancy": int(counts.max()),
                "conditional_mean": conditional_mean,
                "empty_ratio": float((counts == 0).mean()),
                "overflow_ratio": float((counts > 2.0 * conditional_mean).mean()) if conditional_mean else 0.0,
                "gini": gini(counts),
            }
        )
    r_b = float(np.mean([m["conditional_mean"] for m in per_dim]))
    eta_b = float(r_uniform / r_b) if r_b > 0 else 0.0
    return {
        "prefix_bits": prefix_bits,
        "max_occupancy": float(np.mean([m["max_occupancy"] for m in per_dim])),
        "conditional_mean": r_b,
        "r_uniform": r_uniform,
        "r_b": r_b,
        "eta_b": eta_b,
        "empty_ratio": float(np.mean([m["empty_ratio"] for m in per_dim])),
        "overflow_ratio": float(np.mean([m["overflow_ratio"] for m in per_dim])),
        "gini": float(np.mean([m["gini"] for m in per_dim])),
    }


def sketch_dimensions(codes: np.ndarray, requested: int, seed: int) -> np.ndarray:
    dim = codes.shape[1]
    size = min(requested, dim)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(dim, size=size, replace=False)).astype(np.int32)


def packed_cell_keys(prefixes: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(prefixes.astype(np.uint8))
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).reshape(-1)


def joint_sketch_occupancy(codes: np.ndarray, dims: np.ndarray, prefix_bits: int) -> Dict[str, object]:
    prefixes = prefix_codes(codes[:, dims], prefix_bits).astype(np.uint8)
    _, counts = np.unique(packed_cell_keys(prefixes), return_counts=True)
    non_empty_cells = len(counts)
    total_cells_log2 = int(prefix_bits * len(dims))
    total_cells = 2**total_cells_log2 if total_cells_log2 <= 30 else None
    empty_ratio = None if total_cells is None else float(1.0 - non_empty_cells / total_cells)
    conditional_mean = float(counts.mean()) if non_empty_cells else 0.0
    overflow_ratio = float(np.mean(counts > 2.0 * conditional_mean)) if conditional_mean else 0.0
    return {
        "prefix_bits": prefix_bits,
        "sketch_dims": int(len(dims)),
        "non_empty_cells": int(non_empty_cells),
        "total_cells_log2": total_cells_log2,
        "empty_ratio": empty_ratio,
        "max_occupancy": int(counts.max()) if non_empty_cells else 0,
        "conditional_mean": conditional_mean,
        "overflow_ratio_nonempty": overflow_ratio,
        "gini_nonempty": gini(counts),
    }


def local_query_occupancy(codes_c: np.ndarray, codes_q: np.ndarray, dims: np.ndarray, radius: int) -> np.ndarray:
    local = np.zeros(len(codes_q), dtype=np.float32)
    c = codes_c[:, dims].astype(np.int16)
    q = codes_q[:, dims].astype(np.int16)
    for qi in range(len(codes_q)):
        local[qi] = float(np.mean(np.sum(np.abs(c - q[qi][np.newaxis, :]) <= radius, axis=0)))
    return local


def beam_pruning_recall_by_query(
    corpus: np.ndarray,
    queries: np.ndarray,
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    query_ids: np.ndarray,
    k: int,
) -> Dict[int, np.ndarray]:
    n = len(corpus)
    recalls = {bits: [] for bits in BITS}
    for ordinal, qi in enumerate(query_ids):
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        candidates = np.arange(n)
        for bits in BITS:
            beam_width = max(k, n // (2**bits))
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits][candidates])
            if len(candidates) > beam_width:
                local_top = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[local_top]
            recalls[bits].append(len(true_topk & set(candidates.tolist())) / k)
        if (ordinal + 1) % 50 == 0:
            print(f"    pruning query {ordinal + 1}/{len(query_ids)}")
    return {bits: np.asarray(values, dtype=np.float32) for bits, values in recalls.items()}


def binned_recall_curve(occupancies: np.ndarray, recalls: np.ndarray, n_bins: int) -> Dict[str, object]:
    if len(occupancies) == 0:
        return {"curve": [], "knee_occupancy": None, "knee_recall": None}
    lo, hi = float(occupancies.min()), float(occupancies.max())
    if lo == hi:
        return {
            "curve": [{"conditional_mean": lo, "recall_mean": float(recalls.mean()), "recall_std": float(recalls.std()), "n_queries": int(len(recalls))}],
            "knee_occupancy": None,
            "knee_recall": None,
        }
    bins = np.linspace(lo, hi, n_bins + 1)
    bin_idx = np.clip(np.digitize(occupancies, bins) - 1, 0, n_bins - 1)
    curve = []
    for idx in range(n_bins):
        mask = bin_idx == idx
        if int(mask.sum()) < 3:
            continue
        curve.append(
            {
                "conditional_mean": float(occupancies[mask].mean()),
                "recall_mean": float(recalls[mask].mean()),
                "recall_std": float(recalls[mask].std()),
                "n_queries": int(mask.sum()),
            }
        )
    knee_occupancy = None
    knee_recall = None
    if len(curve) >= 3:
        occ = np.asarray([row["conditional_mean"] for row in curve], dtype=np.float64)
        rec = np.asarray([row["recall_mean"] for row in curve], dtype=np.float64)
        slope = np.diff(rec) / np.maximum(np.diff(occ), 1e-12)
        knee_idx = int(np.argmin(slope))
        knee_occupancy = float(occ[knee_idx])
        knee_recall = float(rec[knee_idx])
    return {"curve": curve, "knee_occupancy": knee_occupancy, "knee_recall": knee_recall}


def run_rotation(
    corpus: np.ndarray,
    queries: np.ndarray,
    rotation_name: str,
    rotated_corpus: np.ndarray,
    rotated_queries: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, object]:
    print(f"\n--- {rotation_name} | encoded_dim={rotated_corpus.shape[1]} ---")
    rng = np.random.default_rng(args.seed)
    flat = rotated_corpus.reshape(-1)
    sample = rng.choice(flat, size=min(args.codebook_sample, len(flat)), replace=False)
    print("  fitting 8-bit Lloyd-Max codebook...")
    codebook = lloyd_max_1d(sample, bits=8)
    codes_c = quantize_codes(rotated_corpus, codebook)
    codes_q = quantize_codes(rotated_queries, codebook)

    dims = sketch_dimensions(codes_c, args.sketch_dims, seed=args.seed + 1000 + len(rotation_name))
    local_dims = sketch_dimensions(codes_c, args.local_dims, seed=args.seed + 2000 + len(rotation_name))
    corpus_prefixes = {bits: prefix_codes(codes_c, bits) for bits in BITS}
    query_prefixes = {bits: prefix_codes(codes_q, bits) for bits in BITS}

    marginal = {str(bits): marginal_occupancy_metrics(codes_c, bits) for bits in BITS}
    joint = {str(bits): joint_sketch_occupancy(codes_c, dims, bits) for bits in BITS}
    print(
        "  bit8 marginal capacity: "
        f"R_b={marginal['8']['r_b']:.2f}, "
        f"R_uniform={marginal['8']['r_uniform']:.2f}, "
        f"eta_b={marginal['8']['eta_b']:.3f}, "
        f"max={marginal['8']['max_occupancy']:.1f}, "
        f"gini={marginal['8']['gini']:.4f}"
    )
    print(
        "  bit1 joint sketch: "
        f"cond_mean={joint['1']['conditional_mean']:.2f}, "
        f"max={joint['1']['max_occupancy']}, "
        f"gini={joint['1']['gini_nonempty']:.4f}"
    )

    query_ids = rng.choice(len(queries), size=min(args.prune_queries, len(queries)), replace=False)
    print("  computing local occupancy and pruning recall...")
    local_occ = local_query_occupancy(codes_c, codes_q[query_ids], local_dims, args.local_radius)
    recalls_by_bit = beam_pruning_recall_by_query(corpus, queries, corpus_prefixes, query_prefixes, query_ids, args.top_k)
    final_recalls = recalls_by_bit[8]
    curve = binned_recall_curve(local_occ, final_recalls, args.bins)

    bit_depth_curve = []
    for bits in BITS:
        bit_depth_curve.append(
            {
                "bits": bits,
                "joint_conditional_mean": joint[str(bits)]["conditional_mean"],
                "joint_max_occupancy": joint[str(bits)]["max_occupancy"],
                "recall_mean": float(recalls_by_bit[bits].mean()),
                "recall_std": float(recalls_by_bit[bits].std()),
            }
        )

    return {
        "rotation": rotation_name,
        "encoded_dim": int(rotated_corpus.shape[1]),
        "codebook_min": float(codebook.min()),
        "codebook_max": float(codebook.max()),
        "sketch_dims": dims.tolist(),
        "local_dims": local_dims.tolist(),
        "marginal": marginal,
        "joint_sketch": joint,
        "bit_depth_curve": bit_depth_curve,
        "query_curve": curve,
        "raw_local_occupancies": local_occ.tolist(),
        "raw_final_recalls": final_recalls.tolist(),
    }


def save_summary_csv(path: Path, dataset: str, results: Dict[str, object]) -> None:
    rows = []
    for rotation, result in results.items():
        m8 = result["marginal"]["8"]
        j1 = result["joint_sketch"]["1"]
        j8 = result["joint_sketch"]["8"]
        rows.append(
            {
                "dataset": dataset,
                "rotation": rotation,
                "encoded_dim": result["encoded_dim"],
                "r_uniform_bit8": m8["r_uniform"],
                "r_b_bit8": m8["r_b"],
                "eta_b_bit8": m8["eta_b"],
                "marginal_bit8_max_occupancy": m8["max_occupancy"],
                "marginal_bit8_conditional_mean": m8["conditional_mean"],
                "marginal_bit8_empty_ratio": m8["empty_ratio"],
                "marginal_bit8_gini": m8["gini"],
                "joint_bit1_max_occupancy": j1["max_occupancy"],
                "joint_bit1_conditional_mean": j1["conditional_mean"],
                "joint_bit1_gini_nonempty": j1["gini_nonempty"],
                "joint_bit8_max_occupancy": j8["max_occupancy"],
                "joint_bit8_conditional_mean": j8["conditional_mean"],
                "final_recall_mean": float(np.mean(result["raw_final_recalls"])),
                "knee_occupancy": result["query_curve"]["knee_occupancy"],
                "knee_recall": result["query_curve"]["knee_recall"],
            }
        )
    write_csv(path, rows)


def plot_dataset(path: Path, dataset: str, results: Dict[str, object]) -> None:
    colors = {"none": "#6b7280", "random": "#f97316", "pca": "#dc2626", "hadamard": "#16a34a"}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Experiment 8 - Information Density ({dataset})", fontsize=14, fontweight="bold")

    ax = axes[0]
    metrics = ["max_occupancy", "conditional_mean", "gini"]
    labels = ["Max\noccupancy", "Conditional\nmean", "Gini"]
    x = np.arange(len(metrics))
    width = 0.18
    for idx, rotation in enumerate(ROTATIONS):
        if rotation not in results:
            continue
        m = results[rotation]["marginal"]["8"]
        values = [m["max_occupancy"], m["conditional_mean"], m["gini"] * 1000.0]
        ax.bar(x + idx * width, values, width, label=rotation, color=colors[rotation], alpha=0.85)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(labels)
    ax.set_title("Marginal 8-bit capacity\n(R_b aliases conditional mean)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for rotation in ROTATIONS:
        if rotation not in results:
            continue
        curve = results[rotation]["bit_depth_curve"]
        occ = [row["joint_conditional_mean"] for row in curve]
        rec = [row["recall_mean"] for row in curve]
        bits = [row["bits"] for row in curve]
        ax.plot(occ, rec, "o-", color=colors[rotation], label=rotation, linewidth=2)
        for o, r, b in zip(occ, rec, bits):
            ax.text(o, r, str(b), fontsize=7, color=colors[rotation])
    ax.set_xlabel("Joint sketch conditional load")
    ax.set_ylabel("Recall@10 after prefix pruning")
    ax.set_title("Resolution curve by bit depth")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2]
    for rotation in ["pca", "hadamard"]:
        if rotation not in results:
            continue
        raw = np.asarray(results[rotation]["raw_local_occupancies"], dtype=np.float32)
        ax.hist(raw, bins=30, density=True, alpha=0.55, color=colors[rotation], label=rotation)
    ax.set_xlabel("Per-query local marginal load")
    ax.set_ylabel("Density")
    ax.set_title("Local occupancy distribution")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_dataset(dataset: str, args: argparse.Namespace) -> Dict[str, object]:
    print("\n" + "=" * 78)
    print(f"Experiment 8 dataset={dataset}")
    print("=" * 78)
    corpus, queries, source = load_dataset_vectors(dataset, args)
    rotations = prepare_rotations(corpus, queries, args.seed)
    all_results = {}
    for rotation in ROTATIONS:
        rot_c, rot_q = rotations[rotation]
        all_results[rotation] = run_rotation(corpus, queries, rotation, rot_c, rot_q, args)

    payload = {
        "dataset": dataset,
        "source": source,
        "config": {
            "corpus_size": args.corpus_size,
            "queries": args.queries,
            "prune_queries": min(args.prune_queries, len(queries)),
            "top_k": args.top_k,
            "seed": args.seed,
            "codebook_sample": args.codebook_sample,
            "sketch_dims": args.sketch_dims,
            "local_dims": args.local_dims,
            "local_radius": args.local_radius,
        },
        "objective_note": (
            "Marginal Bin Load R_b and Marginal Resolution Capacity eta_b measure search capacity, "
            "not reconstruction MSE. Joint sketch occupancy is a tractable diagnostic for "
            "high-dimensional prefix-cell crowding; marginal metrics diagnose per-coordinate prefix-bin load."
        ),
        "results": all_results,
    }
    return payload


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for dataset in parse_configs(args.configs):
        payload = run_dataset(dataset, args)
        dataset_results = payload["results"]
        json_path = out_dir / f"exp8_{dataset}_density.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        save_summary_csv(out_dir / f"exp8_{dataset}_summary.csv", dataset, dataset_results)
        plot_dataset(out_dir / f"exp8_{dataset}_density.png", dataset, dataset_results)
        for rotation, result in dataset_results.items():
            m8 = result["marginal"]["8"]
            j1 = result["joint_sketch"]["1"]
            summary_rows.append(
                {
                    "dataset": dataset,
                    "rotation": rotation,
                    "r_uniform_bit8": m8["r_uniform"],
                    "r_b_bit8": m8["r_b"],
                    "eta_b_bit8": m8["eta_b"],
                    "marginal_bit8_conditional_mean": m8["conditional_mean"],
                    "marginal_bit8_max_occupancy": m8["max_occupancy"],
                    "marginal_bit8_gini": m8["gini"],
                    "joint_bit1_conditional_mean": j1["conditional_mean"],
                    "joint_bit1_max_occupancy": j1["max_occupancy"],
                    "joint_bit1_gini_nonempty": j1["gini_nonempty"],
                    "final_recall_mean": float(np.mean(result["raw_final_recalls"])),
                    "knee_occupancy": result["query_curve"]["knee_occupancy"],
                }
            )
        print(f"Saved dataset artifacts -> {out_dir}")

    summary_path = out_dir / "exp8_density_summary.csv"
    write_csv(summary_path, summary_rows)
    print("\n" + "=" * 78)
    print("EXPERIMENT 8 HEADLINE TABLE")
    print("=" * 78)
    print(f"{'Dataset':>8} {'Rotation':>10} {'R_b@8':>9} {'eta_b@8':>8} {'m8_max':>9} {'j1_cond':>9} {'j1_max':>8} {'recall8':>8}")
    print("-" * 78)
    for row in summary_rows:
        print(
            f"{row['dataset']:>8} {row['rotation']:>10} "
            f"{row['r_b_bit8']:>9.2f} "
            f"{row['eta_b_bit8']:>8.3f} "
            f"{row['marginal_bit8_max_occupancy']:>9.1f} "
            f"{row['joint_bit1_conditional_mean']:>9.2f} "
            f"{row['joint_bit1_max_occupancy']:>8} "
            f"{row['final_recall_mean']:>8.3f}"
        )
    print(f"Saved combined summary -> {summary_path}")


if __name__ == "__main__":
    main()

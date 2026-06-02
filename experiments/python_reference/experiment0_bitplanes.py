"""
Experiment 0-2: Progressive Bit-Plane Validation
=================================================

RQ1: Does prefix/MSB distance correlate with true cosine rank?
RQ2: How aggressive is deterministic beam pruning per bit-plane?
RQ3: Are global Hadamard + Lloyd-Max codes bit-balanced, the prerequisite
     for high Marginal Resolution Capacity eta_b?

Usage:
    uv run --extra experiments python experiments/python_reference/experiment0_bitplanes.py
    uv run --extra experiments python experiments/python_reference/experiment0_bitplanes.py --corpus-size 1000 --queries 50 --sample-queries 5 --prune-queries 10
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr


BITS = range(1, 9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Progressive bit-plane validation over Hadamard Lloyd-Max scalar codes.")
    parser.add_argument("--dataset", default="olanokhin/glove-6b-200d-vectors")
    parser.add_argument("--split", default="train")
    parser.add_argument("--column", default="vector")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--sample-queries", type=int, default=50)
    parser.add_argument("--prune-queries", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--out-dir", default="experiments/results/python_reference")
    return parser.parse_args()


def next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform over rows. Number of columns must be power of two."""
    out = x.astype(np.float32, copy=True)
    n = out.shape[1]
    h = 1
    while h < n:
        reshaped = out.reshape(-1, h * 2)
        left = reshaped[:, :h].copy()
        right = reshaped[:, h : h * 2].copy()
        reshaped[:, :h] = left + right
        reshaped[:, h : h * 2] = left - right
        h *= 2
    out /= np.sqrt(n)
    return out


def hadamard_rotate(vectors: np.ndarray, signs: np.ndarray) -> np.ndarray:
    pad_d = signs.shape[0]
    padded = np.zeros((vectors.shape[0], pad_d), dtype=np.float32)
    padded[:, : vectors.shape[1]] = vectors
    padded *= signs[np.newaxis, :]
    return fwht_rows(padded)


def lloyd_max_1d(samples: np.ndarray, bits: int = 8, n_iter: int = 40) -> np.ndarray:
    """Fit a one-dimensional Lloyd-Max scalar codebook on rotated-coordinate samples."""
    levels = 2**bits
    quantiles = (np.arange(levels) + 0.5) / levels
    centroids = np.quantile(samples, quantiles).astype(np.float64)

    for _ in range(n_iter):
        boundaries = (centroids[:-1] + centroids[1:]) / 2
        labels = np.searchsorted(boundaries, samples)
        counts = np.bincount(labels, minlength=levels)
        sums = np.bincount(labels, weights=samples, minlength=levels)
        updated = centroids.copy()
        non_empty = counts > 0
        updated[non_empty] = sums[non_empty] / counts[non_empty]
        if np.max(np.abs(updated - centroids)) < 1e-7:
            break
        centroids = updated

    return centroids.astype(np.float32)


def quantize_codes(x: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Map values to nearest sorted codebook centroid and return uint8 code indices."""
    boundaries = (codebook[:-1] + codebook[1:]) / 2
    return np.searchsorted(boundaries, x).astype(np.uint8)


def prefix_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Extract the top `bits` from 8-bit code indices as integer prefixes."""
    return (codes >> (8 - bits)).astype(np.int16)


def prefix_l1_distance(query_prefix: np.ndarray, corpus_prefix: np.ndarray) -> np.ndarray:
    return np.abs(corpus_prefix - query_prefix[np.newaxis, :]).sum(axis=1)


def load_vectors(dataset: str, split: str, column: str, total: int) -> np.ndarray:
    print(f"Loading {dataset}:{split} column={column} ...")
    ds = load_dataset(dataset, split=split)
    if column not in ds.column_names:
        raise ValueError(f"Column '{column}' not found. Available columns: {ds.column_names}")
    if len(ds) < total:
        raise ValueError(f"Need {total} rows, but dataset split has {len(ds)} rows.")
    vectors = np.asarray(ds.select(range(total))[column], dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D vectors, got shape {vectors.shape}.")
    return vectors


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def experiment_spearman(
    corpus: np.ndarray,
    queries: np.ndarray,
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    n_sample: int,
    seed: int,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    rng = np.random.default_rng(seed)
    query_ids = rng.choice(len(queries), size=min(n_sample, len(queries)), replace=False)
    correlations = {bits: [] for bits in BITS}

    print("\n=== Experiment 0: Spearman rank correlation per bit-plane ===")
    for qi in query_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        for bits in BITS:
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            rho, _ = spearmanr(true_dist, approx)
            if np.isfinite(rho):
                correlations[bits].append(float(rho))

    mean_corr = {bits: float(np.mean(values)) if values else float("nan") for bits, values in correlations.items()}
    std_corr = {bits: float(np.std(values)) if values else float("nan") for bits, values in correlations.items()}

    print(f"{'Bits':>5} {'Spearman rho':>14} {'std':>8} {'Signal?':>10}")
    print("-" * 44)
    for bits in BITS:
        rho = mean_corr[bits]
        flag = "strong" if rho > 0.7 else ("weak" if rho > 0.4 else "poor")
        print(f"{bits:>5} {rho:>14.4f} {std_corr[bits]:>8.4f} {flag:>10}")

    return mean_corr, std_corr


def experiment_bit_balance(codes: np.ndarray) -> Dict[int, float]:
    print("\n=== Experiment 1: Bit balance after Hadamard ===")
    print(f"{'Bit':>5} {'p(bit=1)':>10} {'Balanced?':>12}")
    print("-" * 32)
    probs = {}
    for bit_pos in range(8):
        mask = np.uint8(1 << (7 - bit_pos))
        p = float(((codes & mask) > 0).mean())
        probs[bit_pos + 1] = p
        flag = "yes" if 0.45 < p < 0.55 else "skewed"
        print(f"{bit_pos + 1:>5} {p:>10.4f} {flag:>12}")
    return probs


def experiment_beam_pruning(
    corpus: np.ndarray,
    queries: np.ndarray,
    corpus_prefixes: Dict[int, np.ndarray],
    query_prefixes: Dict[int, np.ndarray],
    prune_queries: int,
    k: int,
    seed: int,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    rng = np.random.default_rng(seed)
    query_ids = rng.choice(len(queries), size=min(prune_queries, len(queries)), replace=False)
    n = len(corpus)
    survivors = {bits: [] for bits in BITS}
    topk_retention = {bits: [] for bits in BITS}

    print("\n=== Experiment 2: Beam pruning curve ===")
    for qi in query_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        true_top_k = set(np.argpartition(true_dist, kth=k - 1)[:k].tolist())
        candidates = np.arange(n)

        for bits in BITS:
            beam_width = max(k, n // (2**bits))
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits][candidates])
            if len(candidates) > beam_width:
                local_top = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[local_top]
            survivors[bits].append(len(candidates))
            retained = len(true_top_k & set(candidates.tolist())) / k
            topk_retention[bits].append(retained)

    avg_survivors = {bits: float(np.mean(values)) for bits, values in survivors.items()}
    avg_retention = {bits: float(np.mean(values)) for bits, values in topk_retention.items()}

    print(f"{'Bits':>5} {'Avg survivors':>15} {'% of N':>10} {'TopK kept':>12}")
    print("-" * 52)
    for bits in BITS:
        avg = avg_survivors[bits]
        pct = avg / n * 100
        kept = avg_retention[bits] * 100
        print(f"{bits:>5} {avg:>15.0f} {pct:>9.2f}% {kept:>11.2f}%")

    return avg_survivors, avg_retention


def plot_results(
    out_path: Path,
    mean_corr: Dict[int, float],
    bit_balance: Dict[int, float],
    survivors: Dict[int, float],
    topk_retention: Dict[int, float],
    n: int,
    k: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Progressive Bit-Plane Validation - GloVe-200", fontsize=14, fontweight="bold")

    bits = list(BITS)

    ax = axes[0, 0]
    ax.plot(bits, [mean_corr[b] for b in bits], "o-", color="#2563eb")
    ax.axhline(0.7, color="#16a34a", linestyle="--", alpha=0.6, label="strong")
    ax.axhline(0.4, color="#f97316", linestyle="--", alpha=0.6, label="weak")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Mean Spearman rho")
    ax.set_title("RQ1: Prefix distance vs true cosine rank")
    ax.set_xticks(bits)
    ax.set_ylim(-0.05, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.bar(bits, [bit_balance[b] for b in bits], color="#22c55e", alpha=0.8)
    ax.axhline(0.5, color="#dc2626", linestyle="--", alpha=0.7, label="perfect balance")
    ax.axhspan(0.45, 0.55, color="#dcfce7", alpha=0.8, label="balanced band")
    ax.set_xlabel("Bit position (1=MSB)")
    ax.set_ylabel("p(bit=1)")
    ax.set_title("RQ3: Global bit balance")
    ax.set_xticks(bits)
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    ax.semilogy(bits, [survivors[b] for b in bits], "s-", color="#ea580c")
    ax.axhline(k, color="#16a34a", linestyle="--", alpha=0.6, label=f"K={k}")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Avg survivors (log)")
    ax.set_title("RQ2: Beam survivors")
    ax.set_xticks(bits)
    ax.set_ylim(max(1, k / 2), n * 1.1)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(bits, [topk_retention[b] * 100 for b in bits], "o-", color="#7c3aed")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("True top-K retained (%)")
    ax.set_title("Beam quality: true top-K retention")
    ax.set_xticks(bits)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = args.corpus_size + args.queries
    vectors = load_vectors(args.dataset, args.split, args.column, total)
    corpus = l2_normalize(vectors[: args.corpus_size, :200].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : total, :200].astype(np.float32))

    dim = corpus.shape[1]
    encoded_dim = next_power_of_2(dim)
    print(f"Corpus={len(corpus)}, Queries={len(queries)}, dim={dim}, encoded_dim={encoded_dim}")

    rng = np.random.default_rng(args.seed)
    signs = rng.choice([-1.0, 1.0], size=encoded_dim).astype(np.float32)

    print("Rotating corpus and queries...")
    rotated = hadamard_rotate(corpus, signs)
    rotated_q = hadamard_rotate(queries, signs)

    print("Fitting 8-bit Lloyd-Max codebook...")
    flat = rotated.reshape(-1)
    sample_size = min(args.codebook_sample, len(flat))
    sample = rng.choice(flat, size=sample_size, replace=False)
    codebook = lloyd_max_1d(sample, bits=8)

    print("Quantizing to 8-bit code indices...")
    codes = quantize_codes(rotated, codebook)
    query_codes = quantize_codes(rotated_q, codebook)

    print("Precomputing prefix codes...")
    corpus_prefixes = {bits: prefix_codes(codes, bits) for bits in BITS}
    query_prefixes = {bits: prefix_codes(query_codes, bits) for bits in BITS}

    mean_corr, std_corr = experiment_spearman(
        corpus,
        queries,
        corpus_prefixes,
        query_prefixes,
        args.sample_queries,
        seed=0,
    )
    bit_balance = experiment_bit_balance(codes)
    survivors, topk_retention = experiment_beam_pruning(
        corpus,
        queries,
        corpus_prefixes,
        query_prefixes,
        args.prune_queries,
        args.top_k,
        seed=1,
    )

    spearman_rows = [
        {"bits": bits, "spearman_mean": mean_corr[bits], "spearman_std": std_corr[bits]} for bits in BITS
    ]
    balance_rows = [
        {"bit_position": bits, "p_bit_1": bit_balance[bits], "balanced": 0.45 < bit_balance[bits] < 0.55}
        for bits in BITS
    ]
    pruning_rows = [
        {
            "bits": bits,
            "avg_survivors": survivors[bits],
            "pct_of_corpus": survivors[bits] / len(corpus) * 100,
            "true_topk_retention": topk_retention[bits],
        }
        for bits in BITS
    ]

    write_csv(out_dir / "experiment0_spearman.csv", spearman_rows)
    write_csv(out_dir / "experiment0_bit_balance.csv", balance_rows)
    write_csv(out_dir / "experiment0_pruning.csv", pruning_rows)

    plot_results(
        out_dir / "experiment0_results.png",
        mean_corr,
        bit_balance,
        survivors,
        topk_retention,
        len(corpus),
        args.top_k,
    )

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "column": args.column,
        "corpus_size": args.corpus_size,
        "queries": args.queries,
        "dim": dim,
        "encoded_dim": encoded_dim,
        "top_k": args.top_k,
        "sample_queries": min(args.sample_queries, len(queries)),
        "prune_queries": min(args.prune_queries, len(queries)),
        "spearman": {str(k): v for k, v in mean_corr.items()},
        "spearman_std": {str(k): v for k, v in std_corr.items()},
        "bit_balance": {str(k): v for k, v in bit_balance.items()},
        "avg_survivors": {str(k): v for k, v in survivors.items()},
        "true_topk_retention": {str(k): v for k, v in topk_retention.items()},
    }
    with (out_dir / "experiment0_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"\nSaved plot    -> {out_dir / 'experiment0_results.png'}")
    print(f"Saved summary -> {out_dir / 'experiment0_summary.json'}")
    print("\nKey numbers:")
    print(f"  bit-1 Spearman rho        : {mean_corr[1]:.4f}")
    print(f"  bit-1 balance p(bit=1)    : {bit_balance[1]:.4f}")
    print(f"  bit-1 survivors           : {survivors[1]:.0f}/{len(corpus)}")
    print(f"  bit-1 true topK retention : {topk_retention[1] * 100:.2f}%")
    print(f"  bit-8 Spearman rho        : {mean_corr[8]:.4f}")
    print(f"  bit-8 true topK retention : {topk_retention[8] * 100:.2f}%")


if __name__ == "__main__":
    main()

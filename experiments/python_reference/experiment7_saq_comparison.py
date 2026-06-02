"""
Experiment 7: Portable CAQ/SAQ-Style Direct-Prefix Baseline
===========================================================

SAQ/CAQ is the primary related work for progressive bit-prefix distance.
This script is not the official SAQ artifact used in the paper's R5 benchmark.
It is a portable PCA/uniform-scalar baseline for Python reference experiments.
The official SAQ C++ artifact results are archived separately under
experiments/results/official_saq and reported in the paper/Rust report.

Default:
    uv run --extra experiments python experiments/python_reference/experiment7_saq_comparison.py

Smoke:
    uv run --extra experiments python experiments/python_reference/experiment7_saq_comparison.py --corpus-size 1000 --queries 50 --sample-queries 5 --prune-queries 10 --configs e5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from phase2b_e5_opq import BITS, l2_normalize, pca_rotation_matrix, topk_indices_from_distance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hadamard Lloyd-Max vs portable CAQ/SAQ-style direct-prefix baseline.")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--sample-queries", type=int, default=100)
    parser.add_argument("--prune-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--configs", default="bge,e5", help="Comma-separated dataset names: bge,e5")
    parser.add_argument("--bge-cache", default="experiments/results/python_reference/phase2a_bge_vectors.npy")
    parser.add_argument("--e5-cache", default="experiments/results/python_reference/phase2b_e5_vectors.npy")
    parser.add_argument("--bge-hadamard-json", default="experiments/results/python_reference/phase2a_bge_results.json")
    parser.add_argument("--e5-hadamard-json", default="experiments/results/python_reference/phase2b_e5_opq_results.json")
    parser.add_argument("--out-dir", default="experiments/results/python_reference/experiment7_saq_comparison")
    parser.add_argument("--official-saq-root", default="", help="Optional path to official howarlii/SAQ checkout.")
    return parser.parse_args()


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_configs(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def load_cached_vectors(path_text: str, total: int, label: str) -> np.ndarray:
    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(f"{label} cache not found: {path}")
    vectors = np.load(path)
    if len(vectors) < total:
        raise ValueError(f"{label} cache has {len(vectors)} rows; need {total}.")
    print(f"Loaded {label} cache: {path} shape={vectors.shape}")
    return vectors[:total].astype(np.float32)


def load_dataset_vectors(dataset: str, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray, str]:
    total = args.corpus_size + args.queries
    if dataset == "bge":
        vectors = load_cached_vectors(args.bge_cache, total, "BGE")
        source = f"local-cache:{args.bge_cache}"
    elif dataset == "e5":
        vectors = load_cached_vectors(args.e5_cache, total, "E5")
        source = f"local-cache:{args.e5_cache}"
    else:
        raise ValueError(f"Unsupported dataset for Exp 7: {dataset}")
    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : total].astype(np.float32))
    return corpus, queries, source


def load_hadamard_result(dataset: str, args: argparse.Namespace) -> Dict[str, object]:
    path = Path(args.bge_hadamard_json if dataset == "bge" else args.e5_hadamard_json)
    if not path.exists():
        raise FileNotFoundError(f"Hadamard result JSON not found: {path}")
    data = json.loads(path.read_text())
    result = data["results"]["hadamard"]
    return result


def official_saq_status(root_text: str) -> Dict[str, object]:
    if not root_text:
        return {
            "status": "not_run_avx512_required",
            "reason": f"official SAQ requires AVX512; local platform is {platform.platform()} / {platform.machine()}",
        }
    root = Path(root_text)
    if not root.exists():
        return {"status": "not_run_missing_root", "root": str(root)}
    return {
        "status": "not_run_adapter_not_configured",
        "root": str(root),
        "reason": "official-code parser/runner is reserved for an AVX512 Linux environment",
    }


def pca_rotation_descending(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cov = np.cov(x.T)
    eigenvalues, vectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order].astype(np.float32)
    vectors = vectors[:, order].astype(np.float32)
    return (x @ vectors).astype(np.float32), vectors, eigenvalues


def variance_bit_allocation(eigenvalues: np.ndarray, total_bits: int) -> np.ndarray:
    d = len(eigenvalues)
    min_total = d
    max_total = d * 8
    if not min_total <= total_bits <= max_total:
        raise ValueError(f"total_bits={total_bits} must be in [{min_total}, {max_total}]")

    log_var = np.log(np.maximum(eigenvalues.astype(np.float64), 1e-12))
    weights = np.maximum(log_var - np.min(log_var), 0.0)
    if np.sum(weights) <= 0:
        raw = np.full(d, total_bits / d)
    else:
        raw = weights / np.sum(weights) * total_bits
    bits = np.clip(np.floor(raw).astype(int), 1, 8)

    while int(bits.sum()) < total_bits:
        room = bits < 8
        if not np.any(room):
            break
        score = raw - bits
        score[~room] = -np.inf
        bits[int(np.argmax(score))] += 1

    while int(bits.sum()) > total_bits:
        room = bits > 1
        if not np.any(room):
            break
        score = bits - raw
        score[~room] = -np.inf
        bits[int(np.argmax(score))] -= 1

    if int(bits.sum()) != total_bits:
        raise RuntimeError(f"Bit allocation failed: got {bits.sum()}, expected {total_bits}")
    return bits.astype(np.int16)


def caq_quantize(x: np.ndarray, bits_per_dim: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = x.shape
    codes = np.zeros((n, d), dtype=np.uint8)
    mins = x.min(axis=0).astype(np.float32)
    maxs = x.max(axis=0).astype(np.float32)
    scales = np.maximum(maxs - mins, 1e-12).astype(np.float32)

    for dim in range(d):
        bits = int(bits_per_dim[dim])
        max_code = (1 << bits) - 1
        values = np.round((x[:, dim] - mins[dim]) / scales[dim] * max_code)
        codes[:, dim] = np.clip(values, 0, max_code).astype(np.uint8)
    return codes, mins, scales


def caq_quantize_queries(x: np.ndarray, bits_per_dim: np.ndarray, mins: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n, d = x.shape
    codes = np.zeros((n, d), dtype=np.uint8)
    for dim in range(d):
        bits = int(bits_per_dim[dim])
        max_code = (1 << bits) - 1
        values = np.round((x[:, dim] - mins[dim]) / scales[dim] * max_code)
        codes[:, dim] = np.clip(values, 0, max_code).astype(np.uint8)
    return codes


def validate_codes(codes: np.ndarray, bits_per_dim: np.ndarray) -> None:
    for dim, bits in enumerate(bits_per_dim):
        max_code = (1 << int(bits)) - 1
        if int(codes[:, dim].max()) > max_code:
            raise ValueError(f"Code overflow in dim={dim}: max={codes[:, dim].max()}, allowed={max_code}")


def caq_progressive_distance(q_code: np.ndarray, corpus_codes: np.ndarray, bits_per_dim: np.ndarray, prefix_bits: int) -> np.ndarray:
    acc = np.zeros(len(corpus_codes), dtype=np.int32)
    for dim, bits in enumerate(bits_per_dim):
        bits_i = int(bits)
        use_bits = min(prefix_bits, bits_i)
        shift = bits_i - use_bits
        q_prefix = int(q_code[dim]) >> shift
        c_prefix = corpus_codes[:, dim].astype(np.int32) >> shift
        acc += np.abs(c_prefix - q_prefix)
    return acc


def run_caq_reimplementation(corpus: np.ndarray, queries: np.ndarray, dataset: str, args: argparse.Namespace) -> Dict[str, object]:
    n, dim = corpus.shape
    total_bits = dim * 8
    print(f"\n=== portable CAQ/SAQ-style baseline on {dataset}: dim={dim}, total_bits/vector={total_bits} ===")
    rotated_corpus, rotation, eigenvalues = pca_rotation_descending(corpus)
    rotated_queries = (queries @ rotation).astype(np.float32)
    bits_per_dim = variance_bit_allocation(eigenvalues, total_bits)
    print(
        f"Bit allocation: min={bits_per_dim.min()}, max={bits_per_dim.max()}, "
        f"mean={bits_per_dim.mean():.2f}, sum={bits_per_dim.sum()}"
    )
    codes_c, mins, scales = caq_quantize(rotated_corpus, bits_per_dim)
    codes_q = caq_quantize_queries(rotated_queries, bits_per_dim, mins, scales)
    validate_codes(codes_c, bits_per_dim)
    validate_codes(codes_q, bits_per_dim)

    rng = np.random.default_rng(0)
    sample_ids = rng.choice(len(queries), size=min(args.sample_queries, len(queries)), replace=False)
    spearman: Dict[int, Dict[str, float]] = {}
    print("Spearman correlation per bit depth...")
    for bits in BITS:
        rhos = []
        for qi in sample_ids:
            true_dist = 1.0 - corpus @ queries[qi]
            approx = caq_progressive_distance(codes_q[qi], codes_c, bits_per_dim, bits)
            rho, _ = spearmanr(true_dist, approx)
            if np.isfinite(rho):
                rhos.append(float(rho))
        spearman[bits] = {"mean": float(np.mean(rhos)), "std": float(np.std(rhos))}

    prune_ids = rng.choice(len(queries), size=min(args.prune_queries, len(queries)), replace=False)
    survivors = {bits: [] for bits in BITS}
    topk_retained = {bits: [] for bits in BITS}
    print("Beam pruning curve...")
    for qi in prune_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, args.top_k).tolist())
        candidates = np.arange(n)
        for bits in BITS:
            beam_width = max(args.top_k, len(candidates) // 2)
            approx = caq_progressive_distance(codes_q[qi], codes_c[candidates], bits_per_dim, bits)
            if len(candidates) > beam_width:
                top_idx = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[top_idx]
            survivors[bits].append(len(candidates))
            retained = len(true_topk & set(candidates.tolist())) / args.top_k
            topk_retained[bits].append(retained)

    pruning = {
        bits: {
            "avg_survivors": float(np.mean(survivors[bits])),
            "pct_of_N": float(np.mean(survivors[bits]) / n * 100),
            "topk_retained_pct": float(np.mean(topk_retained[bits]) * 100),
        }
        for bits in BITS
    }
    print(f"bit1 rho={spearman[1]['mean']:.4f} | bit8 recall={pruning[8]['topk_retained_pct']:.2f}%")

    return {
        "method": "portable_caq_saq_style_equal8",
        "note": (
            "Portable CAQ/SAQ-style PCA scalar baseline; not official SAQ artifact output. "
            "With the equal dim*8 storage budget, variance bit allocation saturates at 8 bits/dim, "
            "so this should be interpreted as a PCA/uniform-scalar competitor, not full SAQ DP."
        ),
        "N": n,
        "NQ": len(queries),
        "dim": dim,
        "total_bits_per_vector": total_bits,
        "bits_per_dim_min": int(bits_per_dim.min()),
        "bits_per_dim_max": int(bits_per_dim.max()),
        "bits_per_dim_mean": float(bits_per_dim.mean()),
        "bits_per_dim_sum": int(bits_per_dim.sum()),
        "spearman": {str(k): v for k, v in spearman.items()},
        "pruning": {str(k): v for k, v in pruning.items()},
    }


def hadamard_metric(result: Dict[str, object], bits: int, metric: str) -> float:
    if metric == "rho":
        return float(result["spearman"][str(bits)]["mean"])
    if metric == "topk":
        return float(result["pruning"][str(bits)]["topk_retained_pct"])
    if metric == "survivors":
        return float(result["pruning"][str(bits)]["avg_survivors"])
    raise ValueError(metric)


def compare_results(dataset: str, hadamard: Dict[str, object], caq: Dict[str, object]) -> Dict[str, object]:
    rows = []
    for bits in BITS:
        h_rho = hadamard_metric(hadamard, bits, "rho")
        c_rho = float(caq["spearman"][str(bits)]["mean"])
        delta = h_rho - c_rho
        rows.append(
            {
                "bits": bits,
                "hadamard_rho": h_rho,
                "caq_rho": c_rho,
                "delta_rho": delta,
                "hadamard_topk_retained_pct": hadamard_metric(hadamard, bits, "topk"),
                "caq_topk_retained_pct": float(caq["pruning"][str(bits)]["topk_retained_pct"]),
                "hadamard_avg_survivors": hadamard_metric(hadamard, bits, "survivors"),
                "caq_avg_survivors": float(caq["pruning"][str(bits)]["avg_survivors"]),
                "verdict": "hadamard" if delta > 0.02 else ("comparable" if abs(delta) <= 0.02 else "caq"),
            }
        )
    bit1_delta = rows[0]["delta_rho"]
    if bit1_delta > 0.05:
        claim = "strong_hadamard_rotation_contribution"
    elif abs(bit1_delta) <= 0.05:
        claim = "comparable_shift_to_isotropy_adr"
    else:
        claim = "caq_stronger_reframe_needed"
    return {
        "dataset": dataset,
        "method_a": "hadamard_lloyd_max",
        "method_b": "portable_caq_saq_style_equal8",
        "bit1_delta_rho": bit1_delta,
        "claim_interpretation": claim,
        "rows": rows,
    }


def print_comparison_table(comparison: Dict[str, object]) -> None:
    print("\n" + "=" * 78)
    print(f"COMPARISON: Hadamard Lloyd-Max vs portable CAQ/SAQ-style baseline - {comparison['dataset']}")
    print("=" * 78)
    print(f"{'Bits':>5} {'Had rho':>9} {'CAQ rho':>9} {'Delta':>9} {'Had TopK':>10} {'CAQ TopK':>10} {'Flag':>11}")
    print("-" * 78)
    for row in comparison["rows"]:
        flag = "Hadamard" if row["verdict"] == "hadamard" else ("CAQ" if row["verdict"] == "caq" else "approx")
        print(
            f"{row['bits']:>5} {row['hadamard_rho']:>9.4f} {row['caq_rho']:>9.4f} "
            f"{row['delta_rho']:>+9.4f} {row['hadamard_topk_retained_pct']:>9.2f}% "
            f"{row['caq_topk_retained_pct']:>9.2f}% {flag:>11}"
        )
    print(f"\nBit-1 delta: {comparison['bit1_delta_rho']:+.4f}")
    print(f"Claim: {comparison['claim_interpretation']}")


def write_summary_csv(path: Path, comparisons: List[Dict[str, object]]) -> None:
    rows = []
    for comparison in comparisons:
        for row in comparison["rows"]:
            rows.append(
                {
                    "dataset": comparison["dataset"],
                    "bits": row["bits"],
                    "hadamard_rho": row["hadamard_rho"],
                    "caq_rho": row["caq_rho"],
                    "delta_rho": row["delta_rho"],
                    "hadamard_topk_retained_pct": row["hadamard_topk_retained_pct"],
                    "caq_topk_retained_pct": row["caq_topk_retained_pct"],
                    "hadamard_avg_survivors": row["hadamard_avg_survivors"],
                    "caq_avg_survivors": row["caq_avg_survivors"],
                    "verdict": row["verdict"],
                    "bit1_delta_rho": comparison["bit1_delta_rho"],
                    "claim_interpretation": comparison["claim_interpretation"],
                }
            )
    write_csv(path, rows)


def plot_comparisons(path: Path, comparisons: List[Dict[str, object]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bits = list(BITS)
    colors = {"bge": "#2563eb", "e5": "#f97316"}

    ax = axes[0]
    for comparison in comparisons:
        dataset = comparison["dataset"]
        rows = comparison["rows"]
        ax.plot(bits, [r["hadamard_rho"] for r in rows], "o-", color=colors.get(dataset, "#16a34a"), linewidth=2, label=f"{dataset} Hadamard")
        ax.plot(bits, [r["caq_rho"] for r in rows], "s--", color=colors.get(dataset, "#16a34a"), linewidth=2, alpha=0.75, label=f"{dataset} CAQ")
    ax.set_title("Spearman rho by prefix bits")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Spearman rho")
    ax.set_xticks(bits)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    for comparison in comparisons:
        dataset = comparison["dataset"]
        rows = comparison["rows"]
        ax.plot(bits, [r["hadamard_topk_retained_pct"] for r in rows], "o-", color=colors.get(dataset, "#16a34a"), linewidth=2, label=f"{dataset} Hadamard")
        ax.plot(bits, [r["caq_topk_retained_pct"] for r in rows], "s--", color=colors.get(dataset, "#16a34a"), linewidth=2, alpha=0.75, label=f"{dataset} CAQ")
    ax.set_title("True Top-K retained")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Top-K retained (%)")
    ax.set_xticks(bits)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Experiment 7 - Hadamard Lloyd-Max vs portable CAQ/SAQ-style baseline", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    official_status = official_saq_status(args.official_saq_root)
    comparisons = []

    for dataset in parse_configs(args.configs):
        print(f"\n=== Experiment 7 dataset={dataset} ===")
        corpus, queries, source = load_dataset_vectors(dataset, args)
        hadamard = load_hadamard_result(dataset, args)
        caq = run_caq_reimplementation(corpus, queries, dataset, args)
        comparison = compare_results(dataset, hadamard, caq)
        print_comparison_table(comparison)
        comparisons.append(comparison)

        payload = {
            "dataset": dataset,
            "source": source,
            "config": {
                "corpus_size": args.corpus_size,
                "queries": args.queries,
                "sample_queries": min(args.sample_queries, len(queries)),
                "prune_queries": min(args.prune_queries, len(queries)),
                "top_k": args.top_k,
                "seed": args.seed,
            },
            "official_saq": official_status,
            "hadamard_tq": hadamard,
            "caq_reimpl": caq,
            "comparison": comparison,
        }
        with (out_dir / f"exp7_saq_comparison_{dataset}.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    write_summary_csv(out_dir / "exp7_saq_comparison_summary.csv", comparisons)
    plot_comparisons(out_dir / "exp7_saq_comparison.png", comparisons)

    avg_bit1 = float(np.mean([c["bit1_delta_rho"] for c in comparisons])) if comparisons else float("nan")
    print("\n" + "=" * 78)
    print("EXPERIMENT 7 HEADLINE")
    print("=" * 78)
    for comparison in comparisons:
        print(f"{comparison['dataset']}: bit1 Hadamard - CAQ = {comparison['bit1_delta_rho']:+.4f} ({comparison['claim_interpretation']})")
    print(f"Average bit1 delta: {avg_bit1:+.4f}")
    print(f"Official SAQ status: {official_status['status']}")
    print(f"Saved summary -> {out_dir / 'exp7_saq_comparison_summary.csv'}")
    print(f"Saved figure  -> {out_dir / 'exp7_saq_comparison.png'}")


if __name__ == "__main__":
    main()

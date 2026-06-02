"""
Experiment 5: Voronoi-Local Hadamard Lloyd-Max
==============================================

Compares the global Hadamard bit-plane funnel with a Voronoi-local variant.
The paper reports this as the Isotropy Paradox: after Hadamard rotation,
local k-means cells do not improve the early-bit rank signal.

1. Cluster corpus vectors with k-means.
2. Encode residuals x - centroid inside each Voronoi cell.
3. Use a per-cell Hadamard sign pattern and per-cell 8-bit Lloyd-Max codebook.
4. At query time, probe the nearest centroids and run progressive bit-plane
   pruning inside those local cells.

Default:
    uv run --extra experiments python experiments/python_reference/experiment5_voronoi_tq.py

Smoke, using a separate cache to avoid slicing a full E5 cache incorrectly:
    uv run --extra experiments python experiments/python_reference/experiment5_voronoi_tq.py --corpus-size 1000 --queries 50 --coarse-k 20 --local-cache experiments/results/python_reference/experiment5_smoke_e5_vectors.npy
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("HF_HOME", "/private/tmp/hf-home")
os.environ.setdefault("TRANSFORMERS_CACHE", "/private/tmp/hf-transformers")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from phase2b_e5_opq import (
    BITS,
    hadamard_rotate,
    l2_normalize,
    lloyd_max_1d,
    load_e5_vectors,
    next_power_of_2,
    prefix_codes,
    prefix_l1_distance,
    quantize_codes,
    run_rotation_experiment,
    topk_indices_from_distance,
)


@dataclass
class VoronoiCell:
    cell_id: int
    ids: np.ndarray
    centroid: np.ndarray
    signs: np.ndarray
    codebook: np.ndarray
    prefixes: Dict[int, np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Voronoi-local Hadamard Lloyd-Max experiment for the Isotropy Paradox.")
    parser.add_argument("--model", default="intfloat/e5-small-v2")
    parser.add_argument("--text-dataset", default="wikimedia/wikipedia")
    parser.add_argument("--text-config", default="20231101.en")
    parser.add_argument("--text-split", default="train")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--sample-queries", type=int, default=100)
    parser.add_argument("--prune-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-sentence-len", type=int, default=220)
    parser.add_argument("--min-sentence-len", type=int, default=30)
    parser.add_argument("--out-dir", default="experiments/results/python_reference")
    parser.add_argument("--local-cache", default="experiments/results/python_reference/phase2b_e5_vectors.npy")
    parser.add_argument("--no-live-encode", action="store_true")
    parser.add_argument("--coarse-k", type=int, default=100)
    parser.add_argument("--probe-cells", type=int, default=4)
    parser.add_argument("--kmeans-iter", type=int, default=30)
    parser.add_argument("--kmeans-nredo", type=int, default=1)
    parser.add_argument("--local-codebook-sample", type=int, default=120_000)
    parser.add_argument("--local-beam-shift", type=int, default=2)
    parser.add_argument("--local-min-per-cell", type=int, default=10)
    parser.add_argument("--target-recall", type=float, default=1.0)
    return parser.parse_args()


def require_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "Faiss is required for k-means. Install dependencies with "
            "`uv sync --extra experiments --extra faiss` or install `faiss-cpu` directly."
        ) from exc
    return faiss


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_voronoi_cells(corpus: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, List[VoronoiCell]]:
    faiss = require_faiss()
    n, dim = corpus.shape
    if not 1 <= args.coarse_k <= n:
        raise ValueError(f"--coarse-k must be in [1, {n}], got {args.coarse_k}.")

    print(f"\n=== Training Voronoi cells: k={args.coarse_k}, dim={dim} ===")
    train = np.ascontiguousarray(corpus.astype(np.float32))
    kmeans = faiss.Kmeans(
        dim,
        args.coarse_k,
        niter=args.kmeans_iter,
        nredo=args.kmeans_nredo,
        seed=args.seed,
        verbose=False,
    )
    kmeans.train(train)
    centroids = np.asarray(kmeans.centroids, dtype=np.float32)

    centroid_index = faiss.IndexFlatL2(dim)
    centroid_index.add(np.ascontiguousarray(centroids))
    _, labels = centroid_index.search(train, 1)
    labels = labels[:, 0]

    encoded_dim = next_power_of_2(dim)
    cells: List[VoronoiCell] = []
    sizes = []
    for cell_id in range(args.coarse_k):
        ids = np.flatnonzero(labels == cell_id).astype(np.int64)
        sizes.append(len(ids))
        if len(ids) == 0:
            continue
        rng = np.random.default_rng(args.seed + cell_id * 9973)
        signs = rng.choice([-1.0, 1.0], size=encoded_dim).astype(np.float32)
        residuals = (corpus[ids] - centroids[cell_id]).astype(np.float32)
        rotated = hadamard_rotate(residuals, signs)
        flat = rotated.reshape(-1)
        sample_size = min(args.local_codebook_sample, len(flat))
        sample = rng.choice(flat, size=sample_size, replace=False)
        codebook = lloyd_max_1d(sample, bits=8)
        codes = quantize_codes(rotated, codebook)
        prefixes = {bits: prefix_codes(codes, bits) for bits in BITS}
        cells.append(
            VoronoiCell(
                cell_id=cell_id,
                ids=ids,
                centroid=centroids[cell_id],
                signs=signs,
                codebook=codebook,
                prefixes=prefixes,
            )
        )

    non_empty = np.asarray([size for size in sizes if size > 0])
    print(
        f"Built {len(cells)}/{args.coarse_k} non-empty cells | "
        f"size min/median/max={non_empty.min()}/{np.median(non_empty):.1f}/{non_empty.max()}"
    )
    return centroids, cells


def make_centroid_index(centroids: np.ndarray):
    faiss = require_faiss()
    index = faiss.IndexFlatL2(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids.astype(np.float32)))
    return index


def encode_query_prefix(query: np.ndarray, cell: VoronoiCell, bits: int) -> np.ndarray:
    residual = (query[np.newaxis, :] - cell.centroid[np.newaxis, :]).astype(np.float32)
    rotated = hadamard_rotate(residual, cell.signs)
    code = quantize_codes(rotated, cell.codebook)
    return prefix_codes(code, bits)[0]


def probe_non_empty_cells(
    query: np.ndarray,
    centroid_index,
    cells_by_id: Dict[int, VoronoiCell],
    probe_cells: int,
) -> List[VoronoiCell]:
    search_k = min(max(probe_cells * 3, probe_cells), centroid_index.ntotal)
    _, labels = centroid_index.search(np.ascontiguousarray(query[np.newaxis, :].astype(np.float32)), search_k)
    cells: List[VoronoiCell] = []
    for cell_id in labels[0]:
        cell = cells_by_id.get(int(cell_id))
        if cell is not None:
            cells.append(cell)
            if len(cells) >= probe_cells:
                break
    return cells


def local_beam_width(cell_size: int, bits: int, args: argparse.Namespace) -> int:
    divisor = 2 ** (bits + args.local_beam_shift)
    return max(args.local_min_per_cell, int(np.ceil(cell_size / divisor)))


def run_voronoi_experiment(
    corpus: np.ndarray,
    queries: np.ndarray,
    centroids: np.ndarray,
    cells: List[VoronoiCell],
    args: argparse.Namespace,
) -> Dict[str, object]:
    n = len(corpus)
    nq = len(queries)
    k = args.top_k
    cells_by_id = {cell.cell_id: cell for cell in cells}
    centroid_index = make_centroid_index(centroids)

    print(f"\n=== Voronoi-local Hadamard | k={args.coarse_k}, probes={args.probe_cells} ===")

    sample_rng = np.random.default_rng(0)
    sample_ids = sample_rng.choice(nq, size=min(args.sample_queries, nq), replace=False)
    spearman: Dict[int, Dict[str, float]] = {}
    print("Exp 0: Local residual Spearman correlation inside probed cells...")
    for bits in BITS:
        rhos = []
        for qi in sample_ids:
            query = queries[qi]
            probed = probe_non_empty_cells(query, centroid_index, cells_by_id, args.probe_cells)
            for cell in probed:
                q_residual = (query - cell.centroid).astype(np.float32)
                cell_residuals = (corpus[cell.ids] - cell.centroid[np.newaxis, :]).astype(np.float32)
                true_dist = np.sum((cell_residuals - q_residual[np.newaxis, :]) ** 2, axis=1)
                q_prefix = encode_query_prefix(query, cell, bits)
                approx = prefix_l1_distance(q_prefix, cell.prefixes[bits])
                if len(cell.ids) < 2:
                    continue
                rho, _ = spearmanr(true_dist, approx)
                if np.isfinite(rho):
                    rhos.append(float(rho))
        spearman[bits] = {"mean": float(np.mean(rhos)), "std": float(np.std(rhos))}

    print("Exp 1: Local bit balance...")
    total_values = sum(cell.prefixes[8].size for cell in cells)
    balance = {}
    for bit_pos in range(8):
        mask = np.uint8(1 << (7 - bit_pos))
        ones = sum(int(((cell.prefixes[8].astype(np.uint8) & mask) > 0).sum()) for cell in cells)
        balance[bit_pos + 1] = float(ones / total_values)

    prune_rng = np.random.default_rng(1)
    prune_ids = prune_rng.choice(nq, size=min(args.prune_queries, nq), replace=False)
    survivors = {bits: [] for bits in BITS}
    survivors_pct_n = {bits: [] for bits in BITS}
    survivors_pct_probe = {bits: [] for bits in BITS}
    topk_retained = {bits: [] for bits in BITS}
    conditional_topk_retained = {bits: [] for bits in BITS}
    coarse_retained = []
    prefix_stability_bits = []
    oracle_recall_bits = []
    final_exact_recall = []

    print("Exp 2: Coarse probe + local beam pruning...")
    for qi in prune_ids:
        query = queries[qi]
        true_dist = 1.0 - corpus @ query
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        probed = probe_non_empty_cells(query, centroid_index, cells_by_id, args.probe_cells)
        initial_ids = np.concatenate([cell.ids for cell in probed]) if probed else np.empty(0, dtype=np.int64)
        initial_size = max(1, len(initial_ids))
        coarse_recall = len(true_topk & set(initial_ids.tolist())) / k
        coarse_retained.append(coarse_recall)

        prefix_topk_sets = {}
        for bits in BITS:
            ids_parts = []
            approx_parts = []
            for cell in probed:
                q_prefix = encode_query_prefix(query, cell, bits)
                ids_parts.append(cell.ids)
                approx_parts.append(prefix_l1_distance(q_prefix, cell.prefixes[bits]))
            ids_full = np.concatenate(ids_parts) if ids_parts else np.empty(0, dtype=np.int64)
            approx_full = np.concatenate(approx_parts) if approx_parts else np.empty(0, dtype=np.float32)
            if len(ids_full) >= k:
                local_top = topk_indices_from_distance(approx_full, k)
                prefix_topk_sets[bits] = set(ids_full[local_top].tolist())
            else:
                prefix_topk_sets[bits] = set(ids_full.tolist())

        final_prefix_topk = prefix_topk_sets[8]
        stability_bit = 8
        for bits in BITS:
            if all(prefix_topk_sets[later] == final_prefix_topk for later in range(bits, 9)):
                stability_bit = bits
                break
        prefix_stability_bits.append(stability_bit)

        active_by_cell = {cell.cell_id: np.arange(len(cell.ids)) for cell in probed}
        oracle_bit = None
        current_ids = initial_ids
        for bits in BITS:
            ids_current_parts = []
            for cell in probed:
                active = active_by_cell[cell.cell_id]
                if len(active) == 0:
                    continue
                q_prefix = encode_query_prefix(query, cell, bits)
                approx = prefix_l1_distance(q_prefix, cell.prefixes[bits][active])
                beam = min(len(active), local_beam_width(len(cell.ids), bits, args))
                if len(active) > beam:
                    top_local = np.argpartition(approx, kth=beam - 1)[:beam]
                    active = active[top_local]
                    active_by_cell[cell.cell_id] = active
                ids_current_parts.append(cell.ids[active])

            current_ids = np.concatenate(ids_current_parts) if ids_current_parts else np.empty(0, dtype=np.int64)
            retained = len(true_topk & set(current_ids.tolist())) / k
            survivors[bits].append(len(current_ids))
            survivors_pct_n[bits].append(len(current_ids) / n * 100)
            survivors_pct_probe[bits].append(len(current_ids) / initial_size * 100)
            topk_retained[bits].append(retained)
            conditional_topk_retained[bits].append(retained / coarse_recall if coarse_recall > 0 else 0.0)
            if oracle_bit is None and retained >= args.target_recall:
                oracle_bit = bits

        final_exact_recall.append(len(true_topk & set(current_ids.tolist())) / k)
        oracle_recall_bits.append(oracle_bit if oracle_bit is not None else 9)

    pruning = {
        bits: {
            "avg_survivors": float(np.mean(survivors[bits])),
            "pct_of_N": float(np.mean(survivors_pct_n[bits])),
            "pct_of_probe": float(np.mean(survivors_pct_probe[bits])),
            "topk_retained_pct": float(np.mean(topk_retained[bits]) * 100),
            "conditional_topk_retained_pct": float(np.mean(conditional_topk_retained[bits]) * 100),
        }
        for bits in BITS
    }
    stability_arr = np.asarray(prefix_stability_bits)
    oracle_arr = np.asarray(oracle_recall_bits)
    early_exit = {
        "definition": "first bit where probed-cell prefix top-K is stable through 8-bit prefix ranking",
        "mean_bits": float(np.mean(stability_arr)),
        "median_bits": float(np.median(stability_arr)),
        "distribution": {str(bits): int(np.sum(stability_arr == bits)) for bits in range(1, 9)},
        "oracle_target_recall": {
            "definition": f"first local beam bit where global true top-K recall >= {args.target_recall}; 9 means never",
            "mean_bits": float(np.mean(oracle_arr)),
            "median_bits": float(np.median(oracle_arr)),
            "distribution": {str(bits): int(np.sum(oracle_arr == bits)) for bits in range(1, 10)},
        },
    }

    print(
        f"bit1 rho={spearman[1]['mean']:.4f} | bit1 balance={balance[1]:.4f} | "
        f"coarse recall={np.mean(coarse_retained) * 100:.2f}% | "
        f"bit8 recall={pruning[8]['topk_retained_pct']:.2f}% | "
        f"bit3 candidates={pruning[3]['pct_of_probe']:.2f}% of probe"
    )

    return {
        "kind": "voronoi_local_hadamard",
        "N": n,
        "NQ": nq,
        "dim": corpus.shape[1],
        "encoded_dim": next_power_of_2(corpus.shape[1]),
        "coarse_k": args.coarse_k,
        "probe_cells": args.probe_cells,
        "local_beam_shift": args.local_beam_shift,
        "local_min_per_cell": args.local_min_per_cell,
        "spearman": {str(k): v for k, v in spearman.items()},
        "balance": {str(k): v for k, v in balance.items()},
        "coarse_recall_pct": float(np.mean(coarse_retained) * 100),
        "pruning": {str(k): v for k, v in pruning.items()},
        "early_exit": early_exit,
        "final_beam_exact_recall_pct": float(np.mean(final_exact_recall) * 100),
    }


def write_summary_csv(global_result: Dict[str, object], local_result: Dict[str, object], out_path: Path) -> None:
    rows = []
    for name, result in [("global_hadamard", global_result), ("voronoi_local", local_result)]:
        rows.append(
            {
                "dataset": "E5-small",
                "method": name,
                "coarse_k": result.get("coarse_k", 1),
                "probe_cells": result.get("probe_cells", 1),
                "bit1_spearman": result["spearman"]["1"]["mean"],
                "bit4_spearman": result["spearman"]["4"]["mean"],
                "recall_at_bit8_pct": result["pruning"]["8"]["topk_retained_pct"],
                "candidates_bit3_pct_of_probe": result["pruning"]["3"].get("pct_of_probe", result["pruning"]["3"]["pct_of_N"]),
                "candidates_bit3_pct_of_N": result["pruning"]["3"]["pct_of_N"],
                "exit_median_bits": result["early_exit"]["median_bits"],
                "oracle_recall_exit_median_bits": result["early_exit"]
                .get("oracle_target_recall", result["early_exit"].get("oracle_full_true_topk_retention", {}))
                .get("median_bits", ""),
            }
        )
    write_csv(out_path, rows)


def plot_results(global_result: Dict[str, object], local_result: Dict[str, object], out_path: Path) -> None:
    bits = list(BITS)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Experiment 5 - Global vs Voronoi-local Hadamard Lloyd-Max", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(bits, [global_result["spearman"][str(b)]["mean"] for b in bits], "o-", label="global_hadamard", linewidth=2)
    ax.plot(bits, [local_result["spearman"][str(b)]["mean"] for b in bits], "o-", label="voronoi_local", linewidth=2)
    ax.set_title("Spearman rho")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("rho")
    ax.set_xticks(bits)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(bits, [global_result["pruning"][str(b)]["topk_retained_pct"] for b in bits], "s-", label="global_hadamard", linewidth=2)
    ax.plot(bits, [local_result["pruning"][str(b)]["topk_retained_pct"] for b in bits], "s-", label="voronoi_local", linewidth=2)
    ax.set_title("Global true top-K retained")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Recall / retained (%)")
    ax.set_xticks(bits)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(bits, [global_result["pruning"][str(b)]["pct_of_N"] for b in bits], "^-", label="global % of N", linewidth=2)
    ax.plot(bits, [local_result["pruning"][str(b)]["pct_of_probe"] for b in bits], "^-", label="local % of probe", linewidth=2)
    ax.plot(bits, [local_result["pruning"][str(b)]["pct_of_N"] for b in bits], "^-", label="local % of N", linewidth=2)
    ax.set_title("Candidate survival")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Candidates (%)")
    ax.set_xticks(bits)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    methods = ["global", "voronoi"]
    values = [global_result["early_exit"]["median_bits"], local_result["early_exit"]["median_bits"]]
    ax.bar(methods, values, color=["#16a34a", "#2563eb"])
    ax.set_title("Prefix stability exit median")
    ax.set_ylabel("Bits")
    ax.set_ylim(0, 8)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def print_summary(global_result: Dict[str, object], local_result: Dict[str, object], out_dir: Path) -> None:
    g_b1 = global_result["spearman"]["1"]["mean"]
    l_b1 = local_result["spearman"]["1"]["mean"]
    l_recall8 = local_result["pruning"]["8"]["topk_retained_pct"]
    l_cand3 = local_result["pruning"]["3"]["pct_of_probe"]
    l_exit = local_result["early_exit"]["median_bits"]
    validated = l_b1 - g_b1 > 0.10 and l_recall8 >= 99.0 and l_cand3 <= 30.0 and l_exit <= 4.0
    verdict = "validated" if validated else "needs tuning"

    print("\n" + "=" * 104)
    print("EXPERIMENT 5 SUMMARY - GLOBAL VS VORONOI-LOCAL HADAMARD LLOYD-MAX")
    print("=" * 104)
    print(
        f"{'Dataset':>10} {'Method':>18} {'Coarse k':>9} {'Bit1 rho':>10} {'Bit4 rho':>10} "
        f"{'Recall@8':>10} {'Cand@3 probe':>13} {'Cand@3 N':>10} {'Exit med':>9}"
    )
    print("-" * 104)
    rows = [
        ("E5-small", "Global Hadamard", 1, global_result),
        ("E5-small", "Voronoi-local", local_result["coarse_k"], local_result),
    ]
    for dataset, method, coarse_k, result in rows:
        cand_probe = result["pruning"]["3"].get("pct_of_probe", result["pruning"]["3"]["pct_of_N"])
        print(
            f"{dataset:>10} {method:>18} {coarse_k:>9} "
            f"{result['spearman']['1']['mean']:>10.4f} {result['spearman']['4']['mean']:>10.4f} "
            f"{result['pruning']['8']['topk_retained_pct']:>9.2f}% {cand_probe:>12.2f}% "
            f"{result['pruning']['3']['pct_of_N']:>9.2f}% {result['early_exit']['median_bits']:>9.1f}"
        )

    print("\nKey deltas:")
    print(f"  Voronoi-local vs Global bit1 rho : {l_b1 - g_b1:+.4f}")
    print(
        "  Voronoi-local candidates@bit3   : "
        f"{l_cand3:.2f}% of probed cells, {local_result['pruning']['3']['pct_of_N']:.2f}% of full corpus"
    )
    print(f"  Voronoi-local coarse recall      : {local_result['coarse_recall_pct']:.2f}%")
    print(f"  Verdict                          : {verdict}")
    print(f"\nSaved JSON -> {out_dir / 'experiment5_voronoi_tq_results.json'}")
    print(f"Saved plot -> {out_dir / 'experiment5_voronoi_tq_results.png'}")


def main() -> None:
    args = parse_args()
    require_faiss()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, source = load_e5_vectors(args)
    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : args.corpus_size + args.queries].astype(np.float32))
    print(f"E5 source={source}")
    print(f"Corpus={len(corpus)}, queries={len(queries)}, dim={corpus.shape[1]}")

    rng = np.random.default_rng(args.seed)
    signs = rng.choice([-1.0, 1.0], size=next_power_of_2(corpus.shape[1])).astype(np.float32)
    global_corpus = hadamard_rotate(corpus, signs)
    global_queries = hadamard_rotate(queries, signs)
    global_result = run_rotation_experiment(corpus, queries, "global_hadamard", global_corpus, global_queries, args)

    centroids, cells = train_voronoi_cells(corpus, args)
    local_result = run_voronoi_experiment(corpus, queries, centroids, cells, args)

    payload = {
        "source": source,
        "config": {
            "model": args.model,
            "corpus_size": args.corpus_size,
            "queries": args.queries,
            "sample_queries": min(args.sample_queries, len(queries)),
            "prune_queries": min(args.prune_queries, len(queries)),
            "top_k": args.top_k,
            "seed": args.seed,
            "coarse_k": args.coarse_k,
            "probe_cells": args.probe_cells,
            "local_beam_shift": args.local_beam_shift,
            "local_min_per_cell": args.local_min_per_cell,
            "target_recall": args.target_recall,
        },
        "results": {
            "global_hadamard": global_result,
            "voronoi_local": local_result,
        },
    }
    json_path = out_dir / "experiment5_voronoi_tq_results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    write_summary_csv(global_result, local_result, out_dir / "experiment5_voronoi_tq_summary.csv")
    plot_results(global_result, local_result, out_dir / "experiment5_voronoi_tq_results.png")
    print_summary(global_result, local_result, out_dir)


if __name__ == "__main__":
    main()

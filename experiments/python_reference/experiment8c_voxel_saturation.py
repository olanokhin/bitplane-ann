"""
Experiment 8C: Fixed-Sketch Joint Prefix-Cell Load
==================================================

Joint sketch diagnostic for progressive search. Experiment 8 defines the
paper-facing marginal metrics R_b and eta_b; this script keeps a fixed subset
of dimensions to inspect joint prefix-cell crowding that marginal metrics do
not fully capture.

Fixed N=25k, fixed codebook per dataset/rotation, and prefix_bits=1..8.
The "voxel" here is an exact joint prefix cell over a fixed set of sampled
dimensions. It is a diagnostic, not the representation stored by Bitplane-ANN.
The same sketch dimensions are used for Hadamard and PCA inside each dataset.

Default:
    uv run --extra experiments python experiments/python_reference/experiment8c_voxel_saturation.py

Smoke:
    uv run --extra experiments python experiments/python_reference/experiment8c_voxel_saturation.py --configs e5 --queries 50 --sketch-dims 12 --out-dir experiments/results/python_reference/experiment8c_smoke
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
    quantize_codes,
    topk_indices_from_distance,
)


ROTATIONS = ["hadamard", "pca"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-sketch joint prefix-cell load experiment.")
    parser.add_argument("--configs", default="bge,e5", help="Comma-separated datasets: bge,e5")
    parser.add_argument("--corpus-size", type=int, default=25_000)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sketch-seed", type=int, default=0)
    parser.add_argument("--sketch-dims", type=int, default=12)
    parser.add_argument("--codebook-sample", type=int, default=300_000)
    parser.add_argument("--bins", type=int, default=10)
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


def load_vectors(dataset: str, args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    path = Path(args.bge_cache if dataset == "bge" else args.e5_cache)
    if not path.exists():
        raise FileNotFoundError(f"{dataset} cache not found: {path}")
    vectors = np.load(path).astype(np.float32)
    total = args.corpus_size + args.queries
    if len(vectors) < total:
        raise ValueError(f"{dataset} cache has {len(vectors)} rows; need {total}.")
    print(f"Loaded {dataset.upper()} cache: {path} shape={vectors.shape}")
    return vectors[:total], f"local-cache:{path}"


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


def packed_keys(prefixes: np.ndarray) -> List[bytes]:
    contiguous = np.ascontiguousarray(prefixes.astype(np.uint8))
    return [row.tobytes() for row in contiguous]


def binned_curve(occupancy: np.ndarray, precision: np.ndarray, recall: np.ndarray, bins: int) -> List[Dict[str, object]]:
    nonzero = occupancy > 0
    if int(nonzero.sum()) == 0:
        return []
    occ = occupancy[nonzero].astype(np.float64)
    prec = precision[nonzero].astype(np.float64)
    rec = recall[nonzero].astype(np.float64)
    lo, hi = float(occ.min()), float(occ.max())
    if lo == hi:
        return [
            {
                "occupancy_mean": lo,
                "precision_mean": float(prec.mean()),
                "recall_mean": float(rec.mean()),
                "n_queries": int(len(occ)),
            }
        ]
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(occ, edges) - 1, 0, bins - 1)
    rows = []
    for bin_id in range(bins):
        mask = idx == bin_id
        if int(mask.sum()) < 2:
            continue
        rows.append(
            {
                "occupancy_mean": float(occ[mask].mean()),
                "precision_mean": float(prec[mask].mean()),
                "recall_mean": float(rec[mask].mean()),
                "n_queries": int(mask.sum()),
            }
        )
    return rows


def voxel_metrics_for_bits(
    corpus_codes: np.ndarray,
    query_codes: np.ndarray,
    true_topk: List[np.ndarray],
    sketch_dims: np.ndarray,
    bits: int,
    top_k: int,
    bins: int,
) -> Dict[str, object]:
    corpus_prefix = prefix_codes(corpus_codes[:, sketch_dims], bits).astype(np.uint8)
    query_prefix = prefix_codes(query_codes[:, sketch_dims], bits).astype(np.uint8)
    corpus_keys = packed_keys(corpus_prefix)
    query_keys = packed_keys(query_prefix)

    counts: Dict[bytes, int] = {}
    for key in corpus_keys:
        counts[key] = counts.get(key, 0) + 1

    occupancies = np.zeros(len(query_keys), dtype=np.int32)
    true_in_voxel = np.zeros(len(query_keys), dtype=np.int32)
    for qi, key in enumerate(query_keys):
        occupancies[qi] = counts.get(key, 0)
        if occupancies[qi] == 0:
            continue
        top_keys = [corpus_keys[int(idx)] for idx in true_topk[qi]]
        true_in_voxel[qi] = sum(1 for top_key in top_keys if top_key == key)

    recall = true_in_voxel.astype(np.float32) / float(top_k)
    precision = np.zeros(len(query_keys), dtype=np.float32)
    nonzero = occupancies > 0
    precision[nonzero] = true_in_voxel[nonzero].astype(np.float32) / occupancies[nonzero].astype(np.float32)

    zero_pct = float(np.mean(occupancies == 0) * 100)
    singleton_pct = float(np.mean(occupancies == 1) * 100)
    stable = zero_pct <= 50.0
    return {
        "bits": bits,
        "stable": stable,
        "unstable_reason": "" if stable else "zero_occupancy_pct_gt_50",
        "mean_occupancy": float(occupancies.mean()),
        "median_occupancy": float(np.median(occupancies)),
        "p90_occupancy": float(np.percentile(occupancies, 90)),
        "max_occupancy": int(occupancies.max()) if len(occupancies) else 0,
        "zero_occupancy_pct": zero_pct,
        "singleton_pct": singleton_pct,
        "neighbor_recall_in_voxel": float(recall.mean()),
        "voxel_precision_all_queries": float(precision.mean()),
        "voxel_precision_nonzero": float(precision[nonzero].mean()) if int(nonzero.sum()) else 0.0,
        "true_neighbors_in_voxel_mean": float(true_in_voxel.mean()),
        "binned_curve": binned_curve(occupancies, precision, recall, bins),
    }


def prepare_rotation_codes(
    corpus: np.ndarray,
    queries: np.ndarray,
    rotation: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    dim = corpus.shape[1]
    pad_dim = next_power_of_2(dim)
    rng = np.random.default_rng(args.seed)
    signs = rng.choice([-1.0, 1.0], size=pad_dim).astype(np.float32)

    if rotation == "hadamard":
        rotated_corpus = hadamard_rotate(corpus, signs)
        rotated_queries = hadamard_rotate(queries, signs)
    elif rotation == "pca":
        q_pca = pca_rotation_matrix(corpus)
        rotated_corpus = (corpus @ q_pca).astype(np.float32)
        rotated_queries = (queries @ q_pca).astype(np.float32)
    else:
        raise ValueError(rotation)

    codes_c, codes_q, codebook = fit_codebook_and_quantize(
        rotated_corpus,
        rotated_queries,
        args.codebook_sample,
        seed=args.seed + (0 if rotation == "hadamard" else 10_000),
    )
    meta = {
        "encoded_dim": int(rotated_corpus.shape[1]),
        "codebook_min": float(codebook.min()),
        "codebook_max": float(codebook.max()),
    }
    return codes_c, codes_q, meta


def true_topk_indices(corpus: np.ndarray, queries: np.ndarray, k: int) -> List[np.ndarray]:
    out = []
    for qi in range(len(queries)):
        true_dist = 1.0 - corpus @ queries[qi]
        out.append(topk_indices_from_distance(true_dist, k))
    return out


def run_dataset(dataset: str, args: argparse.Namespace) -> Dict[str, object]:
    vectors, source = load_vectors(dataset, args)
    corpus = l2_normalize(vectors[: args.corpus_size])
    queries = l2_normalize(vectors[args.corpus_size : args.corpus_size + args.queries])
    original_dim = corpus.shape[1]

    rng_sketch = np.random.default_rng(seed=args.sketch_seed)
    sketch_dims = np.sort(rng_sketch.choice(original_dim, size=min(args.sketch_dims, original_dim), replace=False)).astype(np.int32)
    print("\n" + "=" * 78)
    print(f"Experiment 8C dataset={dataset} | sketch_dims={len(sketch_dims)} | queries={len(queries)}")
    print("=" * 78)
    print(f"Fixed sketch dims shared by rotations: {sketch_dims.tolist()}")
    print("Computing true Top-K once...")
    true_topk = true_topk_indices(corpus, queries, args.top_k)

    results = {}
    for rotation in ROTATIONS:
        print(f"\n--- {rotation} ---")
        codes_c, codes_q, meta = prepare_rotation_codes(corpus, queries, rotation, args)
        per_bit = []
        for bits in BITS:
            metrics = voxel_metrics_for_bits(codes_c, codes_q, true_topk, sketch_dims, bits, args.top_k, args.bins)
            per_bit.append(metrics)
            flag = "stable" if metrics["stable"] else "SPARSE"
            print(
                f"  bits={bits}: occ_mean={metrics['mean_occupancy']:.2f} "
                f"zero={metrics['zero_occupancy_pct']:.1f}% "
                f"recall={metrics['neighbor_recall_in_voxel']:.4f} "
                f"precision={metrics['voxel_precision_nonzero']:.4f} {flag}"
            )
        results[rotation] = {**meta, "per_bit": per_bit}

    return {
        "dataset": dataset,
        "source": source,
        "config": {
            "corpus_size": args.corpus_size,
            "queries": args.queries,
            "top_k": args.top_k,
            "seed": args.seed,
            "sketch_seed": args.sketch_seed,
            "sketch_dims_requested": args.sketch_dims,
            "sketch_dims_used": int(len(sketch_dims)),
            "codebook_sample": args.codebook_sample,
            "bins": args.bins,
        },
        "method_note": (
            "Voxel means an exact joint prefix cell over fixed sketch dimensions; "
            "this is a diagnostic, not the representation stored by Bitplane-ANN. "
            "The same sketch dimension ids are reused for Hadamard and PCA. "
            "Points with zero_occupancy_pct > 50 are marked unstable because query prefix cells are too sparse. "
            "This is a joint-sketch diagnostic, not the paper's marginal eta_b/R_b definition."
        ),
        "sketch_dims": sketch_dims.tolist(),
        "results": results,
    }


def save_dataset_csv(path: Path, payload: Dict[str, object]) -> None:
    rows = []
    for rotation, result in payload["results"].items():
        for row in result["per_bit"]:
            rows.append(
                {
                    "dataset": payload["dataset"],
                    "rotation": rotation,
                    "encoded_dim": result["encoded_dim"],
                    "sketch_dims_used": payload["config"]["sketch_dims_used"],
                    "bits": row["bits"],
                    "stable": row["stable"],
                    "unstable_reason": row["unstable_reason"],
                    "mean_occupancy": row["mean_occupancy"],
                    "median_occupancy": row["median_occupancy"],
                    "p90_occupancy": row["p90_occupancy"],
                    "max_occupancy": row["max_occupancy"],
                    "zero_occupancy_pct": row["zero_occupancy_pct"],
                    "singleton_pct": row["singleton_pct"],
                    "neighbor_recall_in_voxel": row["neighbor_recall_in_voxel"],
                    "voxel_precision_all_queries": row["voxel_precision_all_queries"],
                    "voxel_precision_nonzero": row["voxel_precision_nonzero"],
                    "true_neighbors_in_voxel_mean": row["true_neighbors_in_voxel_mean"],
                }
            )
    write_csv(path, rows)


def plot_payloads(path: Path, payloads: Dict[str, Dict[str, object]]) -> None:
    colors = {"hadamard": "#16a34a", "pca": "#dc2626"}
    nrows = len(payloads)
    fig, axes = plt.subplots(nrows, 3, figsize=(16, 4.8 * nrows), squeeze=False)
    fig.suptitle("Experiment 8C - Fixed-Sketch Voxel Saturation", fontsize=14, fontweight="bold")

    for row_idx, (dataset, payload) in enumerate(payloads.items()):
        ax_occ, ax_recall, ax_prec = axes[row_idx]
        for rotation in ROTATIONS:
            per_bit = payload["results"][rotation]["per_bit"]
            bits = [row["bits"] for row in per_bit]
            occ = [row["mean_occupancy"] for row in per_bit]
            zero = [row["zero_occupancy_pct"] for row in per_bit]
            recall = [row["neighbor_recall_in_voxel"] for row in per_bit]
            precision = [row["voxel_precision_nonzero"] for row in per_bit]
            stable = [row["stable"] for row in per_bit]
            color = colors[rotation]

            ax_occ.plot(bits, occ, "o-", color=color, linewidth=2, label=f"{rotation} occupancy")
            ax_occ.plot(bits, zero, "x--", color=color, alpha=0.45, label=f"{rotation} zero%")

            marker_faces = [color if ok else "white" for ok in stable]
            for x, y, face in zip(occ, recall, marker_faces):
                ax_recall.scatter([x], [y], color=color, facecolors=face, s=55, zorder=3)
            ax_recall.plot(occ, recall, "-", color=color, linewidth=2, label=rotation)

            for x, y, face in zip(occ, precision, marker_faces):
                ax_prec.scatter([x], [y], color=color, facecolors=face, s=55, zorder=3)
            ax_prec.plot(occ, precision, "-", color=color, linewidth=2, label=rotation)

            for x, y, bit in zip(occ, recall, bits):
                ax_recall.annotate(str(bit), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)
            for x, y, bit in zip(occ, precision, bits):
                ax_prec.annotate(str(bit), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color=color)

        ax_occ.axhline(50, color="#64748b", linestyle=":", alpha=0.5)
        ax_occ.set_title(f"{dataset.upper()} joint-sketch load / zero-rate")
        ax_occ.set_xlabel("Prefix bits")
        ax_occ.set_ylabel("Mean joint load / zero occupancy %")
        ax_occ.set_xticks(list(BITS))
        ax_occ.grid(True, alpha=0.25)
        ax_occ.legend(fontsize=8)

        ax_recall.set_title("True-neighbor recall inside query prefix cell")
        ax_recall.set_xlabel("Mean query prefix-cell load")
        ax_recall.set_ylabel("Neighbor recall in prefix cell")
        ax_recall.set_ylim(-0.02, 1.02)
        ax_recall.grid(True, alpha=0.25)
        ax_recall.legend(fontsize=8)

        ax_prec.set_title("Prefix-cell precision among non-empty query cells")
        ax_prec.set_xlabel("Mean query prefix-cell load")
        ax_prec.set_ylabel("Prefix-cell precision")
        ax_prec.set_ylim(-0.02, 1.02)
        ax_prec.grid(True, alpha=0.25)
        ax_prec.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payloads = {}
    combined_rows = []

    for dataset in parse_configs(args.configs):
        if dataset not in {"bge", "e5"}:
            raise ValueError(f"Exp 8C supports bge,e5; got {dataset}")
        payload = run_dataset(dataset, args)
        payloads[dataset] = payload
        json_path = out_dir / f"exp8c_{dataset}_voxel_saturation.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        csv_path = out_dir / f"exp8c_{dataset}_voxel_saturation.csv"
        save_dataset_csv(csv_path, payload)
        for rotation, result in payload["results"].items():
            for row in result["per_bit"]:
                combined_rows.append(
                    {
                        "dataset": dataset,
                        "rotation": rotation,
                        "sketch_dims_used": payload["config"]["sketch_dims_used"],
                        "bits": row["bits"],
                        "stable": row["stable"],
                        "mean_occupancy": row["mean_occupancy"],
                        "zero_occupancy_pct": row["zero_occupancy_pct"],
                        "singleton_pct": row["singleton_pct"],
                        "neighbor_recall_in_voxel": row["neighbor_recall_in_voxel"],
                        "voxel_precision_nonzero": row["voxel_precision_nonzero"],
                    }
                )

    summary_path = out_dir / "exp8c_voxel_saturation_summary.csv"
    write_csv(summary_path, combined_rows)
    plot_payloads(out_dir / "exp8c_voxel_saturation.png", payloads)

    print("\n" + "=" * 78)
    print("EXPERIMENT 8C SUMMARY")
    print("=" * 78)
    print(f"{'Dataset':>8} {'Rotation':>9} {'Bit':>3} {'Occ':>8} {'Zero%':>8} {'Recall':>8} {'PrecNZ':>8} {'Stable':>7}")
    print("-" * 78)
    for row in combined_rows:
        print(
            f"{row['dataset']:>8} {row['rotation']:>9} {row['bits']:>3} "
            f"{row['mean_occupancy']:>8.2f} {row['zero_occupancy_pct']:>7.1f}% "
            f"{row['neighbor_recall_in_voxel']:>8.4f} {row['voxel_precision_nonzero']:>8.4f} "
            f"{str(row['stable']):>7}"
        )
    print(f"Saved summary -> {summary_path}")
    print(f"Saved figure  -> {out_dir / 'exp8c_voxel_saturation.png'}")


if __name__ == "__main__":
    main()

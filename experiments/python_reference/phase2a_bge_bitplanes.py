"""
Phase 2A: Anisotropic Embedding Stress Test
===========================================

Runs the progressive bit-plane validation on BGE-small-en-v1.5 embeddings and
compares rotations: none, random orthogonal, PCA, and Hadamard. These results
support the paper's claim that reconstruction-oriented PCA can lose early rank
separation while Hadamard preserves Resolution Capacity.

Default:
    uv run --extra experiments python experiments/python_reference/phase2a_bge_bitplanes.py

Smoke:
    uv run --extra experiments python experiments/python_reference/phase2a_bge_bitplanes.py --corpus-size 1000 --queries 50 --sample-queries 5 --prune-queries 10

Notes:
    - Tries to load a precomputed HF dataset first.
    - If unavailable, encodes Wikipedia sentences live with sentence-transformers.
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
from scipy.stats import spearmanr


BITS = range(1, 9)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BGE stress test for Hadamard-vs-PCA Resolution Capacity.")
    parser.add_argument("--precomputed-dataset", default="olanokhin/bge-small-en-vectors")
    parser.add_argument("--precomputed-column", default="embedding")
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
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
    parser.add_argument("--local-cache", default="experiments/results/python_reference/phase2a_bge_vectors.npy")
    parser.add_argument("--no-live-encode", action="store_true", help="Fail if precomputed BGE vectors are unavailable.")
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


def random_rotation_matrix(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(h)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return (q * signs).astype(np.float32)


def pca_rotation_matrix(x: np.ndarray) -> np.ndarray:
    cov = np.cov(x.T)
    _, vectors = np.linalg.eigh(cov)
    return vectors.astype(np.float32)


def lloyd_max_1d(samples: np.ndarray, bits: int = 8, n_iter: int = 40) -> np.ndarray:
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
    boundaries = (codebook[:-1] + codebook[1:]) / 2
    return np.searchsorted(boundaries, x).astype(np.uint8)


def prefix_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    return (codes >> (8 - bits)).astype(np.int16)


def prefix_l1_distance(query_prefix: np.ndarray, corpus_prefix: np.ndarray) -> np.ndarray:
    return np.abs(corpus_prefix - query_prefix[np.newaxis, :]).sum(axis=1)


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def collect_wikipedia_sentences(args: argparse.Namespace, total: int) -> List[str]:
    print(f"Loading text stream {args.text_dataset}/{args.text_config}:{args.text_split} ...")
    ds = load_dataset(args.text_dataset, args.text_config, split=args.text_split, streaming=True)
    sentences: List[str] = []
    for article in ds:
        text = article.get("text", "")
        for sentence in text.replace("\n", " ").split(". "):
            sentence = sentence.strip()
            if args.min_sentence_len <= len(sentence) <= args.max_sentence_len:
                sentences.append(sentence)
                if len(sentences) >= total:
                    return sentences
    return sentences


def load_bge_vectors(args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    total = args.corpus_size + args.queries
    cache_path = Path(args.local_cache)
    if cache_path.exists():
        vectors = np.load(cache_path)
        if len(vectors) >= total:
            print(f"Loaded local BGE cache: {cache_path} shape={vectors.shape}")
            return vectors[:total].astype(np.float32), f"local-cache:{cache_path}"
        print(f"Local BGE cache has {len(vectors)} rows; need {total}. Ignoring cache.")

    try:
        print(f"Trying precomputed BGE dataset {args.precomputed_dataset}:{args.split} ...")
        ds = load_dataset(args.precomputed_dataset, split=args.split)
        if args.precomputed_column not in ds.column_names:
            raise ValueError(f"Column {args.precomputed_column!r} not found. Available: {ds.column_names}")
        if len(ds) < total:
            raise ValueError(f"Need {total} vectors, precomputed dataset has {len(ds)}.")
        vectors = np.asarray(ds.select(range(total))[args.precomputed_column], dtype=np.float32)
        print(f"Loaded precomputed BGE vectors: {vectors.shape}")
        return vectors, args.precomputed_dataset
    except Exception as exc:
        if args.no_live_encode:
            raise
        print(f"Precomputed BGE unavailable ({exc}). Encoding live...")

    from sentence_transformers import SentenceTransformer

    sentences = collect_wikipedia_sentences(args, total)
    if len(sentences) < total:
        raise RuntimeError(f"Collected only {len(sentences)} sentences; need {total}.")

    print(f"Loading model {args.model} ...")
    model = SentenceTransformer(args.model)
    print(f"Encoding {total} sentences...")
    vectors = model.encode(
        sentences[:total],
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    print(f"Saved local BGE cache: {cache_path}")
    print(f"Encoded BGE vectors: {vectors.shape}")
    return vectors, f"{args.model} live-encoded from {args.text_dataset}/{args.text_config}"


def prepare_rotations(corpus: np.ndarray, queries: np.ndarray, seed: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    dim = corpus.shape[1]
    encoded_dim = next_power_of_2(dim)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=encoded_dim).astype(np.float32)

    print("Preparing rotations...")
    q_random = random_rotation_matrix(dim, seed=99)
    q_pca = pca_rotation_matrix(corpus)
    return {
        "none": (corpus.copy(), queries.copy()),
        "random": ((corpus @ q_random).astype(np.float32), (queries @ q_random).astype(np.float32)),
        "pca": ((corpus @ q_pca).astype(np.float32), (queries @ q_pca).astype(np.float32)),
        "hadamard": (hadamard_rotate(corpus, signs), hadamard_rotate(queries, signs)),
    }


def run_rotation_experiment(
    corpus: np.ndarray,
    queries: np.ndarray,
    rotation_name: str,
    rotated_corpus: np.ndarray,
    rotated_queries: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, object]:
    n = len(corpus)
    nq = len(queries)
    k = args.top_k
    rng = np.random.default_rng(args.seed)

    print(f"\n=== Rotation: {rotation_name} | encoded_dim={rotated_corpus.shape[1]} ===")
    flat = rotated_corpus.reshape(-1)
    sample_size = min(args.codebook_sample, len(flat))
    sample = rng.choice(flat, size=sample_size, replace=False)
    print("Fitting 8-bit Lloyd-Max codebook...")
    codebook = lloyd_max_1d(sample, bits=8)
    codes_c = quantize_codes(rotated_corpus, codebook)
    codes_q = quantize_codes(rotated_queries, codebook)
    corpus_prefixes = {bits: prefix_codes(codes_c, bits) for bits in BITS}
    query_prefixes = {bits: prefix_codes(codes_q, bits) for bits in BITS}

    sample_rng = np.random.default_rng(0)
    sample_ids = sample_rng.choice(nq, size=min(args.sample_queries, nq), replace=False)
    spearman: Dict[int, Dict[str, float]] = {}
    print("Exp 0: Spearman correlation...")
    for bits in BITS:
        rhos = []
        for qi in sample_ids:
            true_dist = 1.0 - corpus @ queries[qi]
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            rho, _ = spearmanr(true_dist, approx)
            if np.isfinite(rho):
                rhos.append(float(rho))
        spearman[bits] = {"mean": float(np.mean(rhos)), "std": float(np.std(rhos))}

    print("Exp 1: Bit balance...")
    balance = {}
    for bit_pos in range(8):
        mask = np.uint8(1 << (7 - bit_pos))
        balance[bit_pos + 1] = float(((codes_c & mask) > 0).mean())

    prune_rng = np.random.default_rng(1)
    prune_ids = prune_rng.choice(nq, size=min(args.prune_queries, nq), replace=False)
    survivors = {bits: [] for bits in BITS}
    topk_retained = {bits: [] for bits in BITS}
    prefix_stability_bits = []
    oracle_full_retention_bits = []
    final_exact_recall = []

    print("Exp 2: Beam pruning + retention...")
    for qi in prune_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(np.argpartition(true_dist, kth=k - 1)[:k].tolist())

        # Query-adaptive convergence signal: when does the prefix-only top-K stop
        # changing relative to the final 8-bit prefix ranking? This is measurable
        # without peeking at true float32 neighbors.
        prefix_topk_sets = {}
        for bits in BITS:
            approx_full = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            prefix_topk_sets[bits] = set(np.argpartition(approx_full, kth=k - 1)[:k].tolist())
        final_prefix_topk = prefix_topk_sets[8]
        stability_bit = 8
        for bits in BITS:
            if all(prefix_topk_sets[later] == final_prefix_topk for later in range(bits, 9)):
                stability_bit = bits
                break
        prefix_stability_bits.append(stability_bit)

        candidates = np.arange(n)
        oracle_exit_bit = None

        for bits in BITS:
            beam_width = max(k, n // (2**bits))
            approx = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits][candidates])
            if len(candidates) > beam_width:
                top_idx = np.argpartition(approx, kth=beam_width - 1)[:beam_width]
                candidates = candidates[top_idx]
            retained = len(true_topk & set(candidates.tolist())) / k
            survivors[bits].append(len(candidates))
            topk_retained[bits].append(retained)
            if oracle_exit_bit is None and retained >= 1.0:
                oracle_exit_bit = bits

        final_exact_recall.append(len(true_topk & set(candidates.tolist())) / k)
        oracle_full_retention_bits.append(oracle_exit_bit if oracle_exit_bit is not None else 9)

    pruning = {
        bits: {
            "avg_survivors": float(np.mean(survivors[bits])),
            "pct_of_N": float(np.mean(survivors[bits]) / n * 100),
            "topk_retained_pct": float(np.mean(topk_retained[bits]) * 100),
        }
        for bits in BITS
    }
    stability_arr = np.asarray(prefix_stability_bits)
    oracle_arr = np.asarray(oracle_full_retention_bits)
    early_exit = {
        "definition": "first bit where full-corpus prefix top-K is stable through 8-bit prefix ranking",
        "mean_bits": float(np.mean(stability_arr)),
        "median_bits": float(np.median(stability_arr)),
        "distribution": {str(bits): int(np.sum(stability_arr == bits)) for bits in range(1, 9)},
        "oracle_full_true_topk_retention": {
            "definition": "first beam bit where survivors contain all true top-K; 9 means never",
            "mean_bits": float(np.mean(oracle_arr)),
            "median_bits": float(np.median(oracle_arr)),
            "distribution": {str(bits): int(np.sum(oracle_arr == bits)) for bits in range(1, 10)},
        },
    }

    print(
        f"bit1 rho={spearman[1]['mean']:.4f} | bit1 balance={balance[1]:.4f} | "
        f"bit8 retained={pruning[8]['topk_retained_pct']:.2f}% | "
        f"exit median={early_exit['median_bits']:.1f}"
    )

    return {
        "rotation": rotation_name,
        "N": n,
        "NQ": nq,
        "dim": corpus.shape[1],
        "encoded_dim": rotated_corpus.shape[1],
        "spearman": {str(k): v for k, v in spearman.items()},
        "balance": {str(k): v for k, v in balance.items()},
        "pruning": {str(k): v for k, v in pruning.items()},
        "early_exit": early_exit,
        "final_beam_exact_recall_pct": float(np.mean(final_exact_recall) * 100),
    }


def plot_results(all_results: Dict[str, Dict[str, object]], out_path: Path) -> None:
    rotations = ["none", "random", "pca", "hadamard"]
    colors = {"none": "#6b7280", "random": "#f97316", "pca": "#2563eb", "hadamard": "#16a34a"}
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    fig.suptitle("Phase 2A - BGE-small-en-v1.5 Rotation Stress Test", fontsize=14, fontweight="bold")

    for col, name in enumerate(rotations):
        result = all_results[name]
        bits = list(BITS)
        rhos = [result["spearman"][str(b)]["mean"] for b in bits]
        stds = [result["spearman"][str(b)]["std"] for b in bits]
        retained = [result["pruning"][str(b)]["topk_retained_pct"] for b in bits]

        ax = axes[0, col]
        ax.plot(bits, rhos, "o-", color=colors[name], linewidth=2)
        ax.fill_between(bits, np.asarray(rhos) - np.asarray(stds), np.asarray(rhos) + np.asarray(stds), alpha=0.2, color=colors[name])
        ax.axhline(0.6, color="#16a34a", linestyle="--", alpha=0.5)
        ax.axhline(0.4, color="#f97316", linestyle="--", alpha=0.5)
        ax.set_title(f"{name} | Spearman rho")
        ax.set_xticks(bits)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.25)
        if col == 0:
            ax.set_ylabel("Spearman rho")

        ax = axes[1, col]
        ax.plot(bits, retained, "s-", color=colors[name], linewidth=2)
        ax.set_title(f"{name} | true top-K retained")
        ax.set_xlabel("Prefix bits")
        ax.set_xticks(bits)
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.25)
        if col == 0:
            ax.set_ylabel("Top-K retained (%)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary_csv(all_results: Dict[str, Dict[str, object]], out_path: Path) -> None:
    rows = []
    for name, result in all_results.items():
        rows.append(
            {
                "rotation": name,
                "encoded_dim": result["encoded_dim"],
                "bit1_spearman": result["spearman"]["1"]["mean"],
                "bit4_spearman": result["spearman"]["4"]["mean"],
                "bit8_spearman": result["spearman"]["8"]["mean"],
                "bit1_balance": result["balance"]["1"],
                "bit8_topk_retained_pct": result["pruning"]["8"]["topk_retained_pct"],
                "final_beam_exact_recall_pct": result["final_beam_exact_recall_pct"],
                "early_exit_median_bits": result["early_exit"]["median_bits"],
            }
        )
    write_csv(out_path, rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, source = load_bge_vectors(args)
    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : args.corpus_size + args.queries].astype(np.float32))
    print(f"BGE source={source}")
    print(f"Corpus={len(corpus)}, queries={len(queries)}, dim={corpus.shape[1]}, hadamard_dim={next_power_of_2(corpus.shape[1])}")

    rotations = prepare_rotations(corpus, queries, args.seed)
    all_results = {}
    for name in ["none", "random", "pca", "hadamard"]:
        rot_c, rot_q = rotations[name]
        all_results[name] = run_rotation_experiment(corpus, queries, name, rot_c, rot_q, args)

    payload = {
        "source": source,
        "config": {
            "corpus_size": args.corpus_size,
            "queries": args.queries,
            "sample_queries": min(args.sample_queries, len(queries)),
            "prune_queries": min(args.prune_queries, len(queries)),
            "top_k": args.top_k,
            "seed": args.seed,
        },
        "results": all_results,
    }
    json_path = out_dir / "phase2a_bge_results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    write_summary_csv(all_results, out_dir / "phase2a_bge_summary.csv")
    plot_results(all_results, out_dir / "phase2a_bge_results.png")

    print("\n" + "=" * 78)
    print("ROTATION COMPARISON SUMMARY - BGE-small-en-v1.5")
    print("=" * 78)
    print(f"{'Rotation':>10} {'enc_dim':>8} {'bit1 rho':>10} {'bit4 rho':>10} {'bal1':>8} {'topK@8':>9} {'exit_med':>9}")
    print("-" * 78)
    for name in ["none", "random", "pca", "hadamard"]:
        r = all_results[name]
        rho1 = r["spearman"]["1"]["mean"]
        rho4 = r["spearman"]["4"]["mean"]
        bal1 = r["balance"]["1"]
        kept8 = r["pruning"]["8"]["topk_retained_pct"]
        med = r["early_exit"]["median_bits"]
        flag = "OK" if rho1 > 0.6 else ("weak" if rho1 > 0.4 else "poor")
        print(f"{name:>10} {r['encoded_dim']:>8} {rho1:>10.4f} {rho4:>10.4f} {bal1:>8.4f} {kept8:>8.2f}% {med:>9.1f}  {flag}")

    h = all_results["hadamard"]["spearman"]["1"]["mean"]
    p = all_results["pca"]["spearman"]["1"]["mean"]
    rnd = all_results["random"]["spearman"]["1"]["mean"]
    none = all_results["none"]["spearman"]["1"]["mean"]
    print("\nKey deltas:")
    print(f"  Hadamard vs PCA bit1 rho    : {h - p:+.4f}")
    print(f"  Hadamard vs Random bit1 rho : {h - rnd:+.4f}")
    print(f"  Hadamard vs None bit1 rho   : {h - none:+.4f}")
    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved plot -> {out_dir / 'phase2a_bge_results.png'}")


if __name__ == "__main__":
    main()

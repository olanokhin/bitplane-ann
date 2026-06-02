"""
Phase 2B: E5 Reproducibility + Faiss OPQ Stress Test
====================================================

Runs the progressive bit-plane rotation validation on E5 embeddings and adds a
real Faiss OPQ+PQ baseline to check whether optimized PQ rescues PCA-like
structure as a competing approximation method. The paper reports this as the
equal-budget OPQ/PQ diagnostic against Hadamard Lloyd-Max scalar codes.

Default:
    uv run --extra experiments python experiments/python_reference/phase2b_e5_opq.py

Smoke:
    uv run --extra experiments python experiments/python_reference/phase2b_e5_opq.py --corpus-size 1000 --queries 50 --sample-queries 5 --prune-queries 10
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
ROTATIONS = ["none", "random", "pca", "hadamard"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="E5 Resolution Capacity and equal-budget OPQ/PQ stress test.")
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
    parser.add_argument("--no-live-encode", action="store_true", help="Fail if the local E5 vector cache is unavailable.")
    parser.add_argument("--opq-m", type=int, default=48, help="Number of PQ/OPQ subquantizers. Must divide embedding dim.")
    parser.add_argument("--opq-bits", type=int, default=8, help="Bits per PQ subquantizer.")
    parser.add_argument("--opq-iter", type=int, default=20, help="OPQ training iterations.")
    parser.add_argument("--opq-training-sample", type=int, default=25_000)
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


def topk_indices_from_distance(distance: np.ndarray, k: int) -> np.ndarray:
    return np.argpartition(distance, kth=k - 1)[:k]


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


def load_e5_vectors(args: argparse.Namespace) -> Tuple[np.ndarray, str]:
    total = args.corpus_size + args.queries
    cache_path = Path(args.local_cache)
    if cache_path.exists():
        vectors = np.load(cache_path)
        if len(vectors) >= total:
            print(f"Loaded local E5 cache: {cache_path} shape={vectors.shape}")
            return vectors[:total].astype(np.float32), f"local-cache:{cache_path}"
        print(f"Local E5 cache has {len(vectors)} rows; need {total}. Ignoring cache.")
    elif args.no_live_encode:
        raise FileNotFoundError(f"E5 cache not found: {cache_path}")

    from sentence_transformers import SentenceTransformer

    sentences = collect_wikipedia_sentences(args, total)
    if len(sentences) < total:
        raise RuntimeError(f"Collected only {len(sentences)} sentences; need {total}.")

    corpus_texts = [f"passage: {text}" for text in sentences[: args.corpus_size]]
    query_texts = [f"query: {text}" for text in sentences[args.corpus_size : total]]

    print(f"Loading model {args.model} ...")
    model = SentenceTransformer(args.model)
    print(f"Encoding {len(corpus_texts)} E5 passages...")
    corpus = model.encode(
        corpus_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    print(f"Encoding {len(query_texts)} E5 queries...")
    queries = model.encode(
        query_texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    vectors = np.vstack([corpus, queries]).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, vectors)
    print(f"Saved local E5 cache: {cache_path}")
    print(f"Encoded E5 vectors: {vectors.shape}")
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
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())

        prefix_topk_sets = {}
        for bits in BITS:
            approx_full = prefix_l1_distance(query_prefixes[bits][qi], corpus_prefixes[bits])
            prefix_topk_sets[bits] = set(topk_indices_from_distance(approx_full, k).tolist())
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
        "kind": "rotation",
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


def require_faiss():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "Faiss is required for the OPQ baseline. Install dependencies with "
            "`uv sync --extra experiments --extra faiss` or install `faiss-cpu` directly."
        ) from exc
    return faiss


def run_opq_experiment(corpus: np.ndarray, queries: np.ndarray, args: argparse.Namespace) -> Dict[str, object]:
    faiss = require_faiss()
    n, dim = corpus.shape
    nq = len(queries)
    k = args.top_k
    if dim % args.opq_m != 0:
        raise ValueError(f"--opq-m={args.opq_m} must divide dim={dim}.")
    if n < 2**args.opq_bits:
        raise ValueError(f"OPQ/PQ needs at least {2**args.opq_bits} corpus vectors for {args.opq_bits}-bit codebooks; got {n}.")

    print(f"\n=== Baseline: faiss_opq_pq | dim={dim}, M={args.opq_m}, nbits={args.opq_bits} ===")
    train_n = min(args.opq_training_sample, n)
    rng = np.random.default_rng(args.seed)
    train_ids = rng.choice(n, size=train_n, replace=False)
    train = np.ascontiguousarray(corpus[train_ids].astype(np.float32))

    opq = faiss.OPQMatrix(dim, args.opq_m)
    opq.niter = args.opq_iter
    opq.verbose = False
    print(f"Training OPQ on {train_n} corpus vectors...")
    opq.train(train)

    print("Applying OPQ rotation and training PQ codebooks...")
    corpus_opq = np.ascontiguousarray(opq.apply_py(corpus).astype(np.float32))
    queries_opq = np.ascontiguousarray(opq.apply_py(queries).astype(np.float32))
    pq = faiss.ProductQuantizer(dim, args.opq_m, args.opq_bits)
    pq.train(np.ascontiguousarray(corpus_opq[train_ids]))
    codes = pq.compute_codes(corpus_opq)
    decoded = pq.decode(codes).astype(np.float32)

    sample_rng = np.random.default_rng(0)
    sample_ids = sample_rng.choice(nq, size=min(args.sample_queries, nq), replace=False)
    rhos = []
    print("OPQ Exp 0: Spearman correlation...")
    for qi in sample_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        approx_dist = 1.0 - decoded @ queries_opq[qi]
        rho, _ = spearmanr(true_dist, approx_dist)
        if np.isfinite(rho):
            rhos.append(float(rho))

    prune_rng = np.random.default_rng(1)
    prune_ids = prune_rng.choice(nq, size=min(args.prune_queries, nq), replace=False)
    retained = []
    final_recall = []
    print("OPQ Exp 1: Approximate ranking recall...")
    for qi in prune_ids:
        true_dist = 1.0 - corpus @ queries[qi]
        true_topk = set(topk_indices_from_distance(true_dist, k).tolist())
        approx_dist = 1.0 - decoded @ queries_opq[qi]
        approx_topk = set(topk_indices_from_distance(approx_dist, k).tolist())
        recall = len(true_topk & approx_topk) / k
        retained.append(recall)
        final_recall.append(recall)

    result = {
        "kind": "opq_pq_baseline",
        "name": "faiss_opq_pq",
        "N": n,
        "NQ": nq,
        "dim": dim,
        "encoded_dim": dim,
        "opq_m": args.opq_m,
        "opq_bits": args.opq_bits,
        "opq_iter": args.opq_iter,
        "code_size_bytes": int(args.opq_m * args.opq_bits / 8),
        "spearman": {"mean": float(np.mean(rhos)), "std": float(np.std(rhos))},
        "topk_retained_pct": float(np.mean(retained) * 100),
        "final_exact_recall_pct": float(np.mean(final_recall) * 100),
        "metric_note": "Approximate distance is inner product against PQ-decoded OPQ-space corpus vectors.",
    }
    print(
        f"opq rho={result['spearman']['mean']:.4f} | "
        f"topK recall={result['topk_retained_pct']:.2f}% | "
        f"code_size={result['code_size_bytes']} bytes/vector"
    )
    return result


def write_summary_csv(all_results: Dict[str, Dict[str, object]], opq_result: Dict[str, object], out_path: Path) -> None:
    rows = []
    for name in ROTATIONS:
        result = all_results[name]
        rows.append(
            {
                "method": name,
                "kind": "rotation",
                "encoded_dim": result["encoded_dim"],
                "bit1_spearman": result["spearman"]["1"]["mean"],
                "bit4_spearman": result["spearman"]["4"]["mean"],
                "bit8_spearman": result["spearman"]["8"]["mean"],
                "bit1_balance": result["balance"]["1"],
                "bit8_topk_retained_pct": result["pruning"]["8"]["topk_retained_pct"],
                "final_exact_recall_pct": result["final_beam_exact_recall_pct"],
                "early_exit_median_bits": result["early_exit"]["median_bits"],
                "code_size_bytes": "",
            }
        )
    rows.append(
        {
            "method": "faiss_opq_pq",
            "kind": "opq_pq_baseline",
            "encoded_dim": opq_result["encoded_dim"],
            "bit1_spearman": "",
            "bit4_spearman": "",
            "bit8_spearman": opq_result["spearman"]["mean"],
            "bit1_balance": "",
            "bit8_topk_retained_pct": opq_result["topk_retained_pct"],
            "final_exact_recall_pct": opq_result["final_exact_recall_pct"],
            "early_exit_median_bits": "",
            "code_size_bytes": opq_result["code_size_bytes"],
        }
    )
    write_csv(out_path, rows)


def plot_results(all_results: Dict[str, Dict[str, object]], opq_result: Dict[str, object], out_path: Path) -> None:
    colors = {"none": "#6b7280", "random": "#f97316", "pca": "#2563eb", "hadamard": "#16a34a"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Phase 2B - E5 Rotation Reproducibility + Faiss OPQ/PQ", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    for name in ROTATIONS:
        result = all_results[name]
        bits = list(BITS)
        rhos = [result["spearman"][str(b)]["mean"] for b in bits]
        ax.plot(bits, rhos, "o-", color=colors[name], linewidth=2, label=name)
    ax.axhline(opq_result["spearman"]["mean"], color="#111827", linestyle="--", linewidth=2, label="faiss_opq_pq")
    ax.set_title("Spearman vs true cosine distance")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("Spearman rho")
    ax.set_xticks(list(BITS))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[0, 1]
    methods = ROTATIONS + ["faiss_opq_pq"]
    recall = [all_results[name]["pruning"]["8"]["topk_retained_pct"] for name in ROTATIONS] + [opq_result["topk_retained_pct"]]
    ax.bar(methods, recall, color=[colors.get(name, "#111827") for name in methods])
    ax.set_title("Top-K retained / recall")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes[1, 0]
    for name in ROTATIONS:
        result = all_results[name]
        bits = list(BITS)
        retained = [result["pruning"][str(b)]["topk_retained_pct"] for b in bits]
        ax.plot(bits, retained, "s-", color=colors[name], linewidth=2, label=name)
    ax.axhline(opq_result["topk_retained_pct"], color="#111827", linestyle="--", linewidth=2, label="faiss_opq_pq")
    ax.set_title("Progressive candidate retention")
    ax.set_xlabel("Prefix bits")
    ax.set_ylabel("True top-K retained (%)")
    ax.set_xticks(list(BITS))
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    bit1 = [all_results[name]["spearman"]["1"]["mean"] for name in ROTATIONS]
    ax.bar(ROTATIONS, bit1, color=[colors[name] for name in ROTATIONS])
    ax.set_title("One-bit signal quality by rotation")
    ax.set_ylabel("Bit-1 Spearman rho")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def verdict(delta_h_pca: float, delta_h_random: float, opq_recall: float, hadamard_retention: float) -> str:
    rotation_confirmed = delta_h_pca > 0.10 and delta_h_random >= -0.03
    opq_not_rescue = opq_recall <= hadamard_retention + 2.0
    if rotation_confirmed and opq_not_rescue:
        return "confirmed"
    if rotation_confirmed or opq_not_rescue:
        return "mixed"
    return "not confirmed"


def print_summary(all_results: Dict[str, Dict[str, object]], opq_result: Dict[str, object], out_dir: Path) -> None:
    h = all_results["hadamard"]["spearman"]["1"]["mean"]
    p = all_results["pca"]["spearman"]["1"]["mean"]
    rnd = all_results["random"]["spearman"]["1"]["mean"]
    had_ret = all_results["hadamard"]["pruning"]["8"]["topk_retained_pct"]
    opq_ret = opq_result["topk_retained_pct"]
    label = verdict(h - p, h - rnd, opq_ret, had_ret)

    print("\n" + "=" * 86)
    print("PHASE 2B REVIEWER SUMMARY - E5-small-v2 + Faiss OPQ/PQ")
    print("=" * 86)
    print(f"{'Method':>14} {'enc_dim':>8} {'bit1/opq rho':>14} {'bit4 rho':>10} {'topK@8/recall':>16} {'exit_med':>9}")
    print("-" * 86)
    for name in ROTATIONS:
        r = all_results[name]
        print(
            f"{name:>14} {r['encoded_dim']:>8} {r['spearman']['1']['mean']:>14.4f} "
            f"{r['spearman']['4']['mean']:>10.4f} {r['pruning']['8']['topk_retained_pct']:>15.2f}% "
            f"{r['early_exit']['median_bits']:>9.1f}"
        )
    print(
        f"{'faiss_opq_pq':>14} {opq_result['encoded_dim']:>8} {opq_result['spearman']['mean']:>14.4f} "
        f"{'n/a':>10} {opq_result['topk_retained_pct']:>15.2f}% {'n/a':>9}"
    )
    print("\nKey deltas:")
    print(f"  Hadamard vs PCA bit1 rho    : {h - p:+.4f}")
    print(f"  Hadamard vs Random bit1 rho : {h - rnd:+.4f}")
    print(f"  OPQ/PQ recall vs Hadamard bit8 retention: {opq_ret - had_ret:+.2f} pp")
    print(f"\nVerdict: {label}")
    print(f"\nSaved JSON -> {out_dir / 'phase2b_e5_opq_results.json'}")
    print(f"Saved plot -> {out_dir / 'phase2b_e5_opq_results.png'}")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_faiss()

    vectors, source = load_e5_vectors(args)
    corpus = l2_normalize(vectors[: args.corpus_size].astype(np.float32))
    queries = l2_normalize(vectors[args.corpus_size : args.corpus_size + args.queries].astype(np.float32))
    print(f"E5 source={source}")
    print(f"Corpus={len(corpus)}, queries={len(queries)}, dim={corpus.shape[1]}, hadamard_dim={next_power_of_2(corpus.shape[1])}")

    rotations = prepare_rotations(corpus, queries, args.seed)
    all_results = {}
    for name in ROTATIONS:
        rot_c, rot_q = rotations[name]
        all_results[name] = run_rotation_experiment(corpus, queries, name, rot_c, rot_q, args)

    opq_result = run_opq_experiment(corpus, queries, args)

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
            "opq_m": args.opq_m,
            "opq_bits": args.opq_bits,
            "opq_iter": args.opq_iter,
            "opq_training_sample": min(args.opq_training_sample, len(corpus)),
        },
        "results": all_results,
        "opq_pq_baseline": opq_result,
    }
    json_path = out_dir / "phase2b_e5_opq_results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    write_summary_csv(all_results, opq_result, out_dir / "phase2b_e5_opq_summary.csv")
    plot_results(all_results, opq_result, out_dir / "phase2b_e5_opq_results.png")
    print_summary(all_results, opq_result, out_dir)


if __name__ == "__main__":
    main()

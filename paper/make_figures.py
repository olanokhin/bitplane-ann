# /// script
# dependencies = [
#   "matplotlib>=3.8",
# ]
# ///
"""Generate paper figures from saved experiment artifacts.

The script writes compact source CSVs next to the figures. If the original
experiment directories are unavailable later, those CSVs are enough to rebuild the
figures for archival releases.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG_DIR = PAPER / "figures"

PYTHON_RESULTS = ROOT / "experiments/results/python_reference"
RUST_RESULTS = ROOT / "experiments/results/rust_acceleration"
SAQ_RESULTS = ROOT / "experiments/results/official_saq"


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


FIG_RECALL_SOURCE = FIG_DIR / "fig_recall_curves_source.csv"
FIG_SCALE_SOURCE = FIG_DIR / "fig_scale_rust_source.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def rows_from_csv(path: Path) -> list[dict[str, object]]:
    return [dict(row) for row in read_csv(path)]


def load_phase2_bge_rotation_rows() -> list[dict[str, object]]:
    source = PYTHON_RESULTS / "phase2a_bge_results.json"
    if not source.exists():
        raise FileNotFoundError(source)

    data = json.loads(source.read_text())
    rows: list[dict[str, object]] = []
    for rotation, label in (("hadamard", "Hadamard"), ("pca", "PCA")):
        pruning = data["results"][rotation]["pruning"]
        for depth in range(1, 9):
            point = pruning[str(depth)]
            rows.append(
                {
                    "panel": "rotation_bge_25k",
                    "dataset": "BGE-small 25k",
                    "series": label,
                    "depth": depth,
                    "x": point["pct_of_N"],
                    "y": point["topk_retained_pct"],
                    "x_metric": "candidate_pct_of_corpus",
                    "y_metric": "beam_top10_retained_pct",
                    "source": rel(source),
                }
            )
    return rows


def load_r5_bge_latency_rows() -> list[dict[str, object]]:
    r5 = SAQ_RESULTS
    rows: list[dict[str, object]] = []

    for row in read_csv(r5 / "r5_turbovec_quality.csv"):
        if row["dataset"] != "bge":
            continue
        rows.append(
            {
                "panel": "latency_recall_bge_25k",
                "dataset": "BGE-small 25k",
                "series": "Rust direct prefix",
                "depth": int(row["depth"]),
                "x": float(row["median_ms_per_query"]),
                "y": float(row["recall_at_k_pct"]),
                "x_metric": "ms_per_query",
                "y_metric": "direct_recall_at_10_pct",
                "source": rel(r5 / "r5_turbovec_quality.csv"),
            }
        )

    for path in sorted(r5.glob("qps_bge_ivf4096_b*_caq_adj_seg_pca_th4_np*_sm4.csv")):
        match = re.search(r"_b(\d+)_.*_np(\d+)_", path.name)
        if not match:
            continue
        bits = int(match.group(1))
        for row in read_csv(path):
            nprobe = int(row["nprobe"])
            rows.append(
                {
                    "panel": "latency_recall_bge_25k",
                    "dataset": "BGE-small 25k",
                    "series": f"SAQ B={bits}",
                    "depth": "",
                    "nprobe": nprobe,
                    "x": float(row["avg_tm_ms"]),
                    "y": 100.0 * float(row["recall"]),
                    "x_metric": "ms_per_query",
                    "y_metric": "direct_recall_at_10_pct",
                    "source": rel(path),
                }
            )
    return rows


def build_recall_source() -> list[dict[str, object]]:
    rows = load_phase2_bge_rotation_rows() + load_r5_bge_latency_rows()
    fields = [
        "panel",
        "dataset",
        "series",
        "depth",
        "nprobe",
        "x",
        "y",
        "x_metric",
        "y_metric",
        "source",
    ]
    write_csv(FIG_RECALL_SOURCE, rows, fields)
    return rows


def load_recall_source() -> list[dict[str, object]]:
    if FIG_RECALL_SOURCE.exists():
        return rows_from_csv(FIG_RECALL_SOURCE)
    return build_recall_source()


def load_quality_rows(path: Path, dataset_label: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for row in read_csv(path):
        rows.append(
            {
                "dataset": dataset_label,
                "depth": int(row["depth"]),
                "direct_recall_at_10_pct": float(row["exact_topk10_retained_pct"]),
                "beam_retention_pct": float(row["beam_exact_topk10_retained_pct"]),
                "beam_pct_of_N": float(row["beam_pct_of_N"]),
                "spearman_mean": float(row["spearman_mean"]),
                "source": rel(path),
            }
        )
    return rows


def load_speedup_at_depth8(speed_path: Path, dataset_label: str) -> dict[str, object]:
    fast = dense = None
    for row in read_csv(speed_path):
        if row["depth"] != "8":
            continue
        if row["path"].startswith("8bit_search_prefix_l1_depth"):
            fast = float(row["median_sec"])
        elif row["path"].startswith("8bit_prefix_scores_depth"):
            dense = float(row["median_sec"])
    if fast is None or dense is None:
        raise ValueError(f"missing depth-8 speed rows in {speed_path}")
    return {
        "dataset": dataset_label,
        "depth": 8,
        "fast_sec": fast,
        "dense_sec": dense,
        "speedup": dense / fast,
        "source": rel(speed_path),
    }


def build_scale_source() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    bge25 = SAQ_RESULTS / "r5_turbovec_quality.csv"
    for row in read_csv(bge25):
        if row["dataset"] != "bge":
            continue
        rows.append(
            {
                "panel": "bge_25k_vs_1m",
                "dataset": "BGE-small 25k",
                "depth": int(row["depth"]),
                "x": int(row["depth"]),
                "y": float(row["recall_at_k_pct"]),
                "metric": "direct_recall_at_10_pct",
                "source": rel(bge25),
            }
        )

    one_m_quality = {
        "SIFT1M": RUST_RESULTS / "r1_sift1m_quality.csv",
        "BGE@1M": RUST_RESULTS / "r3_bge_1m_quality.csv",
        "GIST1M": RUST_RESULTS / "r2_gist1m_quality.csv",
    }

    for dataset, path in one_m_quality.items():
        for qrow in load_quality_rows(path, dataset):
            rows.append(
                {
                    "panel": "one_m_direct_recall",
                    "dataset": dataset,
                    "depth": qrow["depth"],
                    "x": qrow["depth"],
                    "y": qrow["direct_recall_at_10_pct"],
                    "metric": "direct_recall_at_10_pct",
                    "source": qrow["source"],
                }
            )
            if dataset == "BGE@1M":
                rows.append(
                    {
                        "panel": "bge_25k_vs_1m",
                        "dataset": dataset,
                        "depth": qrow["depth"],
                        "x": qrow["depth"],
                        "y": qrow["direct_recall_at_10_pct"],
                        "metric": "direct_recall_at_10_pct",
                        "source": qrow["source"],
                    }
                )

    one_m_speed = {
        "SIFT1M": RUST_RESULTS / "r1_sift1m_speed.csv",
        "BGE@1M": RUST_RESULTS / "r3_bge_1m_speed.csv",
        "GIST1M": RUST_RESULTS / "r2_gist1m_speed.csv",
    }
    for dataset, path in one_m_speed.items():
        speed = load_speedup_at_depth8(path, dataset)
        rows.append(
            {
                "panel": "rust_speedup_depth8",
                "dataset": dataset,
                "depth": 8,
                "x": dataset,
                "y": speed["speedup"],
                "metric": "dense_prefix_sec_over_fast_search_sec",
                "fast_sec": speed["fast_sec"],
                "dense_sec": speed["dense_sec"],
                "source": speed["source"],
            }
        )

    fields = [
        "panel",
        "dataset",
        "depth",
        "x",
        "y",
        "metric",
        "fast_sec",
        "dense_sec",
        "source",
    ]
    write_csv(FIG_SCALE_SOURCE, rows, fields)
    return rows


def load_scale_source() -> list[dict[str, object]]:
    if FIG_SCALE_SOURCE.exists():
        return rows_from_csv(FIG_SCALE_SOURCE)
    return build_scale_source()


def as_float(row: dict[str, object], key: str) -> float:
    return float(row[key])


def plot_recall_curves(rows: list[dict[str, object]]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), constrained_layout=True)
    ax = axes[0]
    panel = [r for r in rows if r["panel"] == "rotation_bge_25k"]
    styles = {
        "Hadamard": dict(color="#0072B2", marker="o", linewidth=2.3),
        "PCA": dict(color="#D55E00", marker="s", linewidth=2.3),
    }
    for series in ("Hadamard", "PCA"):
        points = sorted([r for r in panel if r["series"] == series], key=lambda r: as_float(r, "x"))
        ax.plot(
            [as_float(p, "x") for p in points],
            [as_float(p, "y") for p in points],
            label=series,
            **styles[series],
        )
    ax.set_xscale("log")
    ax.set_xlabel("Candidate budget (% of corpus, log)")
    ax.set_ylabel("Beam Top-10 retained (%)")
    ax.set_title("(a) Rotation controls pruning quality")
    ax.set_ylim(75, 101)
    ax.legend(frameon=True, loc="lower right")

    ax = axes[1]
    panel = [r for r in rows if r["panel"] == "latency_recall_bge_25k"]
    styles = {
        "SAQ B=1": dict(color="#CC79A7", marker="^", linewidth=2.0),
        "SAQ B=8": dict(color="#009E73", marker="D", linewidth=2.0),
        "Rust direct prefix": dict(color="#0072B2", marker="o", linewidth=2.3),
    }
    for series in ("SAQ B=1", "SAQ B=8", "Rust direct prefix"):
        points = sorted([r for r in panel if r["series"] == series], key=lambda r: as_float(r, "x"))
        ax.plot(
            [as_float(p, "x") for p in points],
            [as_float(p, "y") for p in points],
            label=series,
            **styles[series],
        )
    ax.set_xscale("log")
    ax.set_xlabel("Latency (ms/query, log)")
    ax.set_ylabel("Direct Recall@10 (%)")
    ax.set_title("(b) Official SAQ vs direct prefix")
    ax.set_ylim(20, 100)
    ax.annotate(
        "depth 1..8\nnear-constant latency",
        xy=(13.4, 76.1),
        xytext=(17.5, 86.0),
        arrowprops=dict(arrowstyle="->", color="#0072B2", linewidth=1.2),
        color="#0072B2",
        fontsize=8.5,
        ha="left",
        va="center",
    )
    ax.legend(frameon=True, loc="lower right")
    fig.suptitle("BGE-small, N=25,000, 500 queries", fontsize=12)
    fig.savefig(FIG_DIR / "fig_recall_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scale_rust(rows: list[dict[str, object]]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), constrained_layout=True)

    ax = axes[0]
    panel = [r for r in rows if r["panel"] == "bge_25k_vs_1m"]
    for dataset, color, marker in (("BGE-small 25k", "#0072B2", "o"), ("BGE@1M", "#D55E00", "s")):
        points = sorted([r for r in panel if r["dataset"] == dataset], key=lambda r: as_float(r, "x"))
        ax.plot(
            [as_float(p, "x") for p in points],
            [as_float(p, "y") for p in points],
            label=dataset,
            color=color,
            marker=marker,
            linewidth=2.2,
        )
    ax.set_xlabel("Prefix depth (bits)")
    ax.set_ylabel("Direct Recall@10 (%)")
    ax.set_title("(a) BGE direct recall")
    ax.set_ylim(30, 90)
    ax.set_xticks(range(1, 9))
    ax.legend(frameon=True, loc="lower right")

    ax = axes[1]
    panel = [r for r in rows if r["panel"] == "one_m_direct_recall"]
    styles = {
        "SIFT1M": ("#009E73", "o"),
        "BGE@1M": ("#D55E00", "s"),
        "GIST1M": ("#CC79A7", "^"),
    }
    for dataset, (color, marker) in styles.items():
        points = sorted([r for r in panel if r["dataset"] == dataset], key=lambda r: as_float(r, "x"))
        ax.plot(
            [as_float(p, "x") for p in points],
            [as_float(p, "y") for p in points],
            label=dataset,
            color=color,
            marker=marker,
            linewidth=2.2,
        )
    ax.set_xlabel("Prefix depth (bits)")
    ax.set_ylabel("Direct Recall@10 (%)")
    ax.set_title("(b) 1M direct recall")
    ax.set_ylim(10, 90)
    ax.set_xticks(range(1, 9))
    ax.legend(frameon=True, loc="lower right")

    ax = axes[2]
    panel = [r for r in rows if r["panel"] == "rust_speedup_depth8"]
    labels = ["SIFT1M", "BGE@1M", "GIST1M"]
    values = [as_float(next(r for r in panel if r["dataset"] == label), "y") for label in labels]
    colors = ["#009E73", "#D55E00", "#CC79A7"]
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel("Speedup (dense / fast)")
    ax.set_title("(c) Rust depth-8 fast path")
    ax.set_ylim(0, max(values) * 1.22)
    ax.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.03,
            f"{value:.1f}x",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle("Scaling from 25k to 1M and avoiding dense score materialization", fontsize=12)
    fig.savefig(FIG_DIR / "fig_scale_rust.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        recall_rows = build_recall_source()
    except FileNotFoundError:
        recall_rows = load_recall_source()

    try:
        scale_rows = build_scale_source()
    except FileNotFoundError:
        scale_rows = load_scale_source()

    plot_recall_curves(recall_rows)
    plot_scale_rust(scale_rows)
    print(f"wrote {FIG_DIR / 'fig_recall_curves.pdf'}")
    print(f"wrote {FIG_DIR / 'fig_scale_rust.pdf'}")
    print(f"wrote {FIG_RECALL_SOURCE}")
    print(f"wrote {FIG_SCALE_SOURCE}")


if __name__ == "__main__":
    main()

# R6 End-to-End Beam+Rerank Pipeline

Date: 2026-06-02 19:48:24 UTC

R6 closes the beam-retention caveat by measuring the full pipeline: Rust prefix-L1 beam scan followed by float32 rerank of beam survivors.

## Configuration

- Command: `uv run python experiments/r6_beam_rerank_pipeline.py --datasets sift,bge,gist --depths 4,6,8 --repeats 5 --query-batch-size 50`
- Source workspace: `bitplane-infer`, branch `codex/turbovec-foundation`, commit `ab9980f`
- Depths: `4, 6, 8`
- Repeats: `5`
- Query batch size: `50`
- Rerank chunk size: `65536`

## Results

| Dataset | Depth | Beam width | Recall@10 | Scan ms/q | Rerank ms/q | Total ms/q | HNSW best from R4 |
|:---|---:|---:|---:|---:|---:|---:|:---|
| sift1m | 4 | 62500 | 99.92% | 4.135 | 8.658 | 12.847 | 99.76% / 0.154 ms |
| sift1m | 6 | 15625 | 99.92% | 2.277 | 3.101 | 5.432 | 99.76% / 0.154 ms |
| sift1m | 8 | 3906 | 99.94% | 1.707 | 1.154 | 2.867 | 99.76% / 0.154 ms |
| bge_msmarco_1m | 4 | 62500 | 99.76% | 8.104 | 10.584 | 18.607 | 99.64% / 0.277 ms |
| bge_msmarco_1m | 6 | 15625 | 99.80% | 5.621 | 3.668 | 9.338 | 99.64% / 0.277 ms |
| bge_msmarco_1m | 8 | 3906 | 99.80% | 4.512 | 1.087 | 5.599 | 99.64% / 0.277 ms |
| gist1m | 4 | 62500 | 99.84% | 16.746 | 15.319 | 32.151 | 97.00% / 0.980 ms |
| gist1m | 6 | 15625 | 99.88% | 15.574 | 7.028 | 22.602 | 97.00% / 0.980 ms |
| gist1m | 8 | 3906 | 99.84% | 12.374 | 2.804 | 15.104 | 97.00% / 0.980 ms |

## Artifacts

- `r6_results.json`
- `r6_pipeline_latency.csv`
- `r6_recall_vs_depth.csv`
- `r6_pareto.csv`

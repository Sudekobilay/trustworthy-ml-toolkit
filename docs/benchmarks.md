# Benchmarks

Scalability benchmarks for ingest, validation, preprocessing, prediction and lineage verification.

## Method

`benchmarks/` is a reproducible scalability runner. For each size it
generates a synthetic CSV (setup, not timed) matching `synthetic_schema()`,
ingests it once, trains one small model (5,000 rows, 2 epochs) and then
times each step in a fresh subprocess, so peak memory is per step:

| Step | What is measured |
|---|---|
| `ingest` | `ingest_csv` (chunked CSV -> validated Parquet + quality report + manifest, incl. duplicate/outlier profile) |
| `validate` | `verify_dataset` (manifest/Parquet/schema hashes) |
| `preprocess` | `StreamingStandardizer` fit + transform over all rows |
| `predict` | `TabularPredictor.predict_proba` in batches of 65,536 rows |
| `lineage_verify` | Parquet SHA-256 + split recompute (the data-heavy part of `lineage verify`) |
| `read_pyarrow` / `read_pandas` | whole-CSV read (pandas is skipped when not installed) |

Metrics: wall time, rows/s, CPU time (user+sys), peak RSS
(`resource.getrusage` on Unix, `psutil` if installed on Windows, otherwise
`n/a`), input/output sizes; the median of `--repeats` runs (default 3).
The results JSON contains environment info and the git commit; each run
writes a new `results_<UTC timestamp>.json` and never overwrites one.

```bash
python -m benchmarks.run --rows 100000 1000000 5000000 10000000 \
    --out /tmp/bench_data --seed 0 [--steps ingest predict] [--repeats 3]
python -m benchmarks.report /tmp/bench_data/results_<timestamp>.json
```

Tests run the runner on 1,000 rows; the heavy test runs only with
`RUN_HEAVY_BENCHMARKS=1`.

## Measured results

Machine: 4 vCPU Linux VM, 16 GB RAM, no swap, Python 3.13, CPU-only torch.
Commit `9bd8b5b1bccb39df60548ccb192a4665ee43a90c`, Python 3.13.18, Linux-6.18.44-fc-v1157-x86_64-with-glibc2.39, 4 CPUs; median of 3 runs, seed 0.

| Rows | Step | Wall (s) | Rows/s | CPU (s) | Peak RSS (MiB) | Input (MiB) | Output (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100,000 | ingest | 0.381 | 262,484 | 0.47 | 126.9 | 2.7 | 2.5 |
| 100,000 | validate | 0.010 | 9,669,577 | 0.04 | 68.5 | 2.5 | n/a |
| 100,000 | preprocess | 0.057 | 1,745,698 | 0.06 | 572.2 | 2.5 | n/a |
| 100,000 | predict | 0.113 | 888,808 | 0.21 | 585.4 | 2.5 | n/a |
| 100,000 | lineage_verify | 0.240 | 417,067 | 0.23 | 562.5 | 2.5 | n/a |
| 100,000 | read_pyarrow | 0.023 | 4,363,587 | 0.08 | 89.4 | 2.7 | n/a |
| 1,000,000 | ingest | 1.473 | 678,914 | 1.47 | 180.0 | 28.3 | 25.0 |
| 1,000,000 | validate | 0.057 | 17,555,671 | 0.20 | 68.6 | 25.0 | n/a |
| 1,000,000 | preprocess | 0.474 | 2,110,180 | 0.47 | 601.8 | 25.0 | n/a |
| 1,000,000 | predict | 0.224 | 4,465,158 | 0.69 | 613.6 | 25.0 | n/a |
| 1,000,000 | lineage_verify | 2.357 | 424,273 | 2.34 | 623.0 | 25.0 | n/a |
| 1,000,000 | read_pyarrow | 0.084 | 11,895,482 | 0.34 | 187.6 | 28.3 | n/a |
| 5,000,000 | ingest | 6.073 | 823,279 | 6.12 | 214.3 | 145.6 | 124.8 |
| 5,000,000 | validate | 0.243 | 20,576,842 | 0.36 | 68.8 | 124.8 | n/a |
| 5,000,000 | preprocess | 2.448 | 2,042,370 | 2.41 | 702.0 | 124.8 | n/a |
| 5,000,000 | predict | 1.296 | 3,857,187 | 4.07 | 708.4 | 124.8 | n/a |
| 5,000,000 | lineage_verify | 12.073 | 414,136 | 11.93 | 899.8 | 124.8 | n/a |
| 5,000,000 | read_pyarrow | 0.502 | 9,954,270 | 1.97 | 614.2 | 145.6 | n/a |
| 10,000,000 | ingest | 16.069 | 622,333 | 16.11 | 287.9 | 292.3 | 249.5 |
| 10,000,000 | validate | 0.569 | 17,565,889 | 0.61 | 69.4 | 249.5 | n/a |
| 10,000,000 | preprocess | 4.965 | 2,013,911 | 4.87 | 827.2 | 249.5 | n/a |
| 10,000,000 | predict | 2.189 | 4,567,280 | 7.61 | 816.0 | 249.5 | n/a |
| 10,000,000 | lineage_verify | 22.073 | 453,050 | 21.85 | 1243.1 | 249.5 | n/a |
| 10,000,000 | read_pyarrow | 0.745 | 13,422,715 | 2.93 | 1156.9 | 292.3 | n/a |

Notes:

- The 1M and 10M `ingest` rows were re-measured on 2026-12-03 after vectorizing
  the quality checks (same machine type, base commit `337b3bb` plus the P2
  changes, Python 3.13.18, median of 3). Measured back to back on that day, the
  unmodified `337b3bb` code took 3.732 s (1M, 170.5 MiB) and 37.761 s (10M,
  180.7 MiB). The new ingest also runs the report-only duplicate/outlier
  profile, which reads the written Parquet once more and holds one 64-bit hash
  per row plus one numerical column in memory (higher peak RSS at 10M). Other
  rows are from the earlier commit above.
- The 5M `ingest` row was re-measured on 2026-12-03 with
  `python -m benchmarks.run --rows 5000000 --steps ingest --repeats 3 --seed 0`
  (4 vCPU Linux VM, 15 GiB RAM, no swap, Python 3.13.18, pyarrow 26.0.1,
  commit `267fd5d`, ingest code unchanged by later commits; runs 5.79 /
  6.26 / 6.07 s, median shown). The old 18.1 s value predates the vectorized
  quality checks.
- Single machine, synthetic data, one seed; numbers are indicative only.
- All four sizes (100K, 1M, 5M, 10M rows) were measured. `read_pandas`
  was skipped: pandas is not a project dependency.
- Peak RSS of `preprocess`, `predict` and `lineage_verify` includes about
  500 MiB for importing torch (RSS before the step is 510-540 MiB vs about 60 MiB for ingest).
- Bottlenecks: `ingest` (~620-820K rows/s, one core, previously ~300K rows/s
  with per-value Python checks) is now dominated by CSV parsing, the numeric
  regex check and Parquet writing. `lineage_verify`
  (~420K rows/s) computes one SHA-256 per record id in Python and keeps all
  ids in memory (1.2 GiB peak at 10M rows). `predict`, `preprocess` and
  `validate` scale linearly at millions of rows/s.
- The split recompute in `lineage verify` used to read and verify the
  dataset once per split (three passes). It now reads it once and assigns
  each id (same result, tested): 7.2 s -> 2.0 s on 1M rows. Group-column
  splits still use the per-split path.

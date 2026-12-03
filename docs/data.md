# Data

Dataset contract, ingest, schema inference, the UCI Adult example and data lineage. See also [training and evaluation](training-and-evaluation.md).

## Data contract and ingest

`core_engine/data_pipeline/schema.py` defines a `DatasetSchema`: a list of columns,
each with a role (`numerical`, `categorical`, `target`, `id`, `sensitive`), a dtype,
nullability, optional `min` / `max` ranges and the allowed categories. Exactly one
target is required. `sensitive` columns are kept in the data for fairness analysis
but are never model inputs.

`examples/ingest_dataset.py` validates a CSV against a schema and writes an
ingested dataset directory containing:

- `<name>_v<version>.parquet`: the validated data
- `schema.json`: the contract used
- `quality_report.json`: per-column quality statistics
- `dataset_manifest.json`: SHA-256 hashes of the files above

Training verifies these hashes before reading the data
(`examples/verify_dataset.py` checks them on demand).

Quality checks run vectorized with `pyarrow.compute` (null / empty, wrong type,
NaN, inf, range, unknown category). Values the vectorized path cannot reproduce
exactly (non-ASCII text, spellings such as `nan`, `1_000`, `+5`, integers beyond
2^53, unusual Arrow types) fall back to the row-by-row reference checks, so counts,
dropped/rejected rows and the written Parquet are identical to the previous
implementation (`tests/test_quality_vectorized.py` compares both on random and
edge-case batches and on Parquet bytes).

`quality_report.json` also contains a report-only profile of the written rows
(the invalid-row policy ignores it):

- `duplicate_rows`: exact duplicate rows, counted with a vectorized 64-bit hash
  over all columns (a hash collision could over-count; probability about
  n^2 / 2^65).
- `outliers`: per `numerical` column, values outside
  `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]` (numpy linear quantiles over non-null values);
  `outlier_rule` states the rule.

### Several files, formats and appends

```bash
# CSV, JSON Lines (.jsonl/.ndjson) and Parquet with the same columns -> one dataset
python examples/ingest_dataset.py --input part1.csv part2.jsonl part3.parquet \
    --schema schema.json --out data/my_ingested

# Later: add only files that were not ingested before (by SHA-256)
python examples/ingest_dataset.py --input part3.parquet part4.csv \
    --out data/my_ingested --append
```

- Inputs are read in sorted path order, so the result does not depend on the
  order given. Two inputs with identical content are refused. JSON Lines files
  are read whole, and Arrow infers one type per key.
- The manifest keeps every old field and adds `sources` (file, format, SHA-256,
  rows read / valid, part), `parts` (file, SHA-256, rows, in order),
  `dataset_sha256` and `append_history`. `source_file` / `source_sha256` are set
  only when there is exactly one source.
- `--append` first verifies the dataset, skips sources whose SHA-256 is already
  recorded, writes the new rows to one new part
  (`<name>_v<version>.part-0001.parquet`, plus `quality_report.part-0001.json`)
  under a temporary name, renames it into place and finally replaces
  `dataset_manifest.json` atomically. Existing files are never modified or
  deleted; if the append fails (for example `invalid_row_policy=reject`), the
  dataset is unchanged. The schema is the dataset's own `schema.json`
  (`--schema`, if given, must match it). Duplicate and outlier counts of an
  append describe that part only.
- Dataset identity: `dataset_sha256` equals the Parquet SHA-256 for a single
  part (so existing datasets and runs keep their hashes) and is the SHA-256 of
  the ordered `[file, sha256]` list of parts otherwise. `verify_dataset` checks
  every part, the per-part and total row counts and `dataset_sha256`; manifests
  written before this change (no `parts`) verify as one part. Training reads all
  parts in order (row positions continue across parts) and lineage records
  `dataset_sha256` and the parts; `lineage verify` re-hashes each part. An
  append changes `dataset_manifest.json`, so `lineage verify` of a run trained
  before the append reports the dataset link as broken (the data changed).

### Draft schema inference

```bash
python -m core_engine.data_pipeline.infer_schema sample.csv --out schema.draft.json \
    [--target label] [--max-categories 20] [--max-rows 100000]
```

Writes a loadable draft `DatasetSchema` and `schema.draft.json.notes.json`
listing every guess; it never overwrites either file. It infers dtype,
nullability, the observed `min` / `max` for numerical columns, sorted categories
for string / bool columns up to `--max-categories` distinct values (other string
columns are left out), `id` for unique integer `id` / `*_id` columns and the
target (`--target`, else a name such as `label` / `target`, else the last
column). It never marks a column `sensitive`; names that look sensitive (sex,
race, age, ...) are listed in the notes for review.

### Example: UCI Adult

`examples/adult_schema.json` is a contract for the UCI Adult dataset.
`examples/download_adult.py` downloads `adult.data`, verifies its SHA-256 and
writes a clean CSV. The expected hash must be pinned by the caller with `--sha256`
or the `ADULT_SHA256` environment variable; without it the script fails closed.
To obtain the value once, run with `--print-sha256` on a trusted network, compare it
with an independent source, then pin it.

```bash
# Print the hash of a fresh download (no conversion), then pin it
python examples/download_adult.py --out data/adult --print-sha256
python examples/download_adult.py --out data/adult --sha256 <expected-sha256>

python examples/ingest_dataset.py --csv data/adult/adult.csv \
    --schema examples/adult_schema.json --out data/adult_ingested
```

In PowerShell, use a backtick (`` ` ``) instead of `\` for line continuation, or
write each command on one line.

### Reproduce the Adult results

Measured results are in [training and evaluation](training-and-evaluation.md#adult-results).

To reproduce (PowerShell, one command per line):

```powershell
$env:ADULT_SHA256 = "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"
python examples/download_adult.py --out data/adult
python examples/ingest_dataset.py --csv data/adult/adult.csv --schema examples/adult_schema.json --out data/adult_ingested
python examples/verify_dataset.py data/adult_ingested
python examples/train_from_dataset.py --dataset data/adult_ingested --runs-root artifacts/runs --epochs 10
# the previous command prints the run directory
python examples/build_evaluation_report.py --run-dir artifacts/runs/<run>
Remove-Item Env:ADULT_SHA256
```

## Missing values and imputation

Ingest quality checks are unchanged: nulls in non-nullable columns are still
rejected, so training data is complete. Schema-based training fits an
imputation record on the train split only and stores it in `report.json`
(`imputation`, covered by the integrity manifest):

- numerical: train median
- categorical: an explicit unknown category when the schema has one
  (`__missing__`, `?`, `unknown`, case-insensitive; Adult has `?` for
  `workclass`, `occupation`, `native_country`), otherwise the most frequent
  train category (`strategy: most_frequent`)

The API uses it for `null` request fields (see [API](api.md#request-format)).
Runs trained before this record existed keep rejecting `null`.

## Data lineage

Every training run (`train_from_dataset` and `examples/train_tabular.py`)
embeds a lineage record in `report.json` (so `integrity_manifest.json`
covers it; no new run file). The chain is: model artifact (manifest SHA-256,
the registry id) <- training config hash + `preprocessing.json` hash <- split
record (algorithm, seed, group column, per-split count and an
order-independent SHA-256 of record ids) <- dataset (Parquet, schema and
source-file SHA-256).

```bash
python -m core_engine.ml_engine.lineage show   --run-dir artifacts/runs/<id> [--json]
python -m core_engine.ml_engine.lineage verify --run-dir artifacts/runs/<id> [--data-root data/ingested/adult]
```

`verify` recomputes every link (manifest, dataset files, schema, split ids)
and exits 0 (all OK), 1 (names the first broken link) or 2 (dataset files
not available: unverifiable). The registry (`list`, `GET /registry`) and
`GET /model/info` show a `lineage` summary (dataset/schema/split hashes)
only for runs that have one; older runs are unchanged.

# Training and evaluation

Training, evaluation reports, measured results, reliability scripts and the model registry. Data preparation is described in [data](data.md).

## Training

Synthetic data (original demo pipeline, features `feature_1`, `feature_2`,
`category_id`):

```bash
python examples/train_tabular.py
```

Schema-based training on an ingested dataset:

```bash
python examples/train_from_dataset.py --dataset data/adult_ingested \
    --runs-root artifacts/runs --epochs 10 [--group-column <column>]
```

Other options: `--batch-size`, `--learning-rate`, `--seed`. With `--group-column`
the data is split by that column so that no group spans train, validation and test.
The `DatasetSchema`, its SHA-256 and the split group column are bound into the run's
`report.json`, which `integrity_manifest.json` covers, together with the
train-split imputation record (`imputation`, see [data](data.md#missing-values-and-imputation)).
The command prints the run directory.

## Evaluation report

```bash
python examples/build_evaluation_report.py --run-dir artifacts/runs/<run>
```

Writes `artifacts/reports/<model>/evaluation_report.json`, bound to the model's
manifest SHA-256; an existing report is never overwritten. It contains validation
and test metrics (ROC-AUC, PR-AUC, Brier, ECE), per-slice metrics (each slice
reports `n` and positive rate and is marked reliable only above a minimum sample
count) and an `environment` block (Python, platform, key library versions, git
commit). The API serves it at `/model/report`.

## Results

### Adult results

Measured on the user's machine (Windows, CPU) on 2026-12-03 with the commands in
[data](data.md#reproduce-the-adult-results); numbers are copied from the printed evaluation report of run
`tabular_4dlyd8bm` (10 epochs, seed 42). `adult.data` had SHA-256
`5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`; ingest
accepted all 32,561 rows (24 exact duplicates reported). The fairness group is
`sex`, chosen automatically as the sensitive column whose smallest group is
largest; `race` is reported as a slice.

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 4737 | 0.906 | 0.769 | 0.100 | 0.007 | 0.188 | 0.142 |
| Test | 4905 | 0.900 | 0.753 | 0.107 | 0.018 | 0.179 | 0.104 |

Abstention (predictions within the margin of 0.5 are withheld):

| Split | Margin | Coverage | Accuracy |
|---|---|---|---|
| Validation | 0.1 | 0.909 | 0.887 |
| Validation | 0.3 | 0.688 | 0.948 |
| Test | 0.1 | 0.912 | 0.872 |
| Test | 0.3 | 0.681 | 0.943 |

The demographic parity and equalized odds gaps by `sex` are substantial; the
model is not fairness-mitigated (see `examples/fairness_mitigation.py`).

To reproduce, see [data](data.md#reproduce-the-adult-results).

### Synthetic results

Taken from the evaluation report of the current synthetic-data model (manifest
SHA-256 `b1e08109...f8a5b`, created 2026-12-02). The fairness group is the
synthetic `category_id`, not a demographic attribute.

| Split | Count | ROC-AUC | PR-AUC | Brier | ECE | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Validation | 14774 | 0.840 | 0.845 | 0.163 | 0.008 | 0.263 | 0.180 |
| Test | 14994 | 0.834 | 0.845 | 0.166 | 0.011 | 0.283 | 0.193 |

Abstention on the test split (predictions with a probability within the margin
of 0.5 are withheld):

| Margin | Coverage | Accuracy |
|---|---|---|
| 0.0 | 1.000 | 0.753 |
| 0.1 | 0.819 | 0.795 |
| 0.2 | 0.635 | 0.841 |
| 0.3 | 0.433 | 0.894 |
| 0.4 | 0.213 | 0.945 |

## Reliability scripts

All live in `examples/`, take `--run-dir` and write JSON outputs that are never
overwritten. They do not change the served model.

| Script | Purpose |
|---|---|
| `robustness_report.py` | Gaussian noise, missingness (train-mean imputation) and covariate shift on raw numeric features; metric deltas vs. clean data |
| `compare_calibration.py` | Temperature, Platt and isotonic calibration fitted on validation, compared on test (ECE, Brier, log-loss) |
| `compare_ood.py` | Raw Mahalanobis, standardized Mahalanobis and kNN distance; AUROC against synthetic shifted / noised samples |
| `fairness_mitigation.py` | Group-specific thresholds fitted on validation (equal TPR or demographic parity within a tolerance), applied to test; accuracy, DP gap and EO gap before and after (`--group-column`, e.g. `sex`) |
| `fairness_report.py` | Demographic parity and equalized odds by group |
| `build_bound_calibration.py` | Model-bound temperature scaling bundle (for `ML_CALIBRATION_DIR`) |
| `build_bound_ood.py` | Model-bound OOD bundle (for `ML_OOD_DIR`) |
| `build_explanation_background.py` | Model-bound Shapley background sampled from train (for `ML_EXPLAIN_DIR`; `--size`, `--seed`) |
| `build_drift_reference.py` | Model-bound drift reference from validation (for `ML_DRIFT_REFERENCE_DIR`; `--ood-dir`, optional `--calibration-dir`, `--with-features`) |
| `drift_report.py` | Offline drift report from a trace database |

For synthetic runs, `category_id` serves as the group column; it is not a
demographic attribute and is used only for demonstration. For schema runs
`fairness_report.py` uses the first `sensitive` column (or `--group-column`).

All scripts read splits through `run_outputs.split_dataset` / `split_outputs`,
so a run trained with `--group-column` is evaluated on the same group split
(including `robustness_report.py`, `fairness_report.py`, `build_bound_ood.py`,
`build_explanation_background.py` and `build_drift_reference.py`).
`build_explanation_background.py` writes a format-2 bundle with every
categorical column for schema runs (needed for `/explain` on Adult);
`build_drift_reference.py` records the calibration bundle hash and the
dataset/split hashes.

## Registry and promotion gate

The registry (`artifacts/registry/events.jsonl` by default) is append-only:
register, promote, rollback, list.

```bash
python examples/model_registry.py register --run-dir artifacts/runs/<run> --note "..."
python examples/model_registry.py promote --sha <sha256>
python examples/model_registry.py promote --sha <sha256> --override-reason "..."
python examples/model_registry.py rollback --note "..."
python examples/model_registry.py list
```

`promote` is gated by the model's evaluation report: `--min-roc-auc` (default 0.7),
`--max-ece` (default 0.1), optional `--max-fairness-gap`, checked on `--gate-split`
(default `test`). A failed gate blocks promotion unless `--override-reason` is
given; the reason is recorded in the registry event. The script uses the
library path: `ModelRegistry(path).promote(sha, gate=PromotionGate(...))`.
`promote()` without a gate (and without `promotion_gate=` on the registry) stays
ungated.

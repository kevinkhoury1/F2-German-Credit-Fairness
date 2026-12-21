# F2 — Small Groups, Wide Intervals

An academic MLOps audit of statistical uncertainty in German Credit fairness metrics. Four logistic-regression variants (`baseline`, `age`, `sex`, and `joint` equal-cell re-weighting) are trained and evaluated on 20 stratified 70/30 splits with Fairlearn `MetricFrame` and 1,000 paired bootstrap resamples per split, tracked and registered in MLflow, and explored through an interactive Streamlit dashboard. Everything runs on a laptop CPU with Docker Compose—no GPU or external service is needed.

## Quickstart with Docker Compose (Recommended)
Run the full MLflow server, 80-run experiment pipeline, report generator, and Streamlit dashboard with one command:

```bash
docker compose up --build
```

Services exposed once the pipeline finishes:
- **MLflow Tracking & Model Registry UI:** http://localhost:5001 (`german-credit-fairness` with aliases `baseline`, `age`, `sex`, `joint`; configurable via `MLFLOW_PORT`, defaulting to `5001` to avoid Windows/macOS port-5000 conflicts)
- **Streamlit Audit Dashboard:** http://localhost:8501 (configurable via `DASHBOARD_PORT`)

Run the full automated test suite inside Docker (verifying core math, outputs, live MLflow tracking/registry, and the Streamlit dashboard):

```bash
docker compose --profile test run --rm tests
```

Stop services cleanly:

```bash
docker compose down
```

## Local Python Setup (Optional, Python 3.11–3.12)
If running outside Docker, use Python 3.11 or 3.12 (`requirements.txt` pins `numpy==1.26.4` and `mlflow==2.19.0`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_experiments.py --smoke
python scripts/run_experiments.py
python -m pytest -v
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

In a second activated terminal:

```powershell
streamlit run demo/app.py
```

On Linux/macOS activate with `source .venv/bin/activate`. Windows users can also bootstrap with `powershell -ExecutionPolicy Bypass -File .\setup.ps1`. Reports can be regenerated without retraining via `python scripts/finalize.py --no-mlflow` (or without `--no-mlflow` when an MLflow store matching `outputs/run_manifest.csv` is active).

## Architecture and Files
| Path | Purpose |
| --- | --- |
| `docker-compose.yml`, `Dockerfile` | CPU-only reproducible stack (`mlflow`, `pipeline`, `dashboard`, `tests`) |
| `configs/experiment.yaml` | Central split, model, bootstrap, and power-analysis configuration |
| `data/raw/` | Original UCI `german.data`, `german.doc`, and SHA-256 `source.json` |
| `data/processed/` | Validated target and demographic columns |
| `src/credit_fairness/` | Data, preprocessing, re-weighting, fairness, bootstrap, power, tracking, experiments, and report modules |
| `scripts/` | Dataset download/checksum check, experiment runner, and report finalizer |
| `tests/` | Unit, edge-case, leakage, output-completeness, MLflow registry, and Streamlit dashboard tests |
| `outputs/` | Metrics, counts, predictions, gap/effect intervals, summaries, and `run_manifest.csv` |
| `reports/final_report.md` | Full answers to all project report questions backed by measured tables and figures |
| `reports/figures/` | 14 generated figures |
| `reports/demo_script.md` | 6-minute presentation walkthrough and defense notes |
| `MODEL_CARD.md` | Model details, intended use, fairness metrics, and limitations |
| `demo/app.py` | Interactive Streamlit fairness & sample-size dashboard |
| `mlflow/` | Local SQLite DB and artifact store mounted by Docker Compose (ignored by Git) |

Pipeline flow: validated UCI data → stratified 70/30 splits (20 fixed seeds) → training-only preprocessing and equal-cell re-weighting → held-out predictions → 1,000 paired bootstrap resamples → MLflow tracking & model registry → generated report, model card, figures, and Streamlit dashboard.

## Statistical Decisions
- Good credit (`original_target == 1`) is the favorable positive class (`1`); bad credit (`2`) is `0`.
- Age `< 25` is `under_25`; age `>= 25` is `25_and_over`. `A92`/`A95` map to `women` (note `A95` has 0 rows in UCI German Credit) and `A91`/`A93`/`A94` to `men`.
- Raw `age`, `personal_status`, and all derived sensitive columns are excluded from model predictors ("fairness through unawareness"); correlated proxy features can still persist.
- Equal-cell weights use $w = N / (K \cdot n_{\text{cell}})$ so every observed `(group, label)` combination gets the exact same total training weight (`700/4 = 175.0` for age/sex; `700/8 = 87.5` for joint). This also shifts the effective training class prior from 70/30 to 50/50.
- Bootstrap resampling is stratified within each demographic group and paired across models (`1,000` replicates; intervals require `>= 950` valid replicates). Overlapping repeated splits measure split sensitivity rather than independent studies.

## Key Results Summary
- **Single-split baseline (seed 42):** Accuracy `74.0%`, ROC-AUC `0.772`. All 6 baseline 95% gap intervals include zero (`age_group` TPR gap `-0.144`, 95% CI `[-0.325, +0.024]`).
- **20-split sensitivity (seeds 42–61):** 5 of 6 baseline gap metrics flip sign across splits (`age_group` FPR spans `-0.201` to `+0.226`); `age_group` selection rate excludes zero in `40%` of splits and `age_group` TPR is negative in `20/20` splits (`25%` excluding zero).
- **Equal-cell re-weighting:** Joint re-weighting lowers every group's approval rate, TPR, and FPR (accuracy `70.7%`, ROC-AUC `0.739`, balanced accuracy improves `0.662 → 0.683`). Across all 20 splits and all 3 mitigated variants, **0/360** paired mitigation effect intervals are strictly above zero—re-weighting does not establish a reliable gap reduction beyond uncertainty. On seed 42, `age`-only re-weighting widens `age_group` FPR gap to `+0.300` (CI `[+0.071, +0.526]`).
- **Audit sample size for a 0.10 TPR gap (`alpha=0.05`, `power=0.80`):** Representative `0.70 vs 0.80` requires `294` positives/group (`3,341` audit applicants for age / `1,463` for sex under conservative equal allocation, or `1,819` / `1,000` under exact unequal allocation). Worst-case `0.45 vs 0.55` requires `392` positives/group (`4,455` / `1,951` equal; `2,535` / `1,369` unequal).

## Data Attribution
Hans Hofmann, *Statlog (German Credit Data)*, UCI Machine Learning Repository, CC BY 4.0: https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data .

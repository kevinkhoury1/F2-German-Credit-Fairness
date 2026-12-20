# F2 — Small Groups, Wide Intervals

An academic audit of uncertainty in German Credit fairness metrics. Four logistic-regression variants are evaluated on 20 stratified 70/30 splits with 1,000 paired bootstrap replicates: baseline, age, sex and joint equal-cell re-weighting. No GPU, paid service or external infrastructure is needed.

## Setup
Python 3.11 is tested. Run commands from this repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/download_data.py
```

On Linux/macOS activate with `source .venv/bin/activate` instead. Windows users can also run `powershell -ExecutionPolicy Bypass -File .\setup.ps1`. Subsequent dataset loads use the validated cache without network access. SQLAlchemy is explicitly pinned for compatibility with MLflow 2.19.

## Execute
```powershell
python -m pytest -v
python scripts/run_experiments.py --smoke
python scripts/run_experiments.py
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```
In a separate activated terminal:
```powershell
streamlit run demo/app.py
```
Smoke runs use a separate experiment and output directory. Full runs create 80 model runs and four primary registry versions. Re-running creates new MLflow runs/versions and replaces output tables; it does not delete old tracking history. The manifest identifies the latest execution. Dashboard controls read saved artifacts without retraining.

## Architecture and files
| Path | Purpose |
| --- | --- |
| configs/experiment.yaml | Central split, model, bootstrap and power settings |
| data/raw/ | Original UCI data, documentation, source and checksum |
| data/processed/ | Validated target and demographic columns |
| src/credit_fairness/ | Data, preprocessing, weights, metrics, bootstrap, power, tracking, experiments and report modules |
| scripts/ | Download and experiment entry points |
| tests/ | Hand-calculated, edge-case, pairing, leakage and integration checks |
| outputs/ | Final metrics, counts, predictions, effects, summaries and run manifest |
| reports/final_report.md | Research questions and actual measured results |
| reports/figures/ | 14 figures |
| reports/demo_script.md | Six-minute walkthrough and implementation defense |
| MODEL_CARD.md | Model details, intended use, fairness results and limitations |
| demo/app.py | Interactive Streamlit audit |
| mlflow/ | Local SQLite tracking database and model artifacts (ignored by Git) |

The flow is validated data → stratified split → training-only preprocessing and weighting → held-out predictions → paired uncertainty audit → MLflow and structured results → generated report and dashboard.

## Statistical decisions
Good-credit risk is the favorable positive class. Age 25 belongs to the older group. A92/A95 map to women and A91/A93/A94 to men per assignment. Raw age and personal status and all derived sensitive columns are excluded from predictors. This does not remove proxy information.

Equal-cell weights are N/(K*n_cell), not the alternative independence weighting formula. Undefined rates remain missing. Bootstrap intervals require at least 950 valid replicates. Row resampling is stratified by demographic group and paired across model predictions. Direct signed gap intervals and paired absolute-gap reductions address uncertainty. Tests do not tune models. Overlapping random splits describe robustness, not independent statistical replication. Multiple comparisons are exploratory without multiplicity adjustment.

## Results and limitations
The executed seed-42 baseline achieved 74.0% accuracy and 0.772 ROC-AUC; joint re-weighting achieved 70.7% accuracy and 0.739 ROC-AUC. Joint weighting reduced the age TPR absolute gap by 0.0426, but its paired 95% interval was [-0.0998, 0.1325]. All six primary baseline gap intervals included zero. Across the 20 splits, joint weighting reduced the age TPR gap in 12/20 splits and the sex TPR gap in 9/20; no joint-mitigation effect interval was entirely above zero. Mitigation is therefore not established as a reliable improvement by this audit.

Detecting TPRs of 0.70 versus 0.80 requires 294 actual positive-label applicants per group: approximately 3,341 total applicants for age or 1,463 for sex at observed proportions. The conservative 0.45 versus 0.55 scenario requires 392 positives per group, or approximately 4,455 / 1,951 total applicants respectively.

The generated report and MODEL_CARD contain measured results; outputs/sample_size_analysis.csv contains power calculations and outputs/mitigation_summary.csv measures robustness. Interpret each fairness metric separately. Historical labels, limited sex coding, small subgroups and lack of external validation preclude real lending or compliance use. A zero-containing interval does not establish fairness. MLflow integer signatures assume the validated no-missing-data input schema.

The tested complete environment is captured in requirements-lock.txt. Use `python -m pip install -r requirements-lock.txt` to reproduce transitive versions. Reports can be regenerated and run figures attached without training using `python scripts/finalize.py`. Automated results are saved in reports/test_results.xml. Assignment traceability is in reports/acceptance_checklist.md. Git is initialized in the F2 folder. Files are currently untracked; no initial commit has been created.

## Data attribution
Hans Hofmann, Statlog (German Credit Data), UCI Machine Learning Repository, CC BY 4.0. https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data . The original categorical dataset is cached; no synthetic data are substituted. A tiny synthetic example was used only for environment readiness checking, outside the final experiment.

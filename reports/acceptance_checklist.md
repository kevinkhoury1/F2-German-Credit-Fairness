# ESIB MLOps F2 Requirements Traceability

Maps each requirement of project **F2 — German Credit Fairness** to its implementation and verification artifacts.

| Requirement | Implementation & Evidence |
| --- | --- |
| Laptop CPU + Docker Compose | `Dockerfile`, `docker-compose.yml` (`mlflow`, `pipeline`, `dashboard`, `tests`), `.dockerignore` |
| Fairlearn (`MetricFrame`) library | `requirements.txt` (`fairlearn==0.12.0`), `src/credit_fairness/fairness.py` (`metric_frame`), `src/credit_fairness/bootstrap.py`, `tests/test_core.py` (`test_fairlearn_metric_frame`) |
| Common req: Per-group metrics & group sizes logged in MLflow for every model version | `src/credit_fairness/tracking.py`, `tests/test_outputs.py` (`test_tracking_registry`), MLflow model `german-credit-fairness` versions 1–4 (`baseline`, `age`, `sex`, `joint`) |
| Common req: Model card Fairness section (definition & why, per-group results, mitigation & cost) | `MODEL_CARD.md` (`## Fairness` subsections generated from measured tables in `report.py`) |
| Common req: Deliverables (repo, model card, report with figures, demo) | Repository, `MODEL_CARD.md`, `reports/final_report.md` + 14 figures, `demo/app.py` (Streamlit at `http://localhost:8501`) + `reports/demo_script.md` |
| Official UCI Statlog German Credit dataset | `scripts/download_data.py`, `data/raw/german.data` (LF SHA-256 verified against `data/raw/source.json`), `.gitattributes` |
| Sensitive attributes (`age < 25` vs `>= 25`; `A92`/`A95` women) & good/bad target | `src/credit_fairness/data.py` (`derive`, `load_data`), `tests/test_core.py` (`test_encoding_boundary`, `test_real_data_and_checksum`) |
| Stratified 70/30 split, fixed seed | `configs/experiment.yaml`, `src/credit_fairness/experiments.py` (`primary_seed: 42`), `outputs/partition_counts.csv` |
| Logistic regression model registered in MLflow | `src/credit_fairness/preprocessing.py`, `src/credit_fairness/tracking.py`, MLflow registered model `german-credit-fairness` (aliases `baseline`, `age`, `sex`, `joint`), reload verified in `outputs/run_manifest.csv` |
| Per-group selection rate, TPR, FPR with 95% bootstrap CI (1,000 resamples) + group sizes & positive counts | `src/credit_fairness/fairness.py`, `src/credit_fairness/bootstrap.py`, `outputs/per_group_metrics.csv`, `outputs/fairness_gaps.csv`, `reports/figures/03_baseline_rates.png`, `reports/figures/05_gaps.png` |
| Equal-cell re-weighting + before/after per-group comparison with intervals | `src/credit_fairness/reweighting.py` ($w = N/(K \cdot n_{\text{cell}})$), `outputs/runs/*/weights.csv`, `outputs/mitigation_effects.csv`, `reports/final_report.md` Section 3, `reports/figures/04_joint_rates.png`, `06_effects.png`, `07_weights.png`, `09_tradeoffs.png`, `demo/app.py` Mitigation tab |
| Repeated splits (whole pipeline on 20 random splits) | `configs/experiment.yaml` (`seeds: 42..61`), `outputs/repeated_split_summary.csv`, `outputs/mitigation_summary.csv`, `reports/figures/08_splits.png`, `demo/app.py` Repeated Splits tab |
| Report Q1: Which gaps exceed intervals vs noise | `reports/final_report.md` Section 1 + Figures `03_baseline_rates.png`, `05_gaps.png`, `14_denominators.png` |
| Report Q2: Gap variation across 20 splits & single-split conclusions | `reports/final_report.md` Section 2 + `outputs/primary_representativeness.csv` + Figure `08_splits.png` |
| Report Q3: Re-weighting reduction vs uncertainty & sample size for 0.10 TPR gap | `reports/final_report.md` Sections 3–4 + `src/credit_fairness/power_analysis.py` + `outputs/sample_size_analysis.csv` + Figures `06_effects.png`, `10_power.png` |
| Dashboard & Model Card | `demo/app.py` (Streamlit), `MODEL_CARD.md`, `reports/demo_script.md` |
| Automated tests & verification | `tests/test_core.py`, `tests/test_outputs.py`, `reports/test_results.xml`, `reports/verification.json` |

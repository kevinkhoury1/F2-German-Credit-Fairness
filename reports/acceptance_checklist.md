# Assignment traceability

This maps all 32 sections of the supplied brief to implementation and verification. Final measured execution status is recorded in verification.json after the full run.

| Brief sections | Evidence |
| --- | --- |
| 1–3: scope, context and mandatory stack | README.md, requirements.txt, CPU logistic-regression pipeline; Git initialization verified |
| 4–5: official data, validation, target and groups | scripts/download_data.py; src/credit_fairness/data.py; raw source.json and german.doc; processed dataset |
| 6: EDA | outputs/dataset_counts.csv; figures 01, 02, 11, 12, 13 |
| 7: primary and 20 repeated splits | configs/experiment.yaml; experiments.py; partition_counts.csv; per-run training IDs and test predictions |
| 8: train-only preprocessing and logistic regression | preprocessing.py; test_core.py pipeline test |
| 9: four model variants | reweighting.py VARIANTS; run_manifest.csv |
| 10: performance and predictions | evaluation.py; performance_metrics.csv; per-run predictions.csv and confusion_matrix.json |
| 11–13: definitions, denominators, signed/absolute gaps | fairness.py; per_group_metrics.csv; fairness_gaps.csv |
| 14: 1,000 bootstrap resamples, gap intervals and invalid cases | bootstrap.py; configuration.json; tests; figure 14 |
| 15: equal-cell re-weighting and diagnostics | reweighting.py; per-run weights.csv; MLflow weight min/max/mean/effective sample size; figure 07 |
| 16: paired mitigation effect and costs | bootstrap.py audit; mitigation_effects.csv; performance_metrics.csv; figure 06 |
| 17: dependent repeated-split robustness | repeated_split_summary.csv; mitigation_summary.csv; primary_representativeness.csv; figure 08 |
| 18: sample size and conversion to total applicants | power_analysis.py; sample_size_analysis.csv; figure 10 |
| 19: all model tracking and artifacts | tracking.py; mlflow/mlflow.db; outputs/run_manifest.csv; test_tracking_registry |
| 20: registry and successful reload | primary registry versions and aliases; registry_load_verified in manifest |
| 21: required figures | reports/figures/01 through 10, plus supplementary 11 through 14 |
| 22: dedicated model card and fairness section | MODEL_CARD.md |
| 23: actual-result report, all four research questions | reports/final_report.md; generated from experiment tables; editable Markdown (PDF optional and not generated) |
| 24: dashboard, controls, saved-result loading | demo/app.py; Streamlit AppTest |
| 25–26: modular repository and live configuration | src/credit_fairness; configs/experiment.yaml; pyproject.toml |
| 27: meaningful tests and final checks | tests/test_core.py; tests/test_outputs.py; verification.json |
| 28: installation and executable commands | README.md; setup.ps1 |
| 29: 5–7 minute walkthrough and oral defense | reports/demo_script.md |
| 30–32: execution, final acceptance and handoff | experiment_run.log; verification.json; final response |

## Git status
The user initialized Git in F2, and the repository root and ignore rules were verified. Files are currently untracked; no initial commit has been created. MLflow storage is machine-local and ignored by Git; rerun experiments to rebuild it on another machine.

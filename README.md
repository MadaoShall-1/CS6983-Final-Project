# Seattle Permit Planner

CS 6983 Practical AI final project (Shuhuan Ye, Junzhe Xu, Qi Zhou, Songze Zhu).
A Streamlit app that will estimate how many calendar days a Seattle building
permit may take from SDCI's acceptance of a complete application to issue,
with an 80% prediction interval, and show similar past permits.

Status: data cleaning (phase 1), feature selection (phase 2), model selection
(phase 3: gradient boosting, validation MAE 65.2 days) and phase 4 are done.
Phase 4 covered the 80% interval, the same-day probability, a single test run
and the deployed model in `models/`. On the test year (5,585 permits) the model's
MAE is 52.7 days, against 55.4 for the best lookup and 69.1 for type × use
medians. The 80% interval covers 83.9% of test permits, mean width 232 days.
Both numbers are somewhat optimistic because the most recent permits have
short follow-up (see `docs/data_investigation_log.md` section 10). The app
(phase 5) is next; see `docs/project_schedule.md`.

## Setup (Windows PowerShell, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Reproduce

```powershell
.venv\Scripts\python src\check_dataset.py      # ~20 s; read-only checks behind every number in docs/
.venv\Scripts\python src\clean.py              # ~20 s; writes data/processed/, checks counts against the checks
.venv\Scripts\python src\window_experiment.py  # ~1.5 min; training start year 2015 / 2019 / 2021, validation only
.venv\Scripts\python src\feature_experiment.py # ~6 min; phase 2 feature selection, validation only
.venv\Scripts\python src\train.py              # ~3.5 min; phase 3 model comparison and tuning, validation only
.venv\Scripts\python src\analyze_selection.py  # ~1 min; analysis of the chosen model on validation
.venv\Scripts\python src\validate_uncertainty.py  # ~2.5 min; phase 4 interval + same-day classifier, validation only
.venv\Scripts\python src\evaluate_test.py --dry-run  # ~1 min; rehearsal of the test run without test rows
.venv\Scripts\python src\analyze_test.py       # ~10 s; test vs validation wait distributions, censoring
```

`src\evaluate_test.py` without `--dry-run` is the single test run. It has been
run once and refuses to run again while `reports\final\test_manifest.json`
exists; the manifest records the SHA-256 of every script, input and output.

`src\download_snapshot.py` downloaded the frozen snapshot; it does not need to
be run again (`clean.py` stops if the snapshot's SHA-256 changes).

## Layout

| Path | Contents |
|---|---|
| `data/raw/snapshot_2026-11-18/` | Frozen full snapshot (41 columns) + `snapshot_info.json` (SHA-256, official field definitions) |
| `data/processed/` | `permits.csv.gz` (cleaned applications, rule features, splits), `issuance_audit.csv`, `clean_summary.json` |
| `src/config.py` | Paths, split dates, seed |
| `src/features.py` | Feature rules, fitted steps (ZIP fill, rare-level pooling), feature whitelist, `load_permits()` |
| `src/clean.py` | Cleaning + splits |
| `src/check_dataset.py` | Read-only dataset checks |
| `src/evaluation.py` | Shared fixed-parameter HGB, error segments, project-grouped bootstrap |
| `src/window_experiment.py` | Training start-year experiment |
| `src/feature_experiment.py` | Phase 2 feature selection (selected inputs: `features.SELECTED_CATS` / `SELECTED_NUMS`) |
| `src/train.py` | Phase 3: baselines + Ridge, kNN, tree, random forest, gradient boosting tuned on validation (`--quick` for a smoke test) |
| `src/analyze_selection.py` | Phase 3 analysis: bias, segment errors, gain over the lookup, permutation importance, tuning surface |
| `src/intervals.py` | Continuous CQR on the log1p scale (phase 4 kept it only as a diagnostic) |
| `src/final_models.py` | Phase 4 shared code: quantile models on jittered waits, whole-day CQR, same-day classifier, metrics, deployed bundle (`load_bundle`, `make_input`, `predict`) |
| `src/validate_uncertainty.py` | Phase 4 tuning and calibration on validation; writes `reports/final/frozen_config.json` |
| `src/evaluate_test.py` | Phase 4 single test run + saving the deployed model |
| `src/analyze_test.py` | Phase 4 post-test check: wait distributions and censoring |
| `src/download_snapshot.py` | Downloads the snapshot (already done) |
| `reports/data_checks/` | Dataset checks and the 10-31 vs 11-18 snapshot comparison |
| `reports/experiments/` | Start-year and feature-selection experiment results |
| `reports/model_selection/` | Phase 3 score table, tuning log, segment errors, chosen model (`selection.json`) |
| `reports/final/` | Phase 4 validation results, frozen settings, test results, test manifest, dry-run rehearsal |
| `models/` | Deployed bundle `permit_planner.joblib` (point model, quantile models + CQR offsets, same-day classifier, fitted preprocessing) and `model_info.json` |
| `docs/data_dictionary.md` | Field definitions and processed columns |
| `docs/lecture_methods_for_data_processing.md` | Course methods (lecture + page) for each processing step |
| `docs/data_investigation_log.md` | What was checked, found and decided (report draft) |
| `docs/data_cleaning_record.md` | Cleaning steps in order, rows affected, output checksums (phase 1 archive) |
| `docs/project_schedule.md` | Project phases |
| `agent.md` | Project notes |

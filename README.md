# Seattle Permit Planner

CS 6983 Practical AI final project (Shuhuan Ye, Junzhe Xu, Qi Zhou, Songze Zhu).

A Streamlit app for Seattle homeowners planning a renovation. From a few facts
about the project (permit type, use, estimated cost, ZIP, application date,
review path) it estimates how many **calendar days** a building permit may take
**from SDCI's acceptance of a complete application to issue**. The app gives
an 80% prediction interval and the chance of same-day issue, and shows similar
past permits. The wait counts from acceptance, so screening and corrections
before acceptance are not included.

Data: City of Seattle Building Permits (dataset `76t5-zqzr`), a frozen
41-column snapshot (194,330 rows; rows last updated 2026-11-17).

- **App:** https://seattle-permit-planner.streamlit.app/ (or run it locally
  or with Docker, see below)
- **Final report:** [`Final Report.pdf`](Final%20Report.pdf) (LaTeX sources
  and build in `report/`); one-page AI-use statement:
  [`report/ai_use_statement.md`](report/ai_use_statement.md)
- **Slides:** [`presentation/Seattle_Permit_Planner.pptx`](presentation/Seattle_Permit_Planner.pptx)

## Project phases

| Phase | Content | Status |
|---|---|---|
| 0 Data understanding | Official field definitions, frozen snapshot, two-snapshot comparison, read-only checks, training start year | Done |
| 1 Cleaning and feature rules | Cleaning code, processed data, data dictionary | Done (teammate code review pending) |
| 2 Feature selection | Which inputs the model may use (validation only) | Done: 10 inputs frozen |
| 3 Model comparison and tuning | Baselines and five model families (validation only) | Done: gradient boosting chosen |
| 4 Intervals, same-day probability, test | 80% interval, same-day classifier, single test run, deployed model | Done |
| 5 App | Streamlit form, estimate, similar permits, historical views, Docker image | Done: core case checked in a fresh environment and in Docker |
| 6 Freeze and presentation | Code freeze, number checks, slides, rehearsal | Done: presented in class; app deployed on Streamlit Community Cloud |
| 7 Final report | Draft, peer review, AI-use disclosure | Done: `report/main.pdf`, revised after the presentation feedback |

Task lists: `docs/project_schedule.md`. Everything checked, found and decided,
with the evidence: `docs/data_investigation_log.md` (sections in brackets
below).

## Methods in the completed phases

Course methods come first (lecture and page for each step in
`docs/lecture_methods_for_data_processing.md`). Methods from outside the course
are marked *(outside the course)*.

### Phase 0: understand the data before modeling (sections 2–4)

- Read the dataset's official field definitions. `AppliedDate` is the date
  SDCI accepted a *complete* application, which defines the target. The
  description and cost are officially "subject to change" before issue.
- Compared two snapshots taken 18 days apart and measured how often a field
  is filled at each review stage. As a result, every field filled after
  acceptance (zoning, review times, contractor, …) is excluded. Review-path
  keywords changed for only 0.14% of permits in review.
- Found the facts the later phases rest on:
  - The target is very skewed (median 33 days, 95th percentile 384) and 31%
    of permits are issued the same day.
  - Waits changed regimes in 2020: same-day share fell from ~37% to ~10% and
    the median rose from ~39 to ~55 days.
  - Recent applications are right-censored: 95.4% of eventual issues happen
    within 540 days.
  - A blank cost means "not recorded", which is not the same as $0. This was
    found only after splitting by type × era, and it corrected an earlier
    misreading.
- Training start year experiment (2015 / 2019 / 2021): models with an era
  feature do best from 2015.

### Phase 1: cleaning and feature rules (section 7)

- `src/clean.py` checks the snapshot's SHA-256, drops invalid dates (148,111
  applications kept: 139,178 issued, 4,310 terminated, 4,623 still open) and
  removes text SDCI adds after the outcome ("closed as incomplete", …).
- Target `wait_days` = issue date − acceptance date, for issued permits only.
  Still-open applications are missing not at random, so the model covers
  permits that are eventually issued.
- Chronological split by acceptance date:

  | Split | Accepted | Issued permits |
  |---|---|---|
  | train | 2015-01 to 2023-06 | 60,922 |
  | val | 2023-07 to 2024-06 | 5,162 |
  | test | 2024-07 to 2025-06 | 5,585 |

  Applications from 2025-07 on are excluded because their follow-up is too
  short.
- Rule features (`src/features.py`):
  - three-state `CostStatus` (positive / zero / not recorded) and log10 cost
  - `Era` (≤2019 / 2020 / 2021+)
  - review-path flags (STFI / "per plan") from the description
  - `ProjectGroup` (same address, same day), used for grouped CV and the
    bootstrap
- Steps fitted on training rows only:
  - missing or inconsistent ZIPs are filled from the nearest permit by
    coordinates (hot-deck)
  - categories with fewer than 30 rows are pooled
  - missing costs are filled with the group median (used by the app)
- A whitelist (`features.check_features`) rejects any model input that is not
  known at acceptance.

### Phase 2: feature selection on validation (section 8)

- Wrapper method with backward elimination. The model (a fixed gradient
  boosting model) stays the same and only the feature groups change. Each
  configuration is compared with a reference using a project-grouped paired
  bootstrap (1,000 resamples). The decision rules were set before running.
- Results:
  - The review path matters most: removing it costs **+7.0 days** of MAE.
  - Cost helps (+1.5 days without it).
  - Exact coordinates add nothing beyond ZIP.
  - Dropping the dependent-building flag and the application month made the
    model better.
  - Description keywords and TF-IDF were 0.4–0.7 days better. They are left
    out because a homeowner cannot write an SDCI-style description, and
    descriptions change before issue.
- **Frozen inputs (10)**, all available from the app form: `PermitType`,
  `PermitClass`, `Zip`, `Era`, `CostStatus`, `LogCost`, `AppliedYear`,
  `ZipImputed`, `kw_stfi`, `kw_per_plan`.

### Phase 3: model comparison and tuning on validation (section 9)

- Baselines:

  | Baseline | Prediction |
  |---|---|
  | B0 | training mean |
  | B1 | training median |
  | B2 | median of PermitType × PermitClass |
  | B3 | B2 × review path (what "similar permits" in the app does) |

- Model families:
  - Ridge on log1p(wait) with one-hot, z-scores and interactions
  - kNN
  - decision tree
  - random forest
  - HistGradientBoosting (HGB) with absolute-error loss, so it predicts the
    conditional median that MAE rewards *(gradient boosting for regression
    is outside the course)*
- Each family was tuned on the validation year. Grids were widened where the
  best value sat on an edge. Stochastic models were averaged over 3 seeds.
  Selection rule: lowest validation MAE.
- 5-fold CV inside the training years (grouped by project, stratified by
  type), used only to see the spread.
- **Chosen model:** HGB with absolute-error loss, `max_leaf_nodes=127`,
  `min_samples_leaf=400`, `l2_regularization=1.0`.
- Analysis on validation (section 9.1):
  - no overfitting (train MAE 65.1, val 64.9)
  - permutation importance: review path > type > cost
  - the gain over B3 comes almost entirely from plan-review permits and new
    construction; waits over a year are almost always underestimated

### Phase 4: interval, same-day probability, single test run (section 10)

**80% interval** *(quantile regression and conformal calibration are outside
the course)*:
- Quantile HGB for q = 0.1 and 0.9 with the same 10 inputs.
- Fitted on the raw days, the q = 0.1 model predicted 0 for every permit. Its
  starting value is already the minimum, so every gradient was identical. The
  quantile models are therefore fitted on wait + U[0, 1) ("jitter") and read
  back as whole days.
- Conformalized quantile regression (CQR) on the log1p scale, done on the
  **whole-day** bounds the app shows. Done on continuous bounds, it excluded
  every same-day permit.
- Calibrated separately per review path (STFI / plan review / not stated), by
  a rule set before the run. One global offset gave STFI 88.5% and plan
  review 76.1%.
- The quantile models are fitted on train only and calibrated on val, which
  is never used to fit them.

**Same-day classifier:** HGB classifier with the same inputs, no resampling
(class imbalance ~10%). Settings chosen by validation Brier score *(outside
the course)*. Evaluated with ROC-AUC and precision-recall.

**Single test run:**
- Every setting and the full evaluation plan were written down before the
  test set was opened (log section 10.3). The run was rehearsed on
  train/validation data only.
- Point model and classifier refitted on train + val; quantile models kept
  on train only.
- `src/evaluate_test.py` ran once. Its manifest records the SHA-256 of every
  script, input and output, and the script refuses to run again.
- Uncertainty: 95% intervals from a project-grouped bootstrap (1,000
  resamples), with paired differences against the baselines.
- Nothing was changed after seeing the test results.

## Results

### Validation (phase 3; 5,162 permits, applied 2023-07 to 2024-06)

| Model | Val MAE (days) |
|---|---|
| **HGB, absolute-error loss (chosen)** | **65.2** |
| Random forest | 65.6 |
| HGB, log1p target | 66.1 |
| Ridge | 66.7 |
| kNN (k = 400) | 66.7 |
| Decision tree | 66.9 |
| B3 type × use × review path median | 68.5 |
| B2 type × use median | 81.1 |
| B1 training median | 94.0 |
| B0 training mean | 109.7 |

Every model is significantly worse than the chosen HGB (paired bootstrap).
Grouped 5-fold CV inside the training years: 67.0 ± 1.0.

80% interval on validation: 80.7% coverage, mean width 223 days.

Same-day classifier on validation: ROC-AUC 0.854, Brier 0.0725.

### Test (phase 4, run once; 5,585 permits, applied 2024-07 to 2025-06)

**Point estimate**

| Model | MAE (95% CI) | RMSE | MAE on log1p scale | Median abs. error |
|---|---|---|---|---|
| **HGB (deployed, train + val)** | **52.7** (50.5–55.1) | 96.2 | 0.76 | 24.7 |
| B3 type × use × review path median | 55.4 (53.1–58.0) | 97.2 | 0.79 | 29.0 |
| B2 type × use median | 69.1 (66.6–71.8) | 111.6 | 1.35 | 36.0 |
| B1 training median | 82.9 (79.8–86.2) | 131.1 | 1.53 | 44.0 |
| B0 training mean | 94.0 (91.9–96.4) | 121.1 | 1.64 | 89.8 |

- HGB − B3 = −2.7 days (−3.6 to −1.9); HGB − B2 = −16.4 days (−17.7 to
  −15.4). Both are significant.
- MAE is 44% below the mean baseline.

| Segment (MAE, days) | Permits | HGB | B3 | B2 |
|---|---|---|---|---|
| Core case: residential addition/alteration | 2,890 | 37.3 | 38.0 | 59.0 |
| Same-day issue | 529 | 12.3 | 12.9 | 35.7 |
| New construction | 926 | 85.4 | 96.0 | 99.5 |
| STFI review path | 1,706 | 10.5 | 10.4 | 29.4 |
| Plan review | 3,697 | 72.5 | 76.6 | 88.2 |
| Actual wait > 365 days | 248 | 303.3 | 302.3 | 319.5 |
| Test first half (2024-07 to 12) | 2,816 | 57.0 | 59.9 | 74.7 |
| Test second half (2025-01 to 06) | 2,769 | 48.2 | 50.8 | 63.4 |

**80% interval**

| | Coverage (95% CI) | Below lower | Above upper | Mean width | Median width |
|---|---|---|---|---|---|
| All test permits | **83.9%** (83–85%) | 6.7% | 9.4% | **232 days** | 231 days |
| STFI | 80.9% | 1.4% | 17.8% | 15 days | 10 days |
| Plan review | 85.1% | 9.2% | 5.7% | 335 days | 311 days |
| Core case | 85.6% | 3.6% | 10.8% | 151 days | 135 days |
| Actual wait > 365 days | 53.2% | 0% | 46.8% | 462 days | 448 days |

Every cost band and every permit type with at least 100 test permits is
covered at 80% or more.

**Same-day probability**

| | ROC-AUC | Average precision | Brier |
|---|---|---|---|
| HGB classifier (deployed) | 0.870 | 0.311 | 0.0698 |
| Same-group share lookup | 0.866 | 0.300 | 0.0692 |
| Constant rate | 0.5 | 0.095 | 0.0858 |

Test same-day share: 9.5%. Mean predicted: 8.9%.

**Example: the core case.** A $30,000 single-family addition/alteration in
ZIP 98122, applied in July:

| Review path | Estimate | 80% interval | Same-day chance |
|---|---|---|---|
| STFI | 1.5 days | 0–18 days | 36% |
| Plan review | 89 days | 22–358 days | 0.5% |

### What the numbers mean, and their limits

- **The model beats the lookups mainly for plan-review permits and new
  construction.** For STFI permits and typical home renovations, the
  "similar permits" lookup is almost as good.
- **Test numbers are optimistic.** The test year has fewer very long waits
  than validation, so its MAE (52.7) is lower than validation's (65.2). Part
  of this is a real speed-up: 87% of test applications were issued within a
  year, against 85% in validation. Part is censoring: the second half has
  only 505–685 days of follow-up. If all 479 still-open test applications
  end up issued after their upper bound, interval coverage drops to 77.3%.
  Model-vs-baseline comparisons are paired on the same permits and are not
  affected.
- **Long waits are not predictable from what is known at acceptance.** Waits
  over a year are almost always underestimated, and only half fall inside
  the interval.
- **STFI intervals are narrow, but about 1 in 6 STFI permits takes longer
  than the upper bound.** Almost all STFI misses are above the upper bound.
- **The same-day classifier ranks permits well (AUC 0.87) but adds little
  over the same-group share.** Among the 10% of permits with the highest
  predicted chance, about a third (33%) were actually issued the same day.

## Running with Docker

The image holds the app and everything the scripts in `src/` need: the frozen snapshot, the
processed data, the deployed model and `reports/`. It uses Python 3.12.7 and the versions pinned in
`requirements.txt`, so nothing needs to be installed except Docker (Docker Desktop must be running).
The commands are the same in PowerShell, on macOS and on Linux.

```bash
docker compose up --build
```

Then open http://localhost:8501. Ctrl+C stops the app; `docker compose down` removes the container.
Without Compose:

```bash
docker build -t permit-planner .
docker run --rm -p 8501:8501 permit-planner
```

To check the app in the container without a browser (about 15 s; exit code 0 means all checks
passed):

```bash
docker compose run --rm app python app/check_app.py
```

Any script in `src/` runs the same way, e.g. `docker compose run --rm app python src/check_dataset.py`.
What a script writes stays in that container, which `--rm` deletes afterwards. The image always
keeps the committed files.

- The container runs on Seattle time (`TZ=America/Los_Angeles`), so the form's default acceptance
  date is today's date in Seattle.
- Checked on 2026-12-01 (Windows, Docker Desktop 28.5, linux/amd64): the image builds in about a
  minute and is 1.15 GB. `app/check_app.py` passes in the container with the same numbers as
  outside it. The SHA-256 of the snapshot, `permits.csv.gz` and the model match the recorded values.
- Re-running `src/clean.py` in the container gives the same table (148,111 rows × 54 columns), but
  the new `permits.csv.gz` has a different SHA-256. The committed file was written on Windows, where
  pandas ends lines with CRLF. Also, 5 `LogCost` values differ in the last digit (`log10` rounding in
  a different math library). The image uses the committed file, so the app and the model are not
  affected (log section 11.8).

## Running the app

```powershell
.venv\Scripts\streamlit run app\streamlit_app.py
```

On macOS:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

To keep it reachable from this computer only, add `--server.address localhost`. The address is not
set in `.streamlit/config.toml`, because Streamlit Community Cloud reads that file too.

It opens at http://localhost:8501 with two tabs:

- **Estimate**: the form (permit type, building use, cost or "I don't know", ZIP, expected
  acceptance date, review path: plan review / STFI / not sure). The results open with the estimate
  as a headline ("Typically issued around Mar 1, 2027", with the 80% range in dates) and a timeline
  of the likely issue date. Below that come the model's typical wait, the 80% range and the chance
  of same-day issue.
  - Below that are similar past permits: the type × use × review path lookup on applications
    accepted 2021-01 to 2025-06, with each project counted once. They come with their wait
    distribution and the share of similar applications that were never issued or are still in review.
  - "Not sure" shows the STFI and plan-review cases on one timeline.
  - Plan-review cards also split the wide range by rounds of review. A table shows, for the
    similar projects, the share that needed 1, 2, 3 or 4+ rounds and each group's typical wait. In the
    core case that is 2 rounds 57 days, 3 rounds 104 days and 4+ rounds 213 days. Rounds are known
    only after review, so they describe past permits and are not a model input (log sections 11.7, 12).
  - When the training data has fewer than 30 permits of the same type × use × review path, the
    model gives no estimate and only the similar permits are shown.
- **Explore past permits**: past permits filtered to the project in the form by default (or any
  filters): wait bands, yearly medians and counts, and the permits themselves.

The bottom of the page gives the data date, sample counts, source and limits. Model evaluation
results are in this README, the slides and the report, not in the app. Theme colors are in
`.streamlit/config.toml`.

To check the app without a browser (about 20 s):

```powershell
.venv\Scripts\python app\check_app.py
```

On macOS: `.venv/bin/python app/check_app.py`.

It fills in the core case ($30,000 single-family addition/alteration, ZIP 98122, accepted
2026-07-15) for each review path, with the cost known and not known. It then compares what the
page shows with the example predictions in `models/model_info.json`. It also checks the
review-rounds breakdown, which should appear on plan-review cards only, and renders both tabs.
On 2026-11-29 it passed in a fresh clone with a new virtual environment installed from
`requirements.txt`.

App rules and checks: `docs/data_investigation_log.md` section 11.

## Using the deployed model

```python
import sys; sys.path.insert(0, "src")
import final_models as F

bundle = F.load_bundle()   # models/permit_planner.joblib
row = F.make_input(bundle, "Addition/Alteration", "Single Family/Duplex",
                   30000, "98122", "2026-07-15", "plan review")   # cost=None if not known
F.predict(bundle, row)     # pred_days, lower_80, upper_80 (whole days), p_same_day
```

## Setup (Windows PowerShell, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Setup (macOS, Python 3.12)

With Python 3.12 installed (for example `brew install python@3.12`):

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Without Python 3.12, [uv](https://docs.astral.sh/uv/) can fetch it:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Use 3.12 rather than a newer Python: the pinned versions and the saved model in `models/` were made
with it. On macOS the commands below are the same with `.venv/bin/python` and `/` in paths
(e.g. `.venv/bin/python src/clean.py`). On 2026-12-01 `app/check_app.py` passed on macOS (Apple
silicon) with the uv setup.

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
.venv\Scripts\python src\analyze_review_cycles.py  # ~20 s; where plan-review time goes + rounds-head experiment, train/val only
.venv\Scripts\python src\build_review_rounds.py    # ~5 s; review rounds per permit for the app's breakdown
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
| `data/processed/` | `permits.csv.gz` (cleaned applications, rule features, splits), `issuance_audit.csv`, `clean_summary.json`, `review_rounds.csv.gz` (review rounds per permit, for the app's description only) |
| `src/config.py` | Paths, split dates, seed |
| `src/features.py` | Feature rules, fitted steps (ZIP fill, rare-level pooling, cost imputation), feature whitelist, `load_permits()` |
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
| `src/analyze_review_cycles.py` | Where plan-review time goes (rounds, City review, corrections) and whether predicted rounds help the wait model (validation only) |
| `src/build_review_rounds.py` | Writes `data/processed/review_rounds.csv.gz` for the app's review-rounds breakdown |
| `src/download_snapshot.py` | Downloads the snapshot (already done) |
| `reports/data_checks/` | Dataset checks and the two-snapshot comparison |
| `reports/experiments/` | Start-year and feature-selection experiment results |
| `reports/model_selection/` | Phase 3 score table, tuning log, segment errors, chosen model (`selection.json`) |
| `reports/final/` | Phase 4 validation results, frozen settings, test results, test manifest, dry-run rehearsal |
| `reports/review_cycles/` | `analysis.json`: plan-review time breakdown and the rounds-head experiment |
| `app/streamlit_app.py` | Phase 5 Streamlit app (page layout) |
| `app/planner.py` | App helpers without Streamlit: estimate, similar permits, historical tables, test-run numbers |
| `app/check_app.py` | Runs the app headless on the core case, compares it with `models/model_info.json` and checks the review-rounds breakdown |
| `Dockerfile`, `compose.yaml`, `.dockerignore` | Docker image of the app and the scripts (see Running with Docker) |
| `models/` | Deployed bundle `permit_planner.joblib` (point model, quantile models + CQR offsets, same-day classifier, fitted preprocessing) and `model_info.json` |
| `report/` | Final report: `main.pdf`, LaTeX sources (`main.tex`, `sections/`, `references.bib`), figures and `make_figures.py`, `ai_use_statement.md` |
| `presentation/` | Slides (`Seattle_Permit_Planner.pptx`) and the script that builds them (`build_deck.py`) |
| `docs/data_dictionary.md` | Field definitions, processed columns, model outputs |
| `docs/lecture_methods_for_data_processing.md` | Course methods (lecture + page) for each processing step |
| `docs/data_investigation_log.md` | What was checked, found and decided (report draft) |
| `docs/data_cleaning_record.md` | Cleaning steps in order, rows affected, output checksums (phase 1 archive) |
| `docs/project_schedule.md` | Project phases and task lists |
| `agent.md` | Project notes |

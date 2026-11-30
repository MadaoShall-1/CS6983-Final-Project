# Data dictionary

Source: City of Seattle Building Permits (dataset `76t5-zqzr`). Full 41-column
snapshot downloaded on 2026-11-18 (rows last updated 2026-11-17) by
`src/download_snapshot.py`, in
`data/raw/snapshot_2026-11-18/building_permits_full.csv.gz` (194,330 rows; its
SHA-256 and the official column definitions are in `snapshot_info.json`). The
proposal used an earlier 11-column snapshot of 2026-10-31; that file stays with
the proposal in `../output/seattle-permit-proposal/`.

## Processed data

Built by `src/clean.py` (its SHA-256 check stops the run if the snapshot
changed). Rules live in `src/features.py`; method choices in
`docs/lecture_methods_for_data_processing.md`; the investigation behind them in
`docs/data_investigation_log.md`.

| File (`data/processed/`) | Content |
|---|---|
| `permits.csv.gz` | One row per application with a valid AppliedDate (148,111 rows): outcome, target, follow-up, rule features, splits |
| `issuance_audit.csv` | Applications by applied year × PermitType × Outcome |
| `clean_summary.json` | Row counts at each step, cross-checked against `reports/data_checks/dataset_investigation.json` |
| `review_rounds.csv.gz` | Built by `src/build_review_rounds.py`, not by `clean.py`. One row per application in `permits.csv.gz` (148,111): `PermitNum` and `review_rounds` = raw `NumberReviewCycles` (integer; empty for 5,489 rows). Filled during review, so it is **never a model input**: the app uses it only to describe how many rounds similar past plan-review projects needed (`docs/data_investigation_log.md` sections 11.7 and 12) |

Rows dropped: 46,204 without a valid AppliedDate (including 21 with the 1900
placeholder) and 15 issued before they were applied for.

**Label-side columns (never model inputs)**

| Column | Definition |
|---|---|
| `PermitNum` | Permit ID. Never a feature, never scaled |
| `AppliedDate`, `IssuedDate` | YYYY-MM-DD |
| `Outcome` | `issued` (139,178) / `terminated` (4,310: Canceled, Withdrawn, Expired, Denied, Closed, or Completed without an issue date) / `open` (4,623: still in review; their wait is missing not at random) |
| `wait_days` | Target: IssuedDate − AppliedDate in calendar days, issued rows only (see "Target" below) |
| `followup_days`, `followup_ge_min` | Days from AppliedDate to the data date 2026-11-17; 1 if ≥ 540 (95.4% of eventual issues happen within 540 days) |
| `split_time` | `old` (< 2015) / `train` (2015-01 to 2023-06) / `val` (2023-07 to 2024-06) / `test` (2024-07 to 2025-06) / `recent` (≥ 2025-07, excluded). Issued rows: old 60,969, train 60,922, val 5,162, test 5,585 (5,041 with ≥ 540 days follow-up), recent 6,540 |
| `split_random` | `train` / `test`: 80/20 of issued rows, seed 42, file order. Secondary comparison only (mixes eras and projects); blank for non-issued rows |
| `ProjectGroup` | Normalized address + AppliedDate; 5,710 groups have ≥ 2 permits. Used for grouped CV, grouped bootstrap and de-duplicating similar permits |
| `Description` | Original text, display only |

**Rule features (deterministic, no fitting)**

| Column | Definition |
|---|---|
| `PermitType` | `PermitTypeDesc` with "Tenant Improvment" fixed; blank or "NONE" → "Unknown-" + `PermitTypeMapped` (e.g. Unknown-Demolition 3,829) |
| `PermitClass` | Blank → Unknown (only before 2019). `PermitClassMapped` is not used: it is a function of `PermitClass` |
| `HousingCategory` | Blank → "Not housing" |
| `DependentBuilding` | 0/1 |
| `zip_raw` | First 5 characters if they match 98xxx, else missing (4.0%). Intermediate; models use `Zip` |
| `x_km`, `y_km` | Coordinates in km east / north of (47.6, −122.33); missing for 0.15% |
| `CostStatus` | `positive` (133,755) / `zero` (2,086) / `not_recorded` (12,270: blank cost, only before 2019). Blank is not the same as $0 |
| `LogCost` | log10(EstProjectCost) when cost > 0, else missing |
| `CostBand` | Display and lookup only: Under $15k, $15k–$50k, $50k–$125k, $125k–$400k, Over $400k, Zero, Not recorded (close to equal-depth quintiles) |
| `AppliedYear`, `AppliedMonth`, `Era` | `Era`: <=2019 / 2020 / 2021+ (same-day share fell from ~37% to ~10% after 2020) |
| `kw_*` (30) | Keyword regexes (`features.KEYWORDS`) on the cleaned description; `kw_stfi` and `kw_per_plan` are the review path |
| `desc_clean` | Upper-cased description with post-outcome text removed (`LEAKY_TEXT`; 8,871 issued rows affected). TF-IDF input |

**Fitted in the training code, on training rows only** (classes in `features.py`)

| Output | Step |
|---|---|
| `Zip`, `ZipImputed` | `ZipFixer`: missing ZIP, or ZIP more than 5 km from its training centre → ZIP of the nearest training permit by coordinates; still missing → Unknown |
| pooled levels | `RarePooler`: categorical levels with fewer than 30 training rows → Other |
| `LogCost` (app only) | `GroupMedianImputer`: when an app user does not know the cost, `CostStatus` is set to `positive` and `LogCost` to the training median of the same `PermitType` × `PermitClass` (≥ 30 known values), else of the `PermitType`, else overall. The HGB models themselves handle missing `LogCost` natively in training |

**Whitelist**: `features.ALLOWED_RAW` lists the only raw columns the rules
read; `check_features()` raises if a model input is outside `MODEL_FEATURES`.

**Model inputs selected in phase 2** (`features.SELECTED_CATS` /
`SELECTED_NUMS`; evidence in `docs/data_investigation_log.md` section 8):
`PermitType`, `PermitClass`, `Zip`, `Era`, `CostStatus`, `LogCost`,
`AppliedYear`, `ZipImputed`, `kw_stfi`, `kw_per_plan`. Every one can come from
the app form (type, use, cost or "not known", ZIP, application date, review
path). The other columns above stay in the file for filtering, display,
lookups and analysis: `HousingCategory`, `DependentBuilding`, `AppliedMonth`
and the other keyword flags are not used by the model, and the coordinates are
only used to fill missing ZIPs.

**Reading the file**: use `features.load_permits()` instead of a plain
`pd.read_csv` (CSV does not store types; a plain read turns `zip_raw` into a
float such as 98122.0 and `AppliedMonth` into a number). It returns category
and text columns as strings, `AppliedDate` / `IssuedDate` as datetimes, and
`desc_clean` with "" instead of missing. `wait_days` is an integer with
`issued_only=True`, otherwise a float with NaN for non-issued rows.
`splits=["train", "val"]` keeps only those `split_time` values, so test rows
are never loaded.

```python
from features import load_permits
df = load_permits(splits=["train", "val"], issued_only=True)
```

**Notes**

- ZIP count: the data has 35 valid 98xxx ZIPs. The "46" quoted earlier was the
  number of distinct raw values, which includes 11 malformed codes ("0", "90",
  "100", …).
- $1 costs (1,017 rows; median wait 1 day vs 33 overall) are placeholders,
  mostly "complete and final work of permit #…" or phased permits whose cost is
  on the parent permit. They are kept as real values (`LogCost` = 0). The 92
  "New" permits with 0 < cost < $1,000 (61 of them at $1) follow the same
  pattern, so no error threshold is applied.

## Target

| Column | Definition |
|---|---|
| `wait_days` | `IssuedDate − AppliedDate` in days. **Officially, `AppliedDate` is "the date SDCI accepted the application as a complete submittal"**, so this is calendar days from *acceptance of a complete application* to issue, not from first submission. Time spent before acceptance (screening, incomplete submittals) is not included. 0 = issued the same day it was accepted. Includes applicant time (corrections, paying fees), not only City review time. |

## Model outputs (phase 4)

The deployed bundle `models/permit_planner.joblib` (described in
`models/model_info.json`) was written by `src/evaluate_test.py`. The point
model and the same-day classifier are fitted on train + val (applied 2015-01
to 2024-06, issued). The quantile models are fitted on train only (2015-01 to
2023-06), so the CQR offsets computed on val (2023-07 to 2024-06) stay valid.
Each part keeps the ZIP fill and rare-level pooling fitted on its own rows. Load it with
`final_models.load_bundle()`, build an input row from the form answers with
`final_models.make_input()`, then call `final_models.predict(bundle, row)`
(put `src/` on `sys.path` first). Settings and test results:
`docs/data_investigation_log.md` section 10.

| Output | Definition |
|---|---|
| `pred_days` | Point estimate in days (≥ 0): HGB with absolute-error loss, i.e. the conditional median |
| `lower_80`, `upper_80` | 80% prediction interval in whole days: quantile HGB (q = 0.1 / 0.9) fitted on jittered waits (wait + U[0, 1)) and read back as whole days. The bounds are then widened or narrowed on the log1p scale by a whole-day CQR offset computed on the validation year, separately for each review path (STFI / plan review / not stated). Finally the interval is widened if needed to contain `pred_days`. Test coverage 83.9%, mean width 232 days |
| `p_same_day` | HGB classifier probability that the permit is issued on the day the application is accepted (`wait_days` = 0); no resampling, no recalibration |

## Official field definitions and what they mean for us

Checked against the dataset's own metadata (`https://data.seattle.gov/api/views/76t5-zqzr.json`) on 2026-11-18, after the first model was withdrawn for skipping this check.

| Field | Official definition (summary) | Known at application? | Use |
|---|---|---|---|
| `AppliedDate` | Date SDCI accepted the application as a complete submittal | Yes (start of clock) | Defines the target; app wording must say "from acceptance" |
| `IssuedDate` | Date SDCI issued the permit; applied but not issued generally = still under review | No (outcome) | Target only |
| `Description` | Brief description of the work; **"subject to change before SDCI issues the permit"**, more stable once issued; long ones truncated | **Not reliably**: issued permits show the final version | Cleaned text and keyword flags are built; which text features to keep is decided in phase 2 |
| `EstProjectCost` | Fair market value (parts + labor); **"best available information to date, subject to change if the project is modified"**; not collected for all permit types | Mostly, but may be revised; missing depends on type and era, not random | Kept as `CostStatus` + `LogCost`; with / without cost compared in phase 2 |
| `PermitClass`, `PermitClassMapped`, `PermitTypeMapped`, `PermitTypeDesc` | Project type / residential vs non-residential / permit category / addition vs new | Yes | Used (see `PermitType`, `PermitClass`) |
| `OriginalZip` | ZIP of the project address | Yes | Used (see `zip_raw`, `Zip`) |
| `Latitude`, `Longitude`, `DependentBuilding`, `HousingCategory` | Worksite coordinates; dependent on another permit; type of housing created | Yes (100% filled at acceptance, see below) | Used |
| `StatusCurrent` | Most recent fully completed process step | No | Only to derive `Outcome`; never a feature |
| Filled after issue or during review | `Zoning`, `StandardPlan`, `DwellingUnitType`, `Development Site`, `ParentPermitNum`, `RelatedMup`, `ContractorCompanyName`, `HousingUnits*` (for the completed project), `ExpiresDate`, `CompletedDate`, `NumberReviewCycles`, review-duration fields, `ReadyToIssueDate`, `DaysIssuePermitCity`, `DaysOutCorrections` | No | Never features (not even read by `clean.py`); review-time fields are useful for explaining waits (City time vs applicant correction time) |

### Measured: what changes, and when columns get filled (snapshots 2026-10-31 vs 2026-11-18)

The comparison used the 2026-10-31 snapshot kept with the proposal. Its
results are saved in `reports/data_checks/snapshot_comparison.json` and
`changed_examples.csv`; the comparison script was removed in the repo cleanup
because the old snapshot is no longer in this repo.

**Changes within 18 days for the same permits**

| Group | Permits | Description changed | Cost changed | Any keyword flag changed |
|---|---|---|---|---|
| Issued before 10-31 | 141,052 | 5 | 2 | 0 |
| Issued between 10-31 and 11-18 | 225 | 6 (2.7%) | 8 (3.6%) | 0 |
| Under review on 10-31, applied ≤ 30 days earlier | 367 | 16 (4.4%) | 7 (1.9%) | — |
| All under review on 10-31 | 8,998 | 33 | 22 | 13 (0.14%) |

Description edits are mostly rewording (renamed units, reorganized "establish use" text). STFI / "per plan" flipped 2 times in total. A few cost revisions are large ($80k → $489k; $120k → $12k, likely a typo fix). Limits: an 18-day window only sees late edits, and same-day STFI permits are never seen under review.

**Fill rate of extra columns by current status (permits applied since 2024)**

| Column | Just accepted ("Application Completed") | In review | Issued/completed | Verdict |
|---|---|---|---|---|
| `Latitude`, `Longitude` | 100% | 99.7% | 99.9% | Known at acceptance → used |
| `DependentBuilding`, `HousingCategory` | 100% | 100% | 100% | Known at acceptance → used |
| `Zoning`, `StandardPlan`, `DwellingUnitType`, `Development Site` | 0% | 0% | 10% | Filled after issuance → excluded |
| `ParentPermitNum` | 0% | 0% | 2% | Filled later → excluded |
| `RelatedMup`, `ContractorCompanyName` | 0.4%, 0.2% | 7.9%, 1.1% | 1.8%, 1.9% | Sparse / filled during review → excluded |
| `HousingUnitsAdded/Removed` | 40% | 58% | 65% | Filled during review; officially "for the completed project" → excluded |
| Review-time fields, `ReadyToIssueDate` | — | — | 59–96% of issued (2018–25) | After the fact → never features; usable to explain where time goes |

STFI (subject to field inspection) is a separate SDCI permit pathway for small projects that meet set criteria. The applicant applies for it, and SDCI screens it within a few days (SDCI Tip 316). The criteria were expanded in November 2026, so future STFI shares may differ from history.

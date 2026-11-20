"""Phase 4, after the single test run: why test errors differ from validation (no model is refitted).

Compares the validation year and the two test halves on the data alone:
* issued permits: same-day share, median / mean / p90 wait, share over a year, follow-up
* all accepted applications (issued, still open, terminated): share issued within 30 / 90 / 180 /
  365 days. Every application here has at least 505 days of follow-up, so these shares are not
  affected by right-censoring; differences in them are real changes in speed. The share over a
  year among *issued* permits, by contrast, is cut short in the second half (censoring).
* a worst-case bound for the interval coverage if every still-open test application were issued
  later above its upper bound.

Run from the project folder (after evaluate_test.py):
    .venv/Scripts/python src/analyze_test.py
Writes reports/final/test_analysis.json
"""
import json

import numpy as np
import pandas as pd

import config as C
import final_models as F
from features import load_permits

PERIODS = {"val 2023-07..2024-06": ("2023-07-01", "2024-07-01"),
           "test first half 2024-07..12": ("2024-07-01", "2025-01-01"),
           "test second half 2025-01..06": ("2025-01-01", "2025-07-01")}


def main():
    assert (F.FINAL_DIR / "test_manifest.json").exists(), "run evaluate_test.py first"
    df = load_permits(splits=["val", "test"])
    data_date = pd.Timestamp(C.DATA_DATE)
    out = {}
    for name, (a, b) in PERIODS.items():
        d = df[(df["AppliedDate"] >= a) & (df["AppliedDate"] < b)]
        iss = d[d["Outcome"].eq("issued")]
        w = iss["wait_days"].to_numpy()
        follow = (data_date - d["AppliedDate"]).dt.days
        all_w = d["wait_days"]  # NaN for open / terminated
        out[name] = {
            "applications": len(d), "issued": len(iss),
            "outcome_share": d["Outcome"].value_counts(normalize=True).round(4).to_dict(),
            "followup_days_min_max": [int(follow.min()), int(follow.max())],
            "issued_same_day_share": round(float(np.mean(w == 0)), 4),
            "issued_wait_median": float(np.median(w)), "issued_wait_mean": round(float(w.mean()), 1),
            "issued_wait_p90": float(np.quantile(w, 0.9)),
            "issued_share_over_365": round(float(np.mean(w > 365)), 4),
            "applications_issued_within": {str(k): round(float((all_w <= k).mean()), 4) for k in (0, 30, 90, 180, 365)},
            "plan_review_share_of_issued": round(float(iss["kw_per_plan"].mean()), 4),
            "stfi_share_of_issued": round(float(iss["kw_stfi"].mean()), 4),
        }
    # Coverage is measured on issued permits. If every still-open test application were issued later
    # with a wait above its upper bound, coverage among eventually issued permits would drop to:
    res = json.loads((F.FINAL_DIR / "test_results.json").read_text(encoding="utf-8"))
    test = df[df["split_time"].eq("test")]
    n_issued, n_open = int(test["Outcome"].eq("issued").sum()), int(test["Outcome"].eq("open").sum())
    out["censoring_bound"] = {"test_issued": n_issued, "test_open": n_open}
    for name, m in res["intervals"].items():
        if "before CQR" not in name:
            out["censoring_bound"][f"coverage worst case [{name}]"] = round(m["coverage"] * n_issued / (n_issued + n_open), 4)
    (F.FINAL_DIR / "test_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Analysis of the phase 3 result on the validation year (no test rows).

Uses the model chosen by train.py (reports/model_selection/selection.json), refitted with
seed 42 so every number refers to one model: fit vs validation error, bias, error by
segment, where the gain over the strongest lookup (B3) comes from, error by actual wait,
predicted vs actual spread, largest errors, permutation importance (L8 p38 mentions
variable importance; permutation importance itself is outside the course, gap G13), the
tuning surface, and agreement with the random forest.

Run from the project folder (after train.py):
    .venv/Scripts/python src/analyze_selection.py
Writes reports/model_selection/analysis.json and analysis_segments.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config as C
import train as T
from features import SELECTED_CATS, SELECTED_NUMS

OUT_DIR = C.REPORTS_DIR / "model_selection"
COLS = SELECTED_CATS + SELECTED_NUMS
WAIT_BANDS = ([-1, 0, 30, 90, 180, 365, 1e5], ["0", "1-30", "31-90", "91-180", "181-365", ">365"])


def main():
    sel = json.loads((OUT_DIR / "selection.json").read_text(encoding="utf-8"))
    chosen = sel["chosen"]
    train_raw, val_raw = T.load()
    train, val = T.prepare(train_raw, val_raw)
    y, y_tr = val["wait"].to_numpy(), train["wait"].to_numpy()

    model = T.build(chosen["family"], chosen["params"], C.SEED).fit(train[COLS], y_tr)
    pred = np.clip(model.predict(val[COLS]), 0, None)
    pred_tr = np.clip(model.predict(train[COLS]), 0, None)
    rf = T.fit_predict("M4 Random forest", sel["results"]["M4 Random forest"]["params"], train, val)
    start = sel["results"]["B3 type x use x review path median"]["params"]["start"]
    b3 = T.lookup(train[train["AppliedDate"] >= f"{start}-01-01"].assign(path=T.review_path),
                  val.assign(path=T.review_path(val)),
                  [["PermitType", "PermitClass", "path"], ["PermitType", "path"], ["PermitType"]])

    v = val.assign(path=T.review_path(val), pred=pred, e_model=np.abs(y - pred), e_rf=np.abs(y - rf),
                   e_b3=np.abs(y - b3), above=y > pred,
                   wait_band=pd.cut(y, WAIT_BANDS[0], labels=WAIT_BANDS[1]))
    total_gain = float((v["e_b3"] - v["e_model"]).sum())

    seg_rows = []
    for col in ["PermitType", "path", "PermitClass", "CostStatus", "wait_band"]:
        for level, d in v.groupby(col, observed=True):
            seg_rows.append({"by": col, "level": str(level), "n": len(d),
                             "mae_model": round(float(d["e_model"].mean()), 2),
                             "mae_rf": round(float(d["e_rf"].mean()), 2), "mae_b3": round(float(d["e_b3"].mean()), 2),
                             "actual_median": float(d["wait"].median()), "pred_median": round(float(d["pred"].median()), 1),
                             "share_actual_above_pred": round(float(d["above"].mean()), 3),
                             "share_of_gain_vs_b3": round(float((d["e_b3"] - d["e_model"]).sum()) / total_gain, 3),
                             "share_of_total_error": round(float(d["e_model"].sum() / v["e_model"].sum()), 3)})
    segs = pd.DataFrame(seg_rows)

    pi = permutation_importance(model, val[COLS], y, scoring="neg_mean_absolute_error", n_repeats=5,
                                random_state=C.SEED)
    importance = sorted(({"feature": f, "mae_increase": round(float(m), 2), "sd": round(float(s), 2)}
                         for f, m, s in zip(COLS, pi.importances_mean, pi.importances_std)),
                        key=lambda d: -d["mae_increase"])

    tune = pd.read_csv(OUT_DIR / "tuning.csv")
    h = tune[tune["family"].eq(chosen["family"])].copy()
    params = h["params"].apply(eval)
    surface = {k: h.assign(p=params.apply(lambda d: d[k])).groupby("p")["val_mae"].min().round(2).to_dict()
               for k in chosen["params"]}

    q = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    largest = v.sort_values("e_model", ascending=False).head(15)
    out = {
        "model": chosen, "seed": C.SEED, "test_used": False,
        "fit": {"train_mae": round(float(np.abs(y_tr - pred_tr).mean()), 2),
                "val_mae": round(float(v["e_model"].mean()), 2), "n_iter": int(model[-1].n_iter_)},
        "bias": {"median_residual_days": round(float(np.median(y - pred)), 1),
                 "share_actual_above_pred": round(float(np.mean(y > pred)), 3)},
        "same_day": {"val_share": round(float(np.mean(y == 0)), 3),
                     "share_pred_under_1_day": round(float(np.mean(pred < 1)), 3),
                     "share_same_day_among_pred_under_1_day": round(float(np.mean(y[pred < 1] == 0)), 3),
                     "median_pred_for_same_day_permits": round(float(np.median(pred[y == 0])), 1)},
        "gain_vs_b3": {"b3_start": start, "total_days": round(total_gain), "per_permit": round(total_gain / len(v), 2)},
        "spread": {"actual_quantiles": dict(zip(map(str, q), np.quantile(y, q).round(0).tolist())),
                   "pred_quantiles": dict(zip(map(str, q), np.quantile(pred, q).round(0).tolist())),
                   "max_pred": round(float(pred.max())),
                   "share_actual_over_365_pred_under_180": round(float(np.mean((y > 365) & (pred < 180))), 3)},
        "largest_errors": largest[["PermitType", "PermitClass", "path", "wait", "pred"]].round(0).to_dict("records"),
        "permutation_importance_val": importance,
        "tuning_surface_best_by_value": surface,
        "tuning_grid": {"best": float(h["val_mae"].min()), "tenth_best": float(h["val_mae"].nsmallest(10).max()),
                        "worst": float(h["val_mae"].max()), "configs": len(h)},
        "agreement_with_rf": {"corr": round(float(np.corrcoef(pred, rf)[0, 1]), 3),
                              "mean_abs_diff_days": round(float(np.abs(pred - rf).mean()), 1),
                              "share_diff_over_30_days": round(float(np.mean(np.abs(pred - rf) > 30)), 3)},
        "validation_facts": {"val_era_levels": sorted(val["Era"].unique().tolist()),
                             "val_years": sorted(val["AppliedYear"].unique().tolist()),
                             "val_cost_status_share": v["CostStatus"].value_counts(normalize=True).round(3).to_dict()},
    }
    (OUT_DIR / "analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    segs.to_csv(OUT_DIR / "analysis_segments.csv", index=False)
    print(json.dumps({k: out[k] for k in ["fit", "bias", "same_day", "gain_vs_b3", "spread", "agreement_with_rf",
                                          "tuning_grid", "validation_facts"]}, indent=1))
    print(pd.DataFrame(importance).to_string(index=False))
    print(segs.to_string(index=False))


if __name__ == "__main__":
    main()

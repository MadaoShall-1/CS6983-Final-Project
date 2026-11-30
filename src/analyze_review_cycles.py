"""Where plan-review time goes, and whether review rounds help the prediction (validation only).

Review rounds (`numberreviewcycles`) and the review-time fields are filled only after review,
so they are never model inputs (plan, problem 7). Here they are used in two ways:

1. Explanation: break the wait of issued Addition/Alteration x Single Family/Duplex permits
   (applied 2021-01 to 2024-06) into review rounds, City review days, applicant correction
   days and the time from "ready to issue" to issue, by review path.
2. A "review rounds" head: predict rounds (1 / 2 / 3 / 4+) from the 10 application-time inputs
   on plan-review permits, and test on the validation year whether those predictions help the
   wait model (stacking, L8 p40-47). A leaky "true rounds" model is reported only as an upper bound.

Run from the project folder (after clean.py and train.py):
    .venv/Scripts/python src/analyze_review_cycles.py
Writes reports/review_cycles/analysis.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import config as C
import train as T
from evaluation import fixed_hgb
from features import SELECTED_CATS, SELECTED_NUMS, load_permits

OUT = C.REPORTS_DIR / "review_cycles" / "analysis.json"
COLS = SELECTED_CATS + SELECTED_NUMS
REVIEW_COLS = ["permitnum", "numberreviewcycles", "daysinitialplanreview", "daysplanreviewcity",
               "daysoutcorrections", "readytoissuedate", "issueddate"]
CLASSES = ["1", "2", "3", "4+"]


def review_fields() -> pd.DataFrame:
    raw = pd.read_csv(C.RAW_SNAPSHOT, dtype=str, usecols=REVIEW_COLS, low_memory=False)
    for c in REVIEW_COLS[1:5]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    ready, issued = pd.to_datetime(raw["readytoissuedate"], errors="coerce"), pd.to_datetime(raw["issueddate"], errors="coerce")
    raw["ready_to_issued_days"] = (issued - ready).dt.days
    return raw.rename(columns={"numberreviewcycles": "cycles"}).drop(columns=["readytoissuedate", "issueddate"])


def path_of(d: pd.DataFrame) -> np.ndarray:
    return np.select([d["kw_stfi"].eq(1), d["kw_per_plan"].eq(1)], ["STFI", "plan review"], "not stated")


def rounds_class(c: pd.Series) -> np.ndarray:
    return np.select([c <= 1, c == 2, c == 3], ["1", "2", "3"], "4+")


def time_breakdown(fields: pd.DataFrame) -> dict:
    d = load_permits(splits=["train", "val"], issued_only=True)
    d = d[(d["AppliedDate"] >= "2021-01-01") & d["PermitType"].eq("Addition/Alteration")
          & d["PermitClass"].eq("Single Family/Duplex")].copy()
    d["path"] = path_of(d)
    m = d.merge(fields, left_on="PermitNum", right_on="permitnum", how="left")
    by_path = {}
    for p, g in m.groupby("path"):
        by_path[p] = {"n": len(g), "share": round(len(g) / len(m), 3),
                      "same_day_share": round(float(g["wait_days"].eq(0).mean()), 3),
                      "wait_p10_p25_p50_p75_p90": g["wait_days"].quantile([.1, .25, .5, .75, .9]).round(0).tolist(),
                      "median_rounds": float(g["cycles"].median()),
                      "share_2plus_rounds": round(float((g["cycles"] >= 2).mean()), 3),
                      "median_initial_review_days": float(g["daysinitialplanreview"].median()) if g["daysinitialplanreview"].notna().any() else None}
    plan_rows = m[m["path"].eq("plan review")]
    pr = plan_rows[plan_rows["cycles"].ge(1)].copy()   # same rule as the app: 0 or missing rounds left out
    pr["rounds"] = rounds_class(pr["cycles"])
    rounds = {k: {"n": len(g), "share": round(len(g) / len(pr), 3), "median_wait": float(g["wait_days"].median()),
                  "median_city_days": float(g["daysplanreviewcity"].median()),
                  "median_applicant_days": float(g["daysoutcorrections"].median())}
              for k, g in pr.groupby("rounds")}
    full = pr.dropna(subset=["daysplanreviewcity", "daysoutcorrections", "ready_to_issued_days"])
    total = full["wait_days"].sum()
    long = pr[pr["wait_days"] > 365]
    return {"rows": "issued Addition/Alteration x Single Family/Duplex, applied 2021-01 to 2024-06",
            "by_path": by_path,
            "plan_review_rounds_left_out": {"zero": int(plan_rows["cycles"].eq(0).sum()),
                                            "missing": int(plan_rows["cycles"].isna().sum())},
            "plan_review_by_rounds": rounds,
            "plan_review_share_of_total_wait": {"n": len(full),
                                                "city_review": round(float(full["daysplanreviewcity"].sum() / total), 3),
                                                "applicant_corrections": round(float(full["daysoutcorrections"].sum() / total), 3),
                                                "ready_to_issued": round(float(full["ready_to_issued_days"].sum() / total), 3)},
            "plan_review_over_365_days": {"n": len(long), "median_rounds": float(long["cycles"].median()),
                                          "median_applicant_days": float(long["daysoutcorrections"].median()),
                                          "median_city_days": float(long["daysplanreviewcity"].median())}}


def rounds_classifier(seed=C.SEED):
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
    pre = ColumnTransformer([("c", enc, SELECTED_CATS), ("n", "passthrough", SELECTED_NUMS)])
    model = HistGradientBoostingClassifier(max_leaf_nodes=31, min_samples_leaf=200, learning_rate=0.05, max_iter=500,
                                           early_stopping=True, random_state=seed,
                                           categorical_features=[True] * len(SELECTED_CATS) + [False] * len(SELECTED_NUMS))
    return make_pipeline(pre, model)


def rounds_head(fields: pd.DataFrame) -> dict:
    train_raw, val_raw = T.load()
    train, val = T.prepare(train_raw, val_raw)
    cyc = fields[["permitnum", "cycles"]]
    train = train.merge(cyc, left_on="PermitNum", right_on="permitnum", how="left")
    val = val.merge(cyc, left_on="PermitNum", right_on="permitnum", how="left")
    plan = lambda d: d["kw_per_plan"].eq(1) & d["kw_stfi"].eq(0) & d["cycles"].notna() & (d["cycles"] >= 1)
    a, v = train[plan(train)].copy(), val[plan(val)].copy()
    a["k"], v["k"] = rounds_class(a["cycles"]), rounds_class(v["cycles"])

    clf = rounds_classifier().fit(a[COLS], a["k"])
    classes = list(clf.classes_)
    prob = clf.predict_proba(v[COLS])
    prior = a["k"].value_counts(normalize=True).reindex(classes).to_numpy()
    head = {"train_rows": len(a), "val_rows": len(v),
            "val_class_shares": v["k"].value_counts(normalize=True).round(3).to_dict(),
            "accuracy": round(float(accuracy_score(v["k"], clf.predict(v[COLS]))), 3),
            "accuracy_majority_class": round(float(v["k"].value_counts(normalize=True).max()), 3),
            "log_loss": round(float(log_loss(v["k"], prob, labels=classes)), 3),
            "log_loss_class_prior": round(float(log_loss(v["k"], np.tile(prior, (len(v), 1)), labels=classes)), 3),
            "auc_4plus_vs_rest": round(float(roc_auc_score(v["k"].eq("4+"), prob[:, classes.index("4+")])), 3),
            "spearman_expected_rounds_vs_wait": round(float(spearmanr(prob @ np.array([1, 2, 3, 4.5]), v["wait"]).correlation), 3),
            "spearman_true_rounds_vs_wait": round(float(spearmanr(v["cycles"], v["wait"]).correlation), 3)}

    params = json.loads((C.REPORTS_DIR / "model_selection" / "selection.json").read_text(encoding="utf-8"))["chosen"]["params"]
    y = v["wait"].to_numpy()
    fit = lambda rows, cols: np.clip(fixed_hgb(SELECTED_CATS, cols, C.SEED, **params)
                                     .fit(rows[SELECTED_CATS + cols], rows["wait"]).predict(v2[SELECTED_CATS + cols]), 0, None)
    v2 = v.assign(cyc=v["cycles"].clip(upper=8))
    oof = np.zeros((len(a), len(classes)))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    for i_tr, i_te in cv.split(a, a["k"], a["ProjectGroup"]):
        oof[i_te] = rounds_classifier().fit(a.iloc[i_tr][COLS], a.iloc[i_tr]["k"]).predict_proba(a.iloc[i_te][COLS])
    pcols = [f"p_{c}" for c in classes]
    a3 = pd.concat([a.reset_index(drop=True), pd.DataFrame(oof, columns=pcols)], axis=1)
    v2 = pd.concat([v2.reset_index(drop=True), pd.DataFrame(prob, columns=pcols)], axis=1)
    current = np.clip(fixed_hgb(SELECTED_CATS, SELECTED_NUMS, C.SEED, **params)
                      .fit(train[COLS], train["wait"]).predict(v2[COLS]), 0, None)
    mae = {"current model (all issued training rows)": current,
           "same model, plan-review rows only": fit(a, SELECTED_NUMS),
           "stacked: + predicted round probabilities (out-of-fold)": fit(a3, SELECTED_NUMS + pcols),
           "upper bound: + true rounds (leaky, not usable)": fit(a.assign(cyc=a["cycles"].clip(upper=8)), SELECTED_NUMS + ["cyc"])}
    head["val_plan_review_mae"] = {k: round(float(np.abs(y - p).mean()), 2) for k, p in mae.items()}
    return head


def main():
    fields = review_fields()
    out = {"test_used": False, "time_breakdown": time_breakdown(fields), "rounds_head": rounds_head(fields)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

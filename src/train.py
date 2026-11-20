"""Phase 3: compare baselines and five model families, tune on the validation year, pick one.

All models use the 10 inputs frozen in phase 2 (features.SELECTED_CATS / SELECTED_NUMS).
Training: applied 2015-01 to 2023-06; validation: 2023-07 to 2024-06. Test rows are never
loaded here: refitting on train + val, the single test run, intervals and saving the
deployed model are phase 4.

Fitted steps (ZIP fill, rare-level pooling, cost imputation, one-hot, scaling) are fitted on
training rows only, inside each model's pipeline or before it.

Models (lecture references in docs/lecture_methods_for_data_processing.md):
    B0 training mean, B1 training median, B2 PermitType x PermitClass median (start year tuned),
    B3 B2 x review path (what "similar permits" does)
    M1 Ridge on log1p(wait): one-hot + z-scored imputed cost, with / without type interactions
    M2 kNN on log1p(wait), same design without interactions
    M3 decision tree on log1p(wait), pre-pruned by min_samples_leaf (L7 p90)
    M4 random forest on log1p(wait) (L8 p33-38)
    M5 HistGradientBoosting with absolute-error loss (main candidate), plus a log1p-target variant

Selection rule (set before running): lowest validation MAE (mean over 3 seeds for the
stochastic models). Uncertainty: project-grouped paired bootstrap (L9 p25-28). Spread:
5-fold grouped, type-stratified CV inside the training years (L9 p22). Re-checks with the
chosen model: training start year and the phase 2 feature list.

Run from the project folder (after clean.py):
    .venv/Scripts/python src/train.py
Writes reports/model_selection/
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

import config as C
from evaluation import ci95, fixed_hgb, grouped_bootstrap, segments
from features import (CAT_FEATURES, MIN_LEVEL, NUM_FEATURES, REVIEW_PATH_FLAGS, SELECTED_CATS, SELECTED_NUMS,
                      GroupMedianImputer, RarePooler, ZipFixer, check_features, load_permits)

OUT_DIR = C.REPORTS_DIR / "model_selection"
SEEDS = [42, 43, 44]
STARTS = ["2015-01-01", "2019-01-01", "2021-01-01"]
LINEAR_NUMS = ["ZipImputed"] + REVIEW_PATH_FLAGS  # no numeric year for linear / kNN (plan, problem 1)


# ---------------------------------------------------------------- data
def prepare(train_raw: pd.DataFrame, other_raw: pd.DataFrame):
    """Fit ZIP fill and rare-level pooling on training rows; apply to both."""
    fixer = ZipFixer().fit(train_raw)
    tr, ot = fixer.transform(train_raw), fixer.transform(other_raw)
    pooler = RarePooler().fit(tr)
    return pooler.transform(tr).reset_index(drop=True), pooler.transform(ot).reset_index(drop=True)


def load():
    data = load_permits(splits=["train", "val"], issued_only=True)
    assert not data["split_time"].isin(["test", "recent"]).any(), "test period must not be loaded"
    data["wait"] = data["wait_days"]
    train, val = data[data["split_time"].eq("train")], data[data["split_time"].eq("val")]
    if QUICK:
        train = train.sample(8000, random_state=C.SEED)
    return train, val


# ---------------------------------------------------------------- designs
class LinearDesign(BaseEstimator, TransformerMixin):
    """Design matrix for Ridge / kNN, fitted on training rows only.

    One-hot categories (Week 04: no integer codes), LogCost filled with the group median
    (L3 p24) and z-scored (L3 p18), ZipImputed and review-path flags; optional
    PermitType x {LogCost, STFI, per plan, CostStatus} interactions (Week 04 cell 15).
    """

    def __init__(self, interactions: bool = False):
        self.interactions = interactions

    def fit(self, X, y=None):
        self.imp_ = GroupMedianImputer().fit(X)
        lc = self.imp_.transform(X)
        self.mu_, self.sd_ = float(lc.mean()), float(lc.std())
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[SELECTED_CATS])
        self.types_ = np.array(sorted(X["PermitType"].unique()))
        self.cost_states_ = np.array(sorted(X["CostStatus"].unique()))
        return self

    def transform(self, X):
        lc = ((self.imp_.transform(X) - self.mu_) / self.sd_).to_numpy()
        parts = [self.ohe_.transform(X[SELECTED_CATS]), lc[:, None], X[LINEAR_NUMS].to_numpy(float)]
        if self.interactions:
            t = (X["PermitType"].to_numpy()[:, None] == self.types_[None, :]).astype(float)
            for v in (lc, X["kw_stfi"].to_numpy(float), X["kw_per_plan"].to_numpy(float)):
                parts.append(t * v[:, None])
            s = (X["CostStatus"].to_numpy()[:, None] == self.cost_states_[None, :]).astype(float)
            parts.append((t[:, :, None] * s[:, None, :]).reshape(len(X), -1))
        return np.hstack(parts)


def tree_design():
    """One-hot categories + raw numbers (trees need no scaling; NaN cost handled natively, L7 p94)."""
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), SELECTED_CATS),
                              ("num", "passthrough", SELECTED_NUMS)])


def on_log(model):
    """Fit on log1p(wait) and predict on the day scale (outside the course: gap G2)."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def build(family: str, params: dict, seed: int = C.SEED):
    p = dict(params)
    if family == "M1 Ridge":
        return on_log(make_pipeline(LinearDesign(p.pop("interactions")), Ridge(alpha=p["alpha"])))
    if family == "M2 kNN":
        return on_log(make_pipeline(LinearDesign(False),
                                    KNeighborsRegressor(n_neighbors=p["k"], weights=p["weights"], n_jobs=-1)))
    if family == "M3 Decision tree":
        return on_log(make_pipeline(tree_design(), DecisionTreeRegressor(min_samples_leaf=p["min_samples_leaf"],
                                                                         random_state=seed)))
    if family == "M4 Random forest":
        return on_log(make_pipeline(tree_design(), RandomForestRegressor(
            n_estimators=200, min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
            n_jobs=-1, random_state=seed)))
    if family == "M5 HGB":
        return fixed_hgb(SELECTED_CATS, SELECTED_NUMS, seed, **p)
    if family == "M5 HGB log1p":
        return on_log(fixed_hgb(SELECTED_CATS, SELECTED_NUMS, seed, loss="squared_error", **p))
    raise ValueError(family)


GRIDS = {
    # The first run picked the largest alpha, k and HGB min_samples_leaf, so those ranges were
    # widened (best value at the edge of a grid = the real optimum may lie outside it).
    "M1 Ridge": [{"interactions": i, "alpha": a} for i in (False, True)
                 for a in (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)],
    "M2 kNN": [{"k": k, "weights": w} for k in (10, 25, 50, 100, 200, 400, 800) for w in ("uniform", "distance")],
    "M3 Decision tree": [{"min_samples_leaf": m} for m in (20, 50, 100, 200, 500)],
    "M4 Random forest": [{"min_samples_leaf": m, "max_features": f} for m in (5, 20, 50) for f in (0.33, 1.0)],
    "M5 HGB": [{"max_leaf_nodes": n, "min_samples_leaf": m, "l2_regularization": l}
               for n in (15, 31, 63, 127) for m in (20, 50, 100, 200, 400, 800) for l in (0.0, 1.0)],
}
STOCHASTIC = {"M4 Random forest", "M5 HGB", "M5 HGB log1p"}

# `--quick`: one setting per family, one seed, 8,000 training rows, nothing written. For
# checking that the script runs before the full run (about 15-20 minutes).
QUICK = "--quick" in sys.argv
if QUICK:
    GRIDS = {k: v[:1] for k, v in GRIDS.items()}
    SEEDS = [C.SEED]


def fit_predict(family, params, train, val, seed=C.SEED):
    cols = SELECTED_CATS + SELECTED_NUMS
    m = build(family, params, seed).fit(train[cols], train["wait"].to_numpy())
    return np.clip(m.predict(val[cols]), 0, None)


# ---------------------------------------------------------------- baselines
def lookup(train, val, keys_list):
    """Median of the most specific group with >= MIN_LEVEL training rows, else coarser, else overall."""
    pred = pd.Series(train["wait"].median(), index=val.index, dtype=float)
    for keys in reversed(keys_list):  # coarse first, then overwrite with finer groups
        g = train.groupby(keys)["wait"].agg(["median", "size"])
        g = g[g["size"] >= MIN_LEVEL]["median"]
        m = val.set_index(keys).index.map(g)
        pred = pd.Series(np.where(pd.notna(m), m, pred), index=val.index)
    return pred.to_numpy()


def review_path(df):
    return np.select([df["kw_stfi"].eq(1), df["kw_per_plan"].eq(1)], ["STFI", "plan review"], "not stated")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check_features(SELECTED_CATS + SELECTED_NUMS)
    train_raw, val_raw = load()
    train, val = prepare(train_raw, val_raw)
    y_val = val["wait"].to_numpy()
    mae = lambda p: float(np.abs(y_val - p).mean())

    preds, tuning = {}, []
    best = {"B0 training mean": {}, "B1 training median": {}}

    # Baselines. B2 / B3 start year is tuned on validation like every other model's settings.
    preds["B0 training mean"] = np.full(len(val), train["wait"].mean())
    preds["B1 training median"] = np.full(len(val), train["wait"].median())
    for tag, keys_list in {"B2 type x use median": [["PermitType", "PermitClass"], ["PermitType"]],
                           "B3 type x use x review path median": [["PermitType", "PermitClass", "path"],
                                                                  ["PermitType", "path"], ["PermitType"]]}.items():
        scores = {}
        for start in STARTS:
            tr = train[train["AppliedDate"] >= start].assign(path=lambda d: review_path(d))
            p = lookup(tr, val.assign(path=review_path(val)), keys_list)
            scores[start[:4]] = mae(p)
            tuning.append({"family": tag, "params": {"start": start[:4]}, "val_mae": round(scores[start[:4]], 2)})
            if scores[start[:4]] == min(scores.values()):
                preds[tag], best[tag] = p, {"start": start[:4]}
        print(f"{tag:36s} best start {best[tag]['start']}  val MAE {min(scores.values()):.2f}")

    # Model families: grid on seed 42, then 3 seeds for the best setting of stochastic families.
    for family, grid in GRIDS.items():
        scores = []
        for params in grid:
            s = mae(fit_predict(family, params, train, val))
            scores.append(s)
            tuning.append({"family": family, "params": params, "val_mae": round(s, 2)})
        best[family] = grid[int(np.argmin(scores))]
        print(f"{family:36s} best {best[family]}  val MAE {min(scores):.2f}  ({time.time() - t0:.0f}s)")
    best["M5 HGB log1p"] = {k: v for k, v in best["M5 HGB"].items()}

    results = {}
    for family, params in best.items():
        if family.startswith("B"):
            results[family] = {"params": params, "val_mae_mean": round(mae(preds[family]), 2), "val_mae_sd": 0.0}
            continue
        seeds = SEEDS if family in STOCHASTIC else [C.SEED]
        ps = [fit_predict(family, params, train, val, seed) for seed in seeds]
        preds[family] = ps[0]
        maes = [mae(p) for p in ps]
        results[family] = {"params": params, "val_mae_by_seed": [round(v, 2) for v in maes],
                           "val_mae_mean": round(float(np.mean(maes)), 2), "val_mae_sd": round(float(np.std(maes)), 2)}

    chosen = min((f for f in results if not f.startswith("B")), key=lambda f: results[f]["val_mae_mean"])
    abs_err = {k: np.abs(y_val - p) for k, p in preds.items()}
    boot = grouped_bootstrap(val["ProjectGroup"].to_numpy(), abs_err)
    seg = segments(val)
    rows = []
    for name, r in results.items():
        r["val_rmse"] = round(float(np.sqrt(((y_val - preds[name]) ** 2).mean())), 2)
        r["val_mae_95ci"] = ci95(boot[name])
        for ref in {chosen, "B2 type x use median", "B3 type x use x review path median"} - {name}:
            d = boot[name] - boot[ref]
            lo, hi = ci95(d)
            r[f"diff_vs {ref}"] = {"mean": round(float(d.mean()), 2), "95ci": [lo, hi],
                                   "significant": bool(lo > 0 or hi < 0)}
        for s, mask in seg.items():
            rows.append({"model": name, "segment": s, "n": int(mask.sum()),
                         "mae": round(float(abs_err[name][mask].mean()), 2)})
    print(f"chosen: {chosen} {best[chosen]}  val MAE {results[chosen]['val_mae_mean']}")

    # Spread inside the training years: 5-fold CV grouped by project, stratified by type (L9 p22).
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=C.SEED)
    folds = []
    for k, (i_tr, i_te) in enumerate(cv.split(train_raw, train_raw["PermitType"], train_raw["ProjectGroup"])):
        tr, te = prepare(train_raw.iloc[i_tr], train_raw.iloc[i_te])
        y_te = te["wait"].to_numpy()
        folds.append({"fold": k, "chosen_mae": round(float(np.abs(y_te - fit_predict(chosen, best[chosen], tr, te)).mean()), 2),
                      "B2_mae": round(float(np.abs(y_te - lookup(tr, te, [["PermitType", "PermitClass"], ["PermitType"]])).mean()), 2)})
    cv_summary = {"folds": folds,
                  "chosen_mean": round(float(np.mean([f["chosen_mae"] for f in folds])), 2),
                  "chosen_sd": round(float(np.std([f["chosen_mae"] for f in folds])), 2),
                  "B2_mean": round(float(np.mean([f["B2_mae"] for f in folds])), 2)}
    print(f"grouped 5-fold CV (training years): {cv_summary['chosen_mean']} +/- {cv_summary['chosen_sd']}")

    # Re-checks with the chosen model: start year, and the phase 2 feature list vs all features.
    recheck = {"start_year": {}, "features": {}}
    for start in STARTS:
        tr, va = prepare(train_raw[train_raw["AppliedDate"] >= start], val_raw)
        recheck["start_year"][start[:4]] = round(mae(fit_predict(chosen, best[chosen], tr, va)), 2)
    if chosen == "M5 HGB":
        all_cats, all_nums = list(CAT_FEATURES), list(NUM_FEATURES) + REVIEW_PATH_FLAGS
        m = fixed_hgb(all_cats, all_nums, C.SEED, **best[chosen]).fit(train[all_cats + all_nums], train["wait"])
        recheck["features"] = {"selected_10": round(mae(preds[chosen]), 2),
                               "all_structured_plus_review_path": round(mae(np.clip(m.predict(val[all_cats + all_nums]), 0, None)), 2)}
    print(f"re-check start year {recheck['start_year']}  features {recheck['features']}")

    out = {"data": str(C.PERMITS_PATH.relative_to(C.ROOT)), "train": [C.TIME_TRAIN_START, C.VAL_START],
           "val": [C.VAL_START, C.TEST_START], "test_used": False, "train_rows": len(train), "val_rows": len(val),
           "inputs": {"categorical": SELECTED_CATS, "numeric": SELECTED_NUMS}, "seeds": SEEDS,
           "bootstrap": "1000 resamples of ProjectGroup, paired, seed-42 predictions",
           "selection_rule": "lowest validation MAE (mean over seeds for stochastic models)",
           "chosen": {"family": chosen, "params": best[chosen]}, "results": results,
           "grouped_cv_training_years": cv_summary, "recheck_with_chosen_model": recheck,
           "runtime_seconds": round(time.time() - t0)}
    if QUICK:
        print("quick run: nothing written")
        return
    (OUT_DIR / "selection.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame(tuning).to_csv(OUT_DIR / "tuning.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT_DIR / "segments.csv", index=False)
    table = pd.DataFrame([{"model": k, "params": json.dumps(v["params"]), "val_mae": v["val_mae_mean"],
                           "sd_over_seeds": v["val_mae_sd"], "val_rmse": v["val_rmse"],
                           "mae_95ci": v["val_mae_95ci"]} for k, v in results.items()]).sort_values("val_mae")
    table.to_csv(OUT_DIR / "score_table.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()

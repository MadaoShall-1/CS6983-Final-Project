"""Phase 4, validation only: 80% interval (quantile HGB + CQR) and the same-day classifier.

Everything here uses training rows (applied 2015-01 to 2023-06) to fit and the validation
year (2023-07 to 2024-06) to tune / calibrate. Test rows are never loaded. The settings it
picks are written to reports/final/frozen_config.json, which evaluate_test.py reads; the
protocol for the single test run is in docs/data_investigation_log.md section 10.

0. Diagnostic of the naive version (quantile HGB on raw days + intervals.py CQR): the q = 0.1
   model stays at its starting value 0 for every permit, and CQR then excludes same-day permits.
   This is why the final version below differs (details in final_models.py).
1. Quantile HGB for q = 0.1 and 0.9 (pinball loss, outside the course: G3) on jittered waits,
   same 10 inputs, grid around the point model's tuned settings; per quantile, the lowest
   validation pinball loss of the whole-day quantile wins.
2. Raw validation coverage / width, then whole-day CQR (G4). The quantile models are fitted on
   training rows only; the offset is computed on the validation year (never used for fitting).
3. Checks inside the validation year: repeated project-grouped half splits (calibrate on one
   half, measure coverage on the other) for global CQR vs CQR per review path (Mondrian); seed
   sensitivity of the offset; how often the point estimate falls outside the interval.
4. Same-day classifier (HGB, log-loss, no resampling; L9 p36-51, L10 p13): grid compared by
   validation Brier score (G17); ROC-AUC, average precision, reliability table, precision at
   the top 5% / 10%; compared with a constant rate and a group-share lookup.

Decision rules (set before running, also in the log):
* Quantile settings: lowest validation pinball loss per quantile.
* Interval method: global CQR, unless in the half-split check a review-path group with
  >= 1,000 validation rows has mean coverage outside 75-85% and per-path CQR brings every such
  group inside that band.
* Classifier settings: lowest validation Brier score. No post-hoc recalibration unless the
  mean predicted probability differs from the observed same-day share by more than 2 points.

Run from the project folder (after train.py):
    .venv/Scripts/python src/validate_uncertainty.py            # about 2 minutes
    .venv/Scripts/python src/validate_uncertainty.py --smoke    # small sample, nothing written
Writes reports/final/validation.json, validation_tuning.csv, validation_segments.csv, frozen_config.json
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import config as C
import final_models as F
from evaluation import HGB_PARAMS
from features import MIN_LEVEL, check_features, load_permits
from intervals import apply_cqr, cqr_quantile
from train import review_path

SMOKE = "--smoke" in sys.argv
SEEDS = [42, 43, 44]
Q_GRID = [{"max_leaf_nodes": n, "min_samples_leaf": m, "l2_regularization": 1.0}
          for n in (31, 63, 127) for m in (100, 200, 400, 800)]
CLF_GRID = [{"max_leaf_nodes": n, "min_samples_leaf": m, "l2_regularization": 1.0}
            for n in (15, 31, 63, 127) for m in (50, 100, 200, 400)]
N_SPLITS = 50                    # repeated half splits of the validation year
BAND = (0.75, 0.85)              # acceptable group coverage in the half-split check
MIN_GROUP_ROWS = 1000
B3_KEYS = [["PermitType", "PermitClass", "path"], ["PermitType", "path"], ["PermitType"]]
RECENT_START = "2021-01-01"      # era-unaware statistics use the recent window (log section 4)
if SMOKE:
    Q_GRID, CLF_GRID, N_SPLITS, SEEDS = Q_GRID[-2:], CLF_GRID[-2:], 5, [42]


def load():
    data = load_permits(splits=["train", "val"], issued_only=True)
    assert not data["split_time"].isin(["test", "recent"]).any(), "test period must not be loaded"
    data["wait"] = data["wait_days"]
    train_raw, val_raw = data[data["split_time"].eq("train")], data[data["split_time"].eq("val")]
    if SMOKE:
        train_raw = train_raw.sample(8000, random_state=C.SEED)
    return train_raw, val_raw


def share_lookup(train, rows, keys_list):
    """Same-day share of the most specific group with >= MIN_LEVEL training rows (train.lookup with means)."""
    same = train["wait"].eq(0).astype(float)
    pred = pd.Series(same.mean(), index=rows.index, dtype=float)
    for keys in reversed(keys_list):  # coarse first, then overwrite with finer groups
        g = same.groupby([train[k] for k in keys]).agg(["mean", "size"])
        g = g[g["size"] >= MIN_LEVEL]["mean"]
        m = rows.set_index(keys).index.map(g)
        pred = pd.Series(np.where(pd.notna(m), m, pred), index=rows.index)
    return pred.to_numpy(dtype=float)


def per_group_cqr(y_cal, lo_cal, hi_cal, g_cal, lo, hi, g):
    """Whole-day CQR with the offset computed separately within each group (Mondrian)."""
    lo2, hi2, offsets = np.empty_like(lo), np.empty_like(hi), {}
    q_all = F.cqr_offset_days(y_cal, lo_cal, hi_cal)
    for level_g in np.unique(np.concatenate([g_cal, g])):
        m_cal, m = g_cal == level_g, g == level_g
        q = F.cqr_offset_days(y_cal[m_cal], lo_cal[m_cal], hi_cal[m_cal]) if m_cal.sum() >= 30 else q_all
        offsets[str(level_g)] = q
        lo2[m], hi2[m] = F.apply_cqr_days(lo[m], hi[m], q)
    return lo2, hi2, offsets


def coverage_by(y, lo, hi, groups) -> dict:
    return pd.Series((y >= lo) & (y <= hi)).groupby(np.asarray(groups)).mean().to_dict()


def half_split_check(val, y, lo, hi, path):
    """Calibrate on half of the validation projects, measure coverage on the other half."""
    rng = np.random.default_rng(C.SEED)
    codes, uniq = pd.factorize(val["ProjectGroup"])
    types = val["PermitType"].to_numpy()
    rec = []
    for _ in range(N_SPLITS):
        a = (rng.random(len(uniq)) < 0.5)[codes]
        for cal, ev in ((a, ~a), (~a, a)):
            q = F.cqr_offset_days(y[cal], lo[cal], hi[cal])
            g_lo, g_hi = F.apply_cqr_days(lo[ev], hi[ev], q)
            m_lo, m_hi, _ = per_group_cqr(y[cal], lo[cal], hi[cal], path[cal], lo[ev], hi[ev], path[ev])
            for method, (l2, h2) in {"global": (g_lo, g_hi), "per_review_path": (m_lo, m_hi)}.items():
                row = {"method": method, "coverage": float(np.mean((y[ev] >= l2) & (y[ev] <= h2))),
                       "mean_width": float(np.mean(h2 - l2))}
                row.update({f"coverage[{k}]": float(v) for k, v in coverage_by(y[ev], l2, h2, path[ev]).items()})
                row.update({f"coverage_type[{k}]": float(v) for k, v in coverage_by(y[ev], l2, h2, types[ev]).items()})
                rec.append(row)
    df = pd.DataFrame(rec)
    out = {}
    for method, d in df.groupby("method"):
        d = d.drop(columns="method")
        out[method] = {c: {"mean": round(float(d[c].mean()), 4), "sd": round(float(d[c].std()), 4)}
                       for c in d.columns if d[c].notna().any()}
    return out


def naive_diagnostic(train, val, y, params):
    """Quantile HGB on raw days + intervals.py CQR (the version that was replaced)."""
    lo = F.quantile_model(0.1, params).fit(train[F.COLS], train["wait"].to_numpy()).predict(val[F.COLS])
    hi = F.quantile_model(0.9, params).fit(train[F.COLS], train["wait"].to_numpy()).predict(val[F.COLS])
    lo_c, hi_c = np.clip(np.minimum(lo, hi), 0, None), np.clip(np.maximum(lo, hi), 0, None)
    q = cqr_quantile(y, lo, hi, C.INTERVAL_LEVEL)
    lo2, hi2 = apply_cqr(lo, hi, q)
    same = y == 0
    return {"params": params, "q0.1_distinct_predictions": int(len(np.unique(np.round(lo, 6)))),
            "q0.1_max_prediction": round(float(lo.max()), 4),
            "raw": {k: round(v, 4) for k, v in F.interval_metrics(y, lo_c, hi_c).items()},
            "cqr_offset_log1p": round(q, 4), "cqr": {k: round(v, 4) for k, v in F.interval_metrics(y, lo2, hi2).items()},
            "cqr_coverage_same_day_permits": round(float(np.mean((y[same] >= lo2[same]) & (y[same] <= hi2[same]))), 4),
            "cqr_lower_bound_when_raw_lower_is_0": round(float(np.median(lo2[lo_c == 0])), 4) if (lo_c == 0).any() else None}


def segment_rows(df, y, intervals: dict, by_cols) -> list:
    rows = []
    for col in by_cols:
        for level, idx in df.groupby(col, observed=True).indices.items():
            if len(idx) < 30:
                continue
            for name, (lo, hi) in intervals.items():
                rows.append({"by": col, "level": str(level), "n": len(idx), "interval": name,
                             **{k: round(v, 4) for k, v in F.interval_metrics(y[idx], lo[idx], hi[idx]).items()}})
    return rows


def rounded(d, k=4):
    return {key: round(v, k) if isinstance(v, float) else v for key, v in d.items()}


def main():
    t0 = time.time()
    check_features(F.COLS)
    train_raw, val_raw = load()
    prep = F.Prep().fit(train_raw)
    train, val = prep.transform(train_raw), prep.transform(val_raw)
    y_tr, y = train["wait"].to_numpy(), val["wait"].to_numpy()
    val = val.assign(path=review_path(val), wait_band=pd.cut(y, F.WAIT_BANDS[0], labels=F.WAIT_BANDS[1]))
    path = val["path"].to_numpy()
    point_params = F.chosen_point_params()
    start = {k: point_params[k] for k in ("max_leaf_nodes", "min_samples_leaf", "l2_regularization")}
    point = np.clip(F.point_model(C.SEED, point_params).fit(train[F.COLS], y_tr).predict(val[F.COLS]), 0, None)
    print(f"point model val MAE {np.abs(y - point).mean():.2f}  ({time.time() - t0:.0f}s)")

    # 0. naive version, for the record: the point model's settings, and the q = 0.9 setting the
    #    first (naive) grid picked (31 leaves, min 100 rows per leaf)
    naive = [naive_diagnostic(train, val, y, params) for params in
             (start, {"max_leaf_nodes": 31, "min_samples_leaf": 100, "l2_regularization": 1.0})]
    for nv in naive:
        print(f"naive {nv['params']}: q0.1 distinct predictions {nv['q0.1_distinct_predictions']}, raw {nv['raw']}, "
              f"offset {nv['cqr_offset_log1p']}, CQR coverage {nv['cqr']['coverage']}, "
              f"same-day covered {nv['cqr_coverage_same_day_permits']}")

    # 1. quantile models on jittered waits: grid by validation pinball loss of the whole-day quantile
    tuning, preds = [], {}
    for q in F.QUANTILES:
        for params in Q_GRID:
            p = F.wait_quantile(F.fit_quantile(q, params, train).predict(val[F.COLS]))
            key = json.dumps(params, sort_keys=True)
            preds[(q, key)] = p
            tuning.append({"model": f"quantile {q}", "params": key, "val_pinball": round(F.pinball(y, p, q), 4),
                           "val_share_below": round(float(np.mean(y < p)), 4),
                           "val_share_at_or_below": round(float(np.mean(y <= p)), 4)})
        print(f"quantile {q} grid done ({time.time() - t0:.0f}s)")
    tune = pd.DataFrame(tuning)
    q_params = {}
    for q in F.QUANTILES:
        t = tune[tune["model"].eq(f"quantile {q}")]
        q_params[str(q)] = json.loads(t.loc[t["val_pinball"].idxmin(), "params"])
    pick = lambda q, params: preds[(q, json.dumps(params, sort_keys=True))]
    lo_raw = np.minimum(pick(0.1, q_params["0.1"]), pick(0.9, q_params["0.9"]))
    hi_raw = np.maximum(pick(0.1, q_params["0.1"]), pick(0.9, q_params["0.9"]))
    start_pair = None
    if (0.1, json.dumps(start, sort_keys=True)) in preds:
        lo_s, hi_s = pick(0.1, start), pick(0.9, start)
        start_pair = rounded(F.interval_metrics(y, np.minimum(lo_s, hi_s), np.maximum(lo_s, hi_s)))

    # 2. raw coverage, then whole-day CQR on the validation year
    raw = F.interval_metrics(y, lo_raw, hi_raw)
    offset = F.cqr_offset_days(y, lo_raw, hi_raw)
    lo_cqr, hi_cqr = F.apply_cqr_days(lo_raw, hi_raw, offset)
    cqr = F.interval_metrics(y, lo_cqr, hi_cqr)
    point_outside = float(np.mean((np.floor(point) < lo_cqr) | (np.ceil(point) > hi_cqr)))
    lo_fin, hi_fin = F.final_interval(lo_raw, hi_raw, offset, point)
    print(f"raw coverage {raw['coverage']:.3f} width {raw['mean_width']:.1f}  offset {offset:.4f}  "
          f"CQR coverage {cqr['coverage']:.3f} width {cqr['mean_width']:.1f}  point outside {point_outside:.4f}")

    # 3. checks inside the validation year
    split_check = half_split_check(val, y, lo_raw, hi_raw, path)
    _, _, path_offsets = per_group_cqr(y, lo_raw, hi_raw, path, lo_raw, hi_raw, path)
    big = [g for g, n in pd.Series(path).value_counts().items() if n >= MIN_GROUP_ROWS]
    inside = lambda method: all(BAND[0] <= split_check[method][f"coverage[{g}]"]["mean"] <= BAND[1] for g in big)
    use_mondrian = (not inside("global")) and inside("per_review_path")
    interval_method = "per_review_path" if use_mondrian else "global"
    if use_mondrian:
        lo_fin, hi_fin, _ = per_group_cqr(y, lo_raw, hi_raw, path, lo_raw, hi_raw, path)
        lo_fin, hi_fin = np.minimum(lo_fin, np.floor(point)), np.maximum(hi_fin, np.ceil(point))
    seed_check = []
    for s in SEEDS:
        lo_s = F.wait_quantile(F.fit_quantile(0.1, q_params["0.1"], train, s).predict(val[F.COLS]))
        hi_s = F.wait_quantile(F.fit_quantile(0.9, q_params["0.9"], train, s).predict(val[F.COLS]))
        lo_s, hi_s = np.minimum(lo_s, hi_s), np.maximum(lo_s, hi_s)
        seed_check.append({"seed": s, "raw_coverage": round(F.interval_metrics(y, lo_s, hi_s)["coverage"], 4),
                           "cqr_offset": round(F.cqr_offset_days(y, lo_s, hi_s), 4)})
    print(f"interval method: {interval_method}  seeds {seed_check}  ({time.time() - t0:.0f}s)")

    # 4. same-day classifier
    s_tr, s_val = (y_tr == 0).astype(int), (y == 0).astype(int)
    clf_probs = {}
    for params in CLF_GRID:
        key = json.dumps(params, sort_keys=True)
        clf_probs[key] = F.same_day_classifier(params).fit(train[F.COLS], s_tr).predict_proba(val[F.COLS])[:, 1]
        m = F.prob_metrics(s_val, clf_probs[key])
        tuning.append({"model": "same-day classifier", "params": key, "val_brier": round(m["brier"], 5),
                       "val_roc_auc": round(m["roc_auc"], 4), "val_average_precision": round(m["average_precision"], 4)})
    clf_tune = pd.DataFrame([t for t in tuning if t["model"] == "same-day classifier"])
    clf_key = clf_tune.loc[clf_tune["val_brier"].idxmin(), "params"]
    clf_params, p_val = json.loads(clf_key), clf_probs[clf_key]
    clf = F.prob_metrics(s_val, p_val)
    recalibrate = abs(clf["mean_predicted"] - clf["observed_rate"]) > 0.02
    recent = train[train["AppliedDate"] >= RECENT_START].assign(path=review_path)
    references = {"constant_recent_training_rate": rounded(F.prob_metrics(s_val, np.full(len(val), recent["wait"].eq(0).mean()))),
                  "group_share_lookup_B3_keys_recent": rounded(F.prob_metrics(s_val, share_lookup(recent, val, B3_KEYS))),
                  "point_pred_under_1_day_rule": {"share_flagged": round(float(np.mean(point < 1)), 4),
                                                  "precision": round(float(s_val[point < 1].mean()), 4) if (point < 1).any() else None,
                                                  "recall": round(float(np.mean(point[s_val == 1] < 1)), 4)}}
    print(f"classifier {clf_params}: AUC {clf['roc_auc']:.3f} AP {clf['average_precision']:.3f} Brier {clf['brier']:.4f} "
          f"mean p {clf['mean_predicted']:.3f} vs {clf['observed_rate']:.3f}  ({time.time() - t0:.0f}s)")

    segs = segment_rows(val, y, {"raw": (lo_raw, hi_raw), "cqr": (lo_cqr, hi_cqr), "final": (lo_fin, hi_fin)},
                        ["PermitType", "CostBand", "path", "wait_band"])
    result = {
        "test_used": False, "train_rows": len(train), "val_rows": len(val), "smoke": SMOKE,
        "point_model": {"params": point_params, "val_mae_seed42": round(float(np.abs(y - point).mean()), 2)},
        "naive_diagnostic": naive,
        "interval": {
            "quantiles": list(F.QUANTILES), "fit_target": "wait + U[0,1) (jitter), read back as ceil(Q - 1)",
            "grid": Q_GRID, "chosen_params": q_params, "raw_val_starting_params": start_pair,
            "raw_val": rounded(raw), "cqr_offset_log1p": round(offset, 6), "cqr_val": rounded(cqr),
            "final_val_point_inside": rounded(F.interval_metrics(y, lo_fin, hi_fin)),
            "share_point_outside_cqr_interval": round(point_outside, 4),
            "half_split_check": {"repeats": N_SPLITS, "groups_checked": big, "band": BAND, **split_check},
            "per_review_path_offsets": {k: round(v, 4) for k, v in path_offsets.items()},
            "seed_check": seed_check, "method": interval_method,
        },
        "same_day": {"grid": CLF_GRID, "chosen_params": clf_params, "val": rounded(clf),
                     "precision_at_top": rounded(F.precision_at_top(s_val, p_val)),
                     "reliability": F.reliability_table(s_val, p_val), "recalibrate": recalibrate,
                     "references": references},
        "runtime_seconds": round(time.time() - t0),
    }
    if SMOKE:
        print(json.dumps({k: result["interval"][k] for k in ("chosen_params", "raw_val", "cqr_val", "method")}, default=str))
        print("smoke run: nothing written")
        return

    frozen = {
        "written_by": "src/validate_uncertainty.py", "test_used": False,
        "point_model": {"family": "M5 HGB (absolute_error)", "params": point_params, "base": HGB_PARAMS},
        "interval": {"method": interval_method, "level": C.INTERVAL_LEVEL, "quantiles": list(F.QUANTILES),
                     "quantile_params": q_params, "fit_target": result["interval"]["fit_target"],
                     "cqr": "whole-day CQR on the log1p scale (final_models.cqr_offset_days / apply_cqr_days)",
                     "cqr_offset_log1p": offset, "per_review_path_offsets": path_offsets if use_mondrian else None,
                     "fit_rows": "train (2015-01 to 2023-06)", "calibration_rows": "val (2023-07 to 2024-06)",
                     "point_inside_rule": "final interval = [min(lower, floor(point)), max(upper, ceil(point))]"},
        "same_day": {"params": clf_params, "recalibrate": recalibrate},
        "lookups": F.lookup_starts(), "recent_start": RECENT_START, "min_level": MIN_LEVEL, "seeds": [42, 43, 44],
    }
    F.FINAL_DIR.mkdir(parents=True, exist_ok=True)
    (F.FINAL_DIR / "validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    pd.DataFrame(tuning).to_csv(F.FINAL_DIR / "validation_tuning.csv", index=False)
    pd.DataFrame(segs).to_csv(F.FINAL_DIR / "validation_segments.csv", index=False)
    F.FROZEN_PATH.write_text(json.dumps(frozen, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(pd.DataFrame(segs).query("interval == 'final'").to_string(index=False))
    print(json.dumps({k: result["interval"]["half_split_check"][k] for k in ("global", "per_review_path")}, indent=0)[:3000])
    print(json.dumps({k: v for k, v in result["same_day"].items() if k != "grid"}, indent=1, default=str))


if __name__ == "__main__":
    main()

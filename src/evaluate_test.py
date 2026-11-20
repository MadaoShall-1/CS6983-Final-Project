"""Phase 4: the single test run, then save the deployed model.

Every setting comes from files written before the test was opened:
reports/model_selection/selection.json (phase 3) and reports/final/frozen_config.json
(validate_uncertainty.py). The protocol is in docs/data_investigation_log.md section 10.3,
whose text at run time is copied into the manifest.

Models (all fixed before the run):
  deployed   point HGB + same-day classifier refitted on train + val (2015-01 to 2024-06) with
             the frozen settings (L9: choose on validation, retrain on train + val, test once);
             quantile models fitted on train only (2015-01 to 2023-06) with the CQR offsets
             computed on val (strict split conformal). This bundle is saved to models/.
  A          point HGB + classifier fitted on train only (reference: one year older data).
  refit ref. quantile models refitted on train + val, reusing the val offsets (reference: what
             refitting the interval models would do; the dry run showed it under-covers).
  baselines  B0-B3 on train + val (B2 from 2021, B3 from 2019, as chosen in phase 3).

Test = applied 2024-07 to 2025-06, issued (5,585 permits; 544 with < 540 days follow-up).

Run from the project folder (after validate_uncertainty.py):
    .venv/Scripts/python src/evaluate_test.py --dry-run   # rehearsal: "train" = train rows before
        # 2022-07, "val" = 2022-07..2023-06, "test" = the val year; never loads test rows;
        # results in reports/final/dry_run/, model bundle in a temp folder
    .venv/Scripts/python src/evaluate_test.py             # the single test run (about 1 minute)
The real run refuses to start if reports/final/test_manifest.json exists.
Writes reports/final/test_results.json, test_segments.csv, test_intervals.csv,
test_manifest.json; models/permit_planner.joblib and models/model_info.json
"""
import datetime as dt
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

import config as C
import final_models as F
import train as T
from evaluation import ci95, grouped_bootstrap, segments
from features import load_permits
from validate_uncertainty import B3_KEYS, RECENT_START, share_lookup

DRY = "--dry-run" in sys.argv
SEEDS = [42, 43, 44]
N_BOOT = 1000
LOG_PATH = C.ROOT / "docs" / "data_investigation_log.md"
EXPECTED_TEST_ROWS = 5585
B2, B3 = "B2 type x use median", "B3 type x use x review path median"
DEPLOYED, REFIT = "deployed (train-fit quantiles, val CQR per review path)", "refit reference (train+val quantiles, val offsets)"


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def section_10_text() -> str:
    text = LOG_PATH.read_text(encoding="utf-8")
    i = text.find("\n## 10.")
    if i < 0:
        raise SystemExit("docs/data_investigation_log.md has no section 10: write the pre-test decisions first")
    j = text.find("\n## ", i + 5)
    return text[i + 1: j if j > 0 else None]


def load():
    """(fit rows, calibration rows, evaluation rows); in --dry-run the test period is never read."""
    if DRY:
        data = load_permits(splits=["train", "val"], issued_only=True)
        assert not data["split_time"].isin(["test", "recent"]).any()
        data["wait"] = data["wait_days"]
        tr = data[data["split_time"].eq("train")]
        return tr[tr["AppliedDate"] < "2022-07-01"], tr[tr["AppliedDate"] >= "2022-07-01"], data[data["split_time"].eq("val")]
    data = load_permits(splits=["train", "val", "test"], issued_only=True)
    assert not data["split_time"].eq("recent").any()
    data["wait"] = data["wait_days"]
    fit, cal, ev = (data[data["split_time"].eq(s)] for s in ("train", "val", "test"))
    assert len(ev) == EXPECTED_TEST_ROWS, len(ev)
    return fit, cal, ev


def r(d, k=4):
    return {key: (round(v, k) if isinstance(v, float) else v) for key, v in d.items()}


def main():
    t0 = time.time()
    out_dir = F.FINAL_DIR / "dry_run" if DRY else F.FINAL_DIR
    models_dir = Path(tempfile.mkdtemp(prefix="permit_dry_run_models_")) if DRY else F.MODELS_DIR
    manifest_path = out_dir / "test_manifest.json"
    if not DRY and manifest_path.exists():
        raise SystemExit(f"test already run (see {manifest_path}); the test set is used once")
    frozen = json.loads(F.FROZEN_PATH.read_text(encoding="utf-8"))
    pre_registration = section_10_text()
    scripts = sorted((C.ROOT / "src").glob("*.py"))
    inputs = [C.PERMITS_PATH, F.SELECTION_PATH, F.FROZEN_PATH, F.FINAL_DIR / "validation.json"]
    manifest = {"mode": "dry run (val year as stand-in, test not loaded)" if DRY else "test run",
                "started_at": now(), "python": platform.python_version(),
                "packages": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
                             "joblib": joblib.__version__},
                "git": "Final Project/ is not tracked by git; versions are pinned by the SHA-256 values below",
                "scripts_sha256": {str(p.relative_to(C.ROOT)): F.sha256(p) for p in scripts},
                "inputs_sha256": {str(p.relative_to(C.ROOT)): F.sha256(p) for p in inputs},
                "pre_registration_log_section_10": pre_registration,
                "pre_registration_sha256": hashlib.sha256(pre_registration.encode("utf-8")).hexdigest()}

    fit_raw, cal_raw, test_raw = load()
    trv_raw = pd.concat([fit_raw, cal_raw], ignore_index=True)
    print(f"rows: fit {len(fit_raw)}, calibration {len(cal_raw)}, evaluation {len(test_raw)}  ({manifest['mode']})")

    # ------------------------------------------------ deployed bundle (fixed settings)
    bundle = F.fit_bundle(fit_raw, trv_raw, frozen, C.SEED)
    prep_a, prep_b = bundle["interval_prep"], bundle["prep"]
    tr_a, cal_a, te_a = prep_a.transform(fit_raw), prep_a.transform(cal_raw), prep_a.transform(test_raw)
    trv, te_b = prep_b.transform(trv_raw), prep_b.transform(test_raw)
    y_cal, y = cal_a["wait"].to_numpy(), te_b["wait"].to_numpy()
    lo_cal, hi_cal = F.predict_raw_interval(bundle["quantile_models"], cal_a)
    cqr = F.cqr_offsets(y_cal, lo_cal, hi_cal, F.review_path(cal_a), frozen["interval"]["method"])
    if DRY:   # the frozen offsets belong to the real calibration year
        bundle["cqr"] = cqr
    else:     # recomputed offsets must equal the ones frozen on validation
        assert abs(cqr["global"] - bundle["cqr"]["global"]) < 1e-9, (cqr, bundle["cqr"])
        if cqr["per_review_path"] is not None:
            assert all(abs(cqr["per_review_path"][g] - v) < 1e-9 for g, v in bundle["cqr"]["per_review_path"].items())
    pred = F.predict(bundle, test_raw)
    print(f"deployed bundle fitted and applied ({time.time() - t0:.0f}s)")

    # ------------------------------------------------ references
    y_tr_a, y_trv = tr_a["wait"].to_numpy(), trv["wait"].to_numpy()
    point_b = {C.SEED: pred["pred_days"].to_numpy()}
    for s in SEEDS[1:]:
        point_b[s] = np.clip(F.point_model(s).fit(trv[F.COLS], y_trv).predict(te_b[F.COLS]), 0, None)
    point_a = {s: np.clip(F.point_model(s).fit(tr_a[F.COLS], y_tr_a).predict(te_a[F.COLS]), 0, None) for s in SEEDS}
    p_a = F.same_day_classifier(frozen["same_day"]["params"]).fit(tr_a[F.COLS], (y_tr_a == 0).astype(int)) \
        .predict_proba(te_a[F.COLS])[:, 1]
    qm_refit = F.fit_quantiles(trv, frozen["interval"]["quantile_params"], C.SEED)
    lo_r_raw, hi_r_raw = F.predict_raw_interval(qm_refit, te_b)
    path_te = F.review_path(te_b)
    lo_r, hi_r = F.calibrated_interval(lo_r_raw, hi_r_raw, point_b[C.SEED], bundle["cqr"], path_te)
    lo_a_raw, hi_a_raw = F.predict_raw_interval(bundle["quantile_models"], te_a)

    starts = frozen["lookups"]
    trv_p, te_p = trv.assign(path=T.review_path(trv)), te_b.assign(path=path_te)
    preds = {
        "HGB": point_b[C.SEED],
        "B0 training mean": np.full(len(te_b), y_trv.mean()),
        "B1 training median": np.full(len(te_b), np.median(y_trv)),
        B2: T.lookup(trv_p[trv_p["AppliedDate"] >= f"{starts['B2']}-01-01"], te_p, [["PermitType", "PermitClass"], ["PermitType"]]),
        B3: T.lookup(trv_p[trv_p["AppliedDate"] >= f"{starts['B3']}-01-01"], te_p, B3_KEYS),
        "HGB (A, train only)": point_a[C.SEED],
    }
    print(f"references done ({time.time() - t0:.0f}s)")

    # ------------------------------------------------ point metrics + project-grouped bootstrap
    groups = te_b["ProjectGroup"].to_numpy()
    abs_err = {k: np.abs(y - p) for k, p in preds.items()}
    boot = grouped_bootstrap(groups, abs_err, n_boot=N_BOOT)
    point_res = {}
    for name, p in preds.items():
        m = r(F.point_metrics(y, p), 3)
        m["mae_95ci"] = ci95(boot[name])
        if name == "HGB":
            for ref in (B3, B2, "B1 training median", "B0 training mean", "HGB (A, train only)"):
                d = boot[name] - boot[ref]
                lo_d, hi_d = ci95(d)
                m[f"diff_vs {ref}"] = {"mean": round(float(abs_err[name].mean() - abs_err[ref].mean()), 2),
                                       "95ci": [lo_d, hi_d], "significant": bool(lo_d > 0 or hi_d < 0)}
        point_res[name] = m
    seed_maes = {"deployed (train+val)": [round(float(np.abs(y - point_b[s]).mean()), 2) for s in SEEDS],
                 "A (train only)": [round(float(np.abs(y - point_a[s]).mean()), 2) for s in SEEDS]}
    for k in list(seed_maes):
        seed_maes[k + " mean/sd"] = [round(float(np.mean(seed_maes[k])), 2), round(float(np.std(seed_maes[k])), 2)]

    # ------------------------------------------------ segments
    mid = pd.Timestamp("2024-01-01") if DRY else pd.Timestamp(C.TEST_START) + pd.DateOffset(months=6)
    te = te_p.assign(wait_band=pd.cut(y, F.WAIT_BANDS[0], labels=F.WAIT_BANDS[1]).astype(str),
                     half=np.where(te_p["AppliedDate"] < mid, "first half", "second half"),
                     followup=np.where(te_p["followup_ge_min"].eq(1), ">= 540 days", "< 540 days"))
    seg_masks = {f"segment={k}": v for k, v in segments(te).items()}
    for col in ["PermitType", "wait_band", "half", "followup", "path", "CostBand"]:
        for level, idx in te.groupby(col, observed=True).indices.items():
            mask = np.zeros(len(te), bool)
            mask[idx] = True
            seg_masks[f"{col}={level}"] = mask
    seg_rows = []
    for seg, mask in seg_masks.items():
        if mask.sum() == 0:
            continue
        by, level = seg.split("=", 1)
        for name, p in preds.items():
            seg_rows.append({"by": by, "level": level, "n": int(mask.sum()), "model": name,
                             **r(F.point_metrics(y[mask], p[mask]), 2)})
    seg_df = pd.DataFrame(seg_rows)
    core = seg_masks["segment=core_addalt_residential"]
    core_boot = grouped_bootstrap(groups[core], {k: abs_err[k][core] for k in ("HGB", B3, B2)}, n_boot=N_BOOT)
    core_res = {k: {"mae": round(float(abs_err[k][core].mean()), 2), "95ci": ci95(v)} for k, v in core_boot.items()}
    for ref in (B3, B2):
        d = core_boot["HGB"] - core_boot[ref]
        core_res[f"diff_HGB_vs {ref}"] = {"mean": round(float(abs_err["HGB"][core].mean() - abs_err[ref][core].mean()), 2),
                                          "95ci": ci95(d)}
    core_res["n"] = int(core.sum())

    # ------------------------------------------------ intervals
    ivals = {DEPLOYED: (pred["lower_80"].to_numpy(), pred["upper_80"].to_numpy()), REFIT: (lo_r, hi_r),
             "deployed quantiles before CQR": (lo_a_raw, hi_a_raw), "refit quantiles before CQR": (lo_r_raw, hi_r_raw)}
    miss = {k: 1.0 - ((y >= lo) & (y <= hi)) for k, (lo, hi) in ivals.items()}
    width = {k: hi - lo for k, (lo, hi) in ivals.items()}
    boot_miss, boot_w = grouped_bootstrap(groups, miss, n_boot=N_BOOT), grouped_bootstrap(groups, width, n_boot=N_BOOT)
    interval_res = {}
    for k, (lo, hi) in ivals.items():
        m = r(F.interval_metrics(y, lo, hi))
        m["coverage_95ci"] = sorted(ci95(1 - boot_miss[k]))
        m["mean_width_95ci"] = ci95(boot_w[k])
        interval_res[k] = m
    iv_rows = []
    for col in [None, "PermitType", "CostBand", "path", "half", "followup", "wait_band", "segment"]:
        if col is None:
            parts = {"all": np.arange(len(te))}
        elif col == "segment":
            parts = {"core_addalt_residential": np.flatnonzero(core)}
        else:
            parts = te.groupby(col, observed=True).indices
        for level, idx in parts.items():
            for k, (lo, hi) in ivals.items():
                if "before CQR" in k and col not in (None, "PermitType", "path"):
                    continue
                iv_rows.append({"by": col or "all", "level": str(level), "n": len(idx), "interval": k,
                                **r(F.interval_metrics(y[idx], lo[idx], hi[idx]))})
    iv_df = pd.DataFrame(iv_rows)

    # ------------------------------------------------ same-day classifier
    s = (y == 0).astype(int)
    p_b = pred["p_same_day"].to_numpy()
    recent = trv_p[trv_p["AppliedDate"] >= RECENT_START]
    half = te["half"].to_numpy()
    under1 = point_b[C.SEED] < 1
    clf_res = {"deployed (train+val)": r(F.prob_metrics(s, p_b)), "A (train only)": r(F.prob_metrics(s, p_a)),
               "constant recent training rate (2021+)": r(F.prob_metrics(s, np.full(len(te), recent["wait"].eq(0).mean()))),
               "group share lookup (B3 keys, 2021+)": r(F.prob_metrics(s, share_lookup(recent, te_p, B3_KEYS))),
               "precision_at_top_deployed": r(F.precision_at_top(s, p_b)),
               "reliability_deployed": F.reliability_table(s, p_b),
               "point_pred_under_1_day_rule": {"share_flagged": round(float(under1.mean()), 4),
                                               "precision": round(float(s[under1].mean()), 4) if under1.any() else None,
                                               "recall": round(float(under1[s == 1].mean()), 4)},
               "by_half_deployed": {h: r(F.prob_metrics(s[half == h], p_b[half == h])) for h in ("first half", "second half")}}

    # ------------------------------------------------ write results, save the deployed bundle
    results = {
        "mode": manifest["mode"],
        "rows": {"fit_train": len(tr_a), "calibration_val": len(cal_a), "fit_train_val": len(trv), "test": len(te),
                 "test_followup_lt_540": int(te["followup"].eq("< 540 days").sum())},
        "point": point_res, "hgb_mae_by_seed": seed_maes, "core_addalt_residential": core_res,
        "intervals": interval_res, "cqr_offsets": bundle["cqr"], "same_day": clf_res,
        "bootstrap": f"{N_BOOT} resamples of ProjectGroup, paired, seed-42 models",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    seg_df.to_csv(out_dir / "test_segments.csv", index=False)
    iv_df.to_csv(out_dir / "test_intervals.csv", index=False)

    info = {"created_at": now(), "data": str(C.PERMITS_PATH.relative_to(C.ROOT)), "data_sha256": F.sha256(C.PERMITS_PATH),
            "data_date": C.DATA_DATE,
            "point_model_and_classifier_fit": {"applied": [C.TIME_TRAIN_START, C.TEST_START if not DRY else C.VAL_START],
                                               "rows": len(trv)},
            "quantile_models_fit": {"applied": [C.TIME_TRAIN_START, C.VAL_START if not DRY else "2022-07-01"], "rows": len(tr_a)},
            "cqr_calibration": {"applied": [C.VAL_START, C.TEST_START] if not DRY else ["2022-07-01", C.VAL_START],
                                "rows": len(cal_a), **bundle["cqr"]},
            "inputs": bundle["inputs"], "point_params": F.chosen_point_params(), "frozen_config": frozen,
            "packages": manifest["packages"], "python": manifest["python"],
            "contents": {"prep": "ZipFixer + RarePooler + cost imputer fitted on train + val (point model, classifier, app cost fill)",
                         "zip_fixer / rare_pooler / cost_imputer": "the same objects as prep's, for direct access",
                         "point_model": "HGB absolute error (conditional median), days",
                         "same_day_classifier": "HGB classifier, P(wait = 0)",
                         "interval_prep": "ZipFixer + RarePooler fitted on train (for the quantile models)",
                         "quantile_models": "{0.1, 0.9}: HGB quantile loss on wait + U[0,1)",
                         "cqr": "whole-day CQR offsets (log1p) from the validation year"},
            "usage": ("import sys; sys.path.insert(0, 'src'); import final_models as F; b = F.load_bundle(); "
                      "row = F.make_input(b, 'Addition/Alteration', 'Single Family/Duplex', 30000, '98122', "
                      "'2026-07-15', 'plan review'); F.predict(b, row)")}
    bundle["version"] = info
    bundle.update(zip_fixer=prep_b.zip_fixer, rare_pooler=prep_b.rare_pooler, cost_imputer=prep_b.cost_imputer)
    bundle_path = models_dir / F.BUNDLE_PATH.name
    joblib.dump(bundle, bundle_path, compress=3)
    reloaded = joblib.load(bundle_path)
    assert np.allclose(F.predict(reloaded, test_raw).to_numpy(), pred.to_numpy()), "reloaded bundle predicts differently"
    info["example_core_case"] = F.example_predictions(reloaded)
    (models_dir / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    manifest["finished_at"] = now()
    manifest["runtime_seconds"] = round(time.time() - t0)
    outputs = [out_dir / n for n in ("test_results.json", "test_segments.csv", "test_intervals.csv")]
    if not DRY:
        outputs += [bundle_path, models_dir / "model_info.json"]
    manifest["outputs_sha256"] = {str(p.relative_to(C.ROOT)): F.sha256(p) for p in outputs}
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("diff")} for k, v in point_res.items()}, indent=1))
    print(json.dumps({k: v for k, v in point_res["HGB"].items() if k.startswith("diff")}, indent=1))
    print("seed MAEs", seed_maes)
    print("core", core_res)
    print(json.dumps(interval_res, indent=1))
    print(json.dumps({k: v for k, v in clf_res.items() if k != "reliability_deployed"}, indent=1))
    print(json.dumps(info["example_core_case"], indent=1))
    print(f"written to {out_dir}; bundle {bundle_path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

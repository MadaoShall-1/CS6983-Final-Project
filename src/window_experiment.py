"""Compare three training start years (2015 / 2019 / 2021) on the validation year.

Reads the cleaned data (src/clean.py) and the shared rules (src/features.py).
Fitted steps - ZIP hot-deck / correction and pooling of rare levels - are
fitted on each window's training rows only.

Only the validation period (applied 2023-07-01 to 2024-06-30) is scored. Test
and later rows are dropped on load and never used here. Hyper-parameters are
fixed (not tuned); this run answers "which start year", not "which model".
Decision (2026-11-18): train from 2015; see docs/data_investigation_log.md section 4.

Run from the project folder (after clean.py):
    .venv/Scripts/python src/window_experiment.py
Writes reports/experiments/window_start.json and window_start_segments.csv
"""
import json

import numpy as np
import pandas as pd

import config as C
from evaluation import HGB_PARAMS, fixed_hgb, grouped_bootstrap, segments
from features import (CAT_FEATURES as CATS, MIN_LEVEL, NUM_FEATURES as NUMS, REVIEW_PATH_FLAGS,
                      RarePooler, ZipFixer, check_features, load_permits)

OUT_DIR = C.REPORTS_DIR / "experiments"
STARTS = ["2015-01-01", "2019-01-01", "2021-01-01"]
N_BOOT = 1000
SEEDS = [42, 43, 44]
FEATURE_SETS = {"structured": NUMS, "structured+review_path": NUMS + REVIEW_PATH_FLAGS}


def prepare() -> pd.DataFrame:
    df = load_permits(splits=["train", "val"], issued_only=True)
    assert not df["split_time"].isin(["test", "recent"]).any(), "test period must not be loaded"
    df["applied"] = df["AppliedDate"]
    df["wait"] = df["wait_days"]
    return df


def hgb(nums, seed):
    check_features(CATS + nums)
    return fixed_hgb(CATS, nums, seed)


def lookup_median(train, val):
    """B2: median by PermitType x PermitClass (n >= 30), else PermitType (n >= 30), else overall."""
    pred = pd.Series(train["wait"].median(), index=val.index, dtype=float)
    for keys in (["PermitType"], ["PermitType", "PermitClass"]):
        g = train.groupby(keys)["wait"].agg(["median", "size"])
        g = g[g["size"] >= MIN_LEVEL]["median"]
        m = val.set_index(keys).index.map(g)
        pred = pd.Series(np.where(pd.notna(m), m, pred), index=val.index)
    return pred.to_numpy()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = prepare()
    val_raw = data[data["split_time"].eq("val")]
    preds, info, rows = {}, {}, []

    for start in STARTS:
        tag = start[:4]
        train_raw = data[(data["applied"] >= start) & data["split_time"].eq("train")]
        fixer = ZipFixer().fit(train_raw)
        train_z, val_z = fixer.transform(train_raw), fixer.transform(val_raw)
        pooler = RarePooler().fit(train_z)
        train, val = pooler.transform(train_z), pooler.transform(val_z)
        y = train["wait"].to_numpy()
        info[tag] = {"train_rows": len(train), "val_rows": len(val),
                     "train_zip_imputed_share": round(float(train["ZipImputed"].mean()), 4),
                     "val_zip_imputed_share": round(float(val["ZipImputed"].mean()), 4),
                     "pooled_levels": {c: sorted(set(train_raw[c]) - set(train[c]))
                                       for c in ["PermitType", "PermitClass", "HousingCategory"]},
                     "models": {}}
        preds[f"{tag}|B1 median"] = np.full(len(val), np.median(y))
        preds[f"{tag}|B2 type x class median"] = lookup_median(train, val)
        for fs, nums in FEATURE_SETS.items():
            maes, iters, seed_preds = [], [], []
            for seed in SEEDS:
                m = hgb(nums, seed).fit(train[CATS + nums], y)
                p = m.predict(val[CATS + nums])
                seed_preds.append(p)
                maes.append(float(np.abs(val["wait"] - p).mean()))
                iters.append(int(m[-1].n_iter_))
            preds[f"{tag}|HGB {fs}"] = seed_preds[0]  # seed 42 for bootstrap and segments
            info[tag]["models"][f"HGB {fs}"] = {"val_mae_by_seed": [round(v, 2) for v in maes],
                                                "val_mae_mean": round(float(np.mean(maes)), 2),
                                                "val_mae_sd": round(float(np.std(maes)), 2), "n_iter": iters}
        print(f"start {tag}: train {len(train):,} rows done")

    y_val = val_raw["wait"].to_numpy()
    seg = segments(val_raw)  # segments use the unpooled type / class labels
    abs_err = {k: np.abs(y_val - p) for k, p in preds.items()}
    for k, e in abs_err.items():
        tag, model = k.split("|")
        for s, mask in seg.items():
            rows.append({"start": tag, "model": model, "segment": s, "n": int(mask.sum()),
                         "mae": round(float(e[mask].mean()), 2),
                         "rmse": round(float(np.sqrt(((y_val - preds[k])[mask] ** 2).mean())), 2)})
        info[tag]["models"].setdefault(model, {})["val_mae_seed42" if model.startswith("HGB") else "val_mae"] = \
            round(float(e.mean()), 2)

    boot = grouped_bootstrap(val_raw["ProjectGroup"].to_numpy(), abs_err, n_boot=N_BOOT)
    for k, b in boot.items():
        tag, model = k.split("|")
        entry = info[tag]["models"][model]
        entry["val_mae_95ci"] = [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]
        if tag != "2015":
            diff = b - boot[f"2015|{model}"]
            entry["diff_vs_2015"] = {"mean": round(float(diff.mean()), 2),
                                     "95ci": [round(float(np.percentile(diff, 2.5)), 2),
                                              round(float(np.percentile(diff, 97.5)), 2)]}

    summary = {}
    for model in ["B2 type x class median"] + [f"HGB {fs}" for fs in FEATURE_SETS]:
        key = "val_mae" if model.startswith("B") else "val_mae_mean"
        summary[model] = {t: info[t]["models"][model][key] for t in info}

    result = {"data": str(C.PERMITS_PATH.relative_to(C.ROOT)), "train_end": C.VAL_START,
              "val_period": [C.VAL_START, C.TEST_START], "test_used": False,
              "hgb_params": HGB_PARAMS,
              "seeds": SEEDS, "bootstrap": f"{N_BOOT} resamples of ProjectGroup", "windows": info,
              "decision": "train from 2015 (2026-11-18); era-unaware lookups use a recent window",
              "val_mae_summary": summary}
    (OUT_DIR / "window_start.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                               encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "window_start_segments.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

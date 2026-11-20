"""Phase 2: which feature groups to keep (validation only).

Wrapper-style comparison (L3 p55, p58-59): the model is fixed (evaluation.fixed_hgb,
3 seeds) and only the feature groups change. Every configuration is compared with
the reference R by a paired, project-grouped bootstrap on the validation year.

    R   = all structured features + review path (STFI, "per plan"), exact coordinates
    A   text:      no text / R / 30 keywords / TF-IDF + SVD (k = 25, 50, 100)
    B   cost:      without LogCost and CostStatus
    C   location:  ZIP-centre coordinates (what the app can supply) / ZIP only / coordinates only
    D   drop one group: PermitClass, HousingCategory, DependentBuilding, Era + AppliedYear, AppliedMonth
    E   round 2 (stepwise backward elimination from the round-1 results): F1-F5, also compared with F1

Training: applied 2015-01 to 2023-06; validation: 2023-07 to 2024-06. Test rows are
never loaded. Everything fitted (ZIP fill, pooling, TF-IDF vocabulary, SVD, ZIP centres)
uses training rows only.

Run from the project folder (after clean.py):
    .venv/Scripts/python src/feature_experiment.py
Writes reports/experiments/feature_selection.json and feature_selection_segments.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import f_regression

import config as C
from evaluation import HGB_PARAMS, ci95, fixed_hgb, grouped_bootstrap, segments
from features import (CAT_FEATURES, KW_COLS, NUM_FEATURES, REVIEW_PATH_FLAGS, TEXT_COLUMN,
                      RarePooler, ZipFixer, check_features, load_permits)

OUT_DIR = C.REPORTS_DIR / "experiments"
SEEDS = [42, 43, 44]
SVD_MAX = 100
TFIDF = {"stop_words": "english", "ngram_range": (1, 2), "min_df": 20, "max_features": 20000}

BASE_CATS = list(CAT_FEATURES)
BASE_NUMS = list(NUM_FEATURES) + REVIEW_PATH_FLAGS


def drop(cols, *names):
    return [c for c in cols if c not in names]


# name -> (group, categorical features, numeric features, coordinates, svd components)
CONFIGS = {
    "R reference": ("ref", BASE_CATS, BASE_NUMS, "exact", 0),
    "A no text": ("A text", BASE_CATS, drop(BASE_NUMS, *REVIEW_PATH_FLAGS), "exact", 0),
    "A 30 keywords": ("A text", BASE_CATS, drop(BASE_NUMS, *REVIEW_PATH_FLAGS) + KW_COLS, "exact", 0),
    "A TF-IDF k=25": ("A text", BASE_CATS, BASE_NUMS, "exact", 25),
    "A TF-IDF k=50": ("A text", BASE_CATS, BASE_NUMS, "exact", 50),
    "A TF-IDF k=100": ("A text", BASE_CATS, BASE_NUMS, "exact", 100),
    "B no cost": ("B cost", drop(BASE_CATS, "CostStatus"), drop(BASE_NUMS, "LogCost"), "exact", 0),
    "C ZIP-centre coordinates": ("C location", BASE_CATS, BASE_NUMS, "centre", 0),
    "C ZIP only": ("C location", BASE_CATS, drop(BASE_NUMS, "x_km", "y_km"), "exact", 0),
    "C coordinates only": ("C location", drop(BASE_CATS, "Zip"), drop(BASE_NUMS, "ZipImputed"), "exact", 0),
    "D drop PermitClass": ("D drop", drop(BASE_CATS, "PermitClass"), BASE_NUMS, "exact", 0),
    "D drop HousingCategory": ("D drop", drop(BASE_CATS, "HousingCategory"), BASE_NUMS, "exact", 0),
    "D drop DependentBuilding": ("D drop", BASE_CATS, drop(BASE_NUMS, "DependentBuilding"), "exact", 0),
    "D drop Era + AppliedYear": ("D drop", drop(BASE_CATS, "Era"), drop(BASE_NUMS, "AppliedYear"), "exact", 0),
    "D drop AppliedMonth": ("D drop", drop(BASE_CATS, "AppliedMonth"), BASE_NUMS, "exact", 0),
}

# Round 2 (stepwise backward elimination, L3 p55): built from round-1 results. F1 removes
# what round 1 showed should go (DependentBuilding and AppliedMonth hurt; coordinates add
# nothing beyond ZIP and the app only has a ZIP); then PermitClass and HousingCategory,
# which overlap, are removed together and separately; F5 also tests the date features.
F1_CATS = drop(BASE_CATS, "AppliedMonth")
F1_NUMS = drop(BASE_NUMS, "DependentBuilding", "x_km", "y_km")
CONFIGS.update({
    "F1 R - DependentBuilding - AppliedMonth - coordinates": ("E round 2", F1_CATS, F1_NUMS, "exact", 0),
    "F2 F1 - PermitClass": ("E round 2", drop(F1_CATS, "PermitClass"), F1_NUMS, "exact", 0),
    "F3 F1 - HousingCategory": ("E round 2", drop(F1_CATS, "HousingCategory"), F1_NUMS, "exact", 0),
    "F4 F1 - PermitClass - HousingCategory": ("E round 2", drop(F1_CATS, "PermitClass", "HousingCategory"),
                                              F1_NUMS, "exact", 0),
    "F5 F4 - Era - AppliedYear": ("E round 2", drop(F1_CATS, "PermitClass", "HousingCategory", "Era"),
                                  drop(F1_NUMS, "AppliedYear"), "exact", 0),
})
F1_NAME = "F1 R - DependentBuilding - AppliedMonth - coordinates"


def prepare():
    data = load_permits(splits=["train", "val"], issued_only=True)
    data["wait"] = data["wait_days"]
    train_raw = data[data["split_time"].eq("train")]
    val_raw = data[data["split_time"].eq("val")]
    fixer = ZipFixer().fit(train_raw)
    train, val = fixer.transform(train_raw), fixer.transform(val_raw)
    # ZIP-centre coordinates: what the app has when the user only gives a ZIP
    centre = train.groupby("Zip")[["x_km", "y_km"]].median()
    for df in (train, val):
        df["x_centre"] = df["Zip"].map(centre["x_km"])
        df["y_centre"] = df["Zip"].map(centre["y_km"])
    pooler = RarePooler().fit(train)
    return pooler.transform(train).reset_index(drop=True), pooler.transform(val).reset_index(drop=True)


def text_components(train, val):
    """TF-IDF (L8 p55) fitted on training descriptions, reduced with TruncatedSVD (L3 p90-92)."""
    vec = TfidfVectorizer(**TFIDF).fit(train[TEXT_COLUMN])
    xt, xv = vec.transform(train[TEXT_COLUMN]), vec.transform(val[TEXT_COLUMN])
    svd = TruncatedSVD(n_components=SVD_MAX, random_state=C.SEED).fit(xt)
    zt, zv = svd.transform(xt), svd.transform(xv)
    cols = [f"svd_{i}" for i in range(SVD_MAX)]
    train = pd.concat([train, pd.DataFrame(zt, columns=cols)], axis=1)
    val = pd.concat([val, pd.DataFrame(zv, columns=cols)], axis=1)
    cum = np.cumsum(svd.explained_variance_ratio_)
    # Filter ranking for explanation only (L3 p55-57): terms most related to log wait
    f, _ = f_regression(xt, np.log1p(train["wait"].to_numpy()))
    terms = vec.get_feature_names_out()
    has = (xt > 0).tocsc()
    top = []
    for i in np.argsort(-np.nan_to_num(f))[:25]:
        m = has[:, i].toarray().ravel()
        top.append({"term": terms[i], "F": round(float(f[i]), 1), "docs": int(m.sum()),
                    "median_wait_with": float(np.median(train["wait"][m])),
                    "median_wait_without": float(np.median(train["wait"][~m]))})
    info = {"vocabulary": len(terms), "params": {**TFIDF, "ngram_range": list(TFIDF["ngram_range"])},
            "svd_cumulative_variance": {k: round(float(cum[k - 1]), 4) for k in (10, 25, 50, 100)},
            "svd_variance_first_10": [round(float(v), 4) for v in svd.explained_variance_ratio_[:10]],
            "top_terms_by_f_regression_on_log1p_wait": top}
    return train, val, info


def frame(df, coords):
    if coords == "centre":
        df = df.assign(x_km=df["x_centre"], y_km=df["y_centre"])
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val, text_info = text_components(*prepare())
    y = train["wait"].to_numpy()
    y_val = val["wait"].to_numpy()
    seg = segments(val)

    results, preds, rows = {}, {}, []
    for name, (group, cats, nums, coords, k) in CONFIGS.items():
        check_features(cats + nums + ([TEXT_COLUMN] if k else []))
        num_cols = nums + [f"svd_{i}" for i in range(k)]
        tr, va = frame(train, coords), frame(val, coords)
        maes, iters, first = [], [], None
        for seed in SEEDS:
            m = fixed_hgb(cats, num_cols, seed).fit(tr[cats + num_cols], y)
            p = m.predict(va[cats + num_cols])
            first = p if first is None else first
            maes.append(float(np.abs(y_val - p).mean()))
            iters.append(int(m[-1].n_iter_))
        preds[name] = first  # seed 42: bootstrap and segments
        results[name] = {"group": group, "categorical": cats, "numeric": nums, "coordinates": coords,
                         "svd_components": k, "val_mae_by_seed": [round(v, 2) for v in maes],
                         "val_mae_mean": round(float(np.mean(maes)), 2), "val_mae_sd": round(float(np.std(maes)), 2),
                         "n_iter": iters}
        print(f"{name:28s} val MAE {np.mean(maes):6.2f} +/- {np.std(maes):.2f}")

    abs_err = {k: np.abs(y_val - p) for k, p in preds.items()}
    boot = grouped_bootstrap(val["ProjectGroup"].to_numpy(), abs_err)
    for name, r in results.items():
        r["val_mae_seed42"] = round(float(abs_err[name].mean()), 2)
        r["val_mae_95ci"] = ci95(boot[name])
        refs = [] if name == "R reference" else ["R reference"]
        if r["group"] == "E round 2" and name != F1_NAME:
            refs.append(F1_NAME)
        for ref in refs:
            d = boot[name] - boot[ref]
            lo, hi = ci95(d)
            key = "diff_vs_R" if ref == "R reference" else "diff_vs_F1"
            r[key] = {"mean": round(float(d.mean()), 2), "95ci": [lo, hi], "significant": bool(lo > 0 or hi < 0)}
        for s, mask in seg.items():
            rows.append({"config": name, "segment": s, "n": int(mask.sum()),
                         "mae": round(float(abs_err[name][mask].mean()), 2)})
        r["core_addalt_residential_mae"] = round(float(abs_err[name][seg["core_addalt_residential"]].mean()), 2)

    result = {"data": str(C.PERMITS_PATH.relative_to(C.ROOT)), "train": [C.TIME_TRAIN_START, C.VAL_START],
              "val": [C.VAL_START, C.TEST_START], "test_used": False, "train_rows": len(train),
              "val_rows": len(val), "hgb_params": HGB_PARAMS, "seeds": SEEDS,
              "bootstrap": "1000 resamples of ProjectGroup, paired, seed-42 predictions",
              "reference": "R reference", "configs": results, "text": text_info}
    (OUT_DIR / "feature_selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str),
                                                    encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT_DIR / "feature_selection_segments.csv", index=False)


if __name__ == "__main__":
    main()

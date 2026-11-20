"""Read-only checks on the full 2026-11-18 snapshot, used to choose the processing rules.

Every number quoted in docs/data_investigation_log.md and
docs/lecture_methods_for_data_processing.md comes from this script. It does not
change the data; it only writes a JSON summary (clean.py checks its counts against it).

Run from the project folder:
    .venv/Scripts/python src/check_dataset.py
Writes reports/data_checks/dataset_investigation.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
from features import LEAKY_TEXT

SNAPSHOT = C.RAW_SNAPSHOT
OUT = C.INVESTIGATION_PATH

# Seattle bounding box and a flat-earth km conversion around 47.6 N.
LAT_RANGE, LON_RANGE = (47.45, 47.78), (-122.47, -122.22)
KM_PER_DEG_LAT, KM_PER_DEG_LON = 111.0, 111.0 * np.cos(np.deg2rad(47.6))
BROAD_POST_OUTCOME = r"closed as incomplete|expired permit|cancel|withdrawn"


def share(mask) -> float:
    return round(float(np.mean(mask)), 4)


def load() -> pd.DataFrame:
    df = pd.read_csv(SNAPSHOT, dtype=str, low_memory=False)
    for c in ["applieddate", "issueddate"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["cost"] = pd.to_numeric(df["estprojectcost"], errors="coerce")
    for c in ["latitude", "longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["year"] = df["applieddate"].dt.year
    df["wait"] = (df["issueddate"] - df["applieddate"]).dt.days
    return df


def target_checks(a: pd.DataFrame, iss: pd.DataFrame) -> dict:
    w = iss["wait"]
    by_year = iss[iss.year.between(2010, 2026)].groupby("year")["wait"]
    issued_share = a[a.year.between(2015, 2026)].groupby("year")["issueddate"].apply(lambda s: s.notna().mean())
    cohort = iss[(iss.applieddate >= "2018-01-01") & (iss.applieddate < "2023-01-01")]["wait"]
    return {
        "rows_with_applied_date": len(a),
        "issued_valid_rows": len(iss),
        "negative_wait_rows": int((a["wait"] < 0).sum()),
        "applied_before_1950": int((a.year < 1950).sum()),
        "issued_before_1950": int((a["issueddate"].dt.year < 1950).sum()),
        "wait_quantiles": {str(q): float(w.quantile(q)) for q in [0.25, 0.5, 0.75, 0.9, 0.95, 0.99]},
        "wait_mean": round(float(w.mean()), 2), "wait_max": int(w.max()),
        "same_day_share": share(w == 0),
        "skew_raw": round(float(w.skew()), 2), "skew_log1p": round(float(np.log1p(w).skew()), 2),
        "same_day_share_by_year": by_year.apply(lambda s: share(s == 0)).to_dict(),
        "median_by_year": by_year.median().to_dict(),
        "issued_share_by_applied_year": issued_share.round(4).to_dict(),
        "cohort_2018_2022_share_issued_within_days": {d: share(cohort <= d) for d in [90, 180, 365, 540, 730, 1095]},
    }


def no_issue_checks(a: pd.DataFrame) -> dict:
    noi = a[a["issueddate"].isna()]
    t = a[a.year.between(2015, 2024)]
    return {
        "rows": len(noi),
        "by_status": noi["statuscurrent"].fillna("(blank)").value_counts().to_dict(),
        "not_issued_share_2015_2024_by_type": t.groupby(t["permittypedesc"].fillna("(blank)"))["issueddate"]
        .apply(lambda s: round(1 - s.notna().mean(), 4)).to_dict(),
    }


def cost_checks(a: pd.DataFrame, iss: pd.DataFrame) -> dict:
    era = pd.cut(a.year, [1900, 2014, 2018, 2020, 2027], labels=["<=2014", "2015-18", "2019-20", "2021-26"])
    b = a[a.year >= 2015].copy()
    b["era"] = np.where(b.year <= 2018, "2015-18", "2019+")
    b["state"] = np.select([b.cost.isna(), b.cost.eq(0)], ["missing", "zero"], "positive")
    b["type"] = b["permittypedesc"].fillna("(blank)")
    states = pd.crosstab([b.type, b.era], b.state, normalize="index").round(4)
    states["n"] = b.groupby(["type", "era"]).size()
    bi = b[(b["wait"] >= 0) & (b.applieddate < "2025-06-01") & b.issueddate.notna()]
    waits = bi.groupby(["type", "era", "state"])["wait"].agg(["size", "median"])
    pos = iss[(iss.year >= 2015) & (iss.cost > 0)]
    return {
        "missing_share": share(a.cost.isna()), "zero_share": share(a.cost.eq(0)),
        "quantiles": {str(q): float(a.cost.quantile(q)) for q in [0.01, 0.5, 0.9, 0.99, 0.999]},
        "max": float(a.cost.max()),
        "missing_share_by_era": a.groupby(era, observed=True)["cost"].apply(lambda s: share(s.isna())).to_dict(),
        "zero_share_by_era": a.groupby(era, observed=True)["cost"].apply(lambda s: share(s.eq(0))).to_dict(),
        "missing_share_all_years_by_type": a.groupby(a["permittypedesc"].fillna("(blank)"))["cost"]
        .apply(lambda s: share(s.isna())).to_dict(),
        "state_share_by_type_and_era_2015plus": {f"{t} | {e}": row.to_dict() for (t, e), row in states.iterrows()},
        "issued_wait_by_type_era_state": {f"{t} | {e} | {s}": {"n": int(r["size"]), "median": float(r["median"])}
                                          for (t, e, s), r in waits.iterrows()},
        "spearman_cost_wait_2015plus_cost_gt0": round(float(spearmanr(pos.cost, pos.wait).correlation), 3),
        "equal_depth_quintile_edges_2015_2023_issued_cost_gt0":
            pos[pos.year <= 2023].cost.quantile([0.2, 0.4, 0.6, 0.8]).round(-2).to_dict(),
    }


def category_checks(a: pd.DataFrame) -> dict:
    era = pd.cut(a.year, [1900, 2014, 2018, 2020, 2027], labels=["<=2014", "2015-18", "2019-20", "2021-26"])
    out = {}
    for c in ["permittypedesc", "permitclass", "permitclassmapped", "permittypemapped",
              "housingcategory", "dependentbuilding"]:
        out[f"{c}_counts"] = a[c].fillna("(blank)").value_counts().to_dict()
        if c in ("permittypedesc", "permitclass", "housingcategory", "dependentbuilding"):
            ct = pd.crosstab(a[c].fillna("(blank)"), era)
            out[f"{c}_by_era"] = {k: {str(e): int(v) for e, v in row.items()} for k, row in ct.iterrows()}
    pc = a[["permitclass", "permitclassmapped"]].fillna("(blank)")
    out["permitclassmapped_is_function_of_permitclass"] = bool(pc.groupby("permitclass")["permitclassmapped"].nunique().max() == 1)
    blank = a[a["permittypedesc"].isna()]
    out["blank_permittypedesc_by_permittypemapped"] = blank["permittypemapped"].fillna("(blank)").value_counts().to_dict()
    z = a["originalzip"].astype("string").str.strip().str[:5]
    valid = z.str.fullmatch(r"98\d{3}").fillna(False).astype(bool)
    counts = z[valid].value_counts()
    out["zip"] = {
        "valid_share": share(valid), "blank_rows": int(a["originalzip"].isna().sum()),
        "malformed_rows": int((~valid & a["originalzip"].notna()).sum()),
        "valid_levels": int(counts.size), "levels_under_30": int((counts < 30).sum()),
        "blank_share_by_era": a.groupby(era, observed=True)["originalzip"].apply(lambda s: share(s.isna())).to_dict(),
    }
    return out


def coordinate_checks(a: pd.DataFrame) -> dict:
    has = a[["latitude", "longitude"]].notna().all(axis=1)
    inside = a.latitude.between(*LAT_RANGE) & a.longitude.between(*LON_RANGE)
    z = a["originalzip"].astype("string").str.strip().str[:5]
    g = a[has & z.str.fullmatch(r"98\d{3}").fillna(False).astype(bool)].assign(zip=z)
    cent = g.groupby("zip")[["latitude", "longitude"]].median()
    lat_c = g["zip"].map(cent["latitude"]); lon_c = g["zip"].map(cent["longitude"])
    km = np.hypot((g.latitude - lat_c) * KM_PER_DEG_LAT, (g.longitude - lon_c) * KM_PER_DEG_LON)
    return {
        "missing_share": share(~has), "outside_seattle_box": int((has & ~inside).sum()),
        "km_to_zip_median_centre": {str(q): round(float(km.quantile(q)), 2) for q in [0.5, 0.9, 0.99, 0.999, 1.0]},
        "rows_over_5km": int((km > 5).sum()),
    }


def duplicate_checks(a: pd.DataFrame, iss: pd.DataFrame) -> dict:
    key = a["originaladdress1"].fillna("") + "|" + a["applieddate"].dt.date.astype(str)
    vc = key.value_counts()
    key2 = (iss["originaladdress1"].fillna("") + "|" + iss["applieddate"].dt.date.astype(str)
            + "|" + iss["issueddate"].dt.date.astype(str))
    addr = a["originaladdress1"].fillna("")
    cols = [c for c in a.columns if c not in ("permitnum", "link", "year", "wait", "cost")]
    return {
        "address_applied_groups_size_ge2": int((vc > 1).sum()),
        "rows_in_those_groups": int(key.map(vc).gt(1).sum()), "largest_group": int(vc.max()),
        "issued_rows_sharing_address_applied_issued": int(key2.map(key2.value_counts()).gt(1).sum()),
        "rows_whose_address_repeats_any_date": int(addr.map(addr.value_counts()).gt(1).sum()),
        "rows_identical_except_permitnum_link": int(a.duplicated(subset=cols).sum()),
        "duplicate_permitnum": int(a["permitnum"].duplicated().sum()),
    }


def description_checks(a: pd.DataFrame, iss: pd.DataFrame) -> dict:
    d = a["description"].fillna("")
    up = d.str.upper()
    return {
        "missing_share": share(a["description"].isna()),
        "words": {str(q): float(d.str.split().str.len().quantile(q)) for q in [0.5, 0.9, 0.99]},
        "stfi_rows": int(d.str.contains(r"\bSTFI\b|subject to field inspection", case=False).sum()),
        "per_plan_rows": int(d.str.contains(r"per plan", case=False).sum()),
        "post_outcome_rows_broad_regex": int(d.str.contains(BROAD_POST_OUTCOME, case=False).sum()),
        "post_outcome_rows_features_LEAKY_TEXT": int(up.str.contains(LEAKY_TEXT).sum()),
        "post_outcome_rows_features_LEAKY_TEXT_issued_only": int(
            iss["description"].fillna("").str.upper().str.contains(LEAKY_TEXT).sum()),
    }


def window_checks(iss: pd.DataFrame) -> dict:
    """Describe the three candidate training windows; val is fixed (2023-07 to 2024-06)."""
    val = iss[(iss.applieddate >= C.VAL_START) & (iss.applieddate < C.TEST_START)]
    out = {"val_rows": len(val)}
    for start in ["2015-01-01", "2019-01-01", "2021-01-01"]:
        t = iss[(iss.applieddate >= start) & (iss.applieddate < C.VAL_START)]
        types = t["permittypedesc"].fillna("(blank)")
        med = t.groupby(types)["wait"].median()
        pred = val["permittypedesc"].fillna("(blank)").map(med).fillna(t["wait"].median())
        out[start[:4]] = {
            "train_rows": len(t), "same_day_share": share(t["wait"] == 0), "median_wait": float(t["wait"].median()),
            "cost_missing_share": share(t.cost.isna()), "cost_zero_share": share(t.cost.eq(0)),
            "permitclass_blank_share": share(t["permitclass"].isna()), "zip_blank_share": share(t["originalzip"].isna()),
            "types_under_300_rows": {k: int(v) for k, v in types.value_counts().items() if v < 300},
            "val_mae_type_median_lookup": round(float(np.abs(val["wait"] - pred).mean()), 1),
            "val_mae_global_median": round(float(np.abs(val["wait"] - t["wait"].median()).mean()), 1),
        }
    return out


def main():
    df = load()
    a = df[df["applieddate"].notna()].copy()
    iss = a[a["issueddate"].notna() & (a["wait"] >= 0) & (a.year > 1950) & (a["issueddate"].dt.year > 1950)]
    result = {
        "snapshot": str(SNAPSHOT.relative_to(C.ROOT)), "rows": len(df), "columns": df.shape[1] - 3,  # minus cost/year/wait added in load()
        "target": target_checks(a, iss), "no_issue_date": no_issue_checks(a),
        "est_project_cost": cost_checks(a, iss), "categoricals": category_checks(a),
        "coordinates": coordinate_checks(a), "multi_permit_projects": duplicate_checks(a, iss),
        "description": description_checks(a, iss), "training_windows": window_checks(iss),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"wrote {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()

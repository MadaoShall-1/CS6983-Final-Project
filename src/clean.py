"""Clean the frozen 2026-11-18 snapshot and write the shared processed data.

Rules come from docs/lecture_methods_for_data_processing.md; the feature rules
themselves live in features.py. Nothing here is fitted on the data, so the
output can be shared by every later step. Fitted steps (ZIP hot-deck, pooling
rare levels, imputation, scaling) happen in the training code on training rows.

Run from the project folder:
    .venv/Scripts/python src/clean.py

Outputs (data/processed/):
    permits.csv.gz        every application with a valid AppliedDate: outcome,
                          target, follow-up, rule features, splits
    issuance_audit.csv    applications by year x type x outcome
    clean_summary.json    counts for the report, cross-checked against
                          reports/data_checks/dataset_investigation.json
Read permits.csv.gz with features.load_permits() so every column has the right type.
"""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from features import ALLOWED_RAW, LEAKY_TEXT, build_rule_features, project_group

TERMINATED = {"Canceled", "Withdrawn", "Expired", "Denied", "Closed", "Completed"}
ID_COLUMNS = ["permitnum", "originaladdress1", "statuscurrent", "issueddate"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> pd.DataFrame:
    info = json.loads(C.SNAPSHOT_INFO.read_text(encoding="utf-8"))
    assert sha256(C.RAW_SNAPSHOT) == info["sha256"], "snapshot changed; it is supposed to stay frozen"
    return pd.read_csv(C.RAW_SNAPSHOT, dtype=str, usecols=ALLOWED_RAW + ID_COLUMNS, low_memory=False)


def clean_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows without a usable AppliedDate and rows with impossible dates (L3 p38)."""
    applied = pd.to_datetime(raw["applieddate"], errors="coerce")
    issued = pd.to_datetime(raw["issueddate"], errors="coerce")
    wait = (issued - applied).dt.days
    no_applied = applied.isna() | (applied.dt.year <= 1950)
    bad_issue = ~no_applied & issued.notna() & ((issued.dt.year <= 1950) | (wait < 0))
    counts = {"raw_rows": len(raw), "dropped_no_valid_applied_date": int(no_applied.sum()),
              "dropped_applied_1900_placeholder": int((applied.dt.year <= 1950).sum()),
              "dropped_issued_before_applied_or_1900": int(bad_issue.sum())}
    keep = ~no_applied & ~bad_issue
    df = raw[keep].copy()
    df["AppliedDate"], df["IssuedDate"], df["wait_days"] = applied[keep], issued[keep], wait[keep]
    counts["rows_kept"] = len(df)
    return df, counts


def add_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """issued / terminated / open. Open applications are MNAR for the target (plan, problem 2)."""
    issued = df["IssuedDate"].notna()
    df["Outcome"] = np.where(issued, "issued",
                             np.where(df["statuscurrent"].isin(TERMINATED), "terminated", "open"))
    df["wait_days"] = df["wait_days"].where(issued)
    df["followup_days"] = (pd.Timestamp(C.DATA_DATE) - df["AppliedDate"]).dt.days
    df["followup_ge_min"] = (df["followup_days"] >= C.FOLLOWUP_MIN_DAYS).astype(int)
    return df


def add_splits(df: pd.DataFrame) -> pd.DataFrame:
    a = df["AppliedDate"]
    df["split_time"] = np.select(
        [a < pd.Timestamp(C.TIME_TRAIN_START), a < pd.Timestamp(C.VAL_START),
         a < pd.Timestamp(C.TEST_START), a < pd.Timestamp(C.LABEL_CUTOFF)],
        ["old", "train", "val", "test"], default="recent")
    # Random 80/20 over issued permits (file order, seed 42), kept only to compare with the
    # proposal-style baseline; it mixes eras and project groups, so it is not the main evaluation.
    issued_idx = np.flatnonzero(df["Outcome"].eq("issued").to_numpy())
    train_idx, _ = train_test_split(issued_idx, test_size=0.2, random_state=C.SEED)
    split_random = np.full(len(df), "", dtype=object)
    split_random[issued_idx] = "test"
    split_random[train_idx] = "train"
    df["split_random"] = split_random
    return df


def cross_check(out: pd.DataFrame, summary: dict) -> dict:
    """Counts must match the read-only investigation (phase 1 gate)."""
    if not C.INVESTIGATION_PATH.exists():
        return {"skipped": "run src/check_dataset.py first"}
    inv = json.loads(C.INVESTIGATION_PATH.read_text(encoding="utf-8"))
    iss = out[out["Outcome"].eq("issued")]
    windows = inv["training_windows"]
    checks = {
        "issued_valid_rows": (len(iss), inv["target"]["issued_valid_rows"]),
        "same_day_share": (round(float(iss["wait_days"].eq(0).mean()), 4), inv["target"]["same_day_share"]),
        "leaky_text_rows_issued": (summary["post_outcome_text_rows_issued"],
                                   inv["description"]["post_outcome_rows_features_LEAKY_TEXT_issued_only"]),
        "valid_zip_levels": (int(out["zip_raw"].nunique()), inv["categoricals"]["zip"]["valid_levels"]),
        "train_rows_2015": (int((iss["split_time"].eq("train")).sum()), windows["2015"]["train_rows"]),
        "val_rows": (int(iss["split_time"].eq("val").sum()), windows["val_rows"]),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    assert not bad, f"counts differ from dataset_investigation.json: {bad}"
    return {k: v[0] for k, v in checks.items()}


def main() -> None:
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = load()
    df, counts = clean_rows(raw)
    df = add_splits(add_outcome(df))
    feats = build_rule_features(df)

    out = pd.DataFrame({
        "PermitNum": df["permitnum"], "AppliedDate": df["AppliedDate"].dt.strftime("%Y-%m-%d"),
        "IssuedDate": df["IssuedDate"].dt.strftime("%Y-%m-%d"), "Outcome": df["Outcome"],
        "wait_days": df["wait_days"].astype("Int64"), "followup_days": df["followup_days"],
        "followup_ge_min": df["followup_ge_min"], "split_time": df["split_time"],
        "split_random": df["split_random"], "Description": df["description"],
    })
    out["ProjectGroup"] = project_group(df["originaladdress1"], df["AppliedDate"])
    out = pd.concat([out, feats], axis=1)

    cost = pd.to_numeric(df["estprojectcost"], errors="coerce")
    odd = df[feats["PermitType"].eq("New") & cost.gt(0) & cost.lt(1000)]
    iss = out[out["Outcome"].eq("issued")]
    summary = {
        "snapshot": str(C.RAW_SNAPSHOT.relative_to(C.ROOT)), "data_date": C.DATA_DATE,
        "row_counts": counts,
        "outcome_counts": out["Outcome"].value_counts().to_dict(),
        "issued_by_split_time": iss["split_time"].value_counts().to_dict(),
        "issued_with_followup_ge_min_by_split_time": iss[iss["followup_ge_min"].eq(1)]["split_time"]
        .value_counts().to_dict(),
        "split_random_counts": iss["split_random"].value_counts().to_dict(),
        "time_split_dates": {"train_start": C.TIME_TRAIN_START, "val_start": C.VAL_START,
                             "test_start": C.TEST_START, "label_cutoff": C.LABEL_CUTOFF,
                             "followup_min_days": C.FOLLOWUP_MIN_DAYS},
        "post_outcome_text_rows_all": int(df["description"].fillna("").str.upper().str.contains(LEAKY_TEXT).sum()),
        "post_outcome_text_rows_issued": int(df.loc[df["Outcome"].eq("issued"), "description"].fillna("")
                                             .str.upper().str.contains(LEAKY_TEXT).sum()),
        "cost_status_counts": out["CostStatus"].value_counts().to_dict(),
        "permit_type_counts": out["PermitType"].value_counts().to_dict(),
        "zip_missing_or_malformed_share": round(float(out["zip_raw"].isna().mean()), 4),
        "coordinates_missing_share": round(float(out["x_km"].isna().mean()), 4),
        "project_groups_size_ge2": int(out["ProjectGroup"].value_counts().gt(1).sum()),
        "new_with_cost_between_0_and_1000": {
            "rows": len(odd),
            "examples": odd[["permitnum", "estprojectcost", "description"]].head(20).to_dict("records")},
    }
    summary["cross_check_with_investigation"] = cross_check(out, summary)

    out.to_csv(C.PERMITS_PATH, index=False, compression="gzip")
    audit = (out.assign(AppliedYear=out["AppliedDate"].str[:4].astype(int))
             .groupby(["AppliedYear", "PermitType", "Outcome"]).size().rename("Permits").reset_index())
    audit.to_csv(C.AUDIT_PATH, index=False)
    C.CLEAN_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                    encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "new_with_cost_between_0_and_1000"},
                     indent=2, default=str))
    print("New with 0 < cost < $1,000:", len(odd))


if __name__ == "__main__":
    main()

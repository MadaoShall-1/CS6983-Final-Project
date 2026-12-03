"""Data and model helpers for the Streamlit app (no Streamlit imports, so they can be tested directly).

* The estimate comes from the deployed bundle (models/permit_planner.joblib) through
  final_models.make_input() / predict(), the same code the test run used.
* "Similar permits" is the B3 lookup of phase 3 (type x use x review path, then coarser), on the
  recent window used for era-unaware statistics (2021-01 to 2025-06, frozen_config["recent_start"]
  and config.LABEL_CUTOFF), with each project (same address, same day) counted once.
* The model gives no estimate when the training rows hold fewer than MIN_LEVEL (30) issued permits
  of the same type x use x review path (agent.md section 7).
* Test-run numbers quoted in the app's notes are read from reports/ so they match the test run.
* Review rounds (data/processed/review_rounds.csv.gz, src/build_review_rounds.py) only describe
  similar past plan-review permits ("2 rounds ~2 months, 3 rounds ..."). They are filled after
  review, so they are never a model input and the estimate does not use them.
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
import final_models as F  # noqa: E402
from features import COST_ORDER, MIN_LEVEL, cost_band, load_permits  # noqa: E402

# Review paths: model keys (final_models.REVIEW_PATHS) and the labels the app shows.
PATH_LABELS = {"plan review": "Plan review", "STFI": "STFI (subject to field inspection)",
               "not stated": "Not stated in the description"}
NOT_SURE = "not sure"
FORM_PATHS = ["plan review", "STFI", NOT_SURE]

# B3 keys of phase 3 (train.lookup / validate_uncertainty.B3_KEYS): most specific first.
SIMILAR_LEVELS = [(["PermitType", "PermitClass", "path"], "type, use and review path"),
                  (["PermitType", "path"], "type and review path"),
                  (["PermitType"], "type only")]

WAIT_BANDS = [(0, 0, "Same day"), (1, 7, "1-7 days"), (8, 30, "8-30 days"), (31, 90, "31-90 days"),
              (91, 180, "91-180 days"), (181, 365, "181-365 days"), (366, 730, "1-2 years"),
              (731, 10 ** 6, "Over 2 years")]

HISTORY_COLUMNS = ["PermitNum", "AppliedDate", "IssuedDate", "Outcome", "wait_days", "Description",
                   "ProjectGroup", "PermitType", "PermitClass", "zip_raw", "CostStatus", "LogCost", "CostBand",
                   "AppliedYear", "kw_stfi", "kw_per_plan"]

REVIEW_ROUNDS_PATH = C.PROCESSED_DIR / "review_rounds.csv.gz"   # written by src/build_review_rounds.py
ROUND_CLASSES = [("1", "1 round"), ("2", "2 rounds"), ("3", "3 rounds"), ("4+", "4 or more rounds")]
MIN_ROUND_N = 10    # projects needed before a round count gets its own median and range


# ---------------------------------------------------------------- loading
def load_model() -> dict:
    return F.load_bundle()


def windows(bundle: dict) -> dict:
    """Date windows, all read from the bundle's own record (models/model_info.json)."""
    v = bundle["version"]
    return {"recent": (v["frozen_config"]["recent_start"], C.LABEL_CUTOFF),
            "point_fit": tuple(v["point_model_and_classifier_fit"]["applied"]),
            "interval_fit": tuple(v["quantile_models_fit"]["applied"]),
            "history": (C.TIME_TRAIN_START, C.LABEL_CUTOFF),
            "data_date": v["data_date"]}


def load_history() -> pd.DataFrame:
    """Applications accepted 2015-01 to 2025-06 (all outcomes), with the review path.

    Later applications are left out for the same reason as in training: many are not issued yet,
    so their waits would look shorter than they are (right-censoring).
    """
    df = load_permits()
    df = df[(df["AppliedDate"] >= C.TIME_TRAIN_START) & (df["AppliedDate"] < C.LABEL_CUTOFF)]
    df = df[HISTORY_COLUMNS].copy()
    df["path"] = F.review_path(df)
    if REVIEW_ROUNDS_PATH.exists():   # description only, never a model input
        rounds = pd.read_csv(REVIEW_ROUNDS_PATH, dtype={"PermitNum": str})
        df = df.merge(rounds, on="PermitNum", how="left")
    else:
        df["review_rounds"] = np.nan
    df["Cost"] = np.where(df["LogCost"].notna(), np.round(10 ** df["LogCost"]), np.nan)
    df["Cost"] = df["Cost"].where(df["CostStatus"].ne("zero"), 0.0)
    # Fixed order so "count each project once" keeps the same permit on every run.
    return df.sort_values(["AppliedDate", "PermitNum"]).reset_index(drop=True)


def form_options(bundle: dict, counts: pd.Series) -> dict:
    """Choices for the form: levels the model kept (>= 30 training rows), minus placeholder levels.

    A permit type is offered only if the model can give an estimate for it at least once, i.e. some
    use x review path (plan review or STFI) has >= MIN_LEVEL training permits (`counts`, from
    training_counts). This drops Curb Cut, which is almost never filed with a stated review path.
    ZIPs with fewer than 30 training permits were pooled into "Other" (downtown towers, PO boxes,
    addresses outside the city). That pool behaves differently from any residential ZIP, so it is
    not offered; every residential Seattle ZIP is in the list.
    """
    keep = bundle["rare_pooler"].keep_
    paths = counts[counts.index.get_level_values("path").isin(["plan review", "STFI"])]
    estimable = set(paths[paths >= MIN_LEVEL].index.get_level_values("PermitType"))
    types = sorted(t for t in keep["PermitType"] if not t.startswith("Unknown") and t in estimable)
    types.remove("Addition/Alteration")
    classes = sorted(c for c in keep["PermitClass"] if c != "Unknown")
    classes.remove("Single Family/Duplex")
    zips = sorted(z for z in keep["Zip"] if z not in ("Unknown", "Other"))
    return {"types": ["Addition/Alteration"] + types, "classes": ["Single Family/Duplex"] + classes, "zips": zips}


def training_counts(history: pd.DataFrame, bundle: dict) -> pd.Series:
    """Issued permits per type x use x review path in the rows every part of the model was fitted on
    (the quantile models' window, 2015-01 to 2023-06, which is inside the point model's window)."""
    start, end = windows(bundle)["interval_fit"]
    t = history[history["Outcome"].eq("issued") & (history["AppliedDate"] >= start) & (history["AppliedDate"] < end)]
    return t.groupby(["PermitType", "PermitClass", "path"]).size()


# ---------------------------------------------------------------- estimate
def estimate(bundle: dict, permit_type: str, permit_class: str, cost, zip_code: str,
             accepted: date, path: str) -> dict:
    """Model estimate for one review path ("plan review" or "STFI"). cost=None means not known."""
    row = F.make_input(bundle, permit_type, permit_class, cost, zip_code, accepted.isoformat(), path)
    p = F.predict(bundle, row).iloc[0]
    out = {"pred_days": float(p["pred_days"]), "lower": int(p["lower_80"]), "upper": int(p["upper_80"]),
           "p_same_day": float(p["p_same_day"]), "cost_used": None}
    if cost is None:
        out["cost_used"] = float(10 ** row["LogCost"].iloc[0])
    return out


def issue_date(accepted: date, days: float) -> date:
    return accepted + timedelta(days=int(round(days)))


def fmt_days(days: float) -> str:
    if days < 10:
        d = round(days, 1)
        return f"{d:g} day" if d == 1 else f"{d:g} days"
    return f"{int(round(days)):,} days"


def fmt_range(lo: float, hi: float) -> str:
    """'16–34 days', '0–5 days', '0.5–3 days': both ends in fmt_days style, with one unit."""
    def num(d):
        return f"{round(d, 1):g}" if d < 10 else f"{int(round(d)):,}"
    return f"{num(lo)}–{num(hi)} days"


def fmt_pct(x: float) -> str:
    if x == 0:
        return "0%"
    if x < 0.01:
        return "under 1%"
    return f"{x:.0%}"


def fmt_date(d: date) -> str:
    return f"{d:%b} {d.day}, {d.year}"


# ---------------------------------------------------------------- similar permits
def one_per_project(rows: pd.DataFrame) -> pd.DataFrame:
    """Several permits at the same address on the same day are one project: count it once."""
    return rows.drop_duplicates("ProjectGroup")


def wait_summary(waits: pd.Series) -> dict:
    w = waits.to_numpy(dtype=float)
    if len(w) == 0:
        return {"n": 0}
    q = np.percentile(w, [10, 25, 50, 75, 90])
    return {"n": int(len(w)), "p10": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p90": q[4],
            "same_day": float(np.mean(w == 0))}


def outcome_shares(apps: pd.DataFrame) -> dict:
    n = len(apps)
    if n == 0:
        return {"n": 0}
    vc = apps["Outcome"].value_counts()
    return {"n": int(n), "issued": vc.get("issued", 0) / n, "terminated": vc.get("terminated", 0) / n,
            "open": vc.get("open", 0) / n}


def similar_permits(history: pd.DataFrame, bundle: dict, permit_type: str, permit_class: str, path: str) -> dict:
    """B3-style match on the recent window: the most specific level with >= 30 issued projects.

    If even the type alone has fewer than 30, the type-only rows are returned with enough=False.
    Outcome shares (never issued / still in review) use all applications at the same level.
    """
    start, end = windows(bundle)["recent"]
    recent = history[(history["AppliedDate"] >= start) & (history["AppliedDate"] < end)]
    want = {"PermitType": permit_type, "PermitClass": permit_class, "path": path}
    for keys, label in SIMILAR_LEVELS:
        mask = np.logical_and.reduce([recent[k].eq(want[k]).to_numpy() for k in keys])
        apps = one_per_project(recent[mask])
        issued = apps[apps["Outcome"].eq("issued")]
        if len(issued) >= MIN_LEVEL:
            break
    return {"level": label, "keys": keys, "enough": len(issued) >= MIN_LEVEL, "issued": issued,
            "waits": wait_summary(issued["wait_days"]), "outcomes": outcome_shares(apps), "window": (start, end)}


def path_shares(history: pd.DataFrame, bundle: dict, permit_type: str, permit_class: str) -> dict:
    """How often similar issued projects (type x use, recent window) went STFI / plan review / not stated."""
    start, end = windows(bundle)["recent"]
    r = history[(history["AppliedDate"] >= start) & (history["AppliedDate"] < end) & history["Outcome"].eq("issued")
                & history["PermitType"].eq(permit_type) & history["PermitClass"].eq(permit_class)]
    r = one_per_project(r)
    if len(r) == 0:
        return {"n": 0}
    vc = r["path"].value_counts(normalize=True)
    return {"n": int(len(r)), **{k: float(vc.get(k, 0.0)) for k in PATH_LABELS}}


def round_scenarios(issued: pd.DataFrame) -> dict:
    """How many review rounds similar plan-review projects needed, and how long each group waited.

    `issued`: the similar issued projects of similar_permits(..., "plan review") (one row per project),
    so the counts match the similar-permits section. Projects without a recorded round count are left
    out. A round count with fewer than MIN_ROUND_N projects gets no median. Needs >= MIN_LEVEL projects.
    """
    rounds = pd.to_numeric(issued["review_rounds"], errors="coerce")
    r = issued[rounds.ge(1)]
    if len(r) < MIN_LEVEL:
        return {"n": int(len(r)), "total": int(len(issued)), "enough": False, "rows": []}
    rr = pd.to_numeric(r["review_rounds"])
    cls = np.select([rr <= 1, rr == 2, rr == 3], ["1", "2", "3"], "4+")
    rows = []
    for key, label in ROUND_CLASSES:
        w = r.loc[cls == key, "wait_days"].to_numpy(dtype=float)
        row = {"key": key, "Rounds": label, "Projects": int(len(w)), "Share": len(w) / len(r),
               "Median wait": np.nan, "25th pct": np.nan, "75th pct": np.nan}
        if len(w) >= MIN_ROUND_N:
            row["25th pct"], row["Median wait"], row["75th pct"] = np.percentile(w, [25, 50, 75])
        rows.append(row)
    return {"n": int(len(r)), "total": int(len(issued)), "covered": len(r) / max(len(issued), 1),
            "enough": True, "rows": rows}


def round_cells(rs: dict) -> list:
    """Display text per round count, as shown in the page's table (also used by app/check_app.py)."""
    cells = []
    for row in rs["rows"]:
        known = np.isfinite(row["Median wait"])
        cells.append({"rounds": row["Rounds"], "share": fmt_pct(row["Share"]), "share_value": float(row["Share"]),
                      "typical": fmt_days(row["Median wait"]) if known else "Too few projects",
                      "half": fmt_range(row["25th pct"], row["75th pct"]) if known else ""})
    return cells


def example_rows(issued: pd.DataFrame, cost, zip_code: str, n: int = 20) -> pd.DataFrame:
    """Similar issued permits to show: same ZIP first, then closest cost, then most recent."""
    r = issued.copy()
    r["same_zip"] = r["zip_raw"].eq(zip_code)
    target = np.log10(cost) if cost else np.nan
    r["cost_gap"] = (r["LogCost"] - target).abs() if np.isfinite(target) else 0.0
    r = r.sort_values(["same_zip", "cost_gap", "AppliedDate"], ascending=[False, True, False], na_position="last")
    out = r.head(n)[["PermitNum", "AppliedDate", "IssuedDate", "wait_days", "path", "Cost", "zip_raw", "Description"]]
    return out.rename(columns={"PermitNum": "Permit", "AppliedDate": "Accepted", "IssuedDate": "Issued",
                               "wait_days": "Wait (days)", "path": "Review path", "Cost": "Est. cost ($)",
                               "zip_raw": "ZIP"})


# ---------------------------------------------------------------- historical views
def filter_history(history: pd.DataFrame, permit_type=None, permit_class=None, path=None, cost_band=None,
                   zip_code=None, years=None) -> pd.DataFrame:
    r = history
    for col, val in (("PermitType", permit_type), ("PermitClass", permit_class), ("path", path),
                     ("CostBand", cost_band), ("zip_raw", zip_code)):
        if val is not None:
            r = r[r[col].eq(val)]
    if years is not None:
        r = r[r["AppliedYear"].between(years[0], years[1])]
    return one_per_project(r)


def band_table(issued: pd.DataFrame) -> pd.DataFrame:
    w = issued["wait_days"]
    rows = [{"Wait": label, "order": i, "Permits": int(w.between(lo, hi).sum())}
            for i, (lo, hi, label) in enumerate(WAIT_BANDS)]
    t = pd.DataFrame(rows)
    t["Share"] = t["Permits"] / max(len(w), 1)
    return t


def yearly_table(apps: pd.DataFrame) -> pd.DataFrame:
    """Per applied year: applications, issued, median and quartiles of the wait, same-day share."""
    rows = []
    for year, g in apps.groupby("AppliedYear"):
        s = wait_summary(g.loc[g["Outcome"].eq("issued"), "wait_days"])
        o = outcome_shares(g)
        if s["n"] == 0:
            continue
        rows.append({"Year": int(year), "Applications": o["n"], "Issued": s["n"], "Median wait": s["median"],
                     "25th pct": s["p25"], "75th pct": s["p75"], "Same-day share": s["same_day"],
                     "Not issued": o["terminated"] + o["open"]})
    return pd.DataFrame(rows)


def wait_band(days: float) -> str:
    """Label of the WAIT_BANDS band that holds a (possibly fractional) number of days."""
    d = int(round(days))
    return next(label for lo, hi, label in WAIT_BANDS if lo <= d <= hi)


def cost_band_of(cost):
    """CostBand (features.cost_band) of a form cost; None when the cost is not known."""
    return None if cost is None else str(cost_band(pd.Series([float(cost)])).iloc[0])


def timeline_table(accepted: date, estimates: dict) -> pd.DataFrame:
    """One row per review path: acceptance date, 80% range and typical issue date (for the timeline chart)."""
    rows = []
    for path, e in estimates.items():
        rows.append({"Path": PATH_LABELS[path], "path": path, "Accepted": pd.Timestamp(accepted),
                     "Lower": pd.Timestamp(issue_date(accepted, e["lower"])),
                     "Typical": pd.Timestamp(issue_date(accepted, e["pred_days"])),
                     "Upper": pd.Timestamp(issue_date(accepted, e["upper"])),
                     "Typical wait": fmt_days(e["pred_days"]), "Range": f"{e['lower']:,}–{e['upper']:,} days"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- numbers from the test run
def test_report() -> dict:
    """Interval results of the single test run quoted in the app's notes
    (reports/final/test_intervals.csv, written once by src/evaluate_test.py)."""
    iv = pd.read_csv(C.REPORTS_DIR / "final" / "test_intervals.csv")
    return {"intervals": iv[iv["interval"].str.startswith("deployed (")]}


def interval_row(report: dict, by: str, level: str) -> dict:
    iv = report["intervals"]
    return iv[(iv["by"] == by) & (iv["level"] == level)].iloc[0].to_dict()

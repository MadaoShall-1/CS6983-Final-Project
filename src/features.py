"""Feature rules shared by cleaning, experiments, training and the app.

The rules follow docs/lecture_methods_for_data_processing.md. There are two kinds:

* Rules (build_rule_features): deterministic, row by row, never look at the
  target, so they can be applied to the whole dataset or to one app input.
* Fitted steps (ZipFixer, RarePooler): learn something from data, so they must
  be fitted on training rows only, inside the training code.

Only the raw columns in ALLOWED_RAW are read (all known when SDCI accepts an
application). check_features() rejects any model input outside MODEL_FEATURES.
load_permits() reads the cleaned file written by clean.py with the right types.
"""
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import config as C

# ---------------------------------------------------------------- description text
# Keyword flags from the description (Lecture 8/10: hand-made keyword rules,
# compared with TF-IDF in phase 2). (column, label, regex on the upper-cased text)
KEYWORDS = [
    ("kw_stfi", "Subject to field inspection (STFI, no plan review)",
     r"\bSTFI\b|SUBJECT TO FIELD INSPECTION"),
    ("kw_per_plan", "Reviewed against submitted plans ('per plan')",
     r"\bPER (?:THE )?PLANS?\b|\bPER (?:ATTACHED )?DRAWINGS?\b"),
    ("kw_standard_plan", "Uses an SDCI standard plan", r"STANDARD PLAN"),
    ("kw_establish_use", "Establish or change use",
     r"ESTABLISH(?:ES|ING)? (?:THE )?USE|CHANGE (?:OF )?USE"),
    ("kw_multi_permit", "Part of a multi-permit project",
     r"REVIEW (?:AND|&) PROCESS"),
    ("kw_addition", "Addition", r"\bADDITIONS?\b"),
    ("kw_interior", "Interior alterations", r"\bINTERIOR\b"),
    ("kw_basement", "Basement", r"\bBASEMENT"),
    ("kw_kitchen", "Kitchen", r"\bKITCHEN"),
    ("kw_bathroom", "Bathroom", r"\bBATH(?:ROOM)?S?\b"),
    ("kw_deck", "Deck or porch", r"\bDECKS?\b|\bPORCH"),
    ("kw_garage", "Garage or carport", r"\bGARAGE|\bCARPORT"),
    ("kw_adu", "Accessory dwelling unit (ADU/DADU)",
     r"\b[AD]?ADUS?\b|ACCESSORY DWELLING"),
    ("kw_townhouse", "Townhouse or rowhouse", r"TOWNHOUSE|ROWHOUSE"),
    ("kw_multifamily", "Apartment, multifamily, or mixed use",
     r"APARTMENT|MULTI-?FAMILY|MIXED[- ]USE"),
    ("kw_demolish", "Demolition", r"DEMOLI|\bDEMO\b"),
    ("kw_tenant_improvement", "Tenant improvement", r"TENANT IMPROVEMENT"),
    ("kw_blanket", "Blanket permit (commercial floors)", r"\bBLANKET\b"),
    ("kw_seismic", "Seismic retrofit", r"SEISMIC|RETROFIT"),
    ("kw_repair", "Repair or replace", r"\bREPAIRS?\b|\bREPLAC"),
    ("kw_foundation", "Foundation", r"FOUNDATION"),
    ("kw_roof", "Roof or rooftop", r"\bROOF"),
    ("kw_windows", "Windows or doors", r"\bWINDOWS?\b|\bDOORS?\b"),
    ("kw_structural", "Structural, shoring, or excavation",
     r"STRUCTURAL|SHORING|EXCAVAT"),
    ("kw_substantial", "Substantial alteration", r"SUBSTANTIAL"),
    ("kw_restaurant", "Restaurant", r"RESTAURANT"),
    ("kw_office_retail", "Office or retail", r"\bOFFICES?\b|\bRETAIL"),
    ("kw_mechanical", "Mechanical or HVAC", r"MECHANICAL|HVAC"),
    ("kw_solar", "Solar", r"SOLAR"),
]
KW_COLS = [k[0] for k in KEYWORDS]
KW_LABELS = {k[0]: k[1] for k in KEYWORDS}
_KW_REGEX = {k[0]: re.compile(k[2]) for k in KEYWORDS}

# Text SDCI adds after the outcome is known. It would leak the answer, so it is
# removed before any text feature is built (plan, problem 4).
LEAKY_TEXT = re.compile(
    r"CLOSED AS INCOMPLETE|EXPIRED PERMIT|PERMIT (?:HAS )?EXPIRED|\bCANCEL+ED\b|"
    r"\bWITHDRAWN\b")


def clean_description(desc: pd.Series) -> pd.Series:
    """Upper-case the description and drop post-outcome annotations."""
    text = desc.fillna("").astype(str).str.upper()
    return text.str.replace(LEAKY_TEXT, " ", regex=True)


def keyword_flags(clean_desc: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({col: clean_desc.str.contains(rx).astype(int)
                         for col, rx in _KW_REGEX.items()}, index=clean_desc.index)


# ---------------------------------------------------------------- rule features
# Raw columns known at acceptance (plan, problem 7). Everything else is never read.
ALLOWED_RAW = ["permittypedesc", "permittypemapped", "permitclass", "housingcategory",
               "dependentbuilding", "estprojectcost", "originalzip", "latitude", "longitude",
               "applieddate", "description"]

TYPE_FIX = {"Tenant Improvment": "Tenant Improvement"}
LAT0, LON0 = 47.6, -122.33                      # km grid origin (downtown Seattle)
KM_LAT, KM_LON = 111.0, 111.0 * np.cos(np.deg2rad(LAT0))
FAR_KM = 5.0                                    # ZIP farther than this from its centre = inconsistent
MIN_LEVEL = 30                                  # pool categorical levels rarer than this

# Display bands close to the equal-depth quintiles of 2015-2023 issued costs
# ($15k / $46k / $125k / $372.5k), rounded; zero and not-recorded get their own band.
COST_EDGES = [0, 15_000, 50_000, 125_000, 400_000, np.inf]
COST_LABELS = ["Under $15k", "$15k-$50k", "$50k-$125k", "$125k-$400k", "Over $400k"]
COST_ORDER = COST_LABELS + ["Zero", "Not recorded"]

CAT_FEATURES = ["PermitType", "PermitClass", "HousingCategory", "Zip", "Era", "AppliedMonth", "CostStatus"]
NUM_FEATURES = ["LogCost", "x_km", "y_km", "DependentBuilding", "ZipImputed", "AppliedYear"]
REVIEW_PATH_FLAGS = ["kw_stfi", "kw_per_plan"]
TEXT_COLUMN = "desc_clean"                      # cleaned description, input for TF-IDF only
MODEL_FEATURES = set(CAT_FEATURES + NUM_FEATURES + KW_COLS + [TEXT_COLUMN])  # whitelist of allowed inputs

# Inputs selected in phase 2 (src/feature_experiment.py, validation only; decision rule and
# results in docs/data_investigation_log.md section 8). All can be supplied by the app form:
# project type, use, cost (or "not known"), ZIP, application date, review path.
# Dropped: HousingCategory, DependentBuilding, AppliedMonth, coordinates (still used to fill
# missing ZIPs), the other keyword flags and TF-IDF.
SELECTED_CATS = ["PermitType", "PermitClass", "Zip", "Era", "CostStatus"]
SELECTED_NUMS = ["LogCost", "AppliedYear", "ZipImputed"] + REVIEW_PATH_FLAGS


def permit_type(desc: pd.Series, mapped: pd.Series) -> pd.Series:
    """Fix the typo; blank or "NONE" types are filled from PermitTypeMapped (L3 p38, L2 p95)."""
    d = desc.replace(TYPE_FIX)
    unknown = d.isna() | d.eq("NONE")
    return d.where(~unknown, "Unknown-" + mapped.fillna("Unknown"))


def cost_status(cost: pd.Series) -> pd.Series:
    """positive / zero / not_recorded. Blank cost (only before 2019) is not the same as $0."""
    return pd.Series(np.select([cost.isna(), cost.eq(0)], ["not_recorded", "zero"], "positive"),
                     index=cost.index)


def log_cost(cost: pd.Series) -> pd.Series:
    return np.log10(cost.where(cost > 0))


def cost_band(cost: pd.Series) -> pd.Series:
    band = pd.cut(cost, COST_EDGES, labels=COST_LABELS, right=False).astype(object)
    band = band.where(cost > 0, np.where(cost.eq(0), "Zero", "Not recorded"))
    return band.astype(str)


def era(year: pd.Series) -> pd.Series:
    """Regime before / during / after the 2020 change in same-day issuance."""
    return pd.Series(np.select([year <= 2019, year == 2020], ["<=2019", "2020"], "2021+"), index=year.index)


def zip5(raw_zip: pd.Series) -> pd.Series:
    """First five characters if they look like a Seattle-area ZIP (98xxx), else missing."""
    z = raw_zip.astype("string").str.strip().str[:5]
    return z.where(z.str.fullmatch(r"98\d{3}").fillna(False).astype(bool))


def to_km(lat: pd.Series, lon: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Flat-earth km around downtown Seattle so both axes use the same unit."""
    return (lon - LON0) * KM_LON, (lat - LAT0) * KM_LAT


def project_group(address: pd.Series, applied: pd.Series) -> pd.Series:
    """Permits at the same address accepted the same day belong to one project (plan, problem 8)."""
    addr = address.fillna("").astype(str).str.upper().str.split().str.join(" ")
    return addr + "|" + pd.to_datetime(applied).dt.date.astype(str)


def build_rule_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply every deterministic rule. `raw` uses the snapshot's lower-case column names."""
    raw = raw[ALLOWED_RAW]  # KeyError if a column is missing; nothing outside the whitelist is read
    out = pd.DataFrame(index=raw.index)
    out["PermitType"] = permit_type(raw["permittypedesc"], raw["permittypemapped"])
    out["PermitClass"] = raw["permitclass"].fillna("Unknown")
    out["HousingCategory"] = raw["housingcategory"].fillna("Not housing")
    out["DependentBuilding"] = pd.to_numeric(raw["dependentbuilding"], errors="coerce").fillna(0).astype(int)

    out["zip_raw"] = zip5(raw["originalzip"])
    lat = pd.to_numeric(raw["latitude"], errors="coerce")
    lon = pd.to_numeric(raw["longitude"], errors="coerce")
    out["x_km"], out["y_km"] = to_km(lat, lon)

    cost = pd.to_numeric(raw["estprojectcost"], errors="coerce")
    out["CostStatus"] = cost_status(cost)
    out["LogCost"] = log_cost(cost)
    out["CostBand"] = cost_band(cost)          # display / lookup only, not a model input

    applied = pd.to_datetime(raw["applieddate"], errors="coerce")
    out["AppliedYear"] = applied.dt.year
    out["AppliedMonth"] = applied.dt.month.astype("Int64").astype(str)
    out["Era"] = era(out["AppliedYear"])

    clean = clean_description(raw["description"])  # post-outcome text removed first
    flags = keyword_flags(clean)
    for col in KW_COLS:
        out[col] = flags[col].astype(int)
    out[TEXT_COLUMN] = clean.str.split().str.join(" ")
    return out


# ---------------------------------------------------------------- fitted steps
class ZipFixer:
    """Fitted on training rows only.

    * Missing ZIP -> ZIP of the nearest training permit by coordinates (hot-deck, L3 p25).
    * ZIP more than FAR_KM from that ZIP's training centre -> replaced the same way (L3 p38).
    Adds `Zip` (still missing -> "Unknown") and `ZipImputed` (0/1).
    """

    def fit(self, train: pd.DataFrame) -> "ZipFixer":
        ok = train["zip_raw"].notna() & train[["x_km", "y_km"]].notna().all(axis=1)
        self.centre_ = train[ok].groupby("zip_raw")[["x_km", "y_km"]].median()
        donors = train[ok][self._dist(train[ok]) <= FAR_KM]
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(donors[["x_km", "y_km"]].to_numpy())
        self.donor_zip_ = donors["zip_raw"].to_numpy()
        return self

    def _dist(self, df: pd.DataFrame) -> np.ndarray:
        c = self.centre_.reindex(df["zip_raw"])
        return np.hypot(df["x_km"].to_numpy() - c["x_km"].to_numpy(),
                        df["y_km"].to_numpy() - c["y_km"].to_numpy())

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        has_xy = df[["x_km", "y_km"]].notna().all(axis=1).to_numpy()
        far = np.nan_to_num(self._dist(df), nan=0.0) > FAR_KM
        need = has_xy & (df["zip_raw"].isna().to_numpy() | far)
        zip_ = df["zip_raw"].to_numpy(dtype=object)
        if need.any():
            idx = self.nn_.kneighbors(df.loc[need, ["x_km", "y_km"]].to_numpy(), return_distance=False)[:, 0]
            zip_[need] = self.donor_zip_[idx]
        df["Zip"] = pd.Series(zip_, index=df.index).fillna("Unknown").astype(str)
        df["ZipImputed"] = need.astype(int)
        return df


class RarePooler:
    """Fitted on training rows only: levels with fewer than MIN_LEVEL rows become "Other" (L3 p13)."""

    def __init__(self, columns=tuple(CAT_FEATURES), min_count: int = MIN_LEVEL):
        self.columns, self.min_count = list(columns), min_count

    def fit(self, train: pd.DataFrame) -> "RarePooler":
        self.keep_ = {}
        for c in self.columns:
            vc = train[c].value_counts()
            self.keep_[c] = set(vc[vc >= self.min_count].index)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in self.columns:
            df[c] = df[c].where(df[c].isin(self.keep_[c]), "Other")
        return df


class GroupMedianImputer:
    """Fitted on training rows only: fills missing LogCost with a training median (L3 p24).

    Uses the PermitType x PermitClass group when it has at least MIN_LEVEL known values,
    else the PermitType group, else the overall median (Week 03 cell 33 pattern, with the
    median instead of the mean because costs are very skewed). Used by the linear / kNN
    models, and by the app when a user does not know the cost.
    """

    def __init__(self, value: str = "LogCost", groups=(("PermitType", "PermitClass"), ("PermitType",))):
        self.value, self.groups = value, [list(g) for g in groups]

    def fit(self, train: pd.DataFrame) -> "GroupMedianImputer":
        self.overall_ = float(train[self.value].median())
        self.tables_ = []
        for g in self.groups:
            s = train.groupby(g)[self.value].agg(["median", "count"])
            self.tables_.append((g, s.loc[s["count"] >= MIN_LEVEL, "median"]))
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        out = df[self.value].astype(float).copy()
        for g, table in self.tables_:  # most specific group first
            fill = pd.Series(df.set_index(g).index.map(table), index=df.index, dtype=float)
            out = out.fillna(fill)
        return out.fillna(self.overall_)


def check_features(columns) -> None:
    """Raise if a model input is not on the whitelist (plan, problem 7)."""
    bad = sorted(set(columns) - MODEL_FEATURES)
    if bad:
        raise ValueError(f"not allowed as model inputs: {bad}")


# ---------------------------------------------------------------- reading the cleaned file
# CSV does not store types: without this, zip_raw reads as a float (98122.0) and
# AppliedMonth as a number instead of a category.
STR_COLUMNS = ["PermitNum", "Outcome", "split_time", "split_random", "Description", "ProjectGroup",
               "PermitType", "PermitClass", "HousingCategory", "zip_raw", "CostStatus", "CostBand",
               "AppliedMonth", "Era", TEXT_COLUMN]
DATE_COLUMNS = ["AppliedDate", "IssuedDate"]


def load_permits(splits=None, issued_only: bool = False, path=None) -> pd.DataFrame:
    """Read data/processed/permits.csv.gz (written by clean.py) with the right types.

    * category / text columns -> str (zip_raw stays "98122"; AppliedMonth is "1".."12")
    * AppliedDate, IssuedDate -> datetime
    * wait_days -> int when issued_only=True; otherwise float with NaN for non-issued rows
    * desc_clean -> "" instead of missing, so TF-IDF can read every row
    `splits`: keep only these split_time values, e.g. ["train", "val"] (test is then never loaded
    into memory by the caller).
    """
    df = pd.read_csv(path or C.PERMITS_PATH, dtype={c: str for c in STR_COLUMNS},
                     parse_dates=DATE_COLUMNS, low_memory=False)
    if splits is not None:
        df = df[df["split_time"].isin(list(splits))]
    if issued_only:
        df = df[df["Outcome"].eq("issued")]
        df = df.assign(wait_days=df["wait_days"].astype(int))
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("")
    return df.reset_index(drop=True)

"""Phase 4 building blocks shared by validate_uncertainty.py, evaluate_test.py and the app.

* Fitted preprocessing for a given set of training rows (ZIP fill, rare-level pooling,
  cost imputation for the app), all fitted on those rows only.
* Model builders: the chosen point HGB (reports/model_selection/selection.json), quantile
  HGBs for the 80% interval, and the same-day HGB classifier. All use the 10 inputs frozen
  in phase 2 (features.SELECTED_CATS / SELECTED_NUMS) and the same native-categorical HGB.
* Metrics: point errors, interval coverage / width, same-day probability scores.
* The deployed bundle: fit, save, load, predict. The point model and the classifier are fitted
  on train + val; the quantile models on train only, so the CQR offsets computed on val stay
  valid for them (decided before the test run, docs/data_investigation_log.md 10.3). Each part
  keeps the ZIP fill / pooling fitted on its own rows. The app and the test evaluation use the
  same predict() so the test numbers describe what the app shows.

Outside the course (docs/lecture_methods_for_data_processing.md): quantile loss (G3),
conformalized quantile regression (G4), Brier score and the reliability table (G17).

Interval details (decided on validation, docs/data_investigation_log.md section 10):
* Waits are whole days and ~10% are 0. A quantile HGB fitted on the raw days for q = 0.1
  never moves away from its starting value 0 (the 10th percentile of the training waits):
  every row then has the same gradient, so no split helps. The quantile models are therefore
  fitted on jittered waits z = wait + U[0, 1) (the usual device for quantiles of counts), and
  the wait quantile is read back as ceil(Q_z - 1).
* CQR works on the log1p scale like intervals.py, but on whole-day bounds:
  lower = floor(expm1(log1p(lo) - q)), upper = ceil(expm1(log1p(hi) + q)). The conformity
  score below is the smallest q that covers a permit with these rounded bounds, so the
  split-conformal guarantee holds for the bounds the app displays. (intervals.apply_cqr with
  a negative offset lifts a lower bound of 0 to a fraction of a day and so excludes every
  same-day permit.)
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import config as C
from evaluation import HGB_PARAMS, fixed_hgb
from features import SELECTED_CATS, SELECTED_NUMS, GroupMedianImputer, RarePooler, ZipFixer

COLS = SELECTED_CATS + SELECTED_NUMS
QUANTILES = (0.1, 0.9)                       # 80% central interval (config.INTERVAL_LEVEL)
SELECTION_PATH = C.REPORTS_DIR / "model_selection" / "selection.json"
FINAL_DIR = C.REPORTS_DIR / "final"
FROZEN_PATH = FINAL_DIR / "frozen_config.json"   # written by validate_uncertainty.py before the test run
MODELS_DIR = C.ROOT / "models"
BUNDLE_PATH = MODELS_DIR / "permit_planner.joblib"
WAIT_BANDS = ([-1, 0, 30, 90, 180, 365, 1e5], ["0", "1-30", "31-90", "91-180", "181-365", ">365"])


# ---------------------------------------------------------------- configuration
def chosen_point_params() -> dict:
    """Tuned HGB settings frozen in phase 3."""
    sel = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    assert sel["chosen"]["family"] == "M5 HGB", sel["chosen"]
    return dict(sel["chosen"]["params"])


def lookup_starts() -> dict:
    """Start years picked on validation for the B2 / B3 lookups in phase 3."""
    sel = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))["results"]
    return {"B2": sel["B2 type x use median"]["params"]["start"],
            "B3": sel["B3 type x use x review path median"]["params"]["start"]}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- preprocessing
class Prep:
    """ZipFixer + RarePooler (+ the cost imputer the app uses), fitted on one set of rows."""

    def fit(self, rows: pd.DataFrame) -> "Prep":
        self.zip_fixer = ZipFixer().fit(rows)
        self.rare_pooler = RarePooler().fit(self.zip_fixer.transform(rows))
        self.cost_imputer = GroupMedianImputer().fit(self.transform(rows))
        return self

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        return self.rare_pooler.transform(self.zip_fixer.transform(rows)).reset_index(drop=True)


# ---------------------------------------------------------------- models
def point_model(seed: int = C.SEED, params: dict | None = None):
    """Chosen point model: HGB with absolute-error loss = conditional median (L6 p9, L8)."""
    return fixed_hgb(SELECTED_CATS, SELECTED_NUMS, seed, **(params or chosen_point_params()))


def quantile_model(q: float, params: dict, seed: int = C.SEED):
    """Same HGB with the pinball (quantile) loss for quantile q (outside the course: G3, G4)."""
    return fixed_hgb(SELECTED_CATS, SELECTED_NUMS, seed, loss="quantile", quantile=q, **params)


def same_day_classifier(params: dict, seed: int = C.SEED):
    """HGB classifier for P(issued the day the application is accepted).

    Same inputs and encoding as the point model; log-loss, no resampling so the output stays
    a probability (L9 p36, L10 p13; G17). Early stopping as in evaluation.HGB_PARAMS.
    """
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat", enc, SELECTED_CATS), ("num", "passthrough", SELECTED_NUMS)])
    base = {k: HGB_PARAMS[k] for k in ("learning_rate", "max_iter", "early_stopping", "validation_fraction",
                                       "n_iter_no_change")}
    clf = HistGradientBoostingClassifier(**{**base, **params}, random_state=seed,
                                         categorical_features=[True] * len(SELECTED_CATS) + [False] * len(SELECTED_NUMS))
    return make_pipeline(pre, clf)


def jitter(y, seed: int = C.SEED):
    """z = wait + U[0, 1): continuous version of the whole-day waits for quantile fitting."""
    return np.asarray(y, float) + np.random.default_rng(seed).random(len(y))


def fit_quantile(q: float, params: dict, rows: pd.DataFrame, seed: int = C.SEED):
    return quantile_model(q, params, seed).fit(rows[COLS], jitter(rows["wait"].to_numpy(), seed))


def fit_quantiles(rows: pd.DataFrame, params: dict, seed: int = C.SEED) -> dict:
    return {q: fit_quantile(q, params[str(q)], rows, seed) for q in QUANTILES}


def wait_quantile(z_pred):
    """Quantile of the whole-day wait from the quantile of z = wait + U[0, 1): ceil(Q_z - 1), at least 0."""
    return np.clip(np.ceil(np.asarray(z_pred, float) - 1), 0, None)


def predict_raw_interval(models: dict, rows: pd.DataFrame):
    """Raw (uncalibrated) 10th / 90th percentile in whole days, ordered."""
    lo = wait_quantile(models[QUANTILES[0]].predict(rows[COLS]))
    hi = wait_quantile(models[QUANTILES[1]].predict(rows[COLS]))
    return np.minimum(lo, hi), np.maximum(lo, hi)


DELTA = 1e-4    # days: absorbs float noise so a raw bound of exactly k days stays k when q = 0
EPS = 1e-10     # log1p units: the bounds cover a permit when q > its score, so the offset is nudged up


def cqr_scores_days(y, lo, hi):
    """Smallest log1p offset q that puts y inside the whole-day bounds of apply_cqr_days().

    lower = floor(expm1(log1p(lo) - q) + DELTA) <= y   <=>  q > log1p(lo) - log1p(y + 1 - DELTA)
    upper = ceil(expm1(log1p(hi) + q) - DELTA)  >= y   <=>  q > log1p(y - 1 + DELTA) - log1p(hi)   (y >= 1)
    """
    y = np.asarray(y, float)
    a, b = np.log1p(np.clip(lo, 0, None)), np.log1p(np.clip(hi, 0, None))
    lower_side = a - np.log1p(y + 1 - DELTA)
    upper_side = np.where(y >= 1, np.log1p(np.clip(y - 1 + DELTA, 0, None)) - b, -np.inf)
    return np.maximum(lower_side, upper_side)


def cqr_offset_days(y, lo, hi, level: float = C.INTERVAL_LEVEL) -> float:
    """Split-conformal quantile of the scores (finite-sample rank ceil((n + 1) * level))."""
    s = np.sort(cqr_scores_days(y, lo, hi))
    k = int(np.ceil((len(s) + 1) * level))
    return float(s[min(k, len(s)) - 1])


def apply_cqr_days(lo, hi, q: float):
    q = q + EPS
    lower = np.floor(np.expm1(np.log1p(np.clip(lo, 0, None)) - q) + DELTA)
    upper = np.ceil(np.expm1(np.log1p(np.clip(hi, 0, None)) + q) - DELTA)
    return np.clip(lower, 0, None), np.clip(upper, 0, None)


def final_interval(lo, hi, q_offset, point):
    """Whole-day CQR interval, widened if needed so the point estimate is inside."""
    lo2, hi2 = apply_cqr_days(lo, hi, q_offset)
    return np.minimum(lo2, np.floor(point)), np.maximum(hi2, np.ceil(point))


# ---------------------------------------------------------------- metrics
def point_metrics(y, pred) -> dict:
    e = y - pred
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "log1p_mae": float(np.abs(np.log1p(y) - np.log1p(np.clip(pred, 0, None))).mean()),
            "median_ae": float(np.median(np.abs(e)))}


def pinball(y, pred, q) -> float:
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def interval_metrics(y, lo, hi) -> dict:
    w = hi - lo
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "below_lower": float(np.mean(y < lo)),
            "above_upper": float(np.mean(y > hi)), "mean_width": float(w.mean()), "median_width": float(np.median(w))}


def prob_metrics(is_same_day, p) -> dict:
    y = np.asarray(is_same_day, int)
    out = {"n": int(len(y)), "observed_rate": float(y.mean()), "mean_predicted": float(np.mean(p)),
           "brier": float(brier_score_loss(y, p))}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
    return out


def reliability_table(is_same_day, p, edges=(0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0001)) -> list:
    """Observed same-day share within bins of predicted probability (G17)."""
    y = np.asarray(is_same_day, int)
    bins = pd.cut(p, list(edges), right=False)
    t = pd.DataFrame({"bin": bins, "y": y, "p": p}).groupby("bin", observed=True).agg(
        n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    t["bin"] = t["bin"].astype(str)
    return t.round(4).to_dict("records")


def precision_at_top(is_same_day, p, shares=(0.05, 0.1)) -> dict:
    """Share actually issued the same day among the permits with the highest probabilities (L9 precision at top-k)."""
    y = np.asarray(is_same_day, int)
    order = np.argsort(-np.asarray(p), kind="stable")
    return {f"top_{int(s * 100)}pct": float(y[order[:max(1, int(round(s * len(y))))]].mean()) for s in shares}


# ---------------------------------------------------------------- CQR offsets and the final interval
def review_path(df: pd.DataFrame) -> np.ndarray:
    """STFI / plan review / not stated from the two review-path flags (same rule as train.review_path)."""
    return np.select([df["kw_stfi"].eq(1), df["kw_per_plan"].eq(1)], ["STFI", "plan review"], "not stated")


def cqr_offsets(y, lo, hi, path, method: str) -> dict:
    """Whole-day CQR offsets from calibration rows: one global offset, plus one per review path
    (groups with fewer than 30 calibration rows fall back to the global offset)."""
    q = cqr_offset_days(y, lo, hi)
    per_path = None
    if method == "per_review_path":
        per_path = {str(g): (cqr_offset_days(y[path == g], lo[path == g], hi[path == g]) if (path == g).sum() >= 30 else q)
                    for g in np.unique(path)}
    return {"method": method, "global": q, "per_review_path": per_path}


def calibrated_interval(lo, hi, point, cqr: dict, path) -> tuple:
    """Final whole-day interval: CQR offset (global or per review path), then the point estimate inside."""
    if cqr["per_review_path"] is None:
        return final_interval(lo, hi, cqr["global"], point)
    lo2, hi2 = np.empty_like(lo, dtype=float), np.empty_like(hi, dtype=float)
    for g in np.unique(path):
        m = path == g
        lo2[m], hi2[m] = apply_cqr_days(lo[m], hi[m], cqr["per_review_path"].get(str(g), cqr["global"]))
    return np.minimum(lo2, np.floor(point)), np.maximum(hi2, np.ceil(point))


# ---------------------------------------------------------------- deployed bundle
def fit_bundle(interval_rows_raw: pd.DataFrame, rows_raw: pd.DataFrame, frozen: dict, seed: int = C.SEED) -> dict:
    """Fit what the app needs (decided before the test run, docs/data_investigation_log.md 10.3).

    * point model + same-day classifier (+ their ZIP fill / pooling / cost imputer): `rows_raw`
      (train + val).
    * quantile models (+ their own ZIP fill / pooling): `interval_rows_raw` (train only), so the
      CQR offsets frozen on the validation year stay valid for them.
    Rows are issued rows with rule features and `wait`.
    """
    interval_prep = Prep().fit(interval_rows_raw)
    rows_i = interval_prep.transform(interval_rows_raw)
    prep = Prep().fit(rows_raw)
    rows = prep.transform(rows_raw)
    y = rows["wait"].to_numpy()
    iv = frozen["interval"]
    return {
        "prep": prep,
        "point_model": point_model(seed).fit(rows[COLS], y),
        "same_day_classifier": same_day_classifier(frozen["same_day"]["params"], seed).fit(rows[COLS], (y == 0).astype(int)),
        "interval_prep": interval_prep,
        "quantile_models": fit_quantiles(rows_i, iv["quantile_params"], seed),
        "cqr": {"method": iv["method"], "global": float(iv["cqr_offset_log1p"]),
                "per_review_path": ({k: float(v) for k, v in iv["per_review_path_offsets"].items()}
                                    if iv["method"] == "per_review_path" else None)},
        "inputs": {"categorical": list(SELECTED_CATS), "numeric": list(SELECTED_NUMS)},
        "interval_level": C.INTERVAL_LEVEL, "quantiles": list(QUANTILES), "seed": seed,
    }


def predict(bundle: dict, rows_raw: pd.DataFrame) -> pd.DataFrame:
    """Point estimate, 80% interval (whole days) and same-day probability.

    `rows_raw`: rule-feature rows as made by features.build_rule_features (for app input use
    make_input()). Each model gets the preprocessing fitted on its own training rows.
    """
    rows = bundle["prep"].transform(rows_raw)
    point = np.clip(bundle["point_model"].predict(rows[COLS]), 0, None)
    p = bundle["same_day_classifier"].predict_proba(rows[COLS])[:, 1]
    lo, hi = predict_raw_interval(bundle["quantile_models"], bundle["interval_prep"].transform(rows_raw))
    lo2, hi2 = calibrated_interval(lo, hi, point, bundle["cqr"], review_path(rows_raw))
    return pd.DataFrame({"pred_days": point, "lower_80": lo2, "upper_80": hi2, "p_same_day": p})


REVIEW_PATHS = {"STFI": (1, 0), "plan review": (0, 1), "not stated": (0, 0)}


def make_input(bundle: dict, permit_type: str, permit_class: str, cost, zip_code: str, applied_date: str,
               review_path: str) -> pd.DataFrame:
    """One rule-feature row from app-form answers (the 10 frozen inputs need nothing else).

    cost=None means "not known": CostStatus = positive and LogCost = training median of the same
    type x use (GroupMedianImputer, L3 p24); the app should say the estimate is coarser.
    review_path: "STFI", "plan review" or "not stated".
    """
    from features import ALLOWED_RAW, build_rule_features
    raw = pd.DataFrame([{c: np.nan for c in ALLOWED_RAW}])
    raw = raw.assign(permittypedesc=permit_type, permittypemapped=np.nan, permitclass=permit_class,
                     estprojectcost=np.nan if cost is None else float(cost), originalzip=str(zip_code),
                     applieddate=applied_date, description="")
    rows = build_rule_features(raw)
    rows["kw_stfi"], rows["kw_per_plan"] = REVIEW_PATHS[review_path]
    if cost is None:
        rows["CostStatus"] = "positive"
        rows["LogCost"] = bundle["cost_imputer"].transform(bundle["prep"].transform(rows)).to_numpy()
    return rows


def example_predictions(bundle: dict) -> list:
    """Core case from the proposal: $30,000 basement bathroom, single family, ZIP 98122, July application."""
    out = []
    for path in REVIEW_PATHS:
        for cost in (30_000, None):
            row = make_input(bundle, "Addition/Alteration", "Single Family/Duplex", cost, "98122", "2026-07-15", path)
            p = predict(bundle, row).iloc[0]
            out.append({"review_path": path, "cost": cost if cost else "not known",
                        "pred_days": round(float(p["pred_days"]), 1), "interval_80": [float(p["lower_80"]), float(p["upper_80"])],
                        "p_same_day": round(float(p["p_same_day"]), 3)})
    return out


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    """Load models/permit_planner.joblib (needs src/ on sys.path: it holds features / final_models objects)."""
    import joblib
    return joblib.load(path)

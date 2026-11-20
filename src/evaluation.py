"""Shared helpers for experiments and training: a fixed-parameter HGB, error
segments, and the project-grouped bootstrap used for confidence intervals.

The fixed HGB is for comparing data choices (start year, feature groups), not
the final model; model choice and tuning happen in phase 3.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder

import config as C

RESIDENTIAL = {"Single Family/Duplex", "Multifamily"}
SEGMENT_TYPES = ["Addition/Alteration", "New", "Demolition", "Tenant Improvement"]
HGB_PARAMS = {"loss": "absolute_error", "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 63,
              "min_samples_leaf": 100, "early_stopping": True, "validation_fraction": 0.1,
              "n_iter_no_change": 30}


def fixed_hgb(cats, nums, seed, **overrides):
    """HGB with absolute-error loss and native categorical features (L8 boosting; MAE = L6 p9).

    Without overrides this is the fixed model used by the data-choice experiments;
    train.py passes tuned values through `overrides`.
    """
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)
    pre = ColumnTransformer([("cat", enc, list(cats)), ("num", "passthrough", list(nums))])
    model = HistGradientBoostingRegressor(**{**HGB_PARAMS, **overrides}, random_state=seed,
                                          categorical_features=[True] * len(cats) + [False] * len(nums))
    return make_pipeline(pre, model)


def segments(df: pd.DataFrame) -> dict:
    """Boolean masks for the error segments reported throughout the project."""
    seg = {"all": np.ones(len(df), bool), "same_day": df["wait"].eq(0).to_numpy(),
           "not_same_day": df["wait"].gt(0).to_numpy(),
           "core_addalt_residential": (df["PermitType"].eq("Addition/Alteration")
                                       & df["PermitClass"].isin(RESIDENTIAL)).to_numpy()}
    for t in SEGMENT_TYPES:
        seg[f"type={t}"] = df["PermitType"].eq(t).to_numpy()
    return seg


def grouped_bootstrap(groups: np.ndarray, abs_err: dict, n_boot: int = 1000, seed: int = C.SEED) -> dict:
    """Resample project groups with replacement (L9 p25) and return MAE draws per model.

    Permits of one project share a group, so they are drawn together (plan, problem 8).
    """
    codes, uniq = pd.factorize(groups)
    counts = np.bincount(codes)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)
    n = draws @ counts
    return {k: (draws @ np.bincount(codes, weights=e)) / n for k, e in abs_err.items()}


def ci95(draws: np.ndarray) -> list:
    return [round(float(np.percentile(draws, 2.5)), 2), round(float(np.percentile(draws, 97.5)), 2)]

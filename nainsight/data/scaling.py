"""Training-fitted numeric centres, scales and measurement validation."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _require_real(values):
    if np.iscomplexobj(np.asarray(values)):
        raise ValueError("preprocessing inputs must contain real values")
    return values


def _numeric_values(values: pd.Series) -> pd.Series:
    result = pd.to_numeric(values, errors="coerce")
    _require_real(result)
    if result.isin([np.inf, -np.inf]).any():
        raise ValueError("numeric static values must be finite or missing")
    return result


def robust_center_scale(values: pd.Series) -> tuple[float, float]:
    """(median, IQR / 1.349); falls back to the SD, then to 1, when the IQR is degenerate."""
    v = _numeric_values(values).dropna()
    if len(v) == 0:
        return 0.0, 1.0
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
    if not np.isfinite(med):
        raise ValueError("robust preprocessing centre must be finite")
    scale = float(q3 - q1) / 1.349
    if not (np.isfinite(scale) and scale > 0):
        sd = float(v.std()) if len(v) > 1 else float("nan")
        scale = sd if np.isfinite(sd) and sd > 0 else 1.0
    return float(med), float(scale)


def fit_value_scaler(labs: pd.DataFrame, vitals: pd.DataFrame, io: pd.DataFrame, meds: pd.DataFrame) -> dict:
    """Per-concept robust centre/scale for measured values; per-ingredient centre/scale of log-dose."""
    scaler = {}
    for frame in (labs, vitals, io):
        for c, g in frame.groupby("concept", observed=True):
            scaler[str(c)] = robust_center_scale(_require_real(g["value"]).astype(float))
    for ing, g in meds.groupby("ingredient", observed=True):
        scaler[f"dose::{ing}"] = robust_center_scale(np.log1p(_require_real(g["dose_std"]).astype(float)))
    return scaler

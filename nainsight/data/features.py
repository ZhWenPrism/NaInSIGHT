"""Static covariates and fitted preprocessors.

All statistics (medians, scales, quantile cut-points, category levels) are estimated on the *training*
split only and then frozen; validation, temporal-test and external cohorts are transformed with them.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from ..concepts import INGREDIENTS
from .scaling import _require_real, _numeric_values, robust_center_scale, fit_value_scaler
from .static import StaticPreprocessor

PREOP_LABS = ("LAB_NA", "LAB_K", "LAB_CL", "LAB_GLU", "LAB_CREA", "LAB_UREA", "LAB_ALB", "LAB_HGB",
              "LAB_WBC", "LAB_PLT")
PREOP_DRUGS = {"preop_mannitol": ["MANNITOL"], "preop_glucocorticoid": ["DEXAMETHASONE", "GLUCOCORTICOID_OTHER"],
               "preop_any_aed": ["CARBAMAZEPINE", "OXCARBAZEPINE", "VALPROATE", "LEVETIRACETAM", "OTHER_AED"],
               "preop_oxcarbazepine": ["OXCARBAZEPINE"], "preop_valproate": ["VALPROATE"],
               "preop_hypertonic_saline": ["HYPERTONIC_SALINE"], "preop_desmopressin": ["DESMOPRESSIN"],
               "preop_diuretic": ["LOOP_DIURETIC", "THIAZIDE", "K_SPARING_DIURETIC"]}


def preop_summaries(stays: pd.DataFrame, labs: pd.DataFrame, meds: pd.DataFrame, io: pd.DataFrame) -> pd.DataFrame:
    """Covariates observable before skin incision: last pre-operative laboratory values, medication
    exposure flags and charted urine output per day."""
    start = (-stays.set_index("stay_id")["surgery_duration_h"]).rename("start_rel")
    out = pd.DataFrame(index=stays["stay_id"].values)
    pre_l = labs.join(start, on="stay_id")
    pre_l = pre_l[pre_l["t"] < pre_l["start_rel"]].sort_values(["stay_id", "t"])
    last = pre_l.groupby(["stay_id", "concept"], observed=True)["value"].last().unstack()
    for c in PREOP_LABS:
        out[f"preop_last_{c.lower()}"] = last[c] if c in last else np.nan
    if "LAB_NA" in set(pre_l["concept"].astype(str)):
        out["preop_min_lab_na"] = pre_l[pre_l["concept"] == "LAB_NA"].groupby("stay_id")["value"].min()
    pre_m = meds.join(start, on="stay_id")
    pre_m = pre_m[pre_m["t"] < pre_m["start_rel"]]
    for name, concepts in PREOP_DRUGS.items():
        ids = set(pre_m.loc[pre_m["concept"].isin(concepts), "stay_id"])
        out[name] = out.index.isin(ids).astype(float)
    pre_io = io.join(start, on="stay_id")
    pre_io = pre_io[(pre_io["t"] < pre_io["start_rel"]) & (pre_io["concept"] == "IO_URINE")]
    if len(pre_io):
        span = (pre_io.groupby("stay_id")["t"].agg(lambda s: max(s.max() - s.min(), 24.0)) / 24.0)
        out["preop_urine_ml_per_day"] = pre_io.groupby("stay_id")["value"].sum() / span
    out.index.name = "stay_id"
    return out.reset_index()


def fit_dose_cutpoints(meds: pd.DataFrame, levels: int) -> dict:
    """Within-ingredient quantile cut-points -> dose levels 1..K (0 = dose unknown)."""
    if isinstance(levels, (bool, np.bool_)) or not isinstance(levels, Integral) or not 1 <= levels <= 127:
        raise ValueError("dose levels must be an integer between 1 and 127")
    qs = np.linspace(0, 1, levels + 1)[1:-1]
    cuts = {}
    for ing, g in meds.groupby("ingredient", observed=True):
        d = _require_real(pd.to_numeric(g["dose_std"], errors="raise")).dropna()
        if not np.isfinite(d).all():
            raise ValueError("dose quantiles require finite values or missing doses")
        d = d[d > 0]
        cuts[str(ing)] = [float(x) for x in np.unique(np.quantile(d, qs))] if len(d) >= levels * 5 else []
    return cuts


def dose_levels(meds: pd.DataFrame, cuts: dict) -> np.ndarray:
    lvl = np.zeros(len(meds), dtype=np.int8)
    ing = meds["ingredient"].astype(str).values
    dose = _require_real(meds["dose_std"].values).astype(float)
    for name in np.unique(ing):
        sel = (ing == name) & np.isfinite(dose) & (dose > 0)
        raw_cuts = _require_real(cuts.get(name, []))
        try:
            c = np.asarray(raw_cuts, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("dose cut-points must be a finite increasing vector") from exc
        if (c.ndim != 1 or c.size > 126 or not np.isfinite(c).all()
                or (c <= 0).any() or (np.diff(c) <= 0).any()):
            raise ValueError("dose cut-points must be a finite increasing vector of at most 126 positive values")
        lvl[sel] = np.searchsorted(c, dose[sel], side="right") + 1
    return lvl


def ingredient_concepts() -> dict:
    return {ing: v[0] for ing, v in INGREDIENTS.items()}

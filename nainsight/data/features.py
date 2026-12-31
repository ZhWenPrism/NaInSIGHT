"""Static covariates and fitted preprocessors.

All statistics (medians, scales, quantile cut-points, category levels) are estimated on the *training*
split only and then frozen; validation, temporal-test and external cohorts are transformed with them.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd

from ..concepts import INGREDIENTS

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


@dataclass
class StaticPreprocessor:
    """numeric: median imputation + missing indicator + robust scaling;  binary: missing indicator + 0-fill;
    category: one-hot over levels seen >= ``min_count`` times in training (+ 'other')."""
    schema: dict
    min_count: int = 20
    stats: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.schema, Mapping):
            raise ValueError("static schema must map non-empty column names to numeric, binary or category")
        for col, kind in self.schema.items():
            if (not isinstance(col, str) or not col.strip()
                    or not isinstance(kind, str) or kind not in {"numeric", "binary", "category"}):
                raise ValueError("static schema must map non-empty column names to numeric, binary or category")
        if (isinstance(self.min_count, (bool, np.bool_))
                or not isinstance(self.min_count, Integral) or self.min_count < 0):
            raise ValueError("min_count must be a non-negative integer")
        self.schema = deepcopy(dict(self.schema))
        self.min_count = int(self.min_count)

    def fit(self, df: pd.DataFrame) -> "StaticPreprocessor":
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("static preprocessing requires non-empty training rows")
        fitted = type(self)(self.schema, self.min_count)
        fitted._fit(df)
        self.schema, self.min_count = fitted.schema, fitted.min_count
        self.stats, self.columns = fitted.stats, fitted.columns
        return self

    def _fit(self, df: pd.DataFrame) -> "StaticPreprocessor":
        self.stats = {}
        self.columns = []
        for col, kind in self.schema.items():
            s = df[col]
            if kind == "numeric":
                v = _numeric_values(s)
                med, scale = robust_center_scale(v)
                self.stats[col] = {"kind": kind, "median": med, "scale": scale, "has_missing": bool(v.isna().any())}
            elif kind == "binary":
                self.stats[col] = {"kind": kind, "has_missing": bool(_numeric_values(s).isna().any())}
            else:
                vc = s.astype("string").value_counts()
                self.stats[col] = {"kind": "category", "levels": [str(x) for x in vc[vc >= self.min_count].index]}
        self.columns = list(self.transform(df.head(1)).columns)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}

        def add(name, values):
            if name in out:
                raise ValueError(f"static feature names collide: {name}")
            out[name] = values

        for col, st in self.stats.items():
            s = df[col] if col in df else pd.Series(np.nan, index=df.index)
            if st["kind"] == "numeric":
                v = _numeric_values(s)
                median, scale = float(st["median"]), float(st["scale"])
                if not np.isfinite([median, scale]).all() or scale <= 0:
                    raise ValueError("static numeric statistics require a finite median and positive finite scale")
                add(col, ((v.fillna(median) - median) / scale).clip(-8, 8))
                if st["has_missing"]:
                    add(f"{col}__missing", v.isna().astype(float))
            elif st["kind"] == "binary":
                v = _numeric_values(s)
                add(col, v.fillna(0.0).clip(0, 1))
                if st["has_missing"]:
                    add(f"{col}__missing", v.isna().astype(float))
            else:
                v = s.astype("string")
                for lvl in st["levels"]:
                    add(f"{col}={lvl}", (v == lvl).fillna(False).astype(float))      # missing -> all-zero one-hot
                add(f"{col}=other", (~v.isin(st["levels"]) & v.notna()).fillna(False).astype(float))
        frame = pd.DataFrame(out, index=df.index).astype(np.float32)
        if self.columns:
            frame = frame.reindex(columns=self.columns, fill_value=0.0)
        if not np.isfinite(frame.values).all():
            raise ValueError("static preprocessing produced non-finite values")
        return frame

    def state(self) -> dict:
        return deepcopy({"schema": self.schema, "min_count": self.min_count, "stats": self.stats, "columns": self.columns})

    @classmethod
    def from_state(cls, st: dict) -> "StaticPreprocessor":
        return cls(**deepcopy({key: st[key] for key in ("schema", "min_count", "stats", "columns")}))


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

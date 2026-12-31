"""Fitted encoding of numeric, binary and categorical static predictors."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
import pandas as pd

from .scaling import _numeric_values, robust_center_scale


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

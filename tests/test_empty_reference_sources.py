import pandas as pd
import pytest
from nainsight.graph import reference


def configuration():
    return {"graph": {"baseline_lookback_h": 6, "lags_h": [6]}}


def stays(tz=None):
    return pd.DataFrame({"icu_id": [1], "hadm_id": [2],
                         "in_time": pd.to_datetime(["2026-01-01"], utc=tz is not None),
                         "out_time": pd.to_datetime(["2026-01-02"], utc=tz is not None)})


def specification():
    return {"tables": {key: {} for key in ("labs", "med_admin", "infusions", "outputs")},
            "lab_items": {"LAB_NA": [10]}, "med_ingredients": [{"ingredient": "mannitol", "pattern": "mannitol"}],
            "infusion_items": {10: {"ingredient": "mannitol", "kind": "ml"}},
            "urine_items": [10]}


@pytest.mark.parametrize("name,columns", [
    ("reference_labs", ["icu_id", "t", "concept", "value"]),
    ("reference_drugs", ["icu_id", "t", "ingredient", "concept", "dose_std"]),
    ("reference_infusions", ["icu_id", "t_start", "t_end", "ingredient", "concept", "dose_std", "volume_ml", "na_mmol"]),
    ("reference_urine", ["icu_id", "t", "value"]),
])
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_no_matching_chunks_returns_an_empty_canonical_table(monkeypatch, name, columns, tz):
    monkeypatch.setattr(reference, "iter_source", lambda *a, **k: iter(()))
    frame = getattr(reference, name)(specification(), stays(tz), configuration())
    assert frame.empty and list(frame.columns) == columns

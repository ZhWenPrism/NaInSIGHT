import pandas as pd
import pytest
from nainsight.graph import reference
from test_empty_reference_sources import configuration, specification, stays


@pytest.mark.parametrize("name,chunk,column", [
    ("reference_labs", {"item": [10], "hadm_key": [2], "time": ["2026-01-01T06:00:00Z"], "value": [140]}, "t"),
    ("reference_drugs", {"hadm_key": [2], "admin_key": ["a"], "time": ["2026-01-01T06:00:00Z"],
                          "medication": ["mannitol"], "event": ["given"]}, "t"),
    ("reference_infusions", {"item": [10], "icu_key": [1], "start": ["2026-01-01T06:00:00Z"],
                              "end": ["2026-01-01T07:00:00Z"], "amount": [10]}, "t_start"),
    ("reference_urine", {"item": [10], "icu_key": [1], "time": ["2026-01-01T06:00:00Z"], "value": [100]}, "t"),
])
def test_timezone_aware_exports_align_with_icu_stays(monkeypatch, name, chunk, column):
    monkeypatch.setattr(reference, "iter_source", lambda *a, **k: iter([pd.DataFrame(chunk)]))
    frame = getattr(reference, name)(specification(), stays("UTC"), configuration())
    assert len(frame) == 1 and frame[column].iloc[0] == 6.

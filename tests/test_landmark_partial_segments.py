
import numpy as np
import pandas as pd
import pytest

from nainsight.data.landmarks import build_landmarks


def config(horizons=(24, 36), segment=24):
    return {"outcome": {
        "threshold": 135., "severity_cutpoints": [135., 130.], "horizons_h": list(horizons), "segment_h": segment,
        "baseline": {"enabled": True, "time_h": 0, "gap_h": 0}, "rolling": {"enabled": False},
        "require_full_window_in_hospital": True, "nadir_requires_segment_coverage": True,
    }}


def build(times, values, cfg=None):
    return build_landmarks(pd.DataFrame({"stay_id": [0], "postop_stay_h": [200.]}),
                           pd.DataFrame({"stay_id": [0]*len(times), "t": times, "value": values}),
                           cfg or config()).iloc[0]


def test_unobserved_partial_segment_keeps_nadir_missing_while_risk_remains_known():
    row = build([10.], [133.])
    assert row["risk_36"] == 1.
    assert row["nadir_24"] == 133.
    assert np.isnan(row["nadir_36"]) and np.isnan(row["sev_36"])


def test_a_partial_segment_observation_completes_coverage():
    row = build([10., 30.], [140., 138.])
    assert row["nadir_36"] == 138. and row["sev_36"] == 0.
    row = build([10., 24.], [140., 138.])
    assert np.isnan(row["nadir_36"])


def test_default_grid_and_explicit_no_coverage_mode_keep_their_existing_meaning():
    row = build([10., 40.], [140., 138.], config((24, 48)))
    assert row["nadir_48"] == 138.
    cfg = config()
    cfg["outcome"]["nadir_requires_segment_coverage"] = False
    assert build([10.], [133.], cfg)["nadir_36"] == 133.
    assert build([6.], [140.], config((12,)))["nadir_12"] == 140.


@pytest.mark.parametrize("segment", [0, -1, np.inf, np.nan])
def test_invalid_segment_lengths_fail_before_constructing_coverage_edges(segment):
    with pytest.raises(ValueError, match="segment_h"):
        build([10.], [140.], config(segment=segment))

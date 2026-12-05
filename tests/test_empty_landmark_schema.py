
import pandas as pd
import pytest

from nainsight.data.cohort import FlowLog, finalize_cohort
from nainsight.data.landmarks import build_landmarks, outcome_composition


def config():
    return {"outcome": {
        "threshold": 135., "severity_cutpoints": [135., 130.], "horizons_h": [24, 48], "segment_h": 24,
        "baseline": {"enabled": True, "time_h": 0, "gap_h": 0}, "rolling": {"enabled": False},
        "require_full_window_in_hospital": True, "nadir_requires_segment_coverage": True,
    }}


@pytest.mark.parametrize("stays", [
    pd.DataFrame({"stay_id": [0], "postop_stay_h": [1.]}),
    pd.DataFrame({"stay_id": pd.Series(dtype="int64"), "postop_stay_h": pd.Series(dtype="float64")}),
])
def test_empty_landmark_tables_keep_the_same_column_contract(stays):
    events = pd.DataFrame(columns=["stay_id", "t", "value"])
    out = build_landmarks(stays, events, config())
    expected = ["stay_id", "lmk_id", "mode", "t_lmk", "gap_h"]
    expected += [f"{name}_{h}" for h in [24, 48] for name in ["n_na", "risk", "nadir", "sev"]]
    assert out.empty and list(out.columns) == expected
    assert out["stay_id"].dtype == stays["stay_id"].dtype
    assert out["risk_24"].dtype == "float64" and out["n_na_48"].dtype == "int64"


def test_empty_labels_can_flow_through_cohort_finalisation_and_composition():
    stays = pd.DataFrame({"stay_id": [0], "postop_stay_h": [1.]})
    labels = build_landmarks(stays, pd.DataFrame(columns=["stay_id", "t", "value"]), config())
    cohort = pd.DataFrame({"stay_id": [0], "subject_id": [0], "admit_time": pd.to_datetime(["2020-01-01"])})
    log = FlowLog("synthetic")
    log.add("source", cohort)
    out = finalize_cohort(cohort, pd.Series([False], index=[0]), labels, {"cohort": {}}, log, 0, "external")
    assert out.empty
    assert log.frame()["remaining"].iloc[-1] == 0
    assert outcome_composition(out, labels, [24, 48]).empty


def test_disabling_both_modes_keeps_a_well_formed_empty_table():
    cfg = config()
    cfg["outcome"]["baseline"]["enabled"] = False
    out = build_landmarks(pd.DataFrame({"stay_id": [0], "postop_stay_h": [100.]}),
                          pd.DataFrame(columns=["stay_id", "t", "value"]), cfg)
    assert out.empty and "risk_48" in out and "stay_id" in out

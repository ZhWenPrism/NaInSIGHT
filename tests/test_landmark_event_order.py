
import pandas as pd

from nainsight.data.landmarks import build_landmarks, preop_hyponatraemia


def config():
    return {"outcome": {
        "threshold": 135., "severity_cutpoints": [135., 130.], "horizons_h": [24, 48], "segment_h": 24,
        "baseline": {"enabled": True, "time_h": 0, "gap_h": 0},
        "rolling": {"enabled": True, "first_h": 24, "last_h": 168, "step_h": 24, "gap_h": 6},
        "require_full_window_in_hospital": True, "nadir_requires_segment_coverage": True,
    }}


def test_interleaved_unsorted_events_match_sorted_landmark_labels_without_mutation():
    stays = pd.DataFrame({"stay_id": [0, 1], "postop_stay_h": [200., 200.]})
    events = pd.DataFrame({
        "stay_id": [0]*5 + [1]*4, "t": [90, 10, 130, 40, 60, 75, 25, 45, 12],
        "value": [133, 140, 129, 138, 137, 129, 140, 138, 141],
    }).sample(frac=1, random_state=14)
    original = events.copy(deep=True)
    ordered = events.sort_values(["stay_id", "t"], kind="stable")
    expected = build_landmarks(stays, ordered, config())
    pd.testing.assert_frame_equal(build_landmarks(stays, events, config()), expected)
    pd.testing.assert_frame_equal(events, original)


def test_last_preoperative_result_means_latest_timestamp_instead_of_last_input_row():
    stays = pd.DataFrame({"stay_id": [0, 1], "surgery_duration_h": [2., 2.], "preop_stay_days": [5., 5.]})
    events = pd.DataFrame({"stay_id": [0, 0, 1, 1], "t": [-4., -8., -10., -3.], "value": [140., 130., 140., 129.]})
    cfg = {"cohort": {"preop_sodium": {"threshold": 135., "lookback_days": 30., "rule": "last"}}}
    assert preop_hyponatraemia(stays, events, cfg).tolist() == [False, True]
    cfg["cohort"]["preop_sodium"]["rule"] = "any"
    assert preop_hyponatraemia(stays, events, cfg).tolist() == [True, True]

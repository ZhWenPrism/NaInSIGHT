import numpy as np
import pandas as pd

from nainsight.train.bootstrap import cluster_bootstrap


def cohort():
    frame = pd.DataFrame({"patient": ["a"] * 3 + ["b"] * 2 + ["c"] * 4,
                          "landmark": [0, 1, 2, 0, 1, 0, 1, 2, 3],
                          "value": np.arange(9, dtype=float)})
    frame.index = [17] * len(frame)
    return frame


def test_each_draw_repeats_all_landmarks_of_a_patient_together():
    frame = cohort()
    sizes = frame.groupby("patient").size()
    seen = []

    def statistic(sample):
        total_draws = 0
        for patient, rows in sample.groupby("patient"):
            counts = rows.landmark.value_counts()
            assert len(counts) == sizes[patient]
            assert counts.nunique() == 1
            total_draws += int(counts.iloc[0])
        assert total_draws == len(sizes)
        seen.append(tuple(sample.patient))
        return {"all": {"mean": float(sample.value.mean())}}

    result = cluster_bootstrap(frame, "patient", statistic, n_boot=60, seed=13)
    assert len(seen) == 61
    assert result["all"]["mean"][0] == 4.
    assert any(len(sample) != len(frame) for sample in seen[1:])


def test_fixed_seed_replays_cluster_draws_without_mutating_the_input():
    original = cohort()
    sequences = []

    def run():
        draws = []
        def statistic(sample):
            draws.append(tuple(sample.patient))
            return {"all": {"mean": float(sample.value.mean())}}
        result = cluster_bootstrap(original, "patient", statistic, n_boot=40, seed=8)
        sequences.append(draws)
        return result

    assert run() == run()
    assert sequences[0] == sequences[1]
    pd.testing.assert_frame_equal(original, cohort())

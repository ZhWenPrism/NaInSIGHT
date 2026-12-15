import numpy as np
import pandas as pd
import pytest

from nainsight.graph.effects import _infusion_windows


def infusion(start, end, dose):
    return pd.DataFrame({"icu_id": [7], "t_start": [start], "t_end": [end],
                         "dose_std": [dose], "concept": ["drug"]})


def test_long_infusions_keep_every_exposure_window_and_their_total_dose():
    source = infusion(0., 1500., 250.)
    result = _infusion_windows(source, 6)
    assert len(result) == 250
    np.testing.assert_array_equal(result["k"], np.arange(250))
    np.testing.assert_allclose(result["amount"], 1.)
    assert result["amount"].sum() == pytest.approx(250)
    pd.testing.assert_frame_equal(source, infusion(0., 1500., 250.))


def test_partial_windows_preserve_overlap_fractions():
    result = _infusion_windows(infusion(3., 15., 12.), 6)
    np.testing.assert_array_equal(result["k"], [0, 1, 2])
    np.testing.assert_allclose(result["amount"], [3., 6., 3.])


@pytest.mark.parametrize("step", [0, -1, np.nan, np.inf])
def test_invalid_steps_fail_before_even_empty_window_construction(step):
    with pytest.raises(ValueError, match="step"):
        _infusion_windows(infusion(0, 6, 2).iloc[:0], step)


@pytest.mark.parametrize("start,end,dose", [(12, 6, 1), (np.nan, 6, 1), (0, np.inf, 1), (0, 6, np.inf)])
def test_invalid_interval_values_are_rejected(start, end, dose):
    with pytest.raises(ValueError, match="infusion"):
        _infusion_windows(infusion(start, end, dose), 6)


def test_requested_window_bounds_do_not_renormalise_an_infusion():
    result = _infusion_windows(infusion(0., 1e12, 1e12), 6, max_window_by_stay={7: 2})
    np.testing.assert_array_equal(result["k"], [0, 1, 2])
    np.testing.assert_allclose(result["amount"], [6, 6, 6])


def test_anchor_panel_bounds_expansion_to_observed_stay_windows():
    from nainsight.concepts import DRUG_NODES
    from nainsight.graph.effects import anchor_panel
    from test_anchor_panel_missing_states import panel_inputs

    inputs = list(panel_inputs())
    inputs[0]["los_h"] = 1506.
    inputs[3] = pd.DataFrame({"icu_id": [1], "t_start": [0.], "t_end": [1e12],
                               "dose_std": [1e12], "concept": [DRUG_NODES[0]]})
    panel, _ = anchor_panel(*inputs)
    assert panel["k"].max() == 250
    last = panel[panel["k"] == 250].iloc[0]
    assert last[[name for name in panel if name.startswith("x__" + DRUG_NODES[0] + "__")]].sum() == 1

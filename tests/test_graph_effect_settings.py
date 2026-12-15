import copy
import numpy as np
import pandas as pd
import pytest

from nainsight.graph.effects import anchor_panel, fit_effects, quantile_levels
from nainsight.graph.transfer import prior_matrices
from test_anchor_panel_missing_states import panel_inputs
from test_prior_effect_keys import effects


@pytest.mark.parametrize("field,value", [
    ("dose_levels", 1.5), ("dose_levels", True), ("dose_levels", 128),
    ("lags_h", [6.5]), ("lags_h", [True]), ("lags_h", [0]),
    ("lags_h", [12, 6]), ("lags_h", [6, 6]), ("lags_h", []),
])
def test_graph_settings_fail_before_estimating_or_truncating(field, value):
    inputs = list(panel_inputs())
    inputs[-1]["graph"][field] = value
    cfg = inputs[-1]
    for action in (lambda: anchor_panel(*inputs),
                   lambda: fit_effects(pd.DataFrame(), cfg, "all", 0),
                   lambda: prior_matrices(effects(), cfg)):
        with pytest.raises(ValueError, match="graph"):
            action()


@pytest.mark.parametrize("value", [[6.5], [0], [], [12, 6], [6, 6]])
def test_development_lags_cannot_be_truncated_or_reordered(value):
    cfg = panel_inputs()[-1]
    cfg["graph"]["dev_lags_h"] = value
    with pytest.raises(ValueError, match="dev_lags_h"):
        prior_matrices(effects(), cfg)


@pytest.mark.parametrize("levels", [0, 128, True, 1.5])
def test_reference_quantiles_share_the_token_level_budget(levels):
    with pytest.raises(ValueError, match="dose_levels"):
        quantile_levels(pd.Series([1.]), pd.Series(["drug"]), levels)


def test_whole_hour_float_notation_keeps_the_same_prior_coordinates():
    cfg = {"graph": {"dose_levels": np.int64(1), "lags_h": [6.], "dev_lags_h": [6., 12.]}}
    result = prior_matrices(effects(), copy.deepcopy(cfg))
    assert result["B"][0, 0, 0, 0] == 1
    np.testing.assert_array_equal(result["ref_lags"], [6])
    np.testing.assert_array_equal(result["dev_lags"], [6, 12])

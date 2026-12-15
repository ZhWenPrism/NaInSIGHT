import numpy as np
import pandas as pd
import pytest

from nainsight.graph.transfer import convert_units


def frame():
    return pd.DataFrame({"dst": ["NA", "K"], "beta": [2., -3.], "se": [.5, .25],
                         "beta_all": [1., 2.], "se_sub": [.2, .3], "tau2": [.25, 4.],
                         "seed": [7, 11]})


def test_variance_scales_quadratically_and_unrelated_metadata_is_preserved():
    original = frame()
    result = convert_units(original, {"NA": 10.})
    np.testing.assert_allclose(result["beta"], [20, -3])
    np.testing.assert_allclose(result["se"], [5, .25])
    np.testing.assert_allclose(result["tau2"], [25, 4])
    np.testing.assert_array_equal(result["seed"], [7, 11])
    pd.testing.assert_frame_equal(original, frame())


@pytest.mark.parametrize("factor", [0, -1, np.nan, np.inf, True])
def test_invalid_unit_factors_fail_before_mutating_effects(factor):
    original = frame()
    with pytest.raises(ValueError, match="unit factor"):
        convert_units(original, {"NA": factor})
    pd.testing.assert_frame_equal(original, frame())


def test_unrepresentable_conversion_fails_instead_of_writing_infinite_priors():
    with pytest.raises(ValueError, match="unit conversion"):
        convert_units(frame(), {"NA": 1e308})


def test_identity_units_keep_missing_estimates_missing():
    original = frame()
    original.loc[0, ["beta", "se", "tau2"]] = np.nan
    pd.testing.assert_frame_equal(convert_units(original, {}), original)


import numpy as np
import pandas as pd
import pytest

from nainsight.data.dosing import normalise_doses


@pytest.mark.parametrize("value", [0, -1, np.inf, -np.inf, np.nan, "inf"])
def test_invalid_source_values_remain_missing_without_losing_rows(value):
    frame = pd.DataFrame({"ingredient": ["sodium_chloride"], "value": [value], "unit": ["ml"], "text": ["0.9%500ml"]})
    before = frame.copy(deep=True)
    out = normalise_doses(frame)
    assert len(out) == 1
    assert out[["dose_std", "volume_ml", "na_mmol", "pred_eq_mg"]].isna().all().all()
    pd.testing.assert_frame_equal(frame, before)


def test_overflowed_conversion_and_derived_equivalents_are_missing():
    frame = pd.DataFrame({
        "ingredient": ["desmopressin", "dexamethasone", "sodium_chloride"],
        "value": [1e308, 1e308, 1e308], "unit": ["g", "mg", "ml"], "text": ["", "", "10%"],
    })
    with np.errstate(over="ignore", invalid="ignore"):
        out = normalise_doses(frame)
    assert np.isnan(out.loc[0, "dose_std"])
    assert np.isnan(out.loc[1, "pred_eq_mg"])
    assert not np.isinf(out[["dose_std", "volume_ml", "na_mmol", "pred_eq_mg"]].to_numpy()).any()


def test_valid_volume_and_unknown_strength_still_keep_the_observed_volume():
    frame = pd.DataFrame({"ingredient": ["oxcarbazepine"], "value": [5.], "unit": ["ml"], "text": ["unknown"]})
    out = normalise_doses(frame)
    assert np.isnan(out.loc[0, "dose_std"])
    assert out.loc[0, "volume_ml"] == 5.

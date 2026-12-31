import numpy as np
import pandas as pd
import pytest
from nainsight.data.features import StaticPreprocessor, dose_levels, fit_value_scaler, fit_dose_cutpoints


@pytest.mark.parametrize("kind", ["numeric", "binary"])
def test_static_features_do_not_discard_imaginary_values(kind):
    processor = StaticPreprocessor({"x": kind})
    processor.fit(pd.DataFrame({"x": [0., 1.]}))
    before = processor.state()
    with pytest.raises(ValueError, match="real"):
        processor.transform(pd.DataFrame({"x": [1 + 2j]}))
    assert processor.state() == before


@pytest.mark.parametrize("operation", ["levels", "cuts", "value_scaler", "dose_scaler", "cut_values"])
def test_dose_and_value_scalers_validate_before_float_conversion(operation):
    meds = pd.DataFrame({"ingredient": ["drug"], "dose_std": [1 + 2j]})
    measurements = pd.DataFrame({"concept": ["LAB_NA"], "value": [140 + 1j]})
    empty_values = measurements.iloc[:0]
    calls = {"levels": lambda: dose_levels(meds, {}), "cuts": lambda: fit_dose_cutpoints(meds, 2),
             "value_scaler": lambda: fit_value_scaler(measurements, empty_values, empty_values, meds.iloc[:0]),
             "dose_scaler": lambda: fit_value_scaler(empty_values, empty_values, empty_values, meds),
             "cut_values": lambda: dose_levels(meds.assign(dose_std=2.), {"drug": [1 + 0j]})}
    with pytest.raises(ValueError, match="real"):
        calls[operation]()


def test_real_dose_levels_keep_the_existing_missing_and_boundary_rules():
    meds = pd.DataFrame({"ingredient": ["d"] * 4, "dose_std": [np.nan, 0., 1., 2.]})
    np.testing.assert_array_equal(dose_levels(meds, {"d": [1.5]}), [0, 0, 1, 2])

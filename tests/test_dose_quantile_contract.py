
import numpy as np
import pandas as pd
import pytest

from nainsight.data.features import dose_levels, fit_dose_cutpoints


def meds(values):
    return pd.DataFrame({"ingredient": ["mannitol"]*len(values), "dose_std": values})


def test_unknown_or_non_positive_doses_keep_the_reserved_zero_level():
    frame = meds([np.nan, np.inf, -np.inf, 0., -1., 1., 5., 10.])
    result = dose_levels(frame, {"mannitol": [5.]})
    assert result.dtype == np.int8
    assert result.tolist() == [0, 0, 0, 0, 0, 1, 2, 2]


@pytest.mark.parametrize("cuts", [[5, 1], [1, 1], [0], [-1], [np.nan], [np.inf], [[1]], list(range(1, 128))])
def test_invalid_cutpoints_fail_instead_of_misclassifying_or_wrapping(cuts):
    with pytest.raises(ValueError, match="cut-points"):
        dose_levels(meds([1., 5.]), {"mannitol": cuts})


@pytest.mark.parametrize("levels", [0, -1, 1.5, True, np.bool_(True), 128])
def test_level_budget_must_fit_the_token_integer_storage(levels):
    with pytest.raises(ValueError, match="levels"):
        fit_dose_cutpoints(meds([1., 2.]), levels)


def test_infinite_training_doses_cannot_fit_quantiles():
    with pytest.raises(ValueError, match="finite"):
        fit_dose_cutpoints(meds([1., np.inf]), 1)


def test_valid_quantiles_and_the_largest_representable_level_are_supported():
    frame = meds(np.arange(1., 21.))
    cuts = fit_dose_cutpoints(frame, np.int64(4))
    assert cuts["mannitol"] == pytest.approx([5.75, 10.5, 15.25])
    assert dose_levels(meds([200.]), {"mannitol": np.arange(1., 127.)}).tolist() == [127]
    assert fit_dose_cutpoints(meds([]), 4) == {}

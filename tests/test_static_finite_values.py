
import numpy as np
import pandas as pd
import pytest

from nainsight.data.features import StaticPreprocessor, fit_value_scaler, robust_center_scale


@pytest.mark.parametrize("value", [np.inf, -np.inf, "inf"])
def test_robust_statistics_reject_infinite_training_values(value):
    with pytest.raises(ValueError, match="finite"):
        robust_center_scale(pd.Series([1., value]))


@pytest.mark.parametrize("kind", ["numeric", "binary"])
def test_static_transforms_do_not_hide_infinity_by_clipping(kind):
    processor = StaticPreprocessor({"x": kind}).fit(pd.DataFrame({"x": [0., 1.]}))
    before = processor.state()
    for frame in [pd.DataFrame({"x": [np.inf]}), pd.DataFrame({"x": [-np.inf]})]:
        with pytest.raises(ValueError, match="finite"):
            processor.transform(frame)
        with pytest.raises(ValueError, match="finite"):
            processor.fit(frame)
        assert processor.state() == before


@pytest.mark.parametrize("key,value", [("median", np.inf), ("median", np.nan), ("scale", 0.), ("scale", -1.), ("scale", np.inf)])
def test_invalid_saved_statistics_cannot_become_finite_clipped_outputs(key, value):
    processor = StaticPreprocessor({"x": "numeric"}).fit(pd.DataFrame({"x": [0., 2.]}))
    state = processor.state()
    state["stats"]["x"][key] = value
    restored = StaticPreprocessor.from_state(state)
    with pytest.raises(ValueError, match="statistics"):
        restored.transform(pd.DataFrame({"x": [1.]}))


def test_value_scaler_reuses_the_finite_statistics_contract():
    labs = pd.DataFrame({"concept": ["LAB_NA"], "value": [np.inf]})
    empty = pd.DataFrame(columns=["concept", "value"])
    meds = pd.DataFrame(columns=["ingredient", "dose_std"])
    with pytest.raises(ValueError, match="finite"):
        fit_value_scaler(labs, empty, empty, meds)


def test_missing_and_finite_constant_values_keep_existing_fallbacks():
    assert robust_center_scale(pd.Series([np.nan])) == (0., 1.)
    assert robust_center_scale(pd.Series([4., 4., np.nan])) == (4., 1.)
    frame = pd.DataFrame({"x": [0., 2., np.nan], "flag": [0., 1., np.nan]})
    out = StaticPreprocessor({"x": "numeric", "flag": "binary"}).fit(frame).transform(frame)
    assert np.isfinite(out.to_numpy()).all()
    assert out["flag"].tolist() == [0., 1., 0.]


import pandas as pd
import pytest

from nainsight.data.features import StaticPreprocessor


def training():
    return pd.DataFrame({"x": [1., 3., 5.], "group": ["a", "a", "b"]})


def test_failed_refit_keeps_all_previous_statistics_and_output_columns():
    frame = training()
    processor = StaticPreprocessor({"x": "numeric", "group": "category"}, min_count=1).fit(frame)
    state, expected = processor.state(), processor.transform(frame)
    with pytest.raises(KeyError):
        processor.fit(pd.DataFrame({"x": [100., 200.]}))
    assert processor.state() == state
    pd.testing.assert_frame_equal(processor.transform(frame), expected)
    updated = frame.assign(x=[10., 20., 30.], group=["new"]*3)
    processor.fit(updated)
    assert processor.stats["x"]["median"] == 20.
    assert "group=new" in processor.columns and "group=a" not in processor.columns


@pytest.mark.parametrize("empty", [pd.DataFrame(columns=["x", "group"]), None])
def test_empty_or_missing_training_data_cannot_replace_a_fitted_state(empty):
    processor = StaticPreprocessor({"x": "numeric", "group": "category"}, 1).fit(training())
    state = processor.state()
    with pytest.raises(ValueError, match="training rows"):
        processor.fit(empty)
    assert processor.state() == state

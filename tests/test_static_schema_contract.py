
import numpy as np
import pandas as pd
import pytest

from nainsight.data.features import StaticPreprocessor


@pytest.mark.parametrize("schema", [None, [], {"x": "numric"}, {"": "numeric"}, {" ": "binary"}, {1: "numeric"}, {"x": []}])
def test_invalid_static_schema_cannot_silently_select_category_encoding(schema):
    with pytest.raises(ValueError, match="schema"):
        StaticPreprocessor(schema)


@pytest.mark.parametrize("count", [-1, .5, True, np.bool_(True), np.nan, "2"])
def test_category_frequency_is_a_non_negative_integer(count):
    with pytest.raises(ValueError, match="min_count"):
        StaticPreprocessor({"group": "category"}, min_count=count)


def test_schema_is_snapshotted_and_valid_integer_scalar_settings_are_normalised():
    schema = {"value": "numeric", "group": "category"}
    processor = StaticPreprocessor(schema, min_count=np.int64(0))
    schema["value"] = "binary"
    assert processor.schema["value"] == "numeric"
    assert type(processor.min_count) is int
    out = processor.fit(pd.DataFrame({"value": [2., 4.], "group": ["a", "b"]})).transform(
        pd.DataFrame({"value": [3.], "group": ["a"]}))
    assert out.loc[0, "group=a"] == 1.

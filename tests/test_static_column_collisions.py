
import pandas as pd
import pytest

from nainsight.data.features import StaticPreprocessor


@pytest.mark.parametrize("schema,frame", [
    ({"group": "category"}, pd.DataFrame({"group": ["other", "a"]})),
    ({"x": "numeric", "x__missing": "numeric"}, pd.DataFrame({"x": [1., None], "x__missing": [2., 3.]})),
    ({"group": "category", "group=a": "numeric"}, pd.DataFrame({"group": ["a", "b"], "group=a": [2., 3.]})),
])
def test_ambiguous_expanded_columns_fail_before_fitted_state_is_published(schema, frame):
    processor = StaticPreprocessor(schema, min_count=1)
    with pytest.raises(ValueError, match="collide"):
        processor.fit(frame)
    assert processor.stats == {} and processor.columns == []


def test_an_ambiguous_older_category_state_cannot_silently_replace_the_other_indicator():
    processor = StaticPreprocessor.from_state({
        "schema": {"group": "category"}, "min_count": 1,
        "stats": {"group": {"kind": "category", "levels": ["other"]}},
        "columns": ["group=other"],
    })
    with pytest.raises(ValueError, match="collide"):
        processor.transform(pd.DataFrame({"group": ["other", "new"]}))


def test_distinct_category_and_missing_columns_keep_the_existing_values():
    frame = pd.DataFrame({"x": [1., None], "group": ["a", "b"]})
    out = StaticPreprocessor({"x": "numeric", "group": "category"}, 1).fit(frame).transform(frame)
    assert out["x__missing"].tolist() == [0., 1.]
    assert out["group=a"].tolist() == [1., 0.]
    assert out["group=other"].tolist() == [0., 0.]

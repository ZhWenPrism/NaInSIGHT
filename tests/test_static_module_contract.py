import importlib.util
import pickle
from unittest.mock import patch
import numpy as np
import pandas as pd
from nainsight.data import features


def test_fitted_states_and_legacy_class_names_keep_the_same_encoding():
    frame = pd.DataFrame({"x": [1., 3., np.nan], "b": [0., 1., np.nan], "group": ["a", "b", None]})
    processor = features.StaticPreprocessor({"x": "numeric", "b": "binary", "group": "category"}, 1).fit(frame)
    expected = processor.transform(frame)
    restored = features.StaticPreprocessor.from_state(processor.state())
    pd.testing.assert_frame_equal(restored.transform(frame), expected)
    with patch.object(features.StaticPreprocessor, "__module__", "nainsight.data.features"):
        legacy = pickle.dumps(processor)
    pd.testing.assert_frame_equal(pickle.loads(legacy).transform(frame), expected)
    if importlib.util.find_spec("nainsight.data.static"):
        from nainsight.data.static import StaticPreprocessor
        assert features.StaticPreprocessor is StaticPreprocessor


def test_transform_retains_fixed_training_column_order_for_unseen_categories():
    processor = features.StaticPreprocessor({"g": "category"}, 1).fit(pd.DataFrame({"g": ["b", "a"]}))
    assert processor.transform(pd.DataFrame({"g": ["new"]})).columns.tolist() == processor.columns
    assert processor.transform(pd.DataFrame({"g": ["new"]}))["g=other"].iloc[0] == 1.

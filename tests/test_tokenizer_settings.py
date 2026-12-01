import numpy as np
import pytest
from nainsight.data.tokenizer import ClinicalEventTokenizer


@pytest.mark.parametrize("values", [{"max_len": 0}, {"max_len": 2.5}, {"max_len": True},
    {"dose_levels": 0}, {"min_concept_count": -1}, {"preop_window_h": -1},
    {"preop_window_h": np.inf}, {"value_clip": np.nan}, {"value_clip": -1},
    {"urine_ref": (0, 0)}, {"urine_ref": (np.nan, 1)}])
def test_invalid_settings_fail_for_new_and_restored_tokenizers(values):
    with pytest.raises(ValueError):
        ClinicalEventTokenizer(**values)
    state = ClinicalEventTokenizer().state()
    state.update(values)
    with pytest.raises(ValueError):
        ClinicalEventTokenizer.from_state(state)


def test_zero_windows_and_clipping_and_numpy_integer_limits_remain_valid():
    tok = ClinicalEventTokenizer(max_len=np.int64(3), dose_levels=np.int64(2),
                                 min_concept_count=0, preop_window_h=0, value_clip=0)
    assert tok.max_len == 3 and tok.dose_levels == 2
    assert ClinicalEventTokenizer.from_state(tok.state()).state() == tok.state()

import numpy as np
import pandas as pd
import pytest

from nainsight.concepts import STATE_NODES
from nainsight.graph.transfer import prior_matrices
from test_prior_effect_keys import effects


CFG = {"graph": {"dose_levels": 1, "lags_h": [6], "dev_lags_h": [6]}}


@pytest.mark.parametrize("level", [0, 2, 1.5, np.nan, True, "1"])
def test_invalid_drug_level_codes_cannot_disappear_or_overwrite_a_prior_cell(level):
    frame = effects().assign(level=level)
    with pytest.raises(ValueError, match="effect levels"):
        prior_matrices(frame, CFG)


def test_state_effect_keys_require_the_reserved_zero_level():
    state = effects().assign(src_type="state", src=STATE_NODES[1], level=0)
    duplicate_cell = pd.concat([state, state.assign(level=1, beta=9)], ignore_index=True)
    with pytest.raises(ValueError, match="effect levels"):
        prior_matrices(duplicate_cell, CFG)


def test_integer_valued_csv_level_columns_keep_their_tensor_coordinates():
    frame = effects().assign(level=1.)
    result = prior_matrices(frame, CFG)
    assert result["B"][0, 0, 0, 0] == 1.
    state = frame.assign(src_type="state", src=STATE_NODES[1], level=0.)
    result = prior_matrices(state, CFG)
    assert result["A"][0, 0, 1] == 1.

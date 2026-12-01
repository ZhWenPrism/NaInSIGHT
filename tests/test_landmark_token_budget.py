import numpy as np
import pandas as pd
import pytest
from test_tokenizer_rows import inputs


def with_two_queries():
    tok, stays, events, lmk = inputs(with_events=False)
    extra = lmk[lmk.stay_id == 1].copy()
    extra["t_lmk"], extra["mode"], extra["lmk_id"] = 24., "rolling", 2
    return tok, stays, events, pd.concat([lmk, extra], ignore_index=True)


def test_token_budget_cannot_be_exceeded_by_landmark_query_tokens():
    tok, stays, events, lmk = with_two_queries()
    tok.max_len = 1
    with pytest.raises(ValueError, match="landmark query"):
        tok.encode(stays, events, lmk, np.zeros((2, 1)), [24])


def test_an_exact_query_budget_preserves_all_landmarks():
    tok, stays, events, lmk = with_two_queries()
    tok.max_len = 2
    pack = tok.encode(stays, events, lmk, np.zeros((2, 1)), [24])
    assert set(pack["lmk_id"]) == {0, 1, 2}
    assert np.diff(pack["tok_offsets"]).max() <= 2

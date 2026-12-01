import numpy as np
import pandas as pd
import pytest
from test_tokenizer_rows import inputs


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_static_inputs_fail_before_creating_a_pack(value):
    tok, stays, events, lmk = inputs()
    with pytest.raises(ValueError, match="static"):
        tok.encode(stays, events, lmk, np.full((2, 1), value), [24])


@pytest.mark.parametrize("fault", ["duplicate", "missing_id", "empty", "missing_query", "invalid_time"])
def test_stay_and_query_contracts_fail_with_explicit_errors(fault):
    tok, stays, events, lmk = inputs()
    if fault == "duplicate": stays = pd.concat([stays, stays.iloc[:1]], ignore_index=True)
    if fault == "missing_id": stays.loc[0, "stay_id"] = np.nan
    if fault == "empty": stays = stays.iloc[:0]
    if fault == "missing_query": lmk = lmk[lmk.stay_id == 1]
    if fault == "invalid_time": lmk.loc[0, "t_lmk"] = np.nan
    with pytest.raises(ValueError, match="stays|stay|landmark"):
        tok.encode(stays, events, lmk, np.zeros((len(stays), 1)), [24])

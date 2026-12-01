import numpy as np
from test_tokenizer_rows import inputs
from nainsight.data.tokenizer import ClinicalEventTokenizer


def test_fitted_scalers_and_dose_cuts_do_not_alias_caller_inputs():
    tok, _, events, _ = inputs()
    scaler, cuts = {"LAB_NA": [140., 2.]}, {"example": [1., 2.]}
    tok.fit(events, scaler, cuts)
    scaler["LAB_NA"][0] = -1
    cuts["example"].append(9.)
    assert tok.scaler["LAB_NA"] == [140., 2.]
    assert tok.dose_cuts["example"] == [1., 2.]


def test_snapshots_and_restored_vocabularies_are_independent():
    tok, _, _, _ = inputs()
    state = tok.state()
    state["concept_vocab"]["[PAD]"] = 99
    assert tok.concept_vocab["[PAD]"] == 0
    state = tok.state()
    restored = ClinicalEventTokenizer.from_state(state)
    restored.concept_vocab["[PAD]"] = 99
    assert state["concept_vocab"]["[PAD]"] == tok.concept_vocab["[PAD]"] == 0


def test_restored_state_retains_the_same_encoded_arrays():
    tok, stays, events, lmk = inputs()
    restored = ClinicalEventTokenizer.from_state(tok.state())
    left = tok.encode(stays, events, lmk, np.ones((2, 1)), [24])
    right = restored.encode(stays, events, lmk, np.ones((2, 1)), [24])
    assert left.keys() == right.keys()
    for key in left:
        np.testing.assert_array_equal(left[key], right[key])


def test_read_only_mapping_inputs_remain_supported_and_independent():
    from types import MappingProxyType
    tok, _, events, _ = inputs()
    scaler, cuts = {"LAB_NA": (140., 2.)}, {"example": [1., 2.]}
    tok.fit(events, MappingProxyType(scaler), MappingProxyType(cuts))
    restored = ClinicalEventTokenizer.from_state(MappingProxyType(tok.state()))
    restored.dose_cuts["example"].append(9.)
    assert tok.dose_cuts["example"] == cuts["example"] == [1., 2.]

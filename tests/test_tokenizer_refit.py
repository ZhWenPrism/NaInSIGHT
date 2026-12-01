import pandas as pd
from test_tokenizer_rows import inputs
from nainsight.data.tokenizer import ClinicalEventTokenizer


def test_refitting_on_a_cohort_without_urine_does_not_reuse_previous_statistics():
    tok, _, events, _ = inputs()
    with_urine = dict(events)
    with_urine["io"] = pd.DataFrame({"stay_id": [1, 1], "concept": ["IO_URINE"] * 2,
                                   "t": [-2., -1.], "value": [100., 200.]})
    tok.fit(with_urine, {}, {})
    assert tok.urine_ref == (300., 100.)
    tok.fit(events, {}, {})
    fresh = ClinicalEventTokenizer(min_concept_count=1).fit(events, {}, {})
    assert tok.urine_ref == fresh.urine_ref == (1500., 750.)

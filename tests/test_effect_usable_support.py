import numpy as np
import pandas as pd
from unittest.mock import patch

from nainsight.concepts import DRUG_NODES, STATE_NODES
from nainsight.graph.effects import fit_effects


def panel_and_config(paired):
    rng = np.random.default_rng(8)
    count = 300
    groups = np.arange(count)
    if paired:
        groups[:200] = np.repeat(np.arange(100), 2)
    panel = pd.DataFrame({"icu_id": groups, "subject_id": groups})
    for state in STATE_NODES:
        panel["b__" + state] = rng.normal(size=count)
    for drug in DRUG_NODES:
        panel["x__" + drug + "__1"] = 0
    exposure = "x__" + DRUG_NODES[0] + "__1"
    panel.loc[np.arange(0, 20, 2), exposure] = 1
    panel.loc[np.arange(200, 300), exposure] = 1
    panel["y__NA__6"] = panel["b__NA"] + .5 * panel[exposure] + rng.normal(size=count) * .1
    cfg = {"graph": {"dose_levels": 1, "lags_h": [6], "ridge": .001,
                     "max_anchors_per_fit": 1000, "min_exposed": 20}}
    return panel, cfg


def test_singleton_stays_do_not_form_a_nominally_large_fit():
    panel, cfg = panel_and_config(False)
    with patch("nainsight.graph.effects.np.linalg.pinv", side_effect=AssertionError("fit started")):
        assert fit_effects(panel, cfg, "all", 1).empty


def test_exposure_support_counts_only_retained_within_stay_rows():
    panel, cfg = panel_and_config(True)
    result = fit_effects(panel, cfg, "all", 1)
    row = result[(result.src_type == "drug") & (result.src == DRUG_NODES[0])].iloc[0]
    assert row.n_rows == 200
    assert row.n_exposed == 10
    assert np.isnan(row.beta) and np.isnan(row.se)


def test_two_hundred_usable_rows_still_support_a_fit():
    panel, cfg = panel_and_config(True)
    cfg["graph"]["min_exposed"] = 5
    result = fit_effects(panel, cfg, "all", 1)
    row = result[(result.src_type == "drug") & (result.src == DRUG_NODES[0])].iloc[0]
    assert row.n_rows == 200
    assert np.isfinite(row.beta) and np.isfinite(row.se)

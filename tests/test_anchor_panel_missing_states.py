import numpy as np
import pandas as pd
from nainsight.concepts import DRUG_NODES, STATE_NODES
from nainsight.config import load_config
from nainsight.graph.effects import anchor_panel


def panel_inputs():
    stays = pd.DataFrame({"icu_id": [1], "subject_id": [2], "los_h": [12.], "subpop": [False]})
    labs = pd.DataFrame({"icu_id": [1, 1], "concept": ["LAB_NA"] * 2, "t": [5., 7.], "value": [140., 139.]})
    drugs = pd.DataFrame({"icu_id": [1], "t": [6.], "dose_std": [1.],
                           "ingredient": ["example"], "concept": [DRUG_NODES[0]]})
    infusions = pd.DataFrame(columns=["icu_id", "t_start", "t_end", "concept", "dose_std"])
    urine = pd.DataFrame(columns=["icu_id", "t", "value"])
    cfg = load_config(["configs/nainsight.yaml"]).to_dict()
    cfg["graph"].update(anchor_step_h=6, lags_h=[6])
    return stays, labs, drugs, infusions, urine, cfg


def test_unobserved_states_have_missing_baselines_without_dropping_anchors():
    panel, meta = anchor_panel(*panel_inputs())
    assert len(panel) == meta["n_anchors"] == 1
    assert panel["b__NA"].iloc[0] == 140.
    for state in STATE_NODES:
        assert "b__" + state in panel
        if state != "NA":
            assert panel["b__" + state].isna().all()

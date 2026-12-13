import numpy as np
from nainsight.graph.effects import anchor_panel, fit_effects
from nainsight.graph.transfer import shrink_subpopulation, prior_matrices
from test_anchor_panel_missing_states import panel_inputs


def test_skipped_effect_fits_remain_valid_inputs_to_prior_construction():
    inputs = panel_inputs()
    panel, _ = anchor_panel(*inputs)
    effects = fit_effects(panel, inputs[-1], "all", seed=7)
    assert effects.empty
    assert {"src_type", "src", "level", "dst", "lag_h", "beta", "se", "n_exposed"} <= set(effects.columns)
    transferred = shrink_subpopulation(effects, effects)
    prior = prior_matrices(transferred, inputs[-1])
    assert np.isnan(prior["B_dev"]).all() and np.isnan(prior["A_dev"]).all()

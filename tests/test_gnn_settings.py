import numpy as np
import pytest

from nainsight.config import load_config
from nainsight.graph.gnn import pretrain_graph_prior
from test_empty_graph import empty_graph


def configuration():
    cfg = load_config(["configs/nainsight.yaml"]).to_dict()
    cfg["graph"]["gnn"].update(epochs=1, hidden=8, out_dim=4, layers=1, dropout=0.)
    return cfg


@pytest.mark.parametrize("values", [
    {"epochs": 0}, {"epochs": 1.5}, {"epochs": True}, {"layers": 0},
    {"hidden": 0}, {"out_dim": 0}, {"mask_rate": -0.1},
    {"mask_rate": 1.1}, {"mask_rate": np.nan}, {"dropout": np.nan},
    {"lr": 0}, {"lr": np.inf}, {"weight_decay": np.nan},
    {"loss_weights": {"recon": 0., "sign": 0., "link": 0.}},
    {"loss_weights": {"recon": -1., "sign": 1., "link": 1.}},
    {"loss_weights": {"recon": np.nan, "sign": 1., "link": 1.}},
])
def test_invalid_gnn_settings_do_not_return_untrained_or_nonfinite_priors(values):
    cfg = configuration()
    cfg["graph"]["gnn"].update(values)
    with pytest.raises(ValueError, match="graph gnn"):
        pretrain_graph_prior(empty_graph(True), cfg, seed=7)


def test_valid_integer_scalars_and_zero_individual_losses_remain_supported():
    cfg = configuration()
    cfg["graph"]["gnn"].update(epochs=np.int64(1), mask_rate=0.,
                              loss_weights={"recon": 0., "sign": 1., "link": 0.})
    first = pretrain_graph_prior(empty_graph(True), cfg, seed=7)
    second = pretrain_graph_prior(empty_graph(True), cfg, seed=7)
    np.testing.assert_array_equal(first[0], second[0])
    assert np.isfinite(first[0]).all() and len(first[1]["history"]) == 1

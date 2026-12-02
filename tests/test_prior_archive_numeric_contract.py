import numpy as np
import pytest

from nainsight.model.nainsight import PriorPack


def archives(tmp_path, fault=None):
    graph = {"n_drug": 1, "node_names": ["drug", "state"], "reliability": [.2, .8]}
    effects = {"B_dev": np.zeros((1, 2, 2, 1)), "A_dev": np.zeros((2, 1, 1)),
               "dev_lags": [6., 24.]}
    vectors = {"vectors": np.ones((2, 4))}
    if fault == "nan_vector": vectors["vectors"][0, 0] = np.nan
    if fault == "large_vector": vectors["vectors"][0, 0] = 1e40
    if fault == "empty_vectors": vectors["vectors"] = np.empty((2, 0))
    if fault == "nan_reliability": graph["reliability"][0] = np.nan
    if fault == "negative_reliability": graph["reliability"][0] = -.1
    if fault == "large_reliability": graph["reliability"][0] = 1.1
    if fault == "nan_lag": effects["dev_lags"][0] = np.nan
    if fault == "zero_lag": effects["dev_lags"][0] = 0.
    if fault == "unordered_lags": effects["dev_lags"] = np.array([24, 6], dtype=np.uint64)
    if fault == "infinite_effect": effects["B_dev"][0, 0, 0, 0] = np.inf
    if fault == "large_effect": effects["A_dev"][0, 0, 0] = 1e40
    if fault == "empty_doses": effects["B_dev"] = np.empty((1, 0, 2, 1))
    for name, values in (("graph", graph), ("prior_matrices", effects), ("prior_vectors", vectors)):
        np.savez(tmp_path / f"{name}.npz", **values)


@pytest.mark.parametrize("fault", [
    "nan_vector", "large_vector", "empty_vectors", "nan_reliability",
    "negative_reliability", "large_reliability", "nan_lag", "zero_lag",
    "unordered_lags", "infinite_effect", "large_effect", "empty_doses",
])
def test_invalid_priors_are_rejected_when_archives_are_loaded(tmp_path, fault):
    archives(tmp_path, fault)
    with pytest.raises(ValueError, match="prior"):
        PriorPack.load(tmp_path)


def test_missing_effect_cells_remain_available_for_zero_effect_fallback(tmp_path):
    archives(tmp_path)
    np.savez(tmp_path / "prior_matrices.npz",
             B_dev=np.full((1, 2, 2, 1), np.nan), A_dev=np.full((2, 1, 1), np.nan),
             dev_lags=[6., 24.])
    prior = PriorPack.load(tmp_path)
    assert np.isnan(prior.B).all() and np.isnan(prior.A).all()
    np.testing.assert_array_equal(prior.vectors, np.ones((2, 4)))

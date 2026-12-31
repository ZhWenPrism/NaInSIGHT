import numpy as np
import pytest
import torch
from nainsight.model.heads import CoherentMultiTaskHead


@pytest.mark.parametrize("horizons,floor", [(0, .5), (-1, .5), (True, .5), (1, 0.), (1, -1.),
                                          (1, float("nan")), (1, float("inf")), (1, 1e-100)])
def test_invalid_head_configuration_fails_before_parameter_initialization(horizons, floor):
    state = torch.random.get_rng_state()
    try:
        with pytest.raises(ValueError):
            CoherentMultiTaskHead(4, 4, horizons, 0., floor)
        assert torch.equal(state, torch.random.get_rng_state())
    finally:
        torch.random.set_rng_state(state)


def test_valid_head_preserves_coherent_outputs_and_positive_scales():
    head = CoherentMultiTaskHead(4, 4, np.int64(2), 0., .5)
    out = head(torch.zeros(3, 4), torch.full((3,), 140.), torch.ones(3))
    assert out["risk_logit"].shape == (3, 2)
    assert torch.all(out["risk_logit"][:, 1] >= out["risk_logit"][:, 0])
    assert torch.all(out["nadir_sigma"] >= .5)

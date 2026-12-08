import pytest
import torch

from nainsight.train.losses import MultiTaskLoss


def tensors():
    out = {"risk_logit": torch.zeros(2, 1), "sev_logits": torch.zeros(2, 1, 2),
           "nadir_mu": torch.full((2, 1), 135.), "nadir_sigma": torch.ones(2, 1)}
    targets = {"risk_24": torch.tensor([0., 1.]), "sev_24": torch.tensor([0., 2.]),
               "nadir_24": torch.tensor([134., 136.])}
    return out, targets


def test_caller_cannot_change_weights_after_loss_construction():
    weights = {"risk": 1., "severity": 2., "nadir": .5}
    loss = MultiTaskLoss([24], weighting="fixed", fixed_weights=weights)
    out, targets = tensors()
    before = loss(out, targets)[0]
    weights["risk"] = 900.
    weights.pop("nadir")
    torch.testing.assert_close(loss(out, targets)[0], before, rtol=0, atol=0)


@pytest.mark.parametrize("weights", [{}, {"risk": 1.}])
def test_explicit_incomplete_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="fixed_weights"):
        MultiTaskLoss([24], weighting="fixed", fixed_weights=weights)


def test_absent_weights_keep_the_default_objective():
    out, targets = tensors()
    default = MultiTaskLoss([24], weighting="fixed")
    explicit = MultiTaskLoss([24], weighting="fixed",
                             fixed_weights={"risk": 1., "severity": 1., "nadir": .5})
    torch.testing.assert_close(default(out, targets)[0], explicit(out, targets)[0])

import pytest
import torch

from nainsight.train.losses import MultiTaskLoss


def outputs():
    return {"risk_logit": torch.zeros(2, 1, requires_grad=True),
            "sev_logits": torch.zeros(2, 1, 2, requires_grad=True),
            "nadir_mu": torch.full((2, 1), -1e30, requires_grad=True),
            "nadir_sigma": torch.full((2, 1), 1e-20, requires_grad=True)}


def test_disabled_nadir_and_consistency_do_not_poison_risk_training():
    out = outputs()
    targets = {"risk_24": torch.tensor([0., 1.]), "sev_24": torch.zeros(2),
               "nadir_24": torch.full((2,), 1e30)}
    objective = MultiTaskLoss([24], weighting="fixed",
                             fixed_weights={"risk": 1., "severity": 0., "nadir": 0.},
                             consistency_weight=0.)
    loss, parts = objective(out, targets)
    assert torch.isfinite(loss)
    assert parts["nadir"] == parts["severity"] == parts["consistency"] == 0.
    loss.backward()
    assert torch.isfinite(out["risk_logit"].grad).all()
    assert out["nadir_mu"].grad is None and out["nadir_sigma"].grad is None


def test_zero_weight_objective_has_a_safe_zero_backward():
    out = outputs()
    targets = {name + "_24": torch.zeros(2) for name in ("risk", "sev", "nadir")}
    objective = MultiTaskLoss([24], weighting="fixed",
                             fixed_weights={"risk": 0., "severity": 0., "nadir": 0.},
                             consistency_weight=0.)
    loss, parts = objective(out, targets)
    assert loss.item() == 0. and all(value == 0. for value in parts.values())
    loss.backward()
    torch.testing.assert_close(out["risk_logit"].grad, torch.zeros_like(out["risk_logit"]))


def test_unlabelled_batch_with_disabled_consistency_remains_differentiable():
    out = outputs()
    targets = {name + "_24": torch.full((2,), float("nan")) for name in ("risk", "sev", "nadir")}
    loss, _ = MultiTaskLoss([24], consistency_weight=0.)(out, targets)
    assert loss.item() == 0.
    loss.backward()
    assert out["risk_logit"].grad is not None

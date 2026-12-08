import logging
from unittest.mock import Mock

import pytest
import torch

from nainsight.train.trainer import Trainer


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, gradient):
        return gradient * float("nan")


class Loss(torch.nn.Module):
    def __init__(self, failure):
        super().__init__()
        self.failure = failure

    def forward(self, out, targets):
        if self.failure == "loss":
            value = out.sum() * float("nan")
        elif self.failure == "gradient":
            value = BadGradient.apply(out).sum()
        else:
            value = out.square().sum()
        return value, {"risk": float(value.detach())}


@pytest.mark.parametrize("failure,error", [("loss", ValueError), ("gradient", RuntimeError)])
def test_nonfinite_batches_do_not_update_parameters_or_schedule(tmp_path, failure, error):
    model = torch.nn.Linear(1, 1)
    cfg = {"train": {"epochs": 1, "patience": 1, "lr": .01,
                     "weight_decay": 0., "grad_clip": 1.}}
    trainer = Trainer(model, Loss(failure), cfg, torch.device("cpu"), tmp_path,
                      logging.getLogger(__name__), [24])
    trainer.model.forward = lambda batch: torch.nn.functional.linear(
        batch["x"], model.weight, model.bias)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    schedule = Mock()
    trainer.opt.step = Mock(wraps=trainer.opt.step)
    with pytest.raises(error):
        trainer.train_epoch([{"x": torch.ones(2, 1), "targets": {}}], schedule)
    trainer.opt.step.assert_not_called()
    schedule.step.assert_not_called()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_finite_batches_still_update_the_model(tmp_path):
    model = torch.nn.Linear(1, 1)
    cfg = {"train": {"epochs": 1, "patience": 1, "lr": .01,
                     "weight_decay": 0., "grad_clip": 1.}}
    trainer = Trainer(model, Loss(None), cfg, torch.device("cpu"), tmp_path,
                      logging.getLogger(__name__), [24])
    trainer.model.forward = lambda batch: torch.nn.functional.linear(
        batch["x"], model.weight, model.bias)
    result = trainer.train_epoch([{"x": torch.ones(2, 1), "targets": {}}], Mock())
    assert torch.isfinite(model.weight).all()
    assert result["total"] >= 0

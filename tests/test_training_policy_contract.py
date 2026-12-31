import importlib.util
import logging
import pytest
import torch
from nainsight.train import trainer


def test_learning_rate_sequence_and_parameter_ownership_are_preserved(tmp_path):
    model = torch.nn.Linear(2, 1)
    cfg = {"train": {"epochs": 2, "patience": 1, "lr": .1, "weight_decay": .2, "grad_clip": 1., "warmup_frac": .25}}
    runner = trainer.Trainer(model, torch.nn.Identity(), cfg, torch.device("cpu"), tmp_path, logging.getLogger(__name__), [24])
    schedule = runner._scheduler(2)
    rates = [runner.opt.param_groups[0]["lr"]]
    for _ in range(4):
        runner.opt.step()
        schedule.step()
        rates.append(runner.opt.param_groups[0]["lr"])
    assert rates == pytest.approx([.1, .1, .07625, .02875, .005])
    groups = trainer._param_groups([model, model], .2)
    assert groups[0]["params"] == [model.weight]
    assert groups[1]["params"] == [model.bias]
    if importlib.util.find_spec("nainsight.train.optimization"):
        from nainsight.train import optimization
        assert trainer._param_groups is optimization._param_groups


def test_invalid_training_budgets_fail_before_optimizer_construction(tmp_path):
    cfg = {"train": {"epochs": 0, "patience": 1, "lr": .1, "weight_decay": .2, "grad_clip": 1.}}
    with pytest.raises(ValueError, match="epochs"):
        trainer.Trainer(torch.nn.Linear(2, 1), torch.nn.Identity(), cfg, torch.device("cpu"), tmp_path, logging.getLogger(__name__), [24])

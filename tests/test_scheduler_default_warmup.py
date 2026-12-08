import logging

import pytest
import torch

from nainsight.train.trainer import Trainer


def make_trainer(tmp_path, warmup):
    config = {"train": {"epochs": 3, "patience": 2, "lr": .001,
                         "weight_decay": .01, "grad_clip": 1.}}
    if warmup is not None:
        config["train"]["warmup_frac"] = warmup
    return Trainer(torch.nn.Linear(1, 1), torch.nn.MSELoss(), config,
                   torch.device("cpu"), tmp_path, logging.getLogger(__name__), [24])


@pytest.mark.parametrize("steps", [1, 20, 100])
def test_omitted_warmup_matches_the_default_schedule(tmp_path, steps):
    implicit = make_trainer(tmp_path, None)._scheduler(steps)
    explicit = make_trainer(tmp_path, .05)._scheduler(steps)
    actual = [implicit.lr_lambdas[0](i) for i in range(steps * 3 + 1)]
    expected = [explicit.lr_lambdas[0](i) for i in range(steps * 3 + 1)]
    assert actual == expected

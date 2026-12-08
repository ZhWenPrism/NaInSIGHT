import logging
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from nainsight.train import trainer as module


@pytest.mark.parametrize("scores", [[np.nan, np.nan], [.7, .6]])
def test_result_matches_the_saved_checkpoint(tmp_path, monkeypatch, scores):
    cfg = {"train": {"epochs": 2, "patience": 2, "lr": .01, "weight_decay": 0.,
                     "grad_clip": 1., "warmup_frac": .05}}
    trainer = module.Trainer(torch.nn.Linear(1, 1), torch.nn.MSELoss(), cfg,
                             torch.device("cpu"), tmp_path, logging.getLogger(__name__), [24])
    trainer.train_epoch = Mock(return_value={"total": .1})
    trainer.predict = Mock(return_value=None)
    monkeypatch.setattr(module, "landmark_metrics", lambda *args: {})
    iterator = iter(scores)
    monkeypatch.setattr(module, "validation_score", lambda result: next(iterator))
    result = trainer.fit([1], [1], {})
    checkpoint = torch.load(tmp_path / "best.pt", weights_only=True)
    assert result["best_epoch"] == checkpoint["epoch"]
    if np.isfinite(checkpoint["val_score"]):
        assert result["best_val_score"] == checkpoint["val_score"]
    else:
        assert np.isnan(result["best_val_score"])
    assert checkpoint["epoch"] == (0 if np.isfinite(scores[0]) else 1)

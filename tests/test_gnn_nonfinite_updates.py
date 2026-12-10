import pytest
import torch

from nainsight.graph import gnn
from test_empty_graph import empty_graph
from test_gnn_settings import configuration


@pytest.mark.parametrize("fault", ["loss", "gradient"])
def test_nonfinite_pretraining_never_updates_parameters(monkeypatch, fault):
    steps = []
    original = torch.optim.AdamW.step
    def step(self, *args, **kwargs):
        steps.append(True)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    if fault == "loss":
        mse = gnn.F.mse_loss
        monkeypatch.setattr(gnn.F, "mse_loss", lambda *a, **k: mse(*a, **k) * float("nan"))
    else:
        forward = gnn.GraphPriorEncoder.forward
        def with_bad_gradient(self, *args):
            next(self.parameters()).register_hook(lambda grad: torch.full_like(grad, float("inf")))
            return forward(self, *args)
        monkeypatch.setattr(gnn.GraphPriorEncoder, "forward", with_bad_gradient)
    with pytest.raises((ValueError, RuntimeError), match="finite"):
        gnn.pretrain_graph_prior(empty_graph(True), configuration(), seed=7)
    assert steps == []

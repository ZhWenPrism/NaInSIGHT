import torch

from nainsight.model.prior_adapter import MechanisticProjector, PatientConditionedGraphPriorAdapter


def test_adapter_owns_frozen_type_and_reliability_metadata():
    types = torch.tensor([0, 1, 1])
    reliability = torch.tensor([.2, .4, .8], requires_grad=True)
    adapter = PatientConditionedGraphPriorAdapter(
        8, torch.zeros(3, 4), types, reliability, 2, 2, None, -1., False, 0., None)
    types.fill_(1)
    with torch.no_grad():
        reliability.zero_()
    torch.testing.assert_close(adapter.node_type, torch.tensor([0, 1, 1]))
    torch.testing.assert_close(adapter.reliability, torch.tensor([.2, .4, .8]))
    assert not adapter.reliability.requires_grad


def test_mechanistic_layout_cannot_be_rewritten_by_the_caller():
    layout = {"dose0": 0, "z_last": 3, "measured": 4}
    model = MechanisticProjector(torch.ones(1, 2, 1, 1), torch.ones(1, 1, 1),
                                 torch.ones(1), layout, 1)
    features = torch.tensor([[[0., .2, .3, 0., 0.], [0., 0., 0., 1., 1.]]])
    before = model(features).detach().clone()
    layout["dose0"] = 2
    layout["measured"] = 0
    torch.testing.assert_close(model(features), before)

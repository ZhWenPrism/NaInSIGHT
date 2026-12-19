import torch

from nainsight.model.prior_adapter import PatientConditionedGraphPriorAdapter


def test_tied_logits_retain_exactly_the_configured_number_of_nodes():
    adapter = PatientConditionedGraphPriorAdapter(
        8, torch.randn(5, 4), torch.tensor([0, 0, 1, 1, 1]), torch.ones(5),
        2, 2, 2, -1., False, 0., None).eval()
    with torch.no_grad():
        adapter.q.weight.zero_()
        adapter.q.bias.zero_()
    features = torch.randn(3, 5, 2, requires_grad=True)
    result, auxiliary = adapter(torch.randn(3, 8), features)
    probabilities = auxiliary["prior_attention"]
    assert ((probabilities > 0).sum(-1) == 2).all()
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(3))
    result.square().sum().backward()
    assert torch.isfinite(features.grad).all()

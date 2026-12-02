import pytest
import torch

from nainsight.model.layers import RMSNorm


@pytest.mark.parametrize("module_half", [False, True])
def test_large_half_precision_values_keep_normalised_signal_and_gradients(module_half):
    norm = RMSNorm(2)
    if module_half:
        norm = norm.half()
    x = torch.tensor([[1000., 2000.]], dtype=torch.float16, requires_grad=True)
    result = norm(x)
    reference = x.detach().float()
    reference = reference * torch.rsqrt(reference.square().mean(-1, keepdim=True) + norm.eps)
    assert torch.isfinite(result).all() and torch.count_nonzero(result) == 2
    torch.testing.assert_close(result.float(), reference, rtol=1e-3, atol=1e-3)
    result.float().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad)
    assert torch.isfinite(norm.weight.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_precision_formula_and_dtype_are_preserved(dtype):
    torch.manual_seed(0)
    norm = RMSNorm(4).to(dtype=dtype)
    x = torch.randn(3, 4, dtype=dtype)
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps) * norm.weight
    assert norm(x).dtype == dtype
    torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)

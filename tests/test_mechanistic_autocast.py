import pytest
import torch

from nainsight.model.prior_adapter import MechanisticProjector


@pytest.mark.parametrize("device,dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16)])
def test_mechanistic_contractions_keep_float32_values_under_autocast(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = MechanisticProjector(torch.full((1, 2, 1, 1), 100001.25),
                                 torch.full((1, 1, 1), .123456),
                                 torch.tensor([1.3]), {"dose0": 0, "z_last": 3, "measured": 4}, 1).to(device)
    features = torch.tensor([[[0., 1.2345, .6789, 0., 0.], [0., 0., 0., 1.25, 1.]]],
                            device=device, requires_grad=True)
    expected = ((features[:, 0, 1] + features[:, 0, 2]) * 100001.25 + 1.25 * .123456) / 1.3
    with torch.autocast(device, dtype=dtype):
        actual = model(features)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual[:, 0, 0], expected, rtol=1e-6, atol=1e-4)
    actual.sum().backward()
    assert torch.isfinite(features.grad).all()
    assert torch.isfinite(model.calib.grad).all()


def test_double_precision_mechanistic_modules_keep_their_dtype():
    model = MechanisticProjector(torch.ones(1, 2, 1, 1), torch.ones(1, 1, 1),
                                 torch.ones(1), {"dose0": 0, "z_last": 3, "measured": 4}, 1).double()
    features = torch.ones(2, 2, 5, dtype=torch.float64, requires_grad=True)
    result = model(features)
    assert result.dtype == torch.float64
    result.sum().backward()
    assert features.grad.dtype == torch.float64

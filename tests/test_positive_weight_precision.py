import numpy as np
import pytest
import torch
from nainsight.train.losses import MultiTaskLoss


@pytest.mark.parametrize("weights", [np.array([1 + 2j]), np.array([1 + 0j]),
                                    torch.tensor([1e-100], dtype=torch.float64),
                                    torch.tensor([-1e-100], dtype=torch.float64), [1e-100], [-1e-100]])
def test_class_weights_cannot_lose_components_or_become_disabled(weights):
    with pytest.raises(ValueError, match="pos_weight"):
        MultiTaskLoss([24], pos_weight=weights)


def test_valid_zero_and_numpy_weights_are_owned_and_keep_values():
    values = np.array([0., 2.], dtype=np.float64)
    objective = MultiTaskLoss([24, 48], pos_weight=values)
    values[:] = 3
    torch.testing.assert_close(objective.pos_weight, torch.tensor([0., 2.]))

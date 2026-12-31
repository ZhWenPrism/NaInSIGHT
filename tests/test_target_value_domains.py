import numpy as np
import pytest
import torch
from test_pack_offsets import pack_data
from nainsight.data.pack import validate_pack
from nainsight.train.losses import MultiTaskLoss, positive_weights


@pytest.mark.parametrize("task,value", [("risk", -1.), ("risk", 2.), ("sev", .5), ("sev", 3.),
                                        ("risk", np.inf), ("nadir", np.inf), ("risk", 1 + 0j)])
def test_archives_reject_invalid_targets_instead_of_silently_masking_them(task, value):
    pack = pack_data()
    pack[f"y_{task}_24"] = np.array([value, 0])
    with pytest.raises(ValueError, match=f"y_{task}_24"):
        validate_pack(pack)


@pytest.mark.parametrize("task,value", [("risk", -1.), ("risk", 2.), ("sev", .5), ("sev", 3.), ("nadir", float("inf"))])
def test_direct_losses_reject_invalid_observed_target_values(task, value):
    out = {"risk_logit": torch.zeros(2, 1, requires_grad=True), "sev_logits": torch.zeros(2, 1, 2),
           "nadir_mu": torch.zeros(2, 1), "nadir_sigma": torch.ones(2, 1)}
    targets = {f"{name}_24": torch.zeros(2) for name in ("risk", "sev", "nadir")}
    targets[f"{task}_24"][0] = value
    with pytest.raises(ValueError, match="targets"):
        MultiTaskLoss([24])(out, targets)


def test_positive_weights_do_not_drop_invalid_labels():
    with pytest.raises(ValueError, match="risk targets"):
        positive_weights({"y_risk_24": np.array([0., 1., 2.])}, [24], "balanced")


def test_nan_remains_an_unascertainable_target_and_valid_weights_are_unchanged():
    pack = pack_data()
    pack["y_risk_24"] = np.array([np.nan, 1.])
    validate_pack(pack)
    assert positive_weights({"y_risk_24": np.array([0., 0., 1., np.nan])}, [24], "balanced") == [2.]

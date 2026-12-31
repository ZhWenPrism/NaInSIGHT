import numpy as np
import pytest
import torch
from prediction_helpers import prediction_pack, PredictionModel
from nainsight.train.prediction import prediction_frame


def outputs():
    return PredictionModel()({"lmk_index": torch.tensor([0, 1])})


@pytest.mark.parametrize("field", ["risk_logit", "sev_logits", "nadir_mu", "nadir_sigma", "knowledge_gate"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_outputs_cannot_be_exported_or_dropped_from_validation(field, value):
    out = outputs()
    out[field].flatten()[0] = value
    with pytest.raises(ValueError, match=field):
        prediction_frame(out, np.array([0, 1]), prediction_pack(), [24])


@pytest.mark.parametrize("fault", ["scale", "severity", "complex", "batch"])
def test_invalid_distributions_or_shapes_fail_before_dataframe_assembly(fault):
    out = outputs()
    if fault == "scale":
        out["nadir_sigma"][0, 0] = 0
    elif fault == "severity":
        out["sev_logits"][0, 0, 1] = 5.
    elif fault == "complex":
        out["nadir_mu"] = out["nadir_mu"].to(torch.complex64)
    else:
        out["risk_logit"] = out["risk_logit"][:1]
    with pytest.raises(ValueError, match="prediction"):
        prediction_frame(out, np.array([0, 1]), prediction_pack(), [24])


def test_valid_outputs_keep_all_landmarks_and_probabilities():
    frame = prediction_frame(outputs(), np.array([0, 1]), prediction_pack(), [24])
    assert frame.lmk_index.tolist() == [0, 1]
    np.testing.assert_allclose(frame[["p_sev0_24", "p_sev1_24", "p_sev2_24"]].sum(axis=1), 1, rtol=0, atol=2 * np.finfo(np.float32).eps)

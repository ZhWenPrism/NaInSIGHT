import numpy as np
import pytest
import torch

from prediction_helpers import loader, prediction_pack, trainer


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
def test_low_precision_prediction_tables_keep_finite_float32_outputs(tmp_path,dtype):
    result=trainer(tmp_path,dtype).predict(loader(),prediction_pack())
    columns=[c for c in result if c.startswith(("p_","mu_nadir_","sigma_nadir_")) or c=="knowledge_gate"]
    assert all(result[c].dtype==np.float32 for c in columns)
    assert np.isfinite(result[columns].to_numpy()).all()
    assert (result["p_risk_24"]>0).all()
    np.testing.assert_allclose(result["p_risk_24"],torch.sigmoid(torch.tensor(-20.)).item())


def test_double_precision_prediction_outputs_are_preserved(tmp_path):
    result=trainer(tmp_path,torch.float64).predict(loader(),prediction_pack())
    assert result["p_risk_24"].dtype==np.float64
    assert result["mu_nadir_24"].dtype==np.float64

import importlib.util
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from nainsight.data import features


def test_fitted_statistics_keep_missing_and_constant_column_behavior():
    assert features.robust_center_scale(pd.Series([2., 2., np.nan])) == (2., 1.)
    values = pd.DataFrame({"concept": ["LAB_NA"] * 3, "value": [138., 140., 142.]})
    meds = pd.DataFrame({"ingredient": ["d"] * 3, "dose_std": [1., 2., 3.]})
    result = features.fit_value_scaler(values, values.iloc[:0], values.iloc[:0], meds)
    assert result["LAB_NA"] == features.robust_center_scale(values.value)
    assert result["dose::d"] == features.robust_center_scale(np.log1p(meds.dose_std))
    if importlib.util.find_spec("nainsight.data.scaling"):
        from nainsight.data import scaling
        assert features.fit_value_scaler is scaling.fit_value_scaler
        assert features.robust_center_scale is scaling.robust_center_scale


def test_scaling_import_is_independent_of_tensor_and_feature_assembly_modules():
    if not importlib.util.find_spec("nainsight.data.scaling"):
        pytest.skip("numeric scaling has not been extracted")
    code = ("import sys; sys.modules['torch']=None; import nainsight.data.scaling; "
            "assert 'nainsight.data.features' not in sys.modules; "
            "assert 'nainsight.data.tokenizer' not in sys.modules")
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

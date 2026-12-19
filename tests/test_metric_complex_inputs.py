import numpy as np
import pytest

from nainsight.train.metrics import binary_metrics, ordinal_metrics, regression_metrics


@pytest.mark.parametrize("function,args", [
    (regression_metrics, ([1 + 2j], [1.])),
    (regression_metrics, ([1.], [1 + 2j])),
    (binary_metrics, ([0., 1.], [0.2 + .1j, .8])),
    (ordinal_metrics, ([0.], [[1 + .1j, 0., 0.]])),
])
def test_complex_metric_inputs_are_rejected_before_losing_imaginary_values(function, args):
    with pytest.raises(ValueError, match="real"):
        function(*args)


def test_real_metric_arrays_keep_existing_results_and_nan_filtering():
    assert regression_metrics([1., 2., np.nan], [2., 2., 1.])["MAE"] == .5
    assert binary_metrics([0., 1.], [.2, .8])["n"] == 2
    assert ordinal_metrics([0.], [[1., 0., 0.]])["n"] == 1

import numpy as np
import pytest
from nainsight.graph.transfer import interpolate_lags


@pytest.mark.parametrize("which", ["values", "reference", "development"])
def test_complex_effects_or_coordinates_cannot_be_silently_truncated(which):
    values, reference, development = np.array([[1., 3.]]), np.array([1., 3.]), np.array([2.])
    if which == "values":
        values = values.astype(complex) + 1j
    elif which == "reference":
        reference = reference.astype(complex)
    else:
        development = development.astype(complex)
    with pytest.raises(ValueError, match="real"):
        interpolate_lags(values, reference, development)


def test_real_interpolation_retains_nan_and_endpoint_behavior():
    values = np.array([[1., np.nan, 5.], [np.nan, np.nan, np.nan]])
    actual = interpolate_lags(values, [1., 2., 3.], [0., 2., 4.])
    np.testing.assert_allclose(actual[0], [1., 3., 5.])
    assert np.isnan(actual[1]).all()

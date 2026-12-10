import numpy as np
import pytest

from nainsight.data.dataset import validate_pack
from test_pack_offsets import pack_data


@pytest.mark.parametrize("values", [[0., .5], [0, -1], [2, 1], [[0], [1]]])
def test_invalid_modes_are_rejected_before_embedding(values):
    pack = pack_data()
    pack["lmk_mode"] = np.asarray(values)
    with pytest.raises(ValueError, match="lmk_mode"):
        validate_pack(pack)


def test_exact_float_mode_codes_remain_supported():
    pack = pack_data()
    pack["lmk_mode"] = np.array([0., 1.])
    validate_pack(pack)

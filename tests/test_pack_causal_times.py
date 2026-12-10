import numpy as np
import pytest

from nainsight.data.dataset import validate_pack
from test_pack_offsets import pack_data


@pytest.mark.parametrize("times", [[1., 0., 0., 0., 0.], [0, 0, 2, 1, 1]])
def test_rejects_backwards_time_inside_a_stay(times):
    pack = pack_data()
    pack["tok_time"] = np.asarray(times)
    with pytest.raises(ValueError, match="tok_time"):
        validate_pack(pack)


def test_rejects_a_readout_token_after_its_landmark():
    pack = pack_data()
    pack["tok_time"] = np.array([-1., 1., 0., 0., 0.])
    with pytest.raises(ValueError, match="lmk_pos"):
        validate_pack(pack)


def test_ties_and_time_restarts_between_stays_are_valid():
    pack = pack_data()
    pack["tok_time"] = np.array([-2., 0., -10., -10., 1.])
    validate_pack(pack)

@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
def test_unsigned_landmark_positions_preserve_valid_readouts(dtype):
    pack = pack_data()
    pack["lmk_pos"] = pack["lmk_pos"].astype(dtype)
    pack["lmk_stay"] = pack["lmk_stay"].astype(dtype)
    validate_pack(pack)

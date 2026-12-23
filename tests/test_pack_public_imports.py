import numpy as np

from nainsight.data.dataset import load_pack,validate_pack,target_keys
from test_pack_offsets import pack_data


def test_legacy_pack_entry_points_keep_values_and_target_order(tmp_path):
    values=pack_data()
    path=tmp_path/"pack.npz"
    np.savez(path,**values)
    loaded=load_pack(path)
    validate_pack(loaded)
    for key in values:
        np.testing.assert_array_equal(loaded[key],values[key])
    assert target_keys(loaded)==["risk_24"]

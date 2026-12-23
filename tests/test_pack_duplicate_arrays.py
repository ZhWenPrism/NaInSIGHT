import io
import warnings
import zipfile

import numpy as np
import pytest

from nainsight.data.dataset import load_pack
from test_pack_offsets import pack_data


def test_duplicate_npz_members_are_rejected_before_pack_validation(tmp_path):
    path=tmp_path/"duplicate.npz"
    np.savez(path,**pack_data())
    buffer=io.BytesIO()
    np.save(buffer,np.array([31,41]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        with zipfile.ZipFile(path,"a") as archive:
            archive.writestr("stay_id.npy",buffer.getvalue())
    with pytest.raises(ValueError,match="duplicate array"):
        load_pack(path)

import numpy as np
import pytest
import torch

from nainsight.data.dataset import Collator, validate_pack
from test_pack_offsets import pack_data


@pytest.mark.parametrize("field", ["static", "tok_value", "tok_time", "tok_na_load",
                                  "lmk_time", "lmk_na_last", "node_feat"])
def test_unrepresentable_features_are_rejected(field):
    pack = pack_data()
    pack[field] = pack[field].astype(float)
    pack[field].flat[0] = 1e40
    with pytest.raises(ValueError, match=field):
        validate_pack(pack)


def test_float64_archive_features_are_collated_for_float32_models():
    pack = pack_data()
    validate_pack(pack)
    batch = Collator(pack, 3)([0, 1])
    for field in ("static", "time", "value", "na_load", "lmk_time",
                  "lmk_na_last", "lmk_na_mask", "node_feat"):
        assert batch[field].dtype == torch.float32, field
        assert torch.isfinite(batch[field]).all()
    for field in ("concept", "lmk_mode", "lmk_pos"):
        assert batch[field].dtype == torch.int64

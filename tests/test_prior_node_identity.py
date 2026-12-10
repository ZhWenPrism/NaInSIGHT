import numpy as np
import pytest

from nainsight.model.nainsight import PriorPack


def archives(path):
    data = {
        "graph": dict(n_drug=1, node_names=["drug", "state"], reliability=[.2, .3]),
        "prior_matrices": dict(B_dev=np.zeros((1, 2, 1, 1)),
                               A_dev=np.zeros((1, 1, 1)), dev_lags=[6],
                               drug_nodes=["drug"], state_nodes=["state"]),
        "prior_vectors": dict(vectors=np.ones((2, 4)), node_names=["drug", "state"]),
    }
    return data


@pytest.mark.parametrize("archive,field,values", [
    ("prior_vectors", "node_names", ["state", "drug"]),
    ("prior_vectors", "node_names", ["drug", "other"]),
    ("prior_matrices", "drug_nodes", ["other"]),
    ("prior_matrices", "state_nodes", ["other"]),
])
def test_equal_shapes_do_not_hide_misaligned_node_identities(tmp_path, archive, field, values):
    data = archives(tmp_path)
    data[archive][field] = values
    for name, payload in data.items():
        np.savez(tmp_path / (name + ".npz"), **payload)
    with pytest.raises(ValueError, match="node"):
        PriorPack.load(tmp_path)


@pytest.mark.parametrize("legacy", [False, True])
def test_aligned_and_legacy_archives_remain_supported(tmp_path, legacy):
    data = archives(tmp_path)
    if legacy:
        del data["prior_vectors"]["node_names"]
        del data["prior_matrices"]["drug_nodes"]
        del data["prior_matrices"]["state_nodes"]
    for name, payload in data.items():
        np.savez(tmp_path / (name + ".npz"), **payload)
    assert PriorPack.load(tmp_path).vectors.shape == (2, 4)

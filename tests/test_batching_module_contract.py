import importlib.util
import numpy as np
import torch
from test_pack_offsets import pack_data
from nainsight.train import trainer


def test_batched_stays_keep_landmarks_padding_and_global_rng():
    state = torch.random.get_rng_state()
    pack = pack_data()
    loader = trainer.make_loader(pack, 1, True, 9, 3)
    batches = list(loader)
    assert torch.equal(state, torch.random.get_rng_state())
    rows = np.concatenate([b["lmk_index"].numpy() for b in batches])
    np.testing.assert_array_equal(np.sort(rows), [0, 1])
    assert sorted(int(b["pad_mask"].sum()) for b in batches) == [2, 3]
    for batch in batches:
        moved = trainer.to_device(batch, torch.device("cpu"))
        torch.testing.assert_close(moved["targets"]["risk_24"], batch["targets"]["risk_24"])
        assert all(value.device.type == "cpu" for key, value in moved.items() if key != "targets")
    if importlib.util.find_spec("nainsight.train.batching"):
        from nainsight.train import batching
        assert trainer.make_loader is batching.make_loader
        assert trainer.to_device is batching.to_device

import torch

from test_pack_offsets import pack_data
from nainsight.train.trainer import make_loader


def test_loader_iteration_preserves_the_models_torch_random_stream():
    torch.manual_seed(27)
    state=torch.get_rng_state().clone()
    first=next(iter(make_loader(pack_data(),2,True,19,3)))
    torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)
    second=next(iter(make_loader(pack_data(),2,True,19,3)))
    torch.testing.assert_close(first["lmk_index"],second["lmk_index"],rtol=0,atol=0)
    torch.testing.assert_close(first["time"],second["time"],rtol=0,atol=0)

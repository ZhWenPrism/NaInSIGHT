"""Stay batching and transfers for training and landmark prediction."""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from ..data.dataset import Collator, LengthBucketSampler, StayDataset


def make_loader(pack: dict, batch_size: int, shuffle: bool, seed: int, n_nodes: int) -> DataLoader:
    ds = StayDataset(pack)
    sampler = LengthBucketSampler(ds.lengths, batch_size, shuffle=shuffle, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_sampler=sampler, collate_fn=Collator(pack, n_nodes), num_workers=0,
                      generator=generator)


def to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {kk: vv.to(device) for kk, vv in v.items()}
        else:
            out[k] = v.to(device)
    return out

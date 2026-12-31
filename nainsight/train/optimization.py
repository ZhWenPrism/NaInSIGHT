"""Training configuration, owned parameter groups and learning-rate schedules."""
from __future__ import annotations

import math
from numbers import Integral

import numpy as np
import torch


def _param_groups(modules: list[torch.nn.Module], weight_decay: float) -> list[dict]:
    decay, no_decay, seen = [], [], set()
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim < 2 or any(k in name for k in ("norm", "emb", "bias", "log_vars", "g_local", "g_global",
                                                     "A_log", "dt_bias", "gap_gain", "calib", ".D", "na_default")):
                no_decay.append(p)
            else:
                decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def validate_training_config(tc):
    for name in ("epochs", "patience", "max_steps_per_epoch"):
        value = tc.get(name)
        if name == "max_steps_per_epoch" and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("lr", "weight_decay", "grad_clip", "warmup_frac"):
        if name == "warmup_frac" and name not in tc:
            continue
        value = tc[name]
        if (isinstance(value, (bool, np.bool_)) or not math.isfinite(value)
                or value < 0 or (name in ("lr", "grad_clip") and value == 0)
                or (name == "warmup_frac" and value > 1)):
            raise ValueError(f"invalid {name}: expected a finite value in its training range")


def make_scheduler(optimizer, tc, steps_per_epoch):
    total = max(1, steps_per_epoch * tc["epochs"])
    warm = max(1, int(tc.get("warmup_frac", 0.05) * total))

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        progress = min(1.0, (step - warm) / max(1, total - warm))
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

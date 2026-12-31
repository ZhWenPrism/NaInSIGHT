"""Decode landmark tensors and assemble prediction-table columns."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..model.heads import CoherentMultiTaskHead


def prediction_columns(horizons):
    columns = ["lmk_index", "stay_id", "subject_id", "mode", "t_lmk"]
    for h in horizons:
        columns.extend([f"p_risk_{h}", *(f"p_sev{c}_{h}" for c in range(3)),
                        f"mu_nadir_{h}", f"sigma_nadir_{h}",
                        *(f"y_{task}_{h}" for task in ("risk", "sev", "nadir"))])
    return columns


def _prediction_tensor(value):
    return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value


def _validate_prediction(out, rows, horizons):
    n, h = len(rows), len(horizons)
    shapes = {"risk_logit": (n, h), "sev_logits": (n, h, 2),
              "nadir_mu": (n, h), "nadir_sigma": (n, h)}
    if "knowledge_gate" in out:
        shapes["knowledge_gate"] = (n,)
    for name, shape in shapes.items():
        value = out.get(name)
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                or not value.is_floating_point() or not torch.isfinite(value).all()):
            raise ValueError(f"{name}: prediction tensors must be finite real values with shape {shape}")
    if (out["nadir_sigma"] <= 0).any():
        raise ValueError("nadir_sigma: prediction scales must be positive")
    if (out["sev_logits"][..., 1] > out["sev_logits"][..., 0]).any():
        raise ValueError("sev_logits: cumulative prediction logits must be ordered")


def prediction_frame(out, rows, pack, horizons):
    _validate_prediction(out, rows, horizons)
    stay_row = pack["lmk_stay"][rows]
    f = {"lmk_index": rows, "stay_id": pack["stay_id"][stay_row], "subject_id": pack["subject_id"][stay_row],
         "mode": np.where(pack["lmk_mode"][rows] == 1, "rolling", "baseline"), "t_lmk": pack["lmk_time"][rows]}
    p = torch.sigmoid(_prediction_tensor(out["risk_logit"])).cpu().numpy()
    ps = CoherentMultiTaskHead.severity_probs(_prediction_tensor(out["sev_logits"])).cpu().numpy()
    mu, sig = _prediction_tensor(out["nadir_mu"]).cpu().numpy(), _prediction_tensor(out["nadir_sigma"]).cpu().numpy()
    for i, h in enumerate(horizons):
        f[f"p_risk_{h}"] = p[:, i]
        for c in range(3):
            f[f"p_sev{c}_{h}"] = ps[:, i, c]
        f[f"mu_nadir_{h}"], f[f"sigma_nadir_{h}"] = mu[:, i], sig[:, i]
        for task in ("risk", "sev", "nadir"):
            f[f"y_{task}_{h}"] = pack[f"y_{task}_{h}"][rows]
    if "knowledge_gate" in out:
        f["knowledge_gate"] = _prediction_tensor(out["knowledge_gate"]).cpu().numpy()
    return pd.DataFrame(f)

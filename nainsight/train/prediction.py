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


def prediction_frame(out, rows, pack, horizons):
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

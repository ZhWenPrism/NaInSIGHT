"""Masked multi-task objective.

  risk        BCE with logits per horizon on ascertainable landmarks (optional positive-class weight)
  severity    cumulative-logit (ordinal) BCE on [y >= mild, y >= moderate-severe]
  nadir       heteroscedastic Gaussian negative log-likelihood
  consistency (risk probability - P(nadir < threshold | mu, sigma))^2 on every landmark (label-free)
Task weighting: homoscedastic uncertainty (learned log-variances) or fixed weights.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TASKS = ("risk", "severity", "nadir")


def _target_values(values, count, task):
    if (not isinstance(values, torch.Tensor) or values.is_complex()
            or tuple(values.shape) != (count,) or torch.isinf(values).any()):
        raise ValueError(f"{task}: targets must be aligned real values or NaN")
    observed = values[torch.isfinite(values)]
    if task in {"risk", "severity"}:
        maximum = 1 if task == "risk" else 2
        if ((observed < 0) | (observed > maximum) | (observed != observed.long())).any():
            raise ValueError(f"{task}: targets must be integer class IDs in [0, {maximum}] or NaN")
    return values


class MultiTaskLoss(nn.Module):
    def __init__(self, horizons: list[int], weighting: str = "uncertainty", fixed_weights: dict | None = None,
                 pos_weight: list[float] | None = None, consistency_weight: float = 0.1, threshold: float = 135.0):
        super().__init__()
        self.horizons, self.weighting, self.threshold = list(horizons), weighting, threshold
        if weighting not in {"uncertainty", "fixed"}:
            raise ValueError("weighting must be 'uncertainty' or 'fixed'")
        if not self.horizons or self.horizons != sorted(set(self.horizons)):
            raise ValueError("horizons must be non-empty and strictly increasing")
        self.fixed = ({"risk": 1.0, "severity": 1.0, "nadir": 0.5}
                      if fixed_weights is None else dict(fixed_weights))
        if weighting == "fixed" and (
                set(self.fixed) != set(TASKS)
                or any(not math.isfinite(w) or w < 0 for w in self.fixed.values())):
            raise ValueError("fixed_weights must contain finite non-negative weights for every task")
        if not math.isfinite(consistency_weight) or consistency_weight < 0 or not math.isfinite(threshold):
            raise ValueError("consistency_weight must be non-negative and threshold must be finite")
        self.consistency_weight = consistency_weight
        weight_values = [1.0] * len(self.horizons) if pos_weight is None else pos_weight
        raw_weights = torch.as_tensor(weight_values)
        if raw_weights.is_complex():
            raise ValueError("pos_weight must contain real values")
        raw_weights = torch.as_tensor(weight_values, dtype=torch.float64)
        if not torch.isfinite(raw_weights).all() or (raw_weights < 0).any():
            raise ValueError("pos_weight must contain real finite non-negative values")
        weights = raw_weights.to(dtype=torch.float32).clone()
        if ((raw_weights > 0) & (weights == 0)).any():
            raise ValueError("pos_weight must be representable in float32")
        if weights.shape != (len(self.horizons),) or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("pos_weight must contain one finite non-negative weight per horizon")
        self.register_buffer("pos_weight", weights)
        self.log_vars = nn.Parameter(torch.zeros(len(TASKS))) if weighting == "uncertainty" else None

    def forward(self, out: dict, targets: dict) -> tuple[torch.Tensor, dict]:
        dev = out["risk_logit"].device
        parts = {t: [] for t in TASKS}
        active = {task: self.weighting == "uncertainty" or self.fixed[task] > 0 for task in TASKS}
        zero = out["risk_logit"].new_zeros(())
        for i, h in enumerate(self.horizons):
            y = targets[f"risk_{h}"].to(dev)
            if active["risk"]:
                y = _target_values(y, out["risk_logit"].shape[0], "risk")
            m = torch.isfinite(y)
            if active["risk"] and m.any():
                parts["risk"].append(F.binary_cross_entropy_with_logits(
                    out["risk_logit"][m, i], y[m], pos_weight=self.pos_weight[i]))
            y = targets[f"sev_{h}"].to(dev)
            if active["severity"]:
                y = _target_values(y, out["risk_logit"].shape[0], "severity")
            m = torch.isfinite(y)
            if active["severity"] and m.any():
                cum = torch.stack([(y[m] >= 1).float(), (y[m] >= 2).float()], dim=-1)
                parts["severity"].append(F.binary_cross_entropy_with_logits(out["sev_logits"][m, i], cum))
            y = targets[f"nadir_{h}"].to(dev)
            if active["nadir"]:
                y = _target_values(y, out["risk_logit"].shape[0], "nadir")
            m = torch.isfinite(y)
            if active["nadir"] and m.any():
                mu, sig = out["nadir_mu"][m, i], out["nadir_sigma"][m, i]
                parts["nadir"].append((torch.log(sig) + 0.5 * ((y[m] - mu) / sig) ** 2).mean())
        losses = {t: torch.stack(v).mean() if v else zero for t, v in parts.items()}
        losses["consistency"] = zero
        if self.consistency_weight > 0:
            p_risk = torch.sigmoid(out["risk_logit"])
            p_nadir = 0.5 * (1 + torch.erf((self.threshold - out["nadir_mu"]) / (out["nadir_sigma"] * math.sqrt(2.0))))
            losses["consistency"] = ((p_risk - p_nadir) ** 2).mean()
        if self.weighting == "uncertainty":
            total = sum((torch.exp(-self.log_vars[j]) * losses[t] + self.log_vars[j]
                         for j, t in enumerate(TASKS) if parts[t]), zero)
        else:
            total = sum((self.fixed[t] * losses[t] for t in TASKS if parts[t]), zero)
        total = total + self.consistency_weight * losses["consistency"]
        if not total.requires_grad:
            total = total + out["risk_logit"].reshape(-1)[:0].sum()
        return total, {k: float(v.detach()) for k, v in losses.items()}


def positive_weights(pack: dict, horizons: list[int], mode: str) -> list[float]:
    if mode not in {"none", "balanced", "balanced_sqrt"}:
        raise ValueError("positive class weighting must be none, balanced, or balanced_sqrt")
    out = []
    for h in horizons:
        y = np.asarray(pack[f"y_risk_{h}"])
        if (y.ndim != 1 or y.dtype.kind not in "biuf" or np.isinf(y).any()
                or not np.isin(y[np.isfinite(y)], (0, 1)).all()):
            raise ValueError("risk targets must contain 0/1 class IDs or NaN")
        y = y[np.isfinite(y)]
        pos, neg = float((y == 1).sum()), float((y == 0).sum())
        ratio = neg / max(pos, 1.0)
        out.append(1.0 if mode == "none" else (ratio if mode == "balanced" else math.sqrt(ratio)))
    return out

"""Training loop: AdamW with decoupled weight decay (no decay on norms, biases, embeddings and gates),
linear warm-up + cosine schedule, gradient clipping, early stopping on the validation score (mean risk
AUROC over prediction modes and horizons), best-checkpoint saving and JSON-lines logging."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.dataset import Collator, LengthBucketSampler, StayDataset
from ..model.heads import CoherentMultiTaskHead
from ..utils import save_checkpoint
from .metrics import landmark_metrics, validation_score
from .batching import make_loader, to_device
from .optimization import _param_groups, make_scheduler, validate_training_config
from .prediction import _prediction_tensor, prediction_columns, prediction_frame


class Trainer:
    def __init__(self, model, loss_fn, cfg: dict, device: torch.device, run_dir: Path, logger, horizons: list[int]):
        self.model, self.loss_fn, self.cfg = model.to(device), loss_fn.to(device), cfg
        self.device, self.run_dir, self.log, self.horizons = device, Path(run_dir), logger, horizons
        tc = cfg["train"]
        validate_training_config(tc)
        self.opt = torch.optim.AdamW(_param_groups([self.model, self.loss_fn], tc["weight_decay"]), lr=tc["lr"])
        self.grad_clip = tc["grad_clip"]
        self.max_steps = tc.get("max_steps_per_epoch")

    def _scheduler(self, steps_per_epoch: int):
        return make_scheduler(self.opt, self.cfg["train"], steps_per_epoch)

    def train_epoch(self, loader, sched) -> dict:
        self.model.train(); self.loss_fn.train()
        agg, n = {}, 0
        for step, batch in enumerate(loader):
            if self.max_steps and step >= self.max_steps:
                break
            b = to_device(batch, self.device)
            out = self.model(b)
            loss, parts = self.loss_fn(out, b["targets"])
            if not torch.isfinite(loss):
                raise ValueError("training loss must be finite")
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            parameters = list({id(p): p for p in
                               list(self.model.parameters()) + list(self.loss_fn.parameters())}.values())
            torch.nn.utils.clip_grad_norm_(parameters, self.grad_clip, error_if_nonfinite=True)
            self.opt.step()
            sched.step()
            parts["total"] = float(loss.detach())
            for k, v in parts.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
        return {k: v / max(n, 1) for k, v in agg.items()}

    @torch.no_grad()
    def predict(self, loader, pack: dict) -> pd.DataFrame:
        self.model.eval()
        frames = []
        for batch in loader:
            b = to_device(batch, self.device)
            out = self.model(b)
            rows = batch["lmk_index"].numpy()
            frames.append(prediction_frame(out, rows, pack, self.horizons))
        if not frames:
            return pd.DataFrame(columns=prediction_columns(self.horizons))
        return pd.concat(frames, ignore_index=True).sort_values("lmk_index").reset_index(drop=True)

    def fit(self, train_loader, val_loader, val_pack: dict) -> dict:
        tc = self.cfg["train"]
        if len(train_loader) == 0 or len(val_loader) == 0:
            raise ValueError("training and validation loaders must each contain at least one batch")
        steps = len(train_loader) if not self.max_steps else min(len(train_loader), self.max_steps)
        sched = self._scheduler(steps)
        best, best_epoch, wait = -np.inf, -1, 0
        log_path = self.run_dir / "train_log.jsonl"
        for epoch in range(tc["epochs"]):
            t0 = time.time()
            tr = self.train_epoch(train_loader, sched)
            pred = self.predict(val_loader, val_pack)
            res = landmark_metrics(pred, self.horizons)
            score = validation_score(res)
            rec = {"epoch": epoch, "train": tr, "val_score": score, "seconds": round(time.time() - t0, 1),
                   "val": {f"{m}|{h}|{t}": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for k, v in d.items()} for (m, h, t), d in res.items()}}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            self.log.info("epoch %d | loss %.4f | val score %.4f | %.0fs", epoch, tr.get("total", np.nan), score, rec["seconds"])
            if np.isfinite(score) and score > best:
                best, best_epoch, wait = score, epoch, 0
                save_checkpoint({"model": self.model.state_dict(), "loss": self.loss_fn.state_dict(), "epoch": epoch,
                            "val_score": score}, self.run_dir / "best.pt")
            else:
                wait += 1
                if wait >= tc["patience"]:
                    self.log.info("early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break
        if best_epoch < 0:                                           # no finite validation score: keep last
            save_checkpoint({"model": self.model.state_dict(), "loss": self.loss_fn.state_dict(), "epoch": epoch,
                        "val_score": float("nan")}, self.run_dir / "best.pt")
            best, best_epoch = float("nan"), epoch
        return {"best_val_score": best, "best_epoch": best_epoch}

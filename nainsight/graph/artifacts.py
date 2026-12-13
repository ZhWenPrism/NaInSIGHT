"""Publish the graph encoder, vectors and training history as one recoverable artifact set."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

import torch

from ..utils import save_json, save_npz


def save_graph_prior(out, vectors, random_vectors, node_names, state, history):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = ("prior_vectors.npz", "gnn_encoder.pt", "gnn_history.json")
    targets = {name: out / name for name in names}
    for target in targets.values():
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError("graph prior destinations must be regular files")
    stage = Path(tempfile.mkdtemp(prefix=".prior-", dir=out))
    retain = False
    published = []
    backups = {}
    try:
        save_npz(stage / names[0], vectors=vectors, random=random_vectors, node_names=node_names)
        torch.save(state, stage / names[1])
        save_json(history, stage / names[2])
        for name, target in targets.items():
            if target.exists():
                backup = stage / ("backup-" + name)
                shutil.copy2(target, backup)
                backups[name] = backup
        try:
            for name, target in targets.items():
                os.replace(stage / name, target)
                published.append(name)
        except BaseException as error:
            failures = []
            for name in reversed(published):
                try:
                    if name in backups:
                        os.replace(backups[name], targets[name])
                    else:
                        targets[name].unlink()
                except BaseException as restore_error:
                    failures.append(restore_error)
            if failures:
                retain = True
                raise RuntimeError(f"prior publication failed; recovery copies retained at {stage}") from error
            raise
    finally:
        if not retain:
            shutil.rmtree(stage)

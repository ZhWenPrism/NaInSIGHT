from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pandas as pd
import torch
from nainsight.config import AttrDict


def parser(args):
    return SimpleNamespace(add_argument=lambda *a, **k: None, parse_args=lambda: args)


def reference_context(monkeypatch, root, reuse=False, missing=None):
    import scripts.build_reference_graph as cli
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "extracts"
    cache.mkdir(exist_ok=True)
    names = ("stays", "labs", "drugs", "infusions", "urine")
    frames = {name: pd.DataFrame() for name in names}
    frames["stays"] = pd.DataFrame({"icu_id": [1], "subpop": [False]})
    for name in names:
        if name != missing:
            (cache / (name + ".parquet")).write_bytes(b"cached")
    args = SimpleNamespace(reuse_extracts=reuse, limit_stays=None)
    monkeypatch.setattr(cli, "common_parser", lambda *a: parser(args))
    monkeypatch.setattr(cli, "load_run_context", lambda *a: (
        AttrDict.wrap({"seed": 7}), SimpleNamespace(reference=root, source=lambda *a: {})))
    monkeypatch.setattr(cli, "seed_everything", lambda *a: None)
    monkeypatch.setattr(cli, "get_logger", lambda *a: Mock())
    monkeypatch.setattr(cli, "environment_report", lambda: {})
    def read(path):
        if not Path(path).is_file(): raise FileNotFoundError(str(path))
        return frames[Path(path).stem].copy()
    monkeypatch.setattr(cli.pd, "read_parquet", read)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path: Path(path).write_bytes(b"fresh"))
    calls = []
    for name in names:
        attr = "reference_infusions" if name == "infusions" else "reference_" + name
        def extract(*a, key=name):
            calls.append(key)
            return frames[key].copy()
        monkeypatch.setattr(cli, attr, extract)
    panel = pd.DataFrame({"subpop": [False]})
    meta = {"n_anchors": 1, "n_stays": 1, "baseline_mean": {}, "baseline_sd": {}}
    monkeypatch.setattr(cli, "anchor_panel", lambda *a: (panel, meta))
    effects = pd.DataFrame({"src_type": ["drug"], "src": ["drug"], "dst": ["NA"],
                            "lag_h": [24], "level": [1], "beta": [.1]})
    monkeypatch.setattr(cli, "fit_effects", lambda *a: effects.copy())
    monkeypatch.setattr(cli, "shrink_subpopulation", lambda *a: effects.copy())
    monkeypatch.setattr(cli, "convert_units", lambda frame, *a: frame)
    monkeypatch.setattr(cli, "prior_matrices", lambda *a: {"B_dev": np.array([1.])})
    monkeypatch.setattr(cli, "build_graph", lambda *a: {"edge_index": np.array([[0], [1]])})
    return cli, calls


def pretrain_context(monkeypatch, root):
    import scripts.pretrain_graph_prior as cli
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "graph.npz", node_names=np.array(["drug", "state"]))
    monkeypatch.setattr(cli, "common_parser", lambda *a: parser(SimpleNamespace()))
    monkeypatch.setattr(cli, "load_run_context", lambda *a: (
        AttrDict.wrap({"seed": 7}), SimpleNamespace(reference=root)))
    monkeypatch.setattr(cli, "seed_everything", lambda *a: None)
    monkeypatch.setattr(cli, "get_logger", lambda *a: Mock())
    monkeypatch.setattr(cli, "pretrain_graph_prior", lambda *a, **k: (
        np.ones((2, 3)), {"history": [{"epoch": 0, "loss": 1.}]}, {"weight": torch.ones(2)}))
    return cli

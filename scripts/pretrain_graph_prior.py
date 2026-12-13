#!/usr/bin/env python3
"""Self-supervised pre-training of the edge-conditioned GNN -> knowledge prior vectors (+ random control)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from nainsight.graph.artifacts import save_graph_prior
from nainsight.graph.gnn import pretrain_graph_prior, random_prior_like
from nainsight.utils import get_logger, seed_everything
from nainsight.workspace import common_parser, load_run_context


def main() -> None:
    ap = common_parser(__doc__)
    args = ap.parse_args()
    cfg, ws = load_run_context(args)
    seed_everything(cfg.seed)
    out = ws.reference
    log = get_logger("gnn", out / "pretrain_graph_prior.log")
    with np.load(out / "graph.npz", allow_pickle=False) as archive:
        graph = {key: archive[key] for key in archive.files}
    vectors, hist, state = pretrain_graph_prior(graph, cfg, cfg.seed, device="cpu")
    save_graph_prior(out, vectors, random_prior_like(vectors, cfg.seed), graph["node_names"], state, hist)
    log.info("knowledge prior vectors: %s", vectors.shape)


if __name__ == "__main__":
    main()

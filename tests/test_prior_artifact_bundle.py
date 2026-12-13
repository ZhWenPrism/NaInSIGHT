import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from reference_cli_fixture import pretrain_context


NAMES = ("prior_vectors.npz", "gnn_encoder.pt", "gnn_history.json")


def previous(root):
    for name in NAMES: (root / name).write_bytes(("previous-" + name).encode())
    return {name: (root / name).read_bytes() for name in NAMES}


@pytest.mark.parametrize("fault", ["serialize", "replace"])
def test_failed_prior_updates_restore_the_entire_previous_bundle(tmp_path, monkeypatch, fault):
    cli = pretrain_context(monkeypatch, tmp_path)
    expected = previous(tmp_path)
    if fault == "serialize":
        def fail(state, path):
            Path(path).write_bytes(b"partial checkpoint")
            raise OSError("checkpoint failed")
        monkeypatch.setattr(torch, "save", fail)
    else:
        replace = os.replace
        def fail(source, target):
            if Path(target) == tmp_path / "gnn_encoder.pt":
                raise OSError("publication failed")
            return replace(source, target)
        monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        cli.main()
    assert {name: (tmp_path / name).read_bytes() for name in NAMES} == expected
    assert not list(tmp_path.glob(".prior-*"))


def test_successful_bundle_contains_matching_encoder_vectors_and_history(tmp_path, monkeypatch):
    cli = pretrain_context(monkeypatch, tmp_path)
    cli.main()
    with np.load(tmp_path / NAMES[0], allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["vectors"], np.ones((2, 3)))
        assert archive["node_names"].tolist() == ["drug", "state"]
    state = torch.load(tmp_path / NAMES[1], weights_only=True)
    torch.testing.assert_close(state["weight"], torch.ones(2))
    assert json.loads((tmp_path / NAMES[2]).read_text())["history"][0]["epoch"] == 0
    assert not list(tmp_path.glob(".prior-*"))


def test_failure_without_an_old_bundle_removes_partial_publication(tmp_path, monkeypatch):
    cli = pretrain_context(monkeypatch, tmp_path)
    def fail(state, path):
        raise OSError("checkpoint failed")
    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        cli.main()
    assert not any((tmp_path / name).exists() for name in NAMES)


def test_failed_rollback_keeps_recovery_copies(tmp_path, monkeypatch):
    cli = pretrain_context(monkeypatch, tmp_path)
    expected = previous(tmp_path)
    replace = os.replace
    def fail(source, target):
        if Path(target) == tmp_path / "gnn_encoder.pt" or Path(source).name == "backup-prior_vectors.npz":
            raise OSError("replace failed")
        return replace(source, target)
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(RuntimeError, match="recovery copies"):
        cli.main()
    recovery = list(tmp_path.glob(".prior-*"))
    assert len(recovery) == 1
    assert (recovery[0] / "backup-prior_vectors.npz").read_bytes() == expected["prior_vectors.npz"]
    assert (tmp_path / "gnn_encoder.pt").read_bytes() == expected["gnn_encoder.pt"]

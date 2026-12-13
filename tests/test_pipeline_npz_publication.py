from pathlib import Path
import numpy as np
import pytest
from reference_cli_fixture import reference_context, pretrain_context


@pytest.mark.parametrize("stage", ["reference", "pretrain"])
def test_failed_archive_serialization_preserves_previous_arrays(tmp_path, monkeypatch, stage):
    if stage == "reference":
        cli, _ = reference_context(monkeypatch, tmp_path)
        target = tmp_path / "prior_matrices.npz"
    else:
        cli = pretrain_context(monkeypatch, tmp_path)
        target = tmp_path / "prior_vectors.npz"
    target.write_bytes(b"previous archive")
    def fail(destination, **arrays):
        if hasattr(destination, "write"):
            destination.write(b"partial archive")
        else:
            Path(destination).write_bytes(b"partial archive")
        raise OSError("archive serialization failed")
    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="serialization failed"):
        cli.main()
    assert target.read_bytes() == b"previous archive"
    assert not list(tmp_path.glob(".*.tmp"))


def test_valid_reference_archives_retain_their_arrays(tmp_path, monkeypatch):
    cli, _ = reference_context(monkeypatch, tmp_path)
    cli.main()
    with np.load(tmp_path / "prior_matrices.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["B_dev"], [1.])
    with np.load(tmp_path / "graph.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["edge_index"], [[0], [1]])

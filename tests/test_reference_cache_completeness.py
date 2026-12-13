import pytest
from reference_cli_fixture import reference_context


@pytest.mark.parametrize("missing", ["labs", "drugs", "infusions", "urine"])
def test_partial_reference_caches_are_not_treated_as_complete(tmp_path, monkeypatch, missing):
    cli, calls = reference_context(monkeypatch, tmp_path, reuse=True, missing=missing)
    cli.main()
    assert calls == ["stays", "labs", "drugs", "infusions", "urine"]
    assert (tmp_path / "extracts" / (missing + ".parquet")).is_file()


def test_complete_reference_cache_does_not_repeat_extraction(tmp_path, monkeypatch):
    cli, calls = reference_context(monkeypatch, tmp_path, reuse=True)
    cli.main()
    assert calls == []

import pytest
from nainsight.config import apply_overrides, load_config


@pytest.mark.parametrize("override", [
    "model={width: 32, width: 64}",
    "model={inner: {layers: 1, layers: 2}}",
    "extra=&recursive [*recursive]",
])
def test_overrides_reject_duplicate_keys_and_recursive_aliases(override):
    with pytest.raises(ValueError, match="duplicate|recursive"):
        load_config([], [override])


def test_overrides_keep_merge_precedence_and_shared_acyclic_aliases():
    source = {"model": {"width": 8}}
    result = apply_overrides(source, [
        "model={<<: {width: 16}, width: 32}",
        "extra={a: &values [1, 2], b: *values}",
    ])
    assert source == {"model": {"width": 8}}
    assert result["model"]["width"] == 32
    assert result["extra"] == {"a": [1, 2], "b": [1, 2]}

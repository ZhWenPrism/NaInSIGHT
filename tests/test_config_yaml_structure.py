import pytest
from nainsight.config import load_config, read_yaml


@pytest.mark.parametrize("text", [
    """seed: 1
seed: 2
""",
    """train:
  batch_size: 16
  batch_size: 32
""",
    """true: first
1: second
""",
])
def test_duplicate_explicit_keys_cannot_silently_override_configuration(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate configuration key"):
        read_yaml(path)


@pytest.mark.parametrize("text", ["train: &loop {self: *loop}", "train: &loop [*loop]"])
def test_recursive_aliases_fail_before_attribute_wrapping(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="recursive aliases"):
        load_config([path])


def test_merged_defaults_and_repeated_acyclic_aliases_remain_valid(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("""defaults: &defaults {batch_size: 32, device: cpu}
train: {<<: *defaults, batch_size: 16}
evaluation: *defaults
""", encoding="utf-8")
    cfg = load_config([path])
    assert cfg.train.batch_size == 16 and cfg.train.device == "cpu"
    assert cfg.defaults.batch_size == cfg.evaluation.batch_size == 32

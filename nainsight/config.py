"""YAML configuration with left-to-right merging, dotted command-line overrides and attribute access."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in keys:
                    raise ValueError(f"duplicate configuration key: {key!r}")
                keys.add(key)
            except TypeError as exc:
                raise ValueError("configuration keys must be hashable") from exc
        return super().construct_mapping(node, deep=deep)


def _check_acyclic(value, active=None):
    if not isinstance(value, (dict, list)):
        return
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError("configuration must not contain recursive aliases")
    active.add(id(value))
    for item in value.values() if isinstance(value, dict) else value:
        _check_acyclic(item, active)
    active.remove(id(value))


class AttrDict(dict):
    """Dictionary whose keys are also attributes (recursively)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    @classmethod
    def wrap(cls, obj: Any) -> Any:
        if isinstance(obj, dict):
            return cls({k: cls.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [cls.wrap(v) for v in obj]
        return obj

    def to_dict(self) -> dict:
        def unwrap(o: Any) -> Any:
            if isinstance(o, dict):
                return {k: unwrap(v) for k, v in o.items()}
            if isinstance(o, list):
                return [unwrap(v) for v in o]
            return o
        return unwrap(self)


def deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def read_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.load(fh, Loader=_ConfigLoader)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration must contain a YAML mapping: {path}")
    _check_acyclic(data)
    return data


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply ``a.b.c=value`` overrides; values are parsed as YAML scalars/lists."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = cfg
        keys = dotted.strip().split(".")
        if any(not key.strip() or key != key.strip() for key in keys):
            raise ValueError(f"override has an invalid key path: {item!r}")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ValueError(f"override cannot traverse a non-mapping value: {item!r}")
        value = yaml.load(raw, Loader=_ConfigLoader)
        _check_acyclic(value)
        node[keys[-1]] = value
    return cfg


def load_config(paths: Iterable[str | Path], overrides: Iterable[str] | None = None) -> AttrDict:
    merged: dict = {}
    for path in paths:
        merged = deep_merge(merged, read_yaml(path))
    return AttrDict.wrap(apply_overrides(merged, overrides or []))


def resolve(path: str | Path | None, base: Path = REPO_ROOT) -> Path | None:
    if path is None:
        return None
    p = Path(str(path)).expanduser()
    return p if p.is_absolute() else (base / p).resolve()

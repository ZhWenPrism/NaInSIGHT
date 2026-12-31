"""Tensor-pack archives and array schema validation."""
from __future__ import annotations

from pathlib import Path

import numpy as np


TOKEN_FIELDS = ("concept", "ingredient", "modality", "route", "phase", "dose_level", "value", "value_mask",
                "time", "na_load", "node")
LONG_FIELDS = {"concept", "ingredient", "modality", "route", "phase", "dose_level", "node"}


def load_pack(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if len(z.files) != len(set(z.files)):
            raise ValueError("tensor pack contains duplicate array names")
        pack = {k: z[k] for k in z.files}
    validate_pack(pack)
    return pack


def validate_pack(pack: dict) -> None:
    """Validate the stay boundaries and landmark positions before batching."""
    def array(name):
        if name not in pack:
            raise ValueError(f"pack is missing {name}")
        return np.asarray(pack[name])

    def finite(name, values):
        if (values.dtype.kind not in "biuf" or not np.isfinite(values).all()
                or np.any(np.abs(values) > np.finfo(np.float32).max)):
            raise ValueError(f"{name} must contain finite float32-representable numeric values")

    stays = array("stay_id")
    if stays.ndim != 1:
        raise ValueError("stay_id must be one-dimensional")
    if array("subject_id").shape != stays.shape:
        raise ValueError("subject_id must have one entry per stay")
    static = array("static")
    if static.ndim != 2 or static.shape[0] != stays.size:
        raise ValueError("static must be a matrix with one row per stay")
    finite("static", static)

    def offsets(name, total):
        values = array(name)
        if (values.ndim != 1 or values.size != stays.size + 1
                or values.dtype.kind not in "iu" or values[0] != 0
                or values[-1] != total or (values[1:] < values[:-1]).any()):
            raise ValueError(f"{name} must partition all rows in stay order")
        return values.astype(np.int64)

    token_time = array("tok_time")
    if token_time.ndim != 1:
        raise ValueError("tok_time must be one-dimensional")
    tok = offsets("tok_offsets", token_time.size)
    for field in TOKEN_FIELDS:
        name = f"tok_{field}"
        values = array(name)
        if values.shape != token_time.shape:
            raise ValueError(f"{name} must align with tok_time")
        if field in LONG_FIELDS and (values.dtype.kind not in "iuf"
                or not np.isfinite(values).all() or (values < 0).any()
                or (values >= 2 ** 63).any() or (values != np.floor(values)).any()):
            raise ValueError(f"{name} must contain non-negative integer codes below 2**63")
        if field not in LONG_FIELDS:
            finite(name, values)
    positions = array("lmk_pos")
    if positions.ndim != 1 or positions.dtype.kind not in "iu":
        raise ValueError("lmk_pos must be a one-dimensional integer vector")
    lmk = offsets("lmk_offsets", positions.size)
    landmark_stays = array("lmk_stay")
    expected_stays = np.repeat(np.arange(stays.size), np.diff(lmk))
    if (landmark_stays.shape != positions.shape or landmark_stays.dtype.kind not in "iu"
            or not np.array_equal(landmark_stays, expected_stays)):
        raise ValueError("lmk_stay must match the stays defined by lmk_offsets")
    for start, end in zip(tok[:-1], tok[1:]):
        times = token_time[start:end]
        if (times[1:] < times[:-1]).any():
            raise ValueError("tok_time must be non-decreasing within each stay")
    lengths = np.repeat(np.diff(tok), np.diff(lmk))
    if ((positions < 0) | (positions >= lengths)).any():
        raise ValueError("lmk_pos must index a token within its stay")
    for name in ("lmk_time", "lmk_mode", "lmk_na_last", "lmk_na_mask", "node_feat",
                 *(key for key in pack if key.startswith("y_"))):
        values = array(name)
        if values.ndim < 1 or values.shape[0] != positions.size:
            raise ValueError(f"{name} must align with lmk_pos")
        if name.startswith("y_"):
            if values.ndim != 1 or values.dtype.kind not in "biuf" or np.isinf(values).any():
                raise ValueError(f"{name} must be a real target vector with finite values or NaN")
            allowed = (0, 1) if name.startswith("y_risk_") else (0, 1, 2) if name.startswith("y_sev_") else None
            if allowed is not None and not np.isin(values[np.isfinite(values)], allowed).all():
                raise ValueError(f"{name} contains invalid class IDs")
        else:
            finite(name, values)
        if name == "lmk_mode" and (values.ndim != 1 or not np.isin(values, (0, 1)).all()):
            raise ValueError("lmk_mode must be a vector of baseline (0) or rolling (1) codes")
    if (token_time[tok[landmark_stays] + positions.astype(np.int64, copy=False)] > array("lmk_time")).any():
        raise ValueError("lmk_pos must not select tokens after lmk_time")


def target_keys(pack: dict) -> list[str]:
    return sorted(k[2:] for k in pack if k.startswith("y_"))

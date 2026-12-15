"""Validated dimensions for graph-effect estimation and prior tensors."""
from math import isfinite
from numbers import Integral, Real


def dose_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 1 <= value <= 127:
        raise ValueError("graph dose_levels must be an integer between 1 and 127")
    return int(value)


def hour_grid(values, name):
    try:
        values = tuple(values)
    except TypeError as error:
        raise ValueError(f"graph {name} must be an increasing grid of positive whole hours") from error
    if (not values or any(isinstance(value, bool) or not isinstance(value, Real)
                          or not isfinite(value) or value <= 0 or value != int(value) for value in values)):
        raise ValueError(f"graph {name} must be an increasing grid of positive whole hours")
    result = [int(value) for value in values]
    if any(left >= right for left, right in zip(result, result[1:])):
        raise ValueError(f"graph {name} must be strictly increasing")
    return result


def effect_grid(graph):
    return dose_count(graph["dose_levels"]), hour_grid(graph["lags_h"], "lags_h")

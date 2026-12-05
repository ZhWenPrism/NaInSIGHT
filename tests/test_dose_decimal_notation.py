
import pandas as pd
import pytest

from nainsight.data.dosing import (
    _container_volume_ml, iu_per_ml, mass_concentration_mg_per_ml,
    normalise_doses, unit_strength_mg,
)


@pytest.mark.parametrize("text,expected", [(".5g*30", 500.), (".05mg", .05), ("0.5g*30", 500.), ("5.mg", 5.)])
def test_unit_strength_keeps_leading_decimal_magnitude(text, expected):
    assert unit_strength_mg(text) == pytest.approx(expected)


@pytest.mark.parametrize("text,expected", [
    (".5ml:1mg", 2.), ("1mg:.5ml", 2.), (".5mg 2ml", .25), (".9%", 9.),
])
def test_concentration_decimal_notation(text, expected):
    assert mass_concentration_mg_per_ml(text) == pytest.approx(expected)


def test_volume_and_iu_parsers_share_the_same_decimal_grammar():
    assert _container_volume_ml(".5ml") == .5
    assert iu_per_ml(".5ml:2iu") == 4
    assert iu_per_ml("2iu:.5ml") == 4
    assert unit_strength_mg("1.2.3g") is None


def test_leading_decimal_strength_reaches_dose_normalisation():
    frame = pd.DataFrame({"ingredient": ["levetiracetam"], "value": [1], "unit": ["tablet"], "text": [".5g*30"]})
    assert normalise_doses(frame).loc[0, "dose_std"] == 500.

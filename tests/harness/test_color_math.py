"""Canonical colour maths (harness.utils.color_math)."""

import numpy as np
import pytest

from harness.utils.color_math import (
    compute_ciede2000,
    hex_to_rgb,
    linear_to_srgb,
    rgb_to_hex,
    rgb_to_lab,
    srgb_to_linear,
)


@pytest.mark.parametrize("v", [0.0, 0.001, 0.04045, 0.2, 0.5, 0.735, 1.0])
def test_srgb_linear_round_trip(v):
    lin = srgb_to_linear((v, v, v))
    back = linear_to_srgb(lin)
    assert back == pytest.approx((v, v, v), abs=1e-6)


def test_mid_grey_linear_value():
    # sRGB 0.5 is ~0.214 linear; writing 0.5 into a linear socket is the reviewed bug.
    assert srgb_to_linear((0.5, 0.5, 0.5))[0] == pytest.approx(0.2140, abs=1e-4)


def test_lab_reference_points():
    assert rgb_to_lab((1.0, 1.0, 1.0)) == pytest.approx([100.0, 0.0, 0.0], abs=0.01)
    assert rgb_to_lab((0.0, 0.0, 0.0)) == pytest.approx([0.0, 0.0, 0.0], abs=0.01)
    assert rgb_to_lab((1.0, 0.0, 0.0)) == pytest.approx([53.24, 80.09, 67.20], abs=0.05)


# Sharma, Wu & Dalal (2005) CIEDE2000 test data (pairs 1, 3, 17).
@pytest.mark.parametrize("lab1,lab2,expected", [
    ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
    ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
    ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
])
def test_ciede2000_reference_pairs(lab1, lab2, expected):
    assert compute_ciede2000(np.array(lab1), np.array(lab2)) == pytest.approx(expected, abs=1e-4)


def test_hex_round_trip():
    assert rgb_to_hex(hex_to_rgb("#3a7fc2")) == "#3a7fc2"

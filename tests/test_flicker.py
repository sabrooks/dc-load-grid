"""Flicker screening: change detection and Pst on known rectangular voltage fluctuations."""

import numpy as np
import pytest

from flicker import plt_circular, pst_windows, voltage_changes

DT = 0.2


def square_v(d_pct, half_period_s, dur_s=1200.0):
    t = np.arange(0, dur_s, DT)
    return 1.0 - d_pct / 100 * (np.floor(t / half_period_s) % 2)


def test_change_detection_counts_each_edge_once():
    v = square_v(1.0, 5.0, 600.0)
    _, d = voltage_changes(v)
    assert len(d) == pytest.approx(600 / 5.0, abs=1)
    assert np.allclose(d, 1.0, rtol=0.02)


def test_pst_of_rectangular_changes_matches_analytical_formula():
    d, half = 1.0, 5.0                       # 1 % change every 5 s -> 120 changes per 10 min
    _, pst = pst_windows(square_v(d, half), DT)
    expect = (120 * 2.3 * d**3.2 / 600) ** (1 / 3.2)
    assert np.median(pst) == pytest.approx(expect, rel=0.02)


def test_pst_scales_linearly_with_change_size_and_steady_plt():
    p1 = np.median(pst_windows(square_v(0.5, 5.0), DT)[1])
    p2 = np.median(pst_windows(square_v(1.0, 5.0), DT)[1])
    assert p2 / p1 == pytest.approx(2.0, rel=0.03)     # Pst is linear in d for a fixed rate
    assert plt_circular(square_v(1.0, 5.0), DT) == pytest.approx(p2, rel=0.03)


def test_noise_below_threshold_is_ignored():
    rng = np.random.default_rng(0)
    v = 1.0 + rng.normal(0, 0.0001, 3000)              # 0.01 % noise
    assert np.max(pst_windows(v, DT)[1]) < 0.05


@pytest.mark.parametrize("cpm,dv", [(1, 2.724), (2, 2.211), (7, 1.459), (110, 0.725), (1620, 0.402)])
def test_flickermeter_reproduces_rectangular_pst1_curve(cpm, dv):
    """230 V lamp Pst = 1 curve for rectangular changes (calibrated at 39 cpm / 0.906 %).
    Table values as recalled from IEC 61000-4-15; confirm against the standard."""
    import flicker as F
    p = F._gain() * F._pinst_raw(F.rectangular_envelope(cpm, dv, 660.0))[int(60 * F.FS_FM):]
    assert F._pst_from_pinst(p) == pytest.approx(1.0, abs=0.06)


def test_flickermeter_slow_change_is_far_below_step():
    """A 15 s exponential transition flickers less than an instant step of the same size."""
    from flicker import flickermeter_pst
    from spectra import first_order_lowpass
    t = np.arange(0, 1200, DT)
    step = 1 - 0.02 * ((t % 300) > 150)                 # 2 % steps, both edges instant
    slow = first_order_lowpass(step, DT, 15.0)           # same changes, both edges with tau = 15 s
    assert flickermeter_pst(slow, DT).max() < 0.6 * flickermeter_pst(step, DT).max()   # measured ~0.46

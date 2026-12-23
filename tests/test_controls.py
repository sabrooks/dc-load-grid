"""Control models: ramp limits, SOC bounds, energy balance with efficiency, UPS buffer accounting."""

import numpy as np
import pytest

from controls import bess_ramp_limiter, ups_smoothing

DT = 0.2


def square(n=3000, lo=80.0, hi=100.0, period_s=10.3, start_s=60.0):
    t = np.arange(n) * DT
    x = np.where((t > start_s) & (np.sin(2 * np.pi * t / period_s) > 0), hi, lo)
    x[t < start_s] = 25.0           # job loading, then a 55-75 MW step at start_s
    return x


def ramp_1s(x):
    return np.abs(x[5:] - x[:-5])


def test_ideal_limiter_meets_target_exactly():
    load = square()
    b = bess_ramp_limiter(load, DT, 5.0)
    assert ramp_1s(load - b.p_mw).max() <= 0.95 * 5.0 + 1e-9
    assert not b.power_limited.any() and not b.energy_limited.any()


def test_constant_load_needs_no_battery():
    b = bess_ramp_limiter(np.full(500, 90.0), DT, 5.0, p_rated_mw=20, e_nameplate_mwh=1)
    assert np.allclose(b.p_mw, 0.0) and np.allclose(b.e_mwh, 0.5)


def test_soc_bounds_and_power_rating_respected():
    b = bess_ramp_limiter(square(), DT, 5.0, p_rated_mw=10, e_nameplate_mwh=0.1)
    assert np.abs(b.p_mw).max() <= 10 + 1e-9
    assert b.e_mwh.min() >= 0.1 * 0.1 - 1e-12 and b.e_mwh.max() <= 0.9 * 0.1 + 1e-12
    assert b.power_limited.any() or b.energy_limited.any()


def test_energy_balance_with_round_trip_efficiency():
    b = bess_ramp_limiter(square(), DT, 5.0, p_rated_mw=40, e_nameplate_mwh=5, rte=0.9)
    eta = np.sqrt(0.9)
    p = b.p_mw
    de = -(np.where(p > 0, p / eta, p * eta)).sum() * DT / 3600
    assert b.e_mwh[-1] - 0.5 * 5 == pytest.approx(de, abs=1e-12)
    # losses are positive: delivered energy < energy drawn from storage
    assert (p[p > 0].sum() / eta - p[p > 0].sum()) > 0


def test_recharge_returns_soc_toward_start_without_breaking_ramp():
    load = np.concatenate([np.full(300, 70.0), np.full(2700, 100.0)])   # one 30 MW step, within rating
    b = bess_ramp_limiter(load, DT, 5.0, p_rated_mw=40, e_nameplate_mwh=5)
    soc = b.e_mwh / 5
    assert soc.min() < 0.5 and abs(soc[-1] - 0.5) < abs(soc.min() - 0.5)
    assert ramp_1s(load - b.p_mw).max() <= 0.95 * 5.0 + 1e-9


def test_ups_buffer_accounting():
    it = square()
    ups_in, buf = ups_smoothing(it, DT, 2.0)
    assert np.allclose(ups_in + buf.p_mw, it)
    assert buf.e_mwh[-1] == pytest.approx(-(it - ups_in).sum() * DT / 3600)
    assert ramp_1s(ups_in).max() < ramp_1s(it).max()


def test_ideal_energy_is_single_excursion_and_fits_real_controller():
    from run_mitigation import ideal_nameplate_mwh

    load = np.concatenate([np.full(300, 70.0), np.full(1500, 100.0), np.full(1200, 70.0)])
    ideal = bess_ramp_limiter(load, DT, 5.0)
    e_name = ideal_nameplate_mwh(ideal, DT, 0.9, 0.5, 0.1, 0.9)
    # one 30 MW step at 4.75 MW/s needs ~30^2/(2*4.75) MJ from storage, divided by 0.4 of nameplate
    expect = 30**2 / (2 * 4.75) / 3600 / np.sqrt(0.9) / 0.4
    assert e_name == pytest.approx(expect, rel=0.05)
    real = bess_ramp_limiter(load, DT, 5.0, p_rated_mw=40, e_nameplate_mwh=1.05 * e_name)
    assert not real.energy_limited.any()


def test_smoother_step_ramp_and_cycle_attenuation():
    from controls import bess_smoother
    tau = 15.0
    step = np.concatenate([np.full(300, 40.0), np.full(1500, 100.0)])
    b = bess_smoother(step, DT, tau)
    imp = step - b.p_mw
    assert ramp_1s(imp).max() == pytest.approx(60 / tau, rel=0.1)      # peak ramp ~ dP / tau
    assert b.p_max_mw == pytest.approx(60, rel=0.02)                   # BESS covers the step
    t = np.arange(0, 600, DT)
    cyc = 90 + 11 * np.sign(np.sin(2 * np.pi * t / 10.3))
    imp = cyc - bess_smoother(cyc, DT, tau).p_mw
    steady = slice(len(t) // 2, None)
    gain = np.ptp(imp[steady]) / np.ptp(cyc[steady])
    assert gain == pytest.approx(np.tanh(10.3 / (4 * tau)), rel=0.1)   # square wave p-p gain: tanh(T / 4 tau)


def test_smoother_respects_ratings_and_restores_soc():
    from controls import bess_smoother
    load = np.concatenate([np.full(300, 40.0), np.full(3000, 100.0), np.full(3000, 40.0)])
    b = bess_smoother(load, DT, 15.0, p_rated_mw=40, e_nameplate_mwh=2)
    assert np.abs(b.p_mw).max() <= 40 + 1e-9
    soc = b.e_mwh / 2
    assert soc.min() >= 0.1 - 1e-9 and abs(soc[-1] - 0.5) < 0.02

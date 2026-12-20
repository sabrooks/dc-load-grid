"""Validation checks on model/campus.dss from the brief's 'Validation and limits' section."""

import pytest

from campus import Campus, thevenin_ohms


@pytest.fixture
def campus():
    return Campus(fault_mva=1000)


def test_no_load_is_open_circuit_voltage(campus):
    campus.set_power(ups_mw=0, aux_mw=0)
    s = campus.solve()
    assert s.converged
    assert s.v_poi_pu == pytest.approx(1.0, abs=1e-6)  # engine adds a ~1 ppm anti-float shunt
    assert s.p_import_mw == pytest.approx(0.0, abs=1e-6)


def test_design_point_power_balance(campus):
    """Import + BESS discharge = UPS input + auxiliaries + transformer losses."""
    campus.set_power(ups_mw=100, aux_mw=20, bess_mw=5)
    s = campus.solve()
    assert s.converged and s.in_const_pq_band
    assert s.p_import_mw + 5 == pytest.approx(100 + 20 + s.p_loss_mw, abs=1e-3)
    # Copper loss = 0.5 % x 150 MVA x I_pu^2, with I_pu = (S/150) / V_poi: about 0.5 MW here.
    assert s.p_loss_mw == pytest.approx(0.75 * (s.s_tx_mva / 150 / s.v_poi_pu) ** 2, rel=0.01)


def test_constant_load_stays_constant(campus):
    campus.set_power(ups_mw=80, aux_mw=20)
    first = campus.solve()
    for _ in range(20):
        s = campus.solve()
        assert s.v_poi_pu == pytest.approx(first.v_poi_pu, abs=1e-10)
        assert s.p_import_mw == pytest.approx(first.p_import_mw, abs=1e-6)  # 1 W


def test_bess_discharge_reduces_import(campus):
    campus.set_power(ups_mw=80, aux_mw=20, bess_mw=0)
    a = campus.solve()
    campus.set_power(ups_mw=80, aux_mw=20, bess_mw=10)
    b = campus.solve()
    assert b.p_import_mw - a.p_import_mw == pytest.approx(-10 + (b.p_loss_mw - a.p_loss_mw), abs=1e-6)


def _step(fault_mva, p0_mw, dp_mw):
    """Measured and linear-estimate POI voltage change for a UPS step from p0 to p0 + dp."""
    c = Campus(fault_mva=fault_mva)
    r, x = thevenin_ohms(fault_mva)
    c.set_power(ups_mw=p0_mw, aux_mw=0)
    a = c.solve()
    c.set_power(ups_mw=p0_mw + dp_mw, aux_mw=0)
    b = c.solve()
    dp, dq = b.p_import_mw - a.p_import_mw, b.q_import_mvar - a.q_import_mvar
    return b.v_poi_pu - a.v_poi_pu, -(r * dp + x * dq) / 115.0**2


@pytest.mark.parametrize("fault_mva", [300, 500, 1000, 2000, 5000])
def test_light_load_step_matches_linear_estimate(fault_mva):
    """dV ~ -(R dP + X dQ) / V_LL^2 from no load, using POI-measured dP and dQ."""
    measured, est = _step(fault_mva, p0_mw=0, dp_mw=0.5)
    assert measured == pytest.approx(est, rel=0.01)


def test_loaded_step_deviation_is_quadrature_term():
    """At load, the linear estimate understates the drop by about X^2 P0 dP / V^4 (quadrature term)."""
    fault_mva, p0, dp = 300, 100, 1
    measured, est = _step(fault_mva, p0_mw=p0, dp_mw=dp)
    _, x = thevenin_ohms(fault_mva)
    quad = x**2 * p0 * dp / 115.0**4
    assert abs(measured) > abs(est)
    assert (est - measured) == pytest.approx(quad, rel=0.25)


@pytest.mark.parametrize("fault_mva", [300, 1000, 5000])
def test_capacitor_sizing_puts_poi_at_target(fault_mva):
    c = Campus(fault_mva)
    q = c.size_capacitor(it_mw=85, aux_mw=20)
    assert q > 0
    c.set_power(85, 20)
    assert c.solve().v_poi_pu == pytest.approx(1.0, abs=1e-4)

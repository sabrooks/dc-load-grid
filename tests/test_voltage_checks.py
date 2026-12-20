"""The independent voltage formulas used in milestone 1 agree with OpenDSS and with the brief."""

import numpy as np
import pytest

from campus import Campus, thevenin_ohms
from run_study import operating_point_dv, thevenin_v_pu


@pytest.mark.parametrize("fault_mva", [300, 1000, 5000])
def test_exact_thevenin_matches_opendss(fault_mva):
    c = Campus(fault_mva)
    c.set_power(ups_mw=60, aux_mw=20)
    s = c.solve()
    assert thevenin_v_pu(s.p_import_mw, s.q_import_mvar, fault_mva) == pytest.approx(s.v_poi_pu, abs=1e-9)


def test_operating_point_dv_reduces_to_brief_formula_at_no_load():
    r, x = thevenin_ohms(1000)
    dv = operating_point_dv(0.0, 0.0, 1.0, 1.0, 0.2, 1000)
    assert dv == pytest.approx(-(r * 1.0 + x * 0.2) / 115.0**2, rel=1e-12)


def test_operating_point_dv_matches_opendss_at_design_load():
    c = Campus(1000)
    c.set_power(100, 20)
    a = c.solve()
    c.set_power(100.5, 20)
    b = c.solve()
    est = operating_point_dv((a.p_import_mw + b.p_import_mw) / 2, (a.q_import_mvar + b.q_import_mvar) / 2,
                             (a.v_poi_pu + b.v_poi_pu) / 2, b.p_import_mw - a.p_import_mw,
                             b.q_import_mvar - a.q_import_mvar, 1000)
    assert np.isclose(est, b.v_poi_pu - a.v_poi_pu, rtol=1e-3)

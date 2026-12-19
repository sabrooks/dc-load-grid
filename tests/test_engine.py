"""Smoke test: the DSS engine loads and a Thevenin source solves to 1.0 pu at no load."""

from dss import DSS


def test_source_no_load_is_one_pu():
    DSS.ClearAll()
    DSS.Text.Command = "new circuit.t basekv=115 pu=1.0 phases=3 bus1=poi MVAsc3=1000 x1r1=10"
    DSS.Text.Command = "set voltagebases=[115]"
    DSS.Text.Command = "calcvoltagebases"
    DSS.ActiveCircuit.Solution.Solve()
    assert DSS.ActiveCircuit.Solution.Converged
    assert all(abs(v - 1.0) < 1e-9 for v in DSS.ActiveCircuit.AllBusVmagPu)

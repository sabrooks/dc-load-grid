"""Thin wrapper around model/campus.dss for successive snapshot solves."""

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from dss import DSS
from scipy.optimize import brentq

MODEL = Path(__file__).resolve().parents[1] / "model" / "campus.dss"
V_POI_KV = 115.0
X_R = 10.0


@dataclass(frozen=True)
class Snapshot:
    converged: bool
    p_import_mw: float   # transformer HV terminal, positive into campus
    q_import_mvar: float
    s_tx_mva: float
    v_poi_pu: float
    v_campus_pu: float
    p_loss_mw: float     # transformer losses
    in_const_pq_band: bool  # campus voltage inside the loads' Vminpu..Vmaxpu


def thevenin_ohms(fault_mva: float, kv: float = V_POI_KV, x_r: float = X_R) -> tuple[float, float]:
    """Source R and X in ohms from three-phase fault level and X/R."""
    z = kv**2 / fault_mva
    r = z / sqrt(1 + x_r**2)
    return r, r * x_r


class Campus:
    def __init__(self, fault_mva: float = 1000.0, vmin_pu: float = 0.90, vmax_pu: float = 1.10):
        self.vmin_pu, self.vmax_pu = vmin_pu, vmax_pu
        DSS.AllowChangeDir = False
        DSS.Text.Command = f'Redirect "{MODEL}"'
        self._c = DSS.ActiveCircuit
        self.cap_mvar = 0.0
        self.set_fault_level(fault_mva)
        self._set_band(vmin_pu, vmax_pu)

    def _set_band(self, vmin: float, vmax: float) -> None:
        for name in ("ups", "aux", "bess"):
            kind = "Generator" if name == "bess" else "Load"
            DSS.Text.Command = f"Edit {kind}.{name} Vminpu={vmin} Vmaxpu={vmax}"

    def set_capacitor(self, mvar: float) -> None:
        # OpenDSS rejects kvar=0, so a negligible value stands in for "off".
        DSS.Text.Command = f"Edit Capacitor.cbank kvar={max(mvar * 1e3, 1e-3)}"
        self.cap_mvar = mvar

    def size_capacitor(self, it_mw: float, aux_mw: float, v_poi_target: float = 1.0) -> float:
        """Fixed capacitor (MVAr at rated voltage) that puts the POI at v_poi_target for this load.
        Sizing treats the loads as constant P,Q throughout, so the band is widened while searching."""
        def err(q):
            self.set_capacitor(q)
            self.set_power(it_mw, aux_mw)
            return self.solve().v_poi_pu - v_poi_target

        self._set_band(0.5, 1.5)
        try:
            q = 0.0 if err(0.0) >= 0 else brentq(err, 0.0, 200.0, xtol=1e-4)
        finally:
            self._set_band(self.vmin_pu, self.vmax_pu)
        self.set_capacitor(q)
        return q

    def set_fault_level(self, mva: float) -> None:
        DSS.Text.Command = f"Edit Vsource.source MVAsc3={mva} MVAsc1={mva}"
        self.fault_mva = mva

    def set_power(self, ups_mw: float, aux_mw: float | None = None, bess_mw: float = 0.0) -> None:
        loads = self._c.Loads
        loads.Name = "ups"
        loads.kW = ups_mw * 1e3
        if aux_mw is not None:
            loads.Name = "aux"
            loads.kW = aux_mw * 1e3
        gens = self._c.Generators
        gens.Name = "bess"
        gens.kW = bess_mw * 1e3

    def _bus_pu(self, bus: str) -> float:
        self._c.SetActiveBus(bus)
        v = self._c.ActiveBus.puVmagAngle[0::2]
        return sum(v) / len(v)

    def solve(self) -> Snapshot:
        self._c.Solution.Solve()
        self._c.SetActiveElement("Transformer.T1")
        pw = self._c.ActiveCktElement.Powers  # kW, kvar per conductor, both terminals
        p_hv, q_hv = sum(pw[0:6:2]), sum(pw[1:6:2])
        p_lv = sum(pw[8:14:2])  # terminal 2 (4 conductors per terminal on wye)
        v_campus = self._bus_pu("campus")
        return Snapshot(
            converged=self._c.Solution.Converged,
            p_import_mw=p_hv / 1e3,
            q_import_mvar=q_hv / 1e3,
            s_tx_mva=sqrt(p_hv**2 + q_hv**2) / 1e3,
            v_poi_pu=self._bus_pu("poi"),
            v_campus_pu=v_campus,
            p_loss_mw=(p_hv + p_lv) / 1e3,
            in_const_pq_band=self.vmin_pu <= v_campus <= self.vmax_pu,
        )

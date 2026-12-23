"""Mitigation controls on campus demand traces (MW, fixed time step).

Sign conventions match the network model: buffer power > 0 is discharge (it supplies load and
reduces utility import). Energies are in MWh.
"""

from dataclasses import dataclass

import numpy as np

from spectra import first_order_lowpass


@dataclass
class Buffer:
    """Power delivered by a buffer and its stored-energy trajectory."""
    p_mw: np.ndarray            # > 0 discharge
    e_mwh: np.ndarray           # stored energy (MWh); for ideal buffers relative to the start
    power_limited: np.ndarray   # step clipped by converter rating
    energy_limited: np.ndarray  # step clipped by SOC bounds

    @property
    def p_max_mw(self) -> float:
        return float(np.abs(self.p_mw).max())

    @property
    def e_range_mwh(self) -> float:
        return float(self.e_mwh.max() - self.e_mwh.min())


def ups_smoothing(it_mw: np.ndarray, dt_s: float, tau_s: float) -> tuple[np.ndarray, Buffer]:
    """UPS input follows a first-order low-pass of IT output; UPS batteries supply the difference.
    Hypothetical capability: lossless, no rating limits (vendor limits unknown)."""
    ups_in = first_order_lowpass(it_mw, dt_s, tau_s)
    b = it_mw - ups_in
    e = -np.cumsum(b) * dt_s / 3600
    z = np.zeros(len(b), bool)
    return ups_in, Buffer(b, e, z, z)


def bess_ramp_limiter(load_mw: np.ndarray, dt_s: float, ramp_mw_s: float, p_rated_mw: float = np.inf,
                      e_nameplate_mwh: float = np.inf, rte: float = 0.90, soc0: float = 0.5,
                      soc_min: float = 0.10, soc_max: float = 0.90, margin: float = 0.95,
                      recharge_gain: float = 0.5, recharge_cap: float = 0.2) -> Buffer:
    """Feed-forward ramp limiter at the campus bus.

    Import set-point g follows a desired value d at no more than margin x ramp_mw_s. The desired
    import is campus load minus a recharge term that steers SOC back to soc0:
        P_rec = clip(recharge_gain x P_rated x (SOC - soc0), +/- recharge_cap x P_rated)
    BESS power is load - g, clipped by converter rating and SOC limits. When clipped, import must
    follow the load (g = load - P_actual), which is where target violations come from.
    Charging and discharging each carry sqrt(rte). Infinite ratings give the ideal requirement.
    """
    n = len(load_mw)
    ideal = not np.isfinite(e_nameplate_mwh)
    eta = np.sqrt(rte)
    e_min = soc_min * e_nameplate_mwh if not ideal else -np.inf
    e_max = soc_max * e_nameplate_mwh if not ideal else np.inf
    e = soc0 * e_nameplate_mwh if not ideal else 0.0
    p_rec_scale = p_rated_mw if np.isfinite(p_rated_mw) else 0.0
    step = margin * ramp_mw_s * dt_s
    g = load_mw[0]
    p_out = np.empty(n)
    e_out = np.empty(n)
    plim = np.zeros(n, bool)
    elim = np.zeros(n, bool)
    for k in range(n):
        soc = e / e_nameplate_mwh if not ideal else soc0
        p_rec = np.clip(recharge_gain * p_rec_scale * (soc - soc0), -recharge_cap * p_rec_scale,
                        recharge_cap * p_rec_scale)
        d = load_mw[k] - p_rec
        g_try = g + np.clip(d - g, -step, step) if k else d
        p = load_mw[k] - g_try
        if abs(p) > p_rated_mw:
            p = np.sign(p) * p_rated_mw
            plim[k] = True
        p_dis_max = (e - e_min) * eta * 3600 / dt_s       # MW available before hitting soc_min
        p_ch_max = (e_max - e) / eta * 3600 / dt_s        # MW absorbable before hitting soc_max
        if p > p_dis_max:
            p, elim[k] = p_dis_max, True
        elif -p > p_ch_max:
            p, elim[k] = -p_ch_max, True
        e -= (p / eta if p > 0 else p * eta) * dt_s / 3600
        g = load_mw[k] - p
        p_out[k], e_out[k] = p, e
    return Buffer(p_out, e_out, plim, elim)


def bess_smoother(load_mw: np.ndarray, dt_s: float, tau_s: float, p_rated_mw: float = np.inf,
                  e_nameplate_mwh: float = np.inf, rte: float = 0.90, soc0: float = 0.5,
                  soc_min: float = 0.10, soc_max: float = 0.90, recharge_gain: float = 0.5,
                  recharge_cap: float = 0.05) -> Buffer:
    """Import set-point g follows a first-order low-pass of campus load (time constant tau_s); the
    BESS supplies load - g. One setting serves both targets: a step dP gives a peak import ramp of
    dP/tau, and a square-wave cycle of period T keeps tanh(T / 4 tau) of its peak-to-peak swing.
    A small SOC-restoring term (capped at recharge_cap x rating) replaces round-trip losses.
    Infinite ratings give the ideal requirement."""
    n = len(load_mw)
    ideal = not np.isfinite(e_nameplate_mwh)
    eta = np.sqrt(rte)
    e_min = soc_min * e_nameplate_mwh if not ideal else -np.inf
    e_max = soc_max * e_nameplate_mwh if not ideal else np.inf
    e = soc0 * e_nameplate_mwh if not ideal else 0.0
    rec = p_rated_mw if np.isfinite(p_rated_mw) else 0.0
    a = dt_s / (tau_s + dt_s)
    g = load_mw[0]
    p_out, e_out = np.empty(n), np.empty(n)
    plim, elim = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(n):
        soc = e / e_nameplate_mwh if not ideal else soc0
        p_rec = np.clip(recharge_gain * rec * (soc - soc0), -recharge_cap * rec, recharge_cap * rec)
        g_try = g + a * (load_mw[k] - p_rec - g) if k else load_mw[0]
        p = load_mw[k] - g_try
        if abs(p) > p_rated_mw:
            p, plim[k] = np.sign(p) * p_rated_mw, True
        p_dis_max = (e - e_min) * eta * 3600 / dt_s
        p_ch_max = (e_max - e) / eta * 3600 / dt_s
        if p > p_dis_max:
            p, elim[k] = p_dis_max, True
        elif -p > p_ch_max:
            p, elim[k] = -p_ch_max, True
        e -= (p / eta if p > 0 else p * eta) * dt_s / 3600
        g = load_mw[k] - p
        p_out[k], e_out[k] = p, e
    return Buffer(p_out, e_out, plim, elim)

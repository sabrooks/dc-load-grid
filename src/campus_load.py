"""Build hall and campus IT demand traces (MW) from measured per-node job traces.

A hall's IT rating maps to the per-node reference: hall MW = hall_mw x kW/node / p_ref.
Nodes within a job are synchronized (r >= 0.99, docs/load_data.md), so one job trace
scales linearly to a hall.
"""

import tomllib
from dataclasses import dataclass

import numpy as np

import traces as T


def config() -> dict:
    with open(T.REPO / "cases.toml", "rb") as f:
        return tomllib.load(f)


@dataclass
class CampusLoad:
    name: str
    dt_s: float
    t_s: np.ndarray
    hall_mw: np.ndarray      # [hall, t]
    offsets_s: np.ndarray    # start offset applied to each hall

    @property
    def it_mw(self) -> np.ndarray:
        return self.hall_mw.sum(axis=0)

    def mean_pairwise_corr(self) -> float:
        c = np.corrcoef(self.hall_mw)
        iu = np.triu_indices(len(c), 1)
        return float(np.nanmean(c[iu]))


def hall_trace(tr: T.Trace, hall_mw: float, p_ref_kw: float) -> np.ndarray:
    return hall_mw * tr.kw_per_node / p_ref_kw


def shifted_halls(tr: T.Trace, offsets_s: np.ndarray, hall_mw: float, p_ref_kw: float, name: str) -> CampusLoad:
    """Each hall runs the same job, circularly shifted by its offset. Circular shifts keep the
    hall energy identical across offsets, so aligned and staggered cases carry equal energy."""
    base = hall_trace(tr, hall_mw, p_ref_kw)
    shifts = np.round(offsets_s / tr.dt_s).astype(int)
    halls = np.vstack([np.roll(base, -k) for k in shifts])
    return CampusLoad(name, tr.dt_s, tr.t_s.copy(), halls, offsets_s)


def milestone1_cases() -> tuple[CampusLoad, CampusLoad]:
    cfg = config()
    m, s = cfg["milestone1"], cfg["scaling"]
    tr = next(t for t in T.load_training() if t.workload == m["workload"] and t.job == m["job"])
    n = s["halls"]
    aligned = shifted_halls(tr, np.zeros(n), s["hall_mw"], s["p_ref_kw_per_node"], "aligned")
    rng = np.random.default_rng(m["seed"])
    offsets = rng.uniform(0, tr.t_s[-1], n)
    staggered = shifted_halls(tr, offsets, s["hall_mw"], s["p_ref_kw_per_node"], "staggered")
    return aligned, staggered

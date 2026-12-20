"""Build hall and campus IT demand traces (MW) from measured per-node job traces.

A hall's IT rating maps to the per-node reference: hall MW = hall_mw x kW/node / p_ref.
Nodes within a job are synchronized (r >= 0.99, docs/load_data.md), so one job trace
scales linearly to a hall.
"""

import tomllib
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.signal import butter, sosfiltfilt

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


# ---------------------------------------------------------------- Monte Carlo (milestone 2)

@dataclass
class Pool:
    """Normalized traces (kW/node / p_ref) on a common dt grid, sampled by random windows."""
    name: str
    dt_s: float
    segments: list[np.ndarray]   # contiguous, gap-free pieces
    labels: list[str]

    def lengths_s(self) -> np.ndarray:
        return np.array([len(s) * self.dt_s for s in self.segments])


def lowpass_decimate(x: np.ndarray, dt_in: float, dt_out: float, cutoff_hz: float) -> np.ndarray:
    """Zero-phase 4th-order Butterworth low-pass, then keep every k-th sample."""
    k = round(dt_out / dt_in)
    sos = butter(4, cutoff_hz, fs=1 / dt_in, output="sos")
    return sosfiltfilt(sos, x)[::k]


@cache
def pool(workload: str) -> Pool:
    cfg = config()
    m2, p_ref = cfg["milestone2"], cfg["scaling"]["p_ref_kw_per_node"]
    if workload == "training":
        trs = T.load_training()
        return Pool(workload, m2["dt_s"], [t.kw_per_node / p_ref for t in trs],
                    [f"{t.workload}:{t.job}" for t in trs])
    if workload == "inference":
        # Each online request-rate run (~180 s) is its own segment, filtered and decimated separately,
        # so no window spans the unrecorded gap between runs.
        trs = T.load_inference_online_rate()
        return Pool(workload, m2["dt_s"],
                    [lowpass_decimate(t.kw_per_node / p_ref, t.dt_s, m2["dt_s"], m2["lowpass_hz"]) for t in trs],
                    [f"inference_online_rate:{t.job}" for t in trs])
    raise KeyError(workload)


def _pick(p: Pool, rng: np.random.Generator, window_s: float, stretch: float, lead_s: float = 0.0):
    """Random (segment, start, stretch), length-weighted over the pool. lead_s reserves history
    before the start so the same window can be read with a delay."""
    f = 1 + rng.uniform(-stretch, stretch)
    room = np.clip(p.lengths_s() - window_s * f - p.dt_s - lead_s, 0, None)
    i = rng.choice(len(p.segments), p=room / room.sum())
    return i, lead_s + rng.uniform(0, room[i]), f


def _sample(p: Pool, i: int, t0: float, f: float, n: int) -> np.ndarray:
    seg = p.segments[i]
    return np.interp(t0 + f * np.arange(n) * p.dt_s, np.arange(len(seg)) * p.dt_s, seg)


def draw_window(p: Pool, rng: np.random.Generator, window_s: float, stretch: float) -> tuple[np.ndarray, str]:
    """Random contiguous window, length-weighted over the pool, with a random time stretch."""
    i, t0, f = _pick(p, rng, window_s, stretch)
    return _sample(p, i, t0, f, round(window_s / p.dt_s)), f"{p.labels[i]}@{t0:.1f}s×{f:.3f}"


def monte_carlo_campus(workload: str, sync: float, m: int, seed: int, window_s: float | None = None,
                       lead_s: float = 0.0, sync_offsets_s=None) -> CampusLoad:
    """Each hall: fraction `sync` of its capacity runs one campus-wide job window; the rest is split
    equally among m independently drawn jobs. Random streams are keyed by (seed, slot), so draws are
    shared across sync levels and m (the m = 4 slots are a subset of the m = 16 slots).

    sync_offsets_s staggers the synchronized job: hall h runs it delayed by offsets[h] seconds
    (each hall finishes that much later). lead_s must cover the largest offset."""
    cfg = config()
    m2, s = cfg["milestone2"], cfg["scaling"]
    p = pool(workload)
    W = window_s or m2["window_s"]
    stretch = m2["time_stretch"]
    n = round(W / p.dt_s)
    offsets = np.zeros(s["halls"]) if sync_offsets_s is None else np.asarray(sync_offsets_s, float)
    if offsets.max() > lead_s + 1e-9:
        raise ValueError("lead_s must cover the largest stagger offset")
    i, t0, f = _pick(p, np.random.default_rng([seed, 0]), W, 0.0, lead_s)
    halls = []
    for h in range(s["halls"]):
        x_sync = _sample(p, i, t0 - offsets[h], f, n)
        ind = np.zeros(n)
        for j in range(m):
            x, _ = draw_window(p, np.random.default_rng([seed, 1, h, j]), W, stretch)
            ind += x / m
        halls.append(s["hall_mw"] * (sync * x_sync + (1 - sync) * ind))
    t = np.arange(n) * p.dt_s
    return CampusLoad(f"{workload}|s{round(sync * 100)}|m{m}|seed{seed}", p.dt_s, t, np.vstack(halls), offsets)

"""Flicker estimates from a quasi-static RMS voltage trace.

Primary: an IEC 61000-4-15 style flickermeter (blocks 3-5) applied to the RMS envelope, 230 V lamp
model, verified against the rectangular Pst = 1 curve (tests/test_flicker.py).
Upper bound: the analytical method below with F = 1.

Analytical method for discrete voltage changes (IEC 61000-3-3 style, as used for screening under
IEEE 1453 / IEC 61000-3-7):
    flicker time per change   t_f = 2.3 * (F * d)^3.2     [s], d = relative change in %
    short-term severity       Pst = (sum t_f / T_p)^(1/3.2),  T_p = 600 s
F = 1 treats every change as a step (conservative for the ~1-2 s ramps seen here). This is an
engineering estimate from a 5 Hz quasi-static trace, not an IEC 61000-4-15 flickermeter result.
"""

import numpy as np

TP_S = 600.0


def voltage_changes(v_pu: np.ndarray, threshold_pct: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Zig-zag segmentation: a change is the swing between successive turning points, counted once the
    reversal exceeds threshold_pct. d is relative to nominal voltage (IEC d = ΔV/Vn).
    Returns (sample index where each change ends, magnitude in %)."""
    v = 100 * np.asarray(v_pu, float)
    idx, mag = [], []
    last = ext = v[0]
    ext_i, direction = 0, 0
    for k in range(1, len(v)):
        if direction == 0:
            if abs(v[k] - last) > threshold_pct:
                direction, ext, ext_i = np.sign(v[k] - last), v[k], k
            continue
        if (v[k] - ext) * direction > 0:                       # still moving the same way
            ext, ext_i = v[k], k
        elif (ext - v[k]) * direction > threshold_pct:          # reversal: close this swing
            idx.append(ext_i)
            mag.append(abs(ext - last))
            last, direction, ext, ext_i = ext, -direction, v[k], k
    if direction and abs(ext - last) > threshold_pct:
        idx.append(ext_i)
        mag.append(abs(ext - last))
    return np.asarray(idx, int), np.asarray(mag)


def pst_windows(v_pu: np.ndarray, dt_s: float, shape_factor: float = 1.0, step_s: float = 60.0,
                circular: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Pst for 10-min windows starting every step_s. With circular=True the trace is treated as
    repeating (a job running back to back), so every window is a full 600 s."""
    n = len(v_pu)
    idx, d = voltage_changes(v_pu)
    tf = 2.3 * (shape_factor * d) ** 3.2
    t_change = idx * dt_s
    period = n * dt_s
    starts = np.arange(0, period if circular else period - TP_S + dt_s, step_s)
    out = []
    for s in starts:
        rel = (t_change - s) % period if circular else t_change - s
        out.append((tf[(rel >= 0) & (rel < TP_S)].sum() / TP_S) ** (1 / 3.2))
    return starts, np.asarray(out)


def plt_from_pst(pst_consecutive: np.ndarray) -> float:
    """Plt = cube mean of 12 consecutive 10-min Pst values (2 h)."""
    return float(np.mean(np.asarray(pst_consecutive) ** 3) ** (1 / 3))


def plt_circular(v_pu: np.ndarray, dt_s: float, shape_factor: float = 1.0) -> float:
    """Plt over 2 h of the trace repeated back to back: 12 consecutive non-overlapping windows."""
    n = len(v_pu)
    period = n * dt_s
    idx, d = voltage_changes(v_pu)
    tf = 2.3 * (shape_factor * d) ** 3.2
    t_change = idx * dt_s
    reps = int(np.ceil(7200 / period)) + 1
    t_all = np.concatenate([t_change + r * period for r in range(reps)])
    tf_all = np.tile(tf, reps)
    pst = [(tf_all[(t_all >= w * TP_S) & (t_all < (w + 1) * TP_S)].sum() / TP_S) ** (1 / 3.2) for w in range(12)]
    return plt_from_pst(np.asarray(pst))


# ---------------------------------------------------------------- IEC 61000-4-15 style flickermeter
from scipy.signal import bilinear, butter, lfilter, sosfilt

FS_FM = 200.0                                     # internal sample rate, Hz
# Weighting filter, 230 V / 60 W lamp (IEC 61000-4-15); conservative vs the 120 V lamp model
_K, _LAM = 1.74802, 2 * np.pi * 4.05981
_W1, _W2, _W3, _W4 = (2 * np.pi * f for f in (9.15494, 2.27979, 1.22535, 21.9))
# Calibration: rectangular changes, 39 changes/min at ΔV/V = 0.906 % gives Pst = 1 (230 V lamp table)
CAL_CPM, CAL_DV_PCT = 39, 0.906
_GAIN = None


def _weighting():
    num = np.polymul([_K * _W1, 0], [1 / _W2, 1])
    den = np.polymul(np.polymul([1, 2 * _LAM, _W1**2], [1 / _W3, 1]), [1 / _W4, 1])
    return bilinear(num, den, FS_FM)


def _pinst_raw(rel: np.ndarray) -> np.ndarray:
    """Blocks 2-4 on the relative RMS envelope at FS_FM: squared envelope, 0.05 Hz high-pass,
    35 Hz low-pass, eye-brain weighting, squaring, 300 ms first-order smoothing."""
    x = rel**2
    b, a = butter(1, 0.05, "highpass", fs=FS_FM)
    x = lfilter(b, a, x - x[0])
    x = sosfilt(butter(6, 35, fs=FS_FM, output="sos"), x)
    bw, aw = _weighting()
    x = lfilter(bw, aw, x) ** 2
    alpha = (1 / FS_FM) / (0.3 + 1 / FS_FM)
    return lfilter([alpha], [1, alpha - 1], x)


def _pst_from_pinst(p: np.ndarray) -> float:
    """Block 5: multipoint percentile method over the observation period."""
    def P(x):                      # level exceeded x % of the time
        return np.percentile(p, 100 - x)
    p01 = P(0.1)
    p1 = (P(0.7) + P(1) + P(1.5)) / 3
    p3 = (P(2.2) + P(3) + P(4)) / 3
    p10 = (P(6) + P(8) + P(10) + P(13) + P(17)) / 5
    p50 = (P(30) + P(50) + P(80)) / 3
    return float(np.sqrt(max(0.0314 * p01 + 0.0525 * p1 + 0.0657 * p3 + 0.28 * p10 + 0.08 * p50, 0.0)))


def rectangular_envelope(cpm: float, dv_pct: float, dur_s: float = 600.0, fs: float = FS_FM) -> np.ndarray:
    """Relative envelope with cpm rectangular changes per minute of size dv_pct (two per cycle)."""
    t = np.arange(0, dur_s, 1 / fs)
    half = 60.0 / cpm
    return 1 + dv_pct / 100 * (np.floor(t / half) % 2 - 0.5)


def _gain():
    global _GAIN
    if _GAIN is None:
        settle = int(60 * FS_FM)       # discard the filter start-up
        raw = _pinst_raw(rectangular_envelope(CAL_CPM, CAL_DV_PCT, 660.0))[settle:]
        _GAIN = 1.0 / _pst_from_pinst(raw) ** 2
    return _GAIN


def flickermeter_pst(v_pu: np.ndarray, dt_s: float, settle_s: float = 60.0) -> np.ndarray:
    """Pst for consecutive 10-min periods of a quasi-static RMS voltage trace (sampled at dt_s),
    linearly interpolated to FS_FM. The trace is treated as repeating, with settle_s of lead-in."""
    v = np.asarray(v_pu, float)
    n_lead = round(settle_s / dt_s)
    v = np.concatenate([v[-n_lead:], v, v]) if n_lead else np.concatenate([v, v])
    t = np.arange(len(v)) * dt_s
    tt = np.arange(0, t[-1], 1 / FS_FM)
    rel = np.interp(tt, t, v) / np.mean(v)
    p = _gain() * _pinst_raw(rel)[int(settle_s * FS_FM):]
    period = int(TP_S * FS_FM)
    n_win = max(1, int((len(v_pu) * dt_s) // TP_S + 1))
    return np.array([_pst_from_pinst(p[i * period:(i + 1) * period]) for i in range(n_win)
                     if len(p[i * period:(i + 1) * period]) >= period // 2])


def flickermeter_pst_plt(v_pu: np.ndarray, dt_s: float) -> tuple[float, float]:
    """Max Pst and Plt over 2 h of the trace repeated back to back (12 consecutive 10-min periods)."""
    reps = int(np.ceil(7200 / (len(v_pu) * dt_s)))
    pst = flickermeter_pst(np.tile(np.asarray(v_pu, float), reps), dt_s)[:12]
    return float(pst.max()), plt_from_pst(pst)

"""Welch power spectra in MW^2/Hz, mean removed, limited to f <= f_max."""

import numpy as np
from scipy.signal import welch


def psd_mw2_per_hz(x_mw: np.ndarray, dt_s: float, segment_s: float, f_max: float = 2.0):
    """One-sided PSD with Hann segments of segment_s seconds and 50 % overlap.
    Resolution is 1/segment_s. Integrating the PSD over f returns the variance (MW^2)."""
    nper = round(segment_s / dt_s)
    f, p = welch(x_mw, fs=1 / dt_s, window="hann", nperseg=nper, noverlap=nper // 2,
                 detrend="constant", scaling="density")
    keep = f <= f_max
    return f[keep], p[keep]


def first_order_lowpass(x: np.ndarray, dt_s: float, tau_s: float) -> np.ndarray:
    """Discrete first-order low-pass (backward Euler), y[0] = x[0]. Used for UPS input smoothing."""
    a = dt_s / (tau_s + dt_s)
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for k in range(1, len(x)):
        y[k] = y[k - 1] + a * (x[k] - y[k - 1])
    return y

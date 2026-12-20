"""Known-sinusoid checks for the spectrum calculation and the filters (brief: validation and limits)."""

import numpy as np
import pytest

from campus_load import lowpass_decimate
from spectra import first_order_lowpass, psd_mw2_per_hz

DT = 0.2


def sine(f_hz, amp, dur_s=600.0, dt=DT, offset=50.0):
    t = np.arange(0, dur_s, dt)
    return t, offset + amp * np.sin(2 * np.pi * f_hz * t)


def test_welch_peak_frequency_and_power():
    f0, amp = 1 / 10.5, 10.0                     # LoRA-like cycle, 10 MW amplitude
    _, x = sine(f0, amp)
    f, p = psd_mw2_per_hz(x, DT, segment_s=60.0)
    assert f[1] - f[0] == pytest.approx(1 / 60.0)
    assert abs(f[np.argmax(p)] - f0) <= (f[1] - f[0]) / 2
    # integrated PSD equals variance A^2/2; the mean (offset) is removed
    assert np.trapezoid(p, f) == pytest.approx(amp**2 / 2, rel=0.05)
    assert f.max() <= 2.0


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0, 5.0])
def test_first_order_filter_attenuation(tau):
    f0, amp = 0.1, 1.0
    _, x = sine(f0, amp, dur_s=1200.0, offset=0.0)
    y = first_order_lowpass(x, DT, tau)
    steady = slice(len(y) // 2, None)
    gain = (y[steady].max() - y[steady].min()) / 2 / amp
    assert gain == pytest.approx(1 / np.sqrt(1 + (2 * np.pi * f0 * tau) ** 2), rel=0.03)


def test_antialias_filter_passes_cycle_and_blocks_above_nyquist():
    dt_in = 0.1
    t = np.arange(0, 300, dt_in)
    low = np.sin(2 * np.pi * 0.1 * t)
    high = np.sin(2 * np.pi * 3.0 * t)           # above the 2.5 Hz Nyquist of the 5 Hz output
    out_low = lowpass_decimate(low, dt_in, 0.2, 2.0)
    out_high = lowpass_decimate(high, dt_in, 0.2, 2.0)
    assert np.ptp(out_low[100:-100]) / 2 == pytest.approx(1.0, rel=0.01)
    assert np.ptp(out_high[100:-100]) / 2 < 0.25

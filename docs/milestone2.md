# Milestone 2: unmitigated grid impact (Monte Carlo baseline)

What the utility sees with **no mitigation**, across workload, synchronization, independent jobs per hall
and fault level. All ratings and settings are study assumptions. Reproduce with:

```sh
scripts/fetch_data.sh
uv run python src/run_study.py milestone2     # ~4 min: 3,000 campus loads x 5 fault levels
uv run python src/build_milestone2.py
```

## Engineering summary

1. **Fault level dominates.** The p99 one-second POI voltage change scales roughly as 1/fault level from
   5,000 down to 1,000 MVA. Below that it grows faster than 1/MVA, because the grid behaves nonlinearly
   when it is that weak. For fully synchronized training, the median p99 is
   0.20 % at 5,000 MVA, 1.26 % at 1,000 MVA,
   3.66 % at 500 MVA and 12.9 % at 300 MVA.
2. **300 MVA is outside what a fixed capacitor can handle.** With a short-circuit ratio of about 2.5,
   920 of 3,000 runs left the constant-P,Q band, mostly
   overvoltage in light-load windows, and 245 runs had
   non-converged steps. Treat the 300 MVA results as "needs dynamic reactive support", not as sizing
   numbers.
3. **Synchronization matters most when diversity is high.** At 1,000 MVA, training p99 ΔV rises from
   0.13 % (0 % sync, 16 jobs/hall) to 1.26 %
   (100 % sync), about 9×. With one job per
   hall, the 0 % case is already 0.57 %.
4. **Independent jobs per hall matter as much as the synchronization setting.** At 0 % sync and
   1,000 MVA, going from 1 to 16 jobs per hall cuts training p99 ΔV by
   4.3× (≈ √16 = 4, as expected for independent jobs).
5. **Ramp target.** The median p99 import ramp is 23 MW/s for synchronized
   training and 15 MW/s for synchronized inference. Only diverse,
   unsynchronized cases stay under 5 MW/s: training at 0 % sync with 16 jobs/hall reaches
   2.5 MW/s. Training is above the target for
   21 % of the time at 100 % sync. Milestone 3 tests mitigation.
6. **The workload cycles pass straight through to the utility.** The POI import spectrum equals the IT
   spectrum within a few percent (transformer losses). Training shows a harmonic series at 0.15 Hz (6.7 s); 0.23 Hz (4.3 s); 0.30 Hz (3.3 s); 0.38 Hz (2.6 s), from the
   LoRA 10.3 s and SD ≈13 s cycles.

## 1. Method

| Item | Setting |
|---|---|
| Matrix | 2 workloads × 5 sync levels × 3 jobs-per-hall × 5 fault levels |
| Realizations | 100 per (workload, sync, m), with the same loads reused at every fault level: 15,000 OpenDSS runs |
| Window | 170 s contiguous, 0.2 s steps. Fits inside every ~180 s inference run, so no window spans an unrecorded gap |
| Training pool | All 41 measured jobs (21 Llama 2 LoRA, 20 Stable Diffusion), native 0.2 s, length-weighted random windows |
| Inference pool | 200 Llama 3 70B online request-rate runs, 4th-order 2 Hz zero-phase low-pass, then 10 → 5 Hz |
| Synchronization *s* | Fraction of every hall's capacity running one campus-wide, time-aligned window |
| Jobs per hall *m* | Remaining (1 − *s*) of each hall split among *m* independently drawn windows, each time-stretched by U(±2 %) |
| Common random numbers | Draws keyed by (seed, hall, slot), so all *s* levels share draws and the *m* = 4 slots are a subset of *m* = 16 |
| Scaling | 3.0 kW/node → 10 MW/hall, 10 halls; 20 MW auxiliaries at 0.98 PF |
| Reactive support | Fixed 34.5 kV capacitor sized per fault level so the POI is 1.00 pu at 85 MW IT + 20 MW aux |

**Fixed capacitor per fault level and resulting voltage envelope (all runs):**

| Fault level, MVA | Capacitor, MVAr | POI voltage range, pu | Max campus voltage, pu | Max 1-s ΔV, % | Runs outside band | Runs not converged |
|---|---|---|---|---|---|---|
| 300 | 52.9 | 0.889–1.159 | 1.195 | 22.62 | 920 | 245 |
| 500 | 44.8 | 0.972–1.074 | 1.101 | 8.50 | 3 | 0 |
| 1,000 | 39.2 | 0.991–1.029 | 1.050 | 3.17 | 0 | 0 |
| 2,000 | 36.5 | 0.996–1.013 | 1.032 | 1.38 | 0 | 0 |
| 5,000 | 34.9 | 0.999–1.005 | 1.022 | 0.50 | 0 | 0 |

**Mean demand is visible alongside variability** (1,000 MVA, median across realizations, all *m*):

| Workload | Sync | Mean IT, MW | σ IT, MW |
|---|---|---|---|
| inference | 0 % | 89.2 | 0.5 |
| inference | 25 % | 89.6 | 0.8 |
| inference | 50 % | 90.6 | 1.4 |
| inference | 75 % | 91.5 | 2.0 |
| inference | 100 % | 92.4 | 2.7 |
| training | 0 % | 85.5 | 2.4 |
| training | 25 % | 85.7 | 4.1 |
| training | 50 % | 87.1 | 6.6 |
| training | 75 % | 88.4 | 9.9 |
| training | 100 % | 89.5 | 13.1 |

## 2. Workload diversity (Figure 2)

![Figure 2](../figures/milestone2/fig2_workload_diversity.png)

These are three schedules of the same seed-0 draw. With 100 % sync, the whole campus follows a single
window. In this draw that window catches a job starting, so mean demand is low. With 0 % sync, one job
per hall averages ten windows. With 16 jobs per hall it averages 160 windows and the demand is nearly
flat.

## 3. Grid response (Figure 3)

![Figure 3](../figures/milestone2/fig3_dv_heatmaps.png)

**Base case: one independent job per hall.** Median p99 one-second POI voltage change, %
(⚑ = some runs outside the constant-P,Q band, ✕ = some runs had non-converged steps):

*Training*

| Sync \ MVA | 300 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| 100 % | 12.88 ⚑ ✕ | 3.66 ⚑ | 1.26 | 0.54 | 0.20 |
| 75 % | 9.15 ⚑ ✕ | 2.76 | 0.96 | 0.42 | 0.15 |
| 50 % | 6.44 ⚑ ✕ | 2.07 | 0.71 | 0.30 | 0.11 |
| 25 % | 4.88 ⚑ ✕ | 1.62 | 0.57 | 0.24 | 0.09 |
| 0 % | 4.89 ⚑ ✕ | 1.60 | 0.57 | 0.24 | 0.09 |

*Inference*

| Sync \ MVA | 300 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| 100 % | 7.13 ⚑ ✕ | 2.27 | 0.81 | 0.35 | 0.13 |
| 75 % | 5.31 ⚑ | 1.74 | 0.61 | 0.26 | 0.09 |
| 50 % | 3.83 ⚑ | 1.19 | 0.41 | 0.17 | 0.06 |
| 25 % | 2.44 | 0.75 | 0.26 | 0.11 | 0.04 |
| 0 % | 2.17 | 0.65 | 0.22 | 0.09 | 0.03 |

**Design-oriented view: P95 across realizations** of the p99 ΔV, training, one job per hall:

| Sync \ MVA | 300 | 500 | 1,000 | 2,000 | 5,000 |
|---|---|---|---|---|---|
| 100 % | 21.04 ⚑ ✕ | 8.01 ⚑ | 2.99 | 1.29 | 0.47 |
| 75 % | 17.05 ⚑ ✕ | 6.37 | 2.32 | 1.00 | 0.36 |
| 50 % | 13.47 ⚑ ✕ | 4.61 | 1.65 | 0.71 | 0.26 |
| 25 % | 8.42 ⚑ ✕ | 2.74 | 0.99 | 0.42 | 0.15 |
| 0 % | 7.07 ⚑ ✕ | 2.28 | 0.82 | 0.34 | 0.12 |

The 100 % row is identical for every *m*, because there is no independent capacity left to split. This
is a built-in consistency check.

![Import ramp vs synchronization](../figures/milestone2/m2_import_ramp.png)

The import ramp barely depends on fault level: the campus draws nearly constant power. So this figure is
shown at 1,000 MVA only. With one job per hall, training's time above target is not monotonic in
synchronization. At 0 % sync, ten full-size independent halls exceed 5 MW/s often. At 25 % sync, each
independent hall's swing is scaled by 0.75, and that matters more than the added synchronized share.

## 4. Recurring demand (Figure 4)

![Figure 4](../figures/milestone2/fig4_spectra.png)

- **Frequency resolution** is 0.017 Hz (60 s Hann segments, 50 % overlap, mean
  removed, ≤ 2 Hz). Lines are the mean of 100 realizations.
- **Training:** the largest peaks are 0.15 Hz (6.7 s); 0.23 Hz (4.3 s); 0.30 Hz (3.3 s); 0.38 Hz (2.6 s). That is a harmonic series of the Llama 2 LoRA 10.3 s and
  Stable Diffusion ≈13 s cycles. The fundamentals (0.08–0.10 Hz) fall in the first few bins at this
  resolution.
- **Inference:** the spectrum is broadband, with a small hump near 1.33 Hz. At the training peak frequencies,
  synchronized inference spectral density is 25–80× below synchronized training.
- **Utility import vs IT:** import PSD equals IT PSD × 1.00–1.04. The transformer does not filter
  anything; only the small change in losses adds to it. Every workload cycle appears at the POI, scaled
  by synchronization: about 10× lower density at 0 % sync, one job per hall.

## 5. Checks

| Check | Result |
|---|---|
| Known sinusoid through Welch (`tests/test_spectra_filters.py`) | Peak within half a bin; integrated PSD = A²/2 within 5 % |
| First-order filter attenuation, τ = 0.5–5 s | Within 3 % of 1/√(1 + (2πfτ)²) |
| Anti-alias filter | 0.1 Hz passes within 1 %; 3 Hz (above the 2.5 Hz Nyquist) reduced below 25 % |
| Capacitor sizing | POI = 1.0000 ± 1e-4 pu at the reference load, every fault level |
| Same draws across *m* at 100 % sync | Identical results (see the 100 % rows) |
| Convergence | See below |
| Earlier checks still pass | Constant load, power balance, light-load ΔV, exact two-bus check: 4 test files, all pass |

![Convergence](../figures/milestone2/m2_convergence.png)

**Monte Carlo convergence (demand-only, up to 500 realizations).** The P95 of p99 ramp at
N = 100 is within 2% of its N = 500 value
in all four tested cases. The **median is less stable**, ±5–20 % until N ≈ 400. The p99 distribution is
bimodal: a window either catches a job start or stop, or it doesn't, and the median falls between the
two modes. For design, use P95 or max, not the median.

## 6. Limits and open items

- **Short windows (170 s)** keep inference windows free of gaps. They support event-level statistics
  only, and each window contains at most one job start or stop per slot.
- **The online inference pool** covers the request rates in the benchmark. Real traffic may have larger
  swings, such as diurnal patterns or bursts.
- **Offline inference** (artificial dips at run boundaries) is not included. It is a sensitivity for later.
- **The 300 MVA case** needs a dynamic voltage-support model (STATCOM or SVC) before its ΔV numbers mean
  anything for design.
- **Next: Milestone 3**, mitigation and sizing: staggering, UPS smoothing, the BESS sweep with a C-rate
  limit, and combinations, at 500 and 2,000 MVA with 50 % and 100 % synchronized training.

## Reproducibility

| Item | Value |
|---|---|
| Data | NLR GenAI workload power profiles v2, DOI 10.7799/3025227 |
| Engine | DSS C-API Library version 0.14.5 revision 87d85c2622c8281b92255335bc7c09b11191b21d based on OpenDSS SVN 3723 [FPC 3.2.2] (64-bit build) MVMULT INCREMENTAL_Y CONTEXT_API PM 20240329033829 |
| Python packages | DSS-Python 0.15.7, Python 3.14.4, NumPy 2.5.5, Polars 2.2.0 |
| Configuration | `cases.toml` [network], [scaling], [metrics], [milestone2] |
| Lockfile | `uv.lock` |

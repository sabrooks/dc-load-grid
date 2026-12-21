# Milestone 1: aligned vs staggered training at 1,000 MVA

Two cases built from one measured Llama 2 70B LoRA training job, run through the campus model as
successive DSS-Python snapshots. All ratings and settings are study assumptions. Reproduce with:

```sh
scripts/fetch_data.sh
uv run python src/run_study.py
uv run python src/build_milestone1.py
```

## Result

| | Aligned | Staggered |
|---|---|---|
| p99 one-second POI voltage change, % | 1.39 | 0.35 |
| Max one-second POI voltage change, % | 3.27 | 0.73 |
| POI voltage min–max, pu | 0.9480–0.9896 | 0.9499–0.9712 |
| Largest import rise, MW/s | 50.0 | 7.9 |
| Largest import drop, MW/s | -66.1 | -13.4 |
| p99 import ramp magnitude, MW/s | 24.1 | 6.5 |
| Time above 5 MW/s, s | 482 | 126 |
| Time above 5 MW/s, % of window | 23.2 | 6.1 |
| Mean IT demand, MW | 79.66 | 79.66 |
| IT demand σ, MW | 26.43 | 7.59 |
| IT energy over window, MWh | 45.91 | 45.91 |
| Mean pairwise hall correlation | 1.00 | -0.02 |

**Staggering the same job cuts the p99 one-second voltage change by 3.9×
and the largest import ramp by 4.9×, with identical energy.**
Even staggered, import still exceeds the illustrative 5 MW/s target 6.1 % of the
time. That is because each hall runs a single job (one independent job per hall); see
[open questions](#open-questions).

## 1. One-line

![Figure 1. Campus one-line](../figures/fig1_oneline.png)

Milestone 1 ran before the 34.5 kV capacitor was added in milestone 2 (capacitor = 0 here), so the POI
sits near 0.95 pu at full load.

## 2. Campus demand: aligned vs staggered

![Campus IT demand](../figures/milestone1/m1_campus_load.png)

- **Aligned:** every hall runs the job from t = 0. The campus sees the job's full shape at 10× scale:
  about 5 minutes of loading near 15–25 MW, a step to full load, the ~10.5 s training square wave
  (about 78 ↔ 100 MW), and a 66 MW drop at job end.
- **Staggered:** each hall runs the same job, circularly shifted by a random offset (minutes: 17.7, 32.9, 5.0, 32.8, 10.8, 14.6, 28.6, 14.1, 19.0, 1.0).
  A circular shift loops the job, so every hall uses exactly the same energy. The wrap point joins the
  job's idle end to its idle start (0.4–0.5 kW/node), which adds no artificial ramp.
- Hall-to-hall correlation drops from 1.00 to -0.02.

## 3. Grid response

![POI voltage and import ramp](../figures/milestone1/m1_poi_voltage.png)

- **Aligned:** the POI voltage follows the demand. The 1-s voltage change peaks at
  3.27 % at job end. During training, each edge of the square wave gives a
  1-s change of about 1.2–1.4 % (p99 1.39 %), roughly every 5 s.
- **Staggered:** the in-job cycles of different halls partly cancel, and job start and end are spread
  across the window.
- **Checks:** all 10,374 steps converged in both cases. No step left the constant-P,Q band
  (0.90–1.10 pu); the campus bus minimum is 0.926 pu.

## 4. Independent voltage check

Source impedance at 1,000 MVA, X/R 10: R = 1.316 Ω, X = 13.159 Ω at 115 kV.

**Known 1 MW step** in UPS input at 1,000 MVA. ΔP and ΔQ are measured at the POI, and the estimate is
ΔV ≈ −(RΔP + XΔQ)/V_LL²:

| Operating point | V before, pu | ΔP, MW | ΔQ, MVAr | ΔV OpenDSS, % | ΔV estimate, % | Difference |
|---|---|---|---|---|---|---|
| light load (0 → 1 MW) | 1.0000 | 1.000 | 0.143 | -0.0243 | -0.0242 | 0.2 % |
| design load (120 → 121 MW) | 0.9485 | 1.011 | 0.355 | -0.0647 | -0.0454 | 29.9 % |

At light load the estimate matches. At design load it understates the drop by about a third, for
two reasons:

1. **Operating voltage.** The formula uses nominal kV, but the POI sits near 0.95 pu, which scales the
   sensitivity by about 1/V² ≈ 1.1.
2. **Quadrature term.** The formula drops the X·P·ΔP/V² term, which is small at no load but about
   25 % of the drop at 100 MW. ΔQ also grows with load, because transformer reactive losses rise with
   current.

![Voltage check](../figures/milestone1/m1_voltage_check.png)

**Every 1-s interval** of both traces was checked against two estimates that don't use OpenDSS.
The brief's linear estimate has slope 1.38, the bias explained above. An
operating-point linearization of the exact two-bus equation, dV = −[(V² + a)·da + b·db] / (V·[2(V² + a) − E²])
with a = RP + XQ and b = XP − RQ, has slope 1.0000 and median error
0.004 % on the larger steps.

**Exact closed-form check.** The two-bus quadratic, evaluated at every step from OpenDSS's own P and Q,
reproduces OpenDSS's POI voltage to 7e-16 pu. This confirms source impedance,
voltage base and sign convention. It does not test convergence, which is checked separately.

**Power balance.** Import = UPS input + auxiliaries + transformer losses − BESS, to within 2e-7 MW at
every step.

## Open questions

1. **Independent jobs per hall.** A real 10 MW hall runs many jobs. With one job per hall, "staggered"
   is still lumpy (σ 7.6 MW). The Monte Carlo design should make this a study axis.
2. **Weak-grid operating point.** At 300 and 500 MVA the 120 MW design point falls below the
   constant-P,Q band. The proposal is a fixed tap or capacitor set at mean load.
3. **Job-end step.** The largest event is the synchronized job-end drop (66 MW/s), not the training
   cycle. Software soft-start and soft-stop is a cheap first mitigation to test.

## Reproducibility

| Item | Value |
|---|---|
| Data | NLR GenAI workload power profiles v2, DOI 10.7799/3025227, job 10742842 (16 nodes, 0.2 s) |
| Scaling | 3.0 kW/node → 10 MW per hall, 10 halls |
| Stagger seed | 1 |
| Engine | DSS C-API Library version 0.14.5 revision 87d85c2622c8281b92255335bc7c09b11191b21d based on OpenDSS SVN 3723 [FPC 3.2.2] (64-bit build) MVMULT INCREMENTAL_Y CONTEXT_API PM 20240329033829 |
| Python packages | DSS-Python 0.15.7, Python 3.14.4, NumPy 2.5.5, Polars 2.2.0 |
| Lockfile | `uv.lock` |

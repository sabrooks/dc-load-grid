# Simplified study: campus flicker and capacity with a BESS

> **Study status: screening estimate, not a compliance assessment.**
> - **All inputs are study assumptions:** campus ratings (100 MW IT, 150 MVA transformer),
>   fault levels, the 5 MW/s ramp target, the flicker planning levels (Pst 0.8,
>   Plt 0.6) and the battery choice. None comes from a utility requirement or a vendor
>   quotation.
> - **The flicker calibration values have not yet been checked against the standards.** The
>   rectangular Pst = 1 curve used to calibrate the flickermeter, and the analytical-method formula used
>   for the upper bound, are as recalled from IEC 61000-4-15 and IEC 61000-3-3. Confirm them before
>   relying on any flicker margin.
> - **Planning levels are system-wide;** a single customer's emission limit set by the utility will be
>   lower.
> - **Quasi-static model:** no frequency, converter-interaction or harmonic results. Battery response
>   time and cycling limits need vendor data.

**The short version.** Llama 2 training draws power as a square wave. Every node in a job steps
between about 78 % and 100 % of its rating every ~10 s. Scaled to a 100 MW campus with
every hall in step, that is a **~21 MW swing every ~5 s** and a **~82 MW step**
when a job starts or stops. The utility sees each swing as a voltage change; repeated every few
seconds, that is flicker. A BESS that smooths utility import with a **15 s time constant** limits
the step's ramp to step ÷ τ and keeps only tanh(T/4τ) ≈ 0.17 of the cycle swing. It needs
**MW ≈ the largest 10-s change** and only **MWh ≈ the total job start or stop change × τ**. OpenDSS then checks voltage, flicker, transformer loading
and battery state of charge.

All ratings, the 5 MW/s ramp target and the planning levels are **study assumptions**.
Reproduce with `uv run python src/simple_study.py`. The full Monte Carlo study is the [repository front page](../README.md).

## 1. Design ramps from the Llama 2 training data

![Design ramps](../figures/simple/s1_design_ramps.png)

From all 21 Llama 2 70B LoRA jobs (2–16 nodes), as % of the 3.0 kW/node
reference, scaled to 100 MW:

| Quantity | Per node: median (range over jobs) | Campus, all halls in step |
|---|---|---|
| Training cycle swing (P5–P95, steady training) | 21 % (19–23) | 21 MW |
| Cycle period | 10.3 s (10.0–10.7) | 10.3 s (≈ 0.097 Hz) |
| Edge rate (p99 of 1-s change, steady training) | 23 %/s (20–25) | 23 MW/s |
| Largest 10-s change (job start or end) | 82 % (77–88) | 82 MW |

## 2. Scenarios and BESS sizing

![Scenarios](../figures/simple/s2_scenarios.png)

Job 10742842 (34.6 min: loading, training, job end) runs in each of the ten halls:

- **A · Aligned:** all halls start together. Worst case.
- **B · Planned stagger:** hall *h* starts *h* × 2 s later (a scheduler setting; the
  last hall finishes 18 s later).
- **C · Random start:** each hall at a random point in the job. Normal running with diverse schedules.

**Sizing by formula vs simulation** (τ = 15 s; formula: MW = largest 10-s change,
MWh = largest 60-s change × τ;
simulated: ideal smoother peak MW and its largest stored-energy swing within any 120 s window):

| Scenario | Largest 10-s / 60-s change, MW | Formula MW / kWh | Simulated ideal MW / kWh |
|---|---|---|---|
| A · Aligned (worst case) | 79 / 86 | 79 / 358 | 60 / 311 |
| B · Planned 2 s stagger | 39 / 77 | 39 / 319 | 40 / 293 |
| C · Random start (normal running) | 15 / 24 | 15 / 99 | 13 / 71 |

**Battery selection.** The standard utility building block is the **Tesla Megapack 2 XL, 2-hour configuration (datasheet rev 1.5.1)**:
1.927 MW / 3.854 MWh per unit (0.5 C). Converter MW is
1.10 × the simulated ideal peak, rounded up to whole units:

| Design | Units | MW | MWh | C-rate | Energy actually needed |
|---|---|---|---|---|---|
| BESS-A, sized for scenario A | 35 | 67.4 | 135 | 0.50 C | 311 kWh (0.2 % of nameplate) |
| BESS-S, sized for scenario B | 23 | 44.3 | 89 | 0.50 C | 293 kWh (0.3 % of nameplate) |

**The power rating sets the size; the energy is incidental.** A 2-hour lithium-ion product sized for
power carries about 434× more energy than
smoothing needs. Power-dense alternatives exist: supercapacitor banks,
which Eaton markets for multi-MW AI data center pulse smoothing, and battery + supercapacitor hybrids
studied for this application. They would trade the surplus MWh for cycle life. The frequent
micro-cycling here (every ~5 s) is the main lifetime concern for lithium-ion.

## 3. OpenDSS check: flicker and capacity

![Flicker screening](../figures/simple/s3_flicker.png)

Flicker is from the flickermeter. Without a BESS, Pst and Plt are shown as a range: flickermeter on the
measured edge shape up to the instant-step bound (F = 1 analytical method). **?** means the range
straddles the planning level. With a BESS, import is smoothed by the controller, so only the
flickermeter value applies. Scenario A uses BESS-A; B and C use the smaller BESS-S.
✓ / ✗ against the screening criteria: Pst ≤ 0.8, Plt ≤ 0.6
(IEEE 1453 / IEC 61000-3-7 HV planning levels), import ramp ≤ 5 MW/s, POI voltage within
0.95–1.05 pu, T1 ≤ 150 MVA.

| Fault level, MVA | Scenario | BESS | max Pst | Plt | max 1-s ΔV, % | max ramp, MW/s | POI voltage, pu | T1 max MVA | BESS duty |
|---|---|---|---|---|---|---|---|---|---|
| 500 | A | none | 0.76–3.14 ? | **0.72–2.96 ✗** | 8.48 | **66.02 ✗** | 0.972–1.078 ✗ | 122 | – |
| 500 | A | BESS-A (35 units) | 0.21 ✓ | 0.19 ✓ | 2.65 | 3.99 ✓ | 0.985–1.077 ✗ | 115 | 61 MW peak; SOC 49.6–50.0 %, ends 49.8 %; limited 0.0 % of time |
| 500 | B | none | 0.13–1.40 ? | 0.13–0.94 ? | 0.83 | **7.64 ✗** | 0.988–1.077 ✗ | 114 | – |
| 500 | B | BESS-S (23 units) | 0.06 ✓ | 0.04 ✓ | 0.46 | 2.65 ✓ | 0.990–1.076 ✗ | 113 | 40 MW peak; SOC 49.6–50.0 %, ends 49.9 %; limited 0.0 % of time |
| 500 | C | none | 0.20–1.18 ? | 0.19–1.11 ? | 1.95 | **13.36 ✗** | 0.978–1.035 | 119 | – |
| 500 | C | BESS-S (23 units) | 0.05 ✓ | 0.05 ✓ | 0.53 | 0.85 ✓ | 0.988–1.029 | 113 | 13 MW peak; SOC 49.9–50.0 %, ends 49.9 %; limited 0.0 % of time |
| 1,000 | A | none | 0.26–1.12 ? | 0.25–1.05 ? | 3.16 | **66.01 ✗** | 0.991–1.031 | 122 | – |
| 1,000 | A | BESS-A (35 units) | 0.09 ✓ | 0.08 ✓ | 1.12 | 3.98 ✓ | 0.994–1.031 | 114 | 61 MW peak; SOC 49.6–50.0 %, ends 49.8 %; limited 0.0 % of time |
| 1,000 | B | none | 0.05–0.55 ✓ | 0.04–0.36 ✓ | 0.30 | **7.69 ✗** | 0.996–1.030 | 113 | – |
| 1,000 | B | BESS-S (23 units) | 0.02 ✓ | 0.02 ✓ | 0.19 | 2.65 ✓ | 0.996–1.030 | 112 | 40 MW peak; SOC 49.6–50.0 %, ends 49.9 %; limited 0.0 % of time |
| 1,000 | C | none | 0.07–0.47 ✓ | 0.07–0.43 ✓ | 0.70 | **13.36 ✗** | 0.993–1.013 | 119 | – |
| 1,000 | C | BESS-S (23 units) | 0.02 ✓ | 0.02 ✓ | 0.23 | 0.85 ✓ | 0.996–1.011 | 113 | 13 MW peak; SOC 49.9–50.0 %, ends 49.9 %; limited 0.0 % of time |
| 2,000 | A | none | 0.11–0.50 ✓ | 0.11–0.46 ✓ | 1.37 | **66.01 ✗** | 0.996–1.014 | 122 | – |
| 2,000 | A | BESS-A (35 units) | 0.04 ✓ | 0.04 ✓ | 0.53 | 3.98 ✓ | 0.998–1.014 | 114 | 61 MW peak; SOC 49.6–50.0 %, ends 49.8 %; limited 0.0 % of time |
| 2,000 | B | none | 0.02–0.26 ✓ | 0.02–0.17 ✓ | 0.14 | **7.69 ✗** | 0.998–1.013 | 113 | – |
| 2,000 | B | BESS-S (23 units) | 0.01 ✓ | 0.01 ✓ | 0.09 | 2.65 ✓ | 0.998–1.013 | 112 | 40 MW peak; SOC 49.6–50.0 %, ends 49.9 %; limited 0.0 % of time |
| 2,000 | C | none | 0.03–0.21 ✓ | 0.03–0.20 ✓ | 0.30 | **13.36 ✗** | 0.997–1.006 | 119 | – |
| 2,000 | C | BESS-S (23 units) | 0.01 ✓ | 0.01 ✓ | 0.11 | 0.85 ✓ | 0.998–1.005 | 112 | 13 MW peak; SOC 49.9–50.0 %, ends 49.9 %; limited 0.0 % of time |

![BESS duty](../figures/simple/s4_bess.png)

## 4. What this shows

- **Flicker without a BESS depends on how sharp the real load edges are.** Pst ranges from the
  flickermeter value on the measured edge shape (~1–1.5 s ramps) to the instant-step upper bound.
  Measured GPU power from NVML may be averaged by the sensor, so the true edges could be sharper. By
  scenario: aligned (worst case): 500 MVA 0.76–3.14 (uncertain), 1,000 MVA 0.26–1.12 (uncertain), 2,000 MVA 0.11–0.50 (pass); planned 2 s stagger: 500 MVA 0.13–1.40 (uncertain), 1,000 MVA 0.05–0.55 (pass), 2,000 MVA 0.02–0.26 (pass); random start (normal running): 500 MVA 0.20–1.18 (uncertain), 1,000 MVA 0.07–0.47 (pass), 2,000 MVA 0.03–0.21 (pass). Plt fails even at the lower bound for aligned (worst case) at 500 MVA (0.72): the long-term limit is tighter than Pst.
- **With a BESS (BESS-A, 35 units, for scenario A; BESS-S, 23 units, for B and C), every case meets the Pst and ramp criteria**
  (9 of 9): Pst at most
  0.21, Plt at most 0.19, ramp at most 4.0 MW/s.
  This result does not depend on edge sharpness. The controller makes utility import a 15 s
  exponential whatever the load does, provided the inverter responds faster than the load edges.
  The F = 1 bound does not apply to these smoothed cases.
- **The ramp target fails without a BESS in 9 of
  9 cases.** The planned stagger and random start reduce the maximum ramp but do not reach
  5 MW/s alone.
- **A planned stagger cuts the battery by 34 %:**
  23 units instead of 35, provided the scheduler enforces it.
  With the stagger alone, flicker passes even at the upper bound at
  1,000, 2,000 MVA.
- **Capacity:**
  - T1 peaks at 122 MVA against a 150 MVA rating.
  - The BESS stays at 49.6–50.0 % SOC and is never
    power- or energy-limited.
  - POI voltage leaves 0.95–1.05 pu at 500 MVA during light load (job loading and after job end): the fixed capacitor overvolts the bus. A switched capacitor or the BESS inverter's reactive capability would fix it; neither is modelled here.

## Assumptions and limits

- **Flicker method:** an IEC 61000-4-15 style flickermeter (weighting, smoothing and the multipoint
  Pst statistics) applied to the OpenDSS POI voltage. It uses the 230 V lamp model, which is more
  sensitive and so conservative relative to 120 V.
  - **Calibration:** at one point of the rectangular Pst = 1 curve (39 changes/min, 0.906 %). It
    reproduces the other points from 1 to 1,620 changes/min within 4 % (`tests/test_flicker.py`). The
    curve values are as recalled from the standard; confirm them against IEC 61000-4-15.
  - **Input:** the 5 Hz quasi-static voltage is linearly interpolated, so content faster than 0.2 s is
    not represented.
  - **Upper bound:** the value in brackets uses the IEC 61000-3-3 analytical method with F = 1, which
    treats every change as a step. It overstates slow, smoothed changes: a 15 s exponential
    transition registers about 46 % of an instant step on the flickermeter.
  - **Plt** assumes the job runs back to back for 2 h.
- **Planning levels vs emission limits:** the planning levels are for the whole system. A single
  customer's emission limit (IEC 61000-3-7 stage 2/3, set by the utility) will be lower.
- **Battery model:** the BESS is modelled as an ideal, instant converter at the 34.5 kV bus, unity
  power factor and 90 % round trip. The unit rating is from the Megapack 2 XL datasheet; response
  time and cycling limits must come from the vendor.
- **Not assessed:** frequency stability, converter interactions, harmonics. One measured job; the full
  report covers job diversity and the other workloads.

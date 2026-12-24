# Grid impact of synchronized AI workloads

**100 MW IT campus · 115 kV utility interconnection · quasi-static study**

<img src="figures/One-page%20summary%402x.png" alt="One-page summary: a 1 s stagger plus a 40 MW battery holds a fully synchronized AI campus to 5 MW/s" width="816">

**Two ways in:**
- **Short version:** [one workload, three scenarios, battery check for flicker and capacity](docs/simple_study.md).
- **Full study:** this page, with six figures, the decision and comparison tables, and a reproducibility appendix.

How much does a utility see when thousands of GPUs change power together? This study uses measured
GPU workload traces to estimate the one-second voltage change at the point of interconnection (POI).
It then tests whether staggering jobs, smoothing UPS input power or dispatching a battery keeps
utility import within a stated ramp target.

*Audience: utility interconnection engineers and data center electrical design leads. Every campus
rating, control setting and the 5 MW/s ramp target are **study assumptions**, not design values or
requirements. Built 2026-12-23 from commit `244f16b`; every number below is generated from saved
results by `src/build_report.py`.*

---

## 1. Engineering summary

**Decision.** For each utility fault level tested, this table gives the simplest option that keeps
one-second utility import within **5 MW/s** (illustrative target) in at least
95% of 100 Monte Carlo realizations of a synchronized training campus. Options are tried
in this order: staggering, UPS smoothing, BESS, staggering + BESS, UPS + BESS. Within each, the
smallest setting that passes is chosen.

| Fault level, MVA | Case | Simplest passing option (share passing) | Remaining ΔV, % (unmitigated) | Buffer | Fails when | Smallest passing BESS at ≤ 4 C |
|---|---|---|---|---|---|---|
| 500 | 50 % sync, 1 job/hall | **BESS 40 MW/0.1 MWh** (99%) | 1.37 / 1.96 (from 3.57 / 5.21) | BESS 40 MW / 0.1 MWh (400 C) | 1/100 realizations miss, by up to 1.2 s (peak 18.1 MW/s); 0% at the MW rating, 100% at an SOC limit | BESS 40 MW/10 MWh |
| 500 | 100 % sync, 1 job/hall | **Stagger 1 s + BESS 40 MW/0.5 MWh** (100%) | 0.85 / 0.96 (from 6.72 / 8.55) | BESS 40 MW / 0.5 MWh (80 C) + stagger (jobs finish ≤ 9 s later) | no failing realization in 100 | Stagger 1 s + BESS 40 MW/10 MWh |
| 500 | 50 % sync, 16 jobs/hall | **Stagger 2 s** (95%) | 0.43 / 0.81 (from 3.57 / 4.83) | none (jobs finish ≤ 18 s later) | 5/100 realizations miss, by up to 0.6 s (peak 5.7 MW/s) | BESS 40 MW/10 MWh |
| 2,000 | 50 % sync, 1 job/hall | **BESS 40 MW/0.1 MWh** (99%) | 0.25 / 0.35 (from 0.56 / 0.80) | BESS 40 MW / 0.1 MWh (400 C) | 1/100 realizations miss, by up to 1.2 s (peak 18.1 MW/s); 0% at the MW rating, 100% at an SOC limit | BESS 40 MW/10 MWh |
| 2,000 | 100 % sync, 1 job/hall | **Stagger 1 s + BESS 40 MW/0.5 MWh** (100%) | 0.13 / 0.13 (from 1.05 / 1.39) | BESS 40 MW / 0.5 MWh (80 C) + stagger (jobs finish ≤ 9 s later) | no failing realization in 100 | Stagger 1 s + BESS 40 MW/10 MWh |
| 2,000 | 50 % sync, 16 jobs/hall | **Stagger 2 s** (95%) | 0.06 / 0.12 (from 0.56 / 0.75) | none (jobs finish ≤ 18 s later) | 5/100 realizations miss, by up to 0.6 s (peak 5.7 MW/s) | BESS 40 MW/10 MWh |

*Remaining ΔV is the 1-s POI voltage change after the option: median p99 / P95 of the maximum, in % of
nominal. "Fails when" describes the realizations the option still misses.*

**Which cases warrant mitigation.** Without mitigation, the median p99 one-second import ramp exceeds 5 MW/s for **training** at 25 % synchronization or more (and from 0 % with 1 job/hall), and for **inference** at 50 % synchronization or more. The import ramp barely
depends on fault level: the campus draws the same power on any grid, so the same option passes at
500 MVA and 2,000 MVA. These options also apply at 1,000 and 5,000 MVA, but this report gives their remaining
voltage variation only at the two fault levels simulated. **At 300 MVA (short-circuit ratio ≈ 2.5) a
fixed capacitor cannot hold voltage within limits,** so dynamic reactive support is needed before any
of these options is meaningful.

**Largest observed one-second POI voltage change, no mitigation** (all 15,000 baseline runs):

| Fault level, MVA | Largest 1-s ΔV, % | P95 of per-run maximum, % | Runs flagged (out of band or non-converged) |
|---|---|---|---|
| 300 | 22.62 | 17.16 | 31% (treat as indicative only) |
| 500 | 8.50 | 6.52 | 0% |
| 1,000 | 3.17 | 2.41 | 0% |
| 2,000 | 1.38 | 1.04 | 0% |
| 5,000 | 0.50 | 0.38 | 0% |

**Key findings**

1. **Fault level sets the voltage impact; synchronization and diversity set the ramp.** For fully
   synchronized training, the median p99 one-second voltage change is 0.20 % at
   5,000 MVA, 1.26 % at 1,000 MVA and 3.66 % at 500 MVA.
2. **Independent jobs per hall matter as much as the synchronized share.** With no synchronization,
   splitting each hall among 16 independent jobs instead of one cuts the training voltage change
   4.3× (≈ √16).
3. **Synchronized job start and stop, not the training cycle, sets the battery size.** A synchronized
   start or stop is a 67 MW step (P95). No BESS alone within the brief's 5–40 MW range
   passes at 100 % synchronization. Staggering each hall by 1 s first cuts the requirement to
   26 MW, and then 40 MW passes in every realization.
4. **Scheduling is the cheapest lever, with one caveat.** Phase staggering of 1–2 s per hall (jobs
   finish 9–18 s later) gives the largest cut in voltage change and median time above target of any
   single control, with no hardware. On its own it passes only with diverse halls. The stagger step must
   avoid multiples of half the ~10 s training cycle.
5. **Ramp buffering needs high power and little energy.** The cheapest passing batteries run at
   80–400 C. At a typical lithium-ion rating (≤ 4 C) the answer is 40 MW / 10 MWh, far
   more energy than the ramp target needs.

---

## 2. System and data

![Figure 1](figures/fig1_oneline.png)

**Figure 1.** Campus one-line with measurement points (blue) and control boundaries (dashed).

**Electrical model** (`model/campus.dss`, solved as successive DSS-Python snapshots):

| Element | Study assumption |
|---|---|
| Utility | 60 Hz Thévenin source, 1.0 pu open circuit, X/R = 10, three-phase fault level 300, 500, 1,000, 2,000 or 5,000 MVA at the POI |
| Transformer T1 | 150 MVA, 115/34.5 kV, Z = 10 %, R = 0.5 %, fixed tap, no-load losses neglected |
| UPS input | IT demand (ten 10 MW halls aggregated), 0.99 PF lag, constant P and Q within 0.9–1.1 pu |
| Facility overhead | 20 MW at 0.98 PF lag, fixed over the short windows; includes assumed conversion losses |
| BESS | 34.5 kV bus, unity PF, positive = discharge; SOC, efficiency and limits in the controller |
| Shunt capacitor | Fixed per fault level so the POI is 1.00 pu at 105 MW (85 MW IT + 20 MW auxiliaries): 300 MVA → 52.9 MVAr, 500 MVA → 44.8 MVAr, 1,000 MVA → 39.2 MVAr, 2,000 MVA → 36.5 MVAr, 5,000 MVA → 34.9 MVAr |
| Measurement | Utility import at the T1 115 kV terminal, positive into the campus |

The capacitor is not in the brief. It was added because, at the 120 MW design point with a fixed tap
and no reactive support, the 300 and 500 MVA cases fall below the constant-power band (POI
0.81 and 0.88 pu), and the constant-P,Q loads would silently switch to constant impedance. Sizing at
mean load (measured mean IT demand is 84–90 % of the reference) keeps 500 MVA and stronger grids in
band and leaves the workload-driven changes intact.

**What was measured, scaled and assumed**

| Item | Source and treatment |
|---|---|
| Measured traces | NLR *Dataset of Generative AI Workload Power Profiles* v2 (Kestrel HPC), DOI [10.7799/3025227](https://doi.org/10.7799/3025227). GPU (NVML) + CPU (RAPL) power per node; 4 GPUs per node |
| Training | 41 jobs: Llama 2 70B LoRA (21) and Stable Diffusion (20) on 2–16 nodes, 54.8 h in total, native 0.2 s |
| Inference | 200 Llama 3 70B online request-rate runs (~180 s each, single node), native 0.1 s; 2 Hz low-pass, then 5 Hz |
| Gaps | All 294 training node logs and 3 inference logs checked. Median interval 0.200 s and 0.100 s; largest gap 0.72 s. No window excluded |
| Scaling | Reference 3.0 kW/node = median per-job peak (range 2.97–3.07 kW); hall MW = 10 MW × (kW/node ÷ 3.0) |
| Not measured | Memory, fans, NICs and PSU losses (GPU + CPU only), so fractional swings are conservative for wall power |
| Comparison only | The dataset's simulated DIPLOEE whole-facility profiles (1-min, one year); Section 3 |

Per-job details are in [Appendix A](#a-case-manifest).

---

## 3. Workload diversity

![Figure 2](figures/milestone2/fig2_workload_diversity.png)

**Figure 2.** One Monte Carlo draw of training and inference under three schedules, on common time and
MW axes. Fully aligned campuses follow a single job; independent halls average many.

**How the campus is assembled.** Each realization draws equal-duration contiguous windows from the
measured pool. Each hall gives a fraction *s* (synchronization) of its 10 MW to one campus-wide,
time-aligned job. The remaining 1 − *s* is split among *m* independently drawn jobs, each with a
random start and a ±2 % time stretch. Draws are shared across *s*, *m* and fault level, so cases
differ only by schedule. Pairwise hall correlation is measured separately; it falls from 1.0 at 100 %
sync to about 0 at 0 % sync.

**Variability that survives aggregation** (training, 1,000 MVA, median over 100 realizations;
mean MW shown so utilization differences are visible):

| Sync | 1 job/hall: mean MW / σ MW / p99 ramp MW/s | 4 jobs/hall: mean MW / σ MW / p99 ramp MW/s | 16 jobs/hall: mean MW / σ MW / p99 ramp MW/s |
|---|---|---|---|
| 0 % | 86.1 / 4.6 / 10.8 | 85.0 / 2.4 / 4.9 | 85.6 / 1.3 / 2.5 |
| 25 % | 85.5 / 4.8 / 10.8 | 85.6 / 3.7 / 6.8 | 86.2 / 3.3 / 6.3 |
| 50 % | 86.1 / 6.9 / 12.9 | 86.9 / 6.5 / 12.3 | 87.4 / 6.5 / 12.0 |
| 75 % | 88.4 / 9.9 / 18.3 | 88.2 / 9.7 / 17.7 | 88.5 / 9.8 / 17.5 |
| 100 % | 89.5 / 13.1 / 23.4 | 89.5 / 13.1 / 23.4 | 89.5 / 13.1 / 23.4 |

**Comparison with the simulated facility profiles.** NLR's DIPLOEE profiles simulate whole-facility
scheduling at 1-minute resolution. Scaled to 100 MW, their 1-minute changes are compared with the
measured-trace campus over the same 60 s interval:

| Profile | Case | Mean MW | p99 \|ΔP\| over 1 min, MW | Max \|ΔP\| over 1 min, MW | Native resolution |
|---|---|---|---|---|---|
| Simulated colocation (DIPLOEE), 1-min | 20% utilization | 23.8 | 0.6 | 1.6 | 1 min |
| Simulated colocation (DIPLOEE), 1-min | 40% utilization | 35.6 | 0.9 | 2.6 | 1 min |
| Simulated colocation (DIPLOEE), 1-min | 60% utilization | 47.4 | 1.0 | 2.4 | 1 min |
| Simulated colocation (DIPLOEE), 1-min | 80% utilization | 59.1 | 1.1 | 2.1 | 1 min |
| Measured-trace campus (training), 60 s change | 0% sync, 16 jobs/hall | 86.7 | 4.6 | 8.3 | 0.2 s |
| Measured-trace campus (training), 60 s change | 0% sync, 1 job/hall | 87.2 | 18.6 | 40.7 | 0.2 s |
| Measured-trace campus (training), 60 s change | 100% sync, 1 job/hall | 88.1 | 73.9 | 79.5 | 0.2 s |

**The simulated profiles show far smaller one-minute changes** (at most a few MW on 100 MW) than
even the most diverse measured-trace campus. They schedule thousands of jobs a day across the
facility, and each sample is a one-minute average. That puts them at the highly diverse end of the
jobs-per-hall axis, and their lower utilization (24–59 MW mean) adds to the gap. **At 1-minute
resolution they cannot show the ~10 s training cycle or the one-second job start and stop steps that
drive the ramp and voltage results here.** Those come only from the measured 100–200 ms traces.
(The measured-trace rows are point-to-point changes over 60 s; the simulated rows are differences
between one-minute averages.)

---

## 4. Grid response

![Figure 3](figures/milestone2/fig3_dv_heatmaps.png)

**Figure 3.** p99 one-second POI voltage change by synchronization and fault level, for 1, 4 and
16 independent jobs per hall. Bold is the median of 100 realizations; small is the range.
Hatched cells keep failures visible: ⚑ is the share of realizations with steps outside the
constant-P,Q band, ✕ the share with non-converged steps.

**Base case (one independent job per hall): median p99 one-second POI voltage change, %**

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

- **Voltage change scales with 1/fault level from 5,000 to 1,000 MVA, then faster than that.**
  Weak-grid nonlinearity grows as the short-circuit ratio falls.
- **300 MVA:** 920 of 3,000 runs left the constant-P,Q band (mostly overvoltage in light-load
  windows with the fixed capacitor) and 245 had non-converged steps. Treat these cells as
  "dynamic reactive support needed", not as voltage estimates.
- **The 100 % row is identical for every *m*.** With full synchronization no independent capacity is
  left to split, which is a built-in consistency check.
- **Medians are less stable than P95.** The p99 of a window is bimodal (it either catches a job start or
  stop, or not). The P95 across realizations converges within 2 % by 100 realizations; the median
  moves ±5–20 %. Use P95 for design ([milestone 2 note](docs/milestone2.md#5-checks)).

---

## 5. Recurring demand

![Figure 4](figures/milestone2/fig4_spectra.png)

**Figure 4.** Welch power spectra (60 s Hann segments, 50 % overlap, mean removed, ≤ 2 Hz,
**0.017 Hz resolution**) of IT demand and POI import at 1,000 MVA. Each line is the mean of
100 realizations.

| Workload | Largest recurring peaks (100 % sync) | Source |
|---|---|---|
| Training | 0.15 Hz (6.7 s); 0.23 Hz (4.3 s); 0.30 Hz (3.3 s); 0.38 Hz (2.6 s) | Harmonics of the Llama 2 LoRA 10.3 s cycle (0.097 Hz) and the Stable Diffusion ≈ 13 s cycle (0.077 Hz) |
| Inference | 1.33 Hz (small hump) | Broadband; no strong periodic component |

**The utility sees every workload cycle.** POI import spectral density equals IT demand spectral density
× 1.00–1.04; the transformer does not filter anything, and only the change in losses adds to it.
Synchronized training puts 25–80× more spectral density at these frequencies than synchronized
inference. At 0 % sync, one job per hall, the density falls about 10×.

---

## 6. Mitigation

![Figure 5](figures/milestone3/fig5_event_controls.png)

**Figure 5.** The largest untreated one-second import ramp (500 MVA, 100 % sync, 1 job/hall, realization
61), with the time window held fixed for every control and extended 200 s to show recovery.
Panels: utility import, POI voltage, buffer power and stored energy change.

| Control | What it does in this event |
|---|---|
| Stagger 1 s/hall | Splits each synchronized edge into ten smaller edges. No buffer; jobs finish 9 s later |
| UPS smoothing, τ = 2 s | Exponential import with no hard ramp limit. The UPS batteries supply up to ~50 MW for a few seconds (hypothetical capability) |
| BESS 20 MW / 1 MWh | Holds the import ramp until the converter saturates at 20 MW, then import follows the load; the target is missed |
| Stagger + BESS | Import stays on a controlled ramp well inside the converter rating |
| Recovery | Recharge is capped at 20 % of rating and stays inside the ramp target, so it creates no second ramp |

**Comparison table:** every control family on the same 100 realizations, 500 MVA, 100 % sync, 1 job/hall (ΔV also at 2,000 MVA).

| Control | Share passing | Seconds above target in 600 s (median / P95) | P95 peak ramp, MW/s | Median p99 ΔV, %: 500 / 2,000 MVA | Buffer |
|---|---|---|---|---|---|
| No mitigation | 0% | 132 / 169 | 67.7 | 6.72 / 1.05 | – |
| Stagger 1 s | 19% | 38 / 115 | 7.7 | 1.15 / 0.16 | jobs ≤ 9 s later |
| Stagger 2 s | 18% | 11 / 43 | 9.0 | 0.74 / 0.11 | jobs ≤ 18 s later |
| Stagger 5 s | 14% | 11 / 84 | 19.8 | 0.86 / 0.12 | jobs ≤ 45 s later |
| UPS τ=2 s | 0% | 84 / 167 | 23.8 | 2.55 / 0.41 | UPS 52 MW / 42 kWh |
| UPS τ=5 s | 13% | 26 / 71 | 12.0 | 1.35 / 0.20 | UPS 63 MW / 101 kWh |
| BESS 20 MW/1 MWh | 2% | 25 / 133 | 51.9 | 5.11 / 0.86 | 20 MW / 1 MWh (20 C); end SOC 48% |
| BESS 40 MW/10 MWh | 19% | 17 / 61 | 31.6 | 3.50 / 0.60 | 40 MW / 10 MWh (4 C); end SOC 50% |
| Stagger 1 s + BESS 20 MW/1 MWh | 75% | 0 / 7 | 7.5 | 0.87 / 0.13 | 20 MW / 1 MWh (20 C); end SOC 50% |
| Stagger 1 s + BESS 40 MW/0.5 MWh | 100% | 0 / 0 | 4.8 | 0.85 / 0.13 | 40 MW / 0.5 MWh (80 C); end SOC 50% |
| UPS τ=1 s + BESS 40 MW/10 MWh | 58% | 0 / 16 | 15.2 | 1.62 / 0.29 | 40 MW / 10 MWh (4 C); end SOC 51% |

---

## 7. Sizing and limits

![Figure 6](figures/milestone3/fig6_bess_sizing.png)

**Figure 6.** BESS converter MW versus usable MWh, colored by P95 seconds above the 5 MW/s
target. A green ring marks a pass; the star or arrow marks the ideal P95 requirement; gray shading marks
C-rates above 4.

**Ideal buffer requirement** (no power or energy limits; largest single charge or discharge
excursion; the same at every fault level):

| Case | BESS sees | Power, MW (median / P95) | Usable energy, kWh (median / P95) | C-rate at P95 |
|---|---|---|---|---|
| 50 % sync, 1 job/hall | campus load | 29.0 / 33.3 | 40 / 81 | 329 |
| 50 % sync, 1 job/hall | after 1 s stagger | 4.2 / 6.3 | 3 / 10 | 506 |
| 50 % sync, 1 job/hall | after UPS τ = 1 s | 14.6 / 21.0 | 26 / 56 | 297 |
| 50 % sync, 16 jobs/hall | campus load | 27.3 / 31.1 | 36 / 72 | 344 |
| 50 % sync, 16 jobs/hall | after 1 s stagger | 0.0 / 0.4 | 0 / 0 | – |
| 50 % sync, 16 jobs/hall | after UPS τ = 1 s | 13.0 / 19.6 | 24 / 52 | 299 |
| 100 % sync, 1 job/hall | campus load | 59.7 / 66.7 | 127 / 289 | 185 |
| 100 % sync, 1 job/hall | after 1 s stagger | 8.4 / 25.7 | 21 / 106 | 194 |
| 100 % sync, 1 job/hall | after UPS τ = 1 s | 37.3 / 52.1 | 107 / 251 | 166 |

**When the controller runs out**

- **Power, at 100 % synchronization.** A synchronized job start or stop needs about 67 MW
  (P95). No tested BESS alone passes (best: 19% of realizations), and adding MWh does not
  help.
- **Energy, only at the smallest sizes.** Single excursions need tens to a few hundred kWh. A
  0.1 MWh unit (80 kWh usable) passes 99% of realizations at 50 % sync; its misses hit an
  SOC limit.
- **Recharge.** Median ending SOC is 49.8%–52.2% for every passing BESS case. Each
  buffer is accounted separately; UPS energy is reported, not netted against the BESS.
- **Upstream controls cut the battery needed.** A 1 s stagger cuts the P95 ideal power from
  67 to 26 MW at 100 % sync. UPS smoothing at τ = 1 s cuts it to
  52 MW ([milestone 3 note](docs/milestone3.md)).

**Scope limits.** This is a quasi-static study of voltage and demand variation. It does not establish
frequency stability, converter interactions, harmonic distortion or flicker compliance. Windows of
170–600 s support event-level sizing only; sustained operation needs longer traces with repeated
recharge cycles. UPS smoothing is hypothetical until vendor limits are known. No cost ranking is made
because there is no equipment or operating cost data.

---

## Appendix

### A. Case manifest

**Studies**

| Study | Workloads | Cases | Realizations | Window | Network runs |
|---|---|---|---|---|---|
| Milestone 1 | 1 LoRA training job (10742842) | aligned vs staggered, 1,000 MVA | 1 | 34.6 min | 2 |
| Milestone 2 (baseline) | training, inference | 5 sync × 3 jobs/hall × 5 fault levels | 100 per case | 170 s | 15,000 |
| Milestone 3 (mitigation) | training | 3 cases × 2 fault levels × 72 control variants | 100 per case | 600 s | 43,200 |

**Configuration** (`cases.toml`)

| Section | Key | Value |
|---|---|---|
| [network] | fault_mva | `[300, 500, 1000, 2000, 5000]` |
| [network] | x_r | `10.0` |
| [network] | v_poi_kv | `115.0` |
| [network] | vmin_pu | `0.9` |
| [network] | vmax_pu | `1.1` |
| [network] | aux_mw | `20.0` |
| [network] | cap_ref_it_mw | `85.0` |
| [network] | cap_v_poi_target_pu | `1.0` |
| [scaling] | p_ref_kw_per_node | `3.0` |
| [scaling] | halls | `10` |
| [scaling] | hall_mw | `10.0` |
| [metrics] | ramp_target_mw_s | `5.0` |
| [metrics] | window_s | `1.0` |
| [milestone2] | workloads | `['training', 'inference']` |
| [milestone2] | sync_pct | `[0, 25, 50, 75, 100]` |
| [milestone2] | jobs_per_hall | `[1, 4, 16]` |
| [milestone2] | realizations | `100` |
| [milestone2] | window_s | `170.0` |
| [milestone2] | dt_s | `0.2` |
| [milestone2] | lowpass_hz | `2.0` |
| [milestone2] | time_stretch | `0.02` |
| [milestone2] | welch_segment_s | `60.0` |
| [milestone2] | spectrum_max_hz | `2.0` |
| [milestone2] | convergence_realizations | `500` |
| [milestone3] | workload | `training` |
| [milestone3] | fault_mva | `[500, 2000]` |
| [milestone3] | cases | `[[50, 1], [100, 1], [50, 16]]` |
| [milestone3] | realizations | `100` |
| [milestone3] | window_s | `600.0` |
| [milestone3] | lead_s | `60.0` |
| [milestone3] | stagger_step_s | `[0.5, 1.0, 2.0, 5.0]` |
| [milestone3] | ups_tau_s | `[0.5, 1.0, 2.0, 5.0]` |
| [milestone3] | bess_mw | `[5, 10, 20, 40]` |
| [milestone3] | bess_mwh | `[0.1, 0.5, 1.0, 5.0, 10.0]` |
| [milestone3] | rte | `0.9` |
| [milestone3] | soc0 | `0.5` |
| [milestone3] | soc_min | `0.1` |
| [milestone3] | soc_max | `0.9` |
| [milestone3] | margin | `0.95` |
| [milestone3] | recharge_gain | `0.5` |
| [milestone3] | recharge_cap | `0.2` |
| [milestone3] | combo_stagger_step_s | `1.0` |
| [milestone3] | combo_ups_tau_s | `1.0` |
| [milestone3] | pass_share | `0.95` |
| [milestone3] | c_rate_typical_max | `4.0` |
| [milestone3] | fig5 | `[500, 100, 1]` |
| [milestone3] | fig5_bess | `[20, 1.0]` |

**Training jobs** (pool for all training cases; reference 3.0 kW/node for every job; units: W
summed over GPU + CPU of all nodes in the job)

| Model | Nodes | Slurm job | Duration, min | Sample interval, s | Largest raw gap, s | Peak, kW/node | Mean, kW/node |
|---|---|---|---|---|---|---|---|
| Llama 2 70B LoRA | 2 | 10742795 | 88.7 | 0.2 | 0.58 | 3.07 | 2.63 |
| Llama 2 70B LoRA | 2 | 10742796 | 97.2 | 0.2 | 0.55 | 3.06 | 2.64 |
| Llama 2 70B LoRA | 2 | 10742797 | 88.5 | 0.2 | 0.72 | 3.06 | 2.64 |
| Llama 2 70B LoRA | 2 | 10742798 | 88.6 | 0.2 | 0.65 | 3.06 | 2.61 |
| Llama 2 70B LoRA | 2 | 10742800 | 88.6 | 0.2 | 0.57 | 3.07 | 2.63 |
| Llama 2 70B LoRA | 4 | 10742829 | 57.6 | 0.2 | 0.50 | 3.06 | 2.56 |
| Llama 2 70B LoRA | 4 | 10742831 | 56.5 | 0.2 | 0.42 | 3.04 | 2.59 |
| Llama 2 70B LoRA | 4 | 10742832 | 55.8 | 0.2 | 0.41 | 3.03 | 2.62 |
| Llama 2 70B LoRA | 4 | 10742833 | 48.0 | 0.2 | 0.55 | 3.04 | 2.54 |
| Llama 2 70B LoRA | 4 | 10742834 | 67.4 | 0.2 | 0.49 | 3.02 | 2.57 |
| Llama 2 70B LoRA | 8 | 10742766 | 34.6 | 0.2 | 0.25 | 3.03 | 2.45 |
| Llama 2 70B LoRA | 8 | 10742817 | 42.4 | 0.2 | 0.39 | 3.03 | 2.47 |
| Llama 2 70B LoRA | 8 | 10742818 | 38.4 | 0.2 | 0.27 | 3.03 | 2.47 |
| Llama 2 70B LoRA | 8 | 10742819 | 38.5 | 0.2 | 0.39 | 3.03 | 2.47 |
| Llama 2 70B LoRA | 8 | 10742820 | 42.3 | 0.2 | 0.29 | 3.03 | 2.49 |
| Llama 2 70B LoRA | 8 | 10742821 | 38.4 | 0.2 | 0.34 | 3.03 | 2.47 |
| Llama 2 70B LoRA | 16 | 10742842 | 34.6 | 0.2 | 0.54 | 3.03 | 2.39 |
| Llama 2 70B LoRA | 16 | 10742843 | 34.3 | 0.2 | 0.55 | 3.02 | 2.41 |
| Llama 2 70B LoRA | 16 | 10742844 | 34.5 | 0.2 | 0.54 | 3.03 | 2.40 |
| Llama 2 70B LoRA | 16 | 10742845 | 34.9 | 0.2 | 0.39 | 3.02 | 2.38 |
| Llama 2 70B LoRA | 16 | 10742846 | 33.9 | 0.2 | 0.40 | 3.02 | 2.42 |
| Stable Diffusion | 2 | 10742951 | 212.6 | 0.2 | 0.42 | 3.01 | 2.63 |
| Stable Diffusion | 2 | 10742971 | 209.6 | 0.2 | 0.45 | 3.02 | 2.67 |
| Stable Diffusion | 2 | 10742974 | 210.6 | 0.2 | 0.36 | 3.02 | 2.66 |
| Stable Diffusion | 2 | 10742976 | 251.7 | 0.2 | 0.48 | 3.01 | 2.66 |
| Stable Diffusion | 2 | 10742977 | 209.5 | 0.2 | 0.36 | 3.00 | 2.66 |
| Stable Diffusion | 2 | 10742978 | 167.6 | 0.2 | 0.29 | 3.01 | 2.67 |
| Stable Diffusion | 4 | 10742981 | 121.7 | 0.2 | 0.30 | 2.98 | 2.09 |
| Stable Diffusion | 4 | 10742982 | 93.9 | 0.2 | 0.25 | 2.98 | 2.47 |
| Stable Diffusion | 4 | 10742983 | 93.5 | 0.2 | 0.30 | 2.99 | 2.48 |
| Stable Diffusion | 4 | 10742986 | 94.4 | 0.2 | 0.25 | 2.99 | 2.46 |
| Stable Diffusion | 4 | 10742988 | 93.1 | 0.2 | 0.32 | 2.98 | 2.48 |
| Stable Diffusion | 8 | 10742992 | 64.9 | 0.2 | 0.30 | 2.98 | 2.02 |
| Stable Diffusion | 8 | 10742993 | 64.9 | 0.2 | 0.29 | 2.97 | 2.01 |
| Stable Diffusion | 8 | 10742994 | 50.3 | 0.2 | 0.30 | 3.00 | 2.38 |
| Stable Diffusion | 8 | 10742995 | 49.2 | 0.2 | 0.36 | 2.98 | 2.42 |
| Stable Diffusion | 8 | 10742996 | 51.1 | 0.2 | 0.25 | 2.98 | 2.36 |
| Stable Diffusion | 16 | 10743000 | 23.4 | 0.2 | 0.38 | 2.97 | 2.23 |
| Stable Diffusion | 16 | 10743001 | 30.2 | 0.2 | 0.25 | 2.97 | 1.89 |
| Stable Diffusion | 16 | 10743003 | 24.8 | 0.2 | 0.25 | 2.98 | 2.14 |
| Stable Diffusion | 16 | 10743005 | 27.8 | 0.2 | 0.26 | 2.97 | 2.01 |

**Inference runs:** 200 online request-rate runs, ids 000001–000200. Each is ~180 s at 0.1 s; each
run is its own segment, so no window spans the unrecorded gap between runs.

### B. Equations

| Quantity | Definition |
|---|---|
| One-second voltage change | ΔV₁ₛ(t) = 100 · \|V_pu(t) − V_pu(t − 1 s)\|, % of nominal; reported as p99 and maximum per run |
| Import ramp | R(t) = [P_import(t) − P_import(t − 1 s)] / 1 s; seconds above target = Σ 𝟙(\|R\| > 5) · Δt |
| Thévenin impedance | \|Z\| = kV² / MVA_sc, R = \|Z\| / √(1 + (X/R)²), X = R · (X/R) |
| Linear voltage estimate (brief) | ΔV_pu ≈ −(R ΔP + X ΔQ) / V_LL², with ohms, three-phase MW and MVAr and kV |
| Exact two-bus voltage | E²V² = (V² + a)² + b², a = RP + XQ, b = XP − RQ (per unit) |
| Operating-point estimate | dV = −[(V² + a) da + b db] / (V [2(V² + a) − E²]); reduces to the brief's formula at no load |
| Spectrum | Welch, Hann, 60 s segments, 50 % overlap, constant detrend, density scaling (MW²/Hz), f ≤ 2 Hz |
| UPS smoothing | y[k] = y[k−1] + Δt/(τ + Δt) · (x[k] − y[k−1]); buffer = IT − UPS input; energy = −Σ buffer · Δt |
| BESS limiter | g[k] = g[k−1] + clip(d[k] − g[k−1], ±0.95 · R_target · Δt), d = load − P_rec; P_BESS = load − g, clipped by MW rating and SOC |
| Recharge | P_rec = clip(0.5 · P_rated · (SOC − 0.5), ±0.2 · P_rated) |
| Efficiency | η_c = η_d = √0.90; E[k] = E[k−1] − (P/η_d if P > 0 else P · η_c) · Δt |
| Ideal energy | Largest same-sign excursion of the unconstrained limiter; nameplate = max(discharge/0.4, charge/0.4) |

### C. Checks

| Check | Where | Result |
|---|---|---|
| Constant load gives constant voltage and import | tests/test_campus_model.py | ≤ 1e-10 pu, ≤ 1 W over 20 solves |
| Power balance: import + BESS = UPS + aux + losses | milestones 1 and 3 | ≤ 2e-7 MW at every step |
| Light-load step vs ΔV ≈ −(RΔP + XΔQ)/V² | tests, milestone 1 | within 1 % at all five fault levels |
| Design-load deviation explained | milestone 1 | brief formula slope 1.38; operating-point estimate slope 1.0000 |
| Exact two-bus solution vs OpenDSS | milestone 1 | 7e-16 pu |
| Known sinusoid through Welch | tests/test_spectra_filters.py | peak within ½ bin; ∫PSD = A²/2 within 5 % |
| UPS filter attenuation | tests/test_spectra_filters.py | within 3 % of 1/√(1 + (2πfτ)²), τ = 0.5–5 s |
| Anti-alias filter (10 → 5 Hz) | tests/test_spectra_filters.py | 0.1 Hz passes within 1 %; 3 Hz below 25 % |
| Battery energy balance with 90 % RTE and SOC bounds | tests/test_controls.py | to 1e-12 MWh |
| Ideal single-excursion energy | tests/test_controls.py | within 5 % of ΔP²/(2R); real BESS at 1.05× never SOC-limited |
| Target judged at the POI after losses | milestone 3 | 1,800 ideal runs: peak 4.80 MW/s |
| Capacitor sizing | tests/test_campus_model.py | POI = 1.0000 ± 1e-4 pu at reference load |
| Monte Carlo convergence | milestone 2 | P95 within 2 % of N = 500 at N = 100 |
| Raw data gaps | all raw logs | largest 0.72 s; no window excluded |
| Non-converged runs | milestones 2–3 | 245 of 15,000 baseline runs (all at 300 MVA); 0 in mitigation |
| Runs outside constant-P,Q band | milestones 2–3 | 923 baseline (300 and 500 MVA); 13 mitigation (500 MVA, light-load overvoltage) |
| Full test suite | uv run pytest | 44 passed |

### D. Exclusions and deviations from the brief

| Item | Treatment and reason |
|---|---|
| Fixed 34.5 kV capacitor | Added: without it the 300 and 500 MVA design points fall outside the constant-P,Q band |
| Monte Carlo instead of 5 seeds | 100 realizations per combination (a superset of five seeds); median, range and P95 reported; independent jobs per hall *m* added as a study axis |
| Window length | 170 s in the baseline so inference windows never span gaps between runs; 600 s for training-only mitigation, to show recharge and recovery |
| Offline inference | Excluded: drops to ~0.75 kW/node at every benchmark run boundary appear to come from the benchmark harness, not from serving load |
| Simulated facility profiles | Used only as a 1-minute comparison (Section 3), never mixed with measured traces |
| 300 MVA | Reported, but flagged as outside what passive compensation can hold; no mitigation sizing |
| C-rate | Not enforced; flagged, and the smallest passing BESS at ≤ 4 C reported separately |
| Not assessed | Frequency stability, converter interactions, harmonics, flicker compliance, cost |

### E. Reproduce

```sh
uv sync                                   # Python 3.14.4, packages pinned in uv.lock
scripts/fetch_data.sh                     # NLR dataset v2, SHA-256 checked, ~1 GB (git-ignored)
uv run pytest                             # 44 tests
uv run python src/run_study.py milestone1
uv run python src/run_study.py milestone2 # ~4 min
uv run python src/run_study.py milestone3 # ~6 min on 8 cores
uv run python src/build_milestone1.py && uv run python src/build_milestone2.py && uv run python src/build_milestone3.py
uv run python src/build_report.py         # writes README.md (this page) from report.template.md
uv run python src/simple_study.py         # docs/simple_study.md, ~10 s
```

| Item | Value |
|---|---|
| Engine | DSS C-API Library version 0.14.5 revision 87d85c2622c8281b92255335bc7c09b11191b21d based on OpenDSS SVN 3723 [FPC 3.2.2] (64-bit build) MVMULT INCREMENTAL_Y CONTEXT_API PM 20240329033829 |
| Packages | DSS-Python 0.15.7, NumPy 2.5.5, Polars 2.2.0, SciPy, Matplotlib |
| Data | https://data.nlr.gov/submissions/312 · SHA-256 `dcad6de800fb565d850b163902e2eddae48aabd1ed1c7336f9a1cdaf3012f137` |
| Milestone notes | [Data inventory](docs/data.md) · [Trace diagnostics](docs/load_data.md) · [Milestone 1](docs/milestone1.md) · [Milestone 2](docs/milestone2.md) · [Milestone 3](docs/milestone3.md) |

### F. Sources

- Vercellino et al., "Measurement of Generative AI Workload Power Profiles for Whole-Facility Data
  Center Infrastructure Planning," *Advances in Applied Energy* (2026),
  doi:[10.1016/j.adapen.2026.100320](https://doi.org/10.1016/j.adapen.2026.100320);
  [arXiv:2604.07345](https://arxiv.org/abs/2604.07345).
- NLR, *Dataset of Generative AI Workload Power Profiles*, v2,
  [data.nlr.gov/submissions/312](https://data.nlr.gov/submissions/312),
  DOI [10.7799/3025227](https://doi.org/10.7799/3025227).
- DSS-Extensions, [DSS-Python](https://github.com/dss-extensions/DSS-Python) (DSS C-API engine based on EPRI OpenDSS).
- EPRI, [OpenDSS](https://www.epri.com/pages/sa/opendss).

### G. Repository guide

OpenDSS runs through [DSS-Python](https://github.com/dss-extensions/DSS-Python), which ships the DSS
C-API engine as a native wheel. It runs on macOS (Apple Silicon or Intel) with no Windows, COM or Wine.

| Path | Purpose |
|---|---|
| `cases.toml` | Ratings, trace IDs, seeds, controller settings and thresholds for every study |
| `model/campus.dss` | Source, transformer, loads, capacitor, BESS connection and voltage bases |
| `src/run_study.py`, `src/run_mitigation.py` | Build campus traces, run cases, write Parquet to `results/` |
| `src/simple_study.py` | Simplified study: one job, three scenarios, BESS and flicker check |
| `src/build_*.py` | Render figures and notes from saved results; `build_report.py` writes this page |
| `report.template.md` | Narrative and placeholders for this page; edit this, not `README.md` |
| `docs/` | [Project brief](docs/brief.md), [data inventory](docs/data.md), [trace diagnostics](docs/load_data.md), [milestone 1](docs/milestone1.md), [2](docs/milestone2.md), [3](docs/milestone3.md), [simplified study](docs/simple_study.md) |
| `figures/` | Committed PNGs referenced by this page and the notes |
| `data/raw/`, `results/` | Dataset download and intermediate results (git-ignored, regenerable) |

**License.** Code and documentation are [MIT](LICENSE). The NLR dataset is not redistributed here.
`scripts/fetch_data.sh` downloads it under its own terms
([data.nlr.gov/submissions/312](https://data.nlr.gov/submissions/312)).

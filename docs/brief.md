# Project brief: Grid impact of synchronized AI workloads

100 MW IT campus · 115 kV utility interconnection

How much does a utility see when thousands of GPUs change power together? Use measured
workload traces to estimate the voltage change at the point of interconnection (POI), then
test whether staggering jobs, smoothing UPS input power, or dispatching a battery reduces it.

**Decision for the reader.** For a given utility fault level, identify the simplest tested
option that meets a stated import ramp target. Report the remaining voltage variation, the
required buffer in MW and MWh, and the conditions under which that option fails.

## Deliverable

A GitHub-readable `report.md` with six numbered figures, a comparison table and a
reproducibility appendix. All plots are static PNGs in `figures/`, linked with relative paths.
A reader should be able to review the evidence without installing software.

Audience: utility interconnection engineer or data center electrical design lead. All campus
ratings and control settings are study assumptions.

## Report outline

| Section | What the reader should learn | Evidence |
|---|---|---|
| 1. Engineering summary | Which cases warrant mitigation and why? | Decision table and the largest observed one-second voltage change |
| 2. System and data | What was measured, scaled or assumed? | Fig 1. One-line with measurement points and control boundaries |
| 3. Workload diversity | How much variability survives aggregation? | Fig 2. Training and inference on common time and MW axes, aligned vs staggered |
| 4. Grid response | Which combinations of synchronization and source strength matter? | Fig 3. Paired heatmaps of p99 absolute 1 s POI voltage change |
| 5. Recurring demand | Which workload cycles appear in utility import? | Fig 4. Overlaid power spectra for IT demand and POI import in MW²/Hz |
| 6. Mitigation | What does each control do during the same event? | Fig 5. Aligned panels for import, POI voltage, buffer power and stored energy |
| 7. Sizing and limits | When does the controller run out of power or energy? | Fig 6. Battery MW vs usable MWh, colored by seconds above the ramp target |
| Appendix | Can another engineer reproduce the findings? | Case manifest, equations, checks, exclusions and source links |

For Figure 5, select the largest absolute one-second import ramp in the untreated case. Hold
that time window fixed for all controls. Include recovery so the reader can see whether
charging creates a second ramp.

## Electrical model

60 Hz Thévenin source behind an impedance terminating at the 115 kV POI. One transformer to a
34.5 kV bus supplying UPS input and auxiliary load. Battery connected separately to that bus.
Utility import measured at the transformer high-side terminal, positive into the campus.

| Parameter | Starting assumption |
|---|---|
| Utility | 1.0 pu open circuit, X/R 10, 3φ fault levels 300, 500, 1,000, 2,000, 5,000 MVA at POI |
| Transformer | 150 MVA, 115/34.5 kV, 10% impedance, 0.5% resistance, fixed tap |
| IT demand | Ten 10 MW halls, aggregated into one balanced load for the power flow |
| Facility overhead | Fixed 20 MW at 0.98 lagging PF over short windows, incl. assumed conversion losses |
| UPS input | 0.99 lagging PF, constant P and Q at each step within the specified model voltage range |
| BESS | Unity PF, positive MW = discharge, initial SOC 50%, operating range 10–90% |
| Design point | 120 MW at full IT demand before transformer losses. PUE varies at partial load |

Successive DSS-Python snapshot solves. Record POI MW, MVAr and voltage, campus voltage,
transformer MVA and convergence at each step. Flag excursions outside the configured
constant-power range. Check the load model before interpreting low-voltage cases.

## Study sequence

### 1. Build the campus traces

Use the NLR Kestrel dataset and associated paper. Keep measured component traces separate from
the dataset's simulated facility profiles; use the latter as a comparison case.

- Select training and inference jobs with comparable hardware. Record job IDs, duration, units,
  sample interval, gaps and the reference wattage used to scale each trace.
- Retain native 100 or 200 ms samples. For cross-workload comparisons, low-pass filter before
  downsampling 10 Hz traces to 5 Hz. Use equal-duration contiguous windows and exclude gaps.
- Give each hall an independently selected job or start offset. Replace a fraction of each
  hall's capacity with the same time-aligned job. Define that fraction as synchronization and
  measure pairwise correlation separately.
- Compare synchronized and staggered schedules using the same jobs and energy over the analysis
  window. Report mean MW alongside variability.

### 2. Run the unmitigated cases

Start with one training window at 1,000 MVA, staggered then fully aligned. Confirm traces,
signs and voltage response before running the full matrix.

| Variable | Values |
|---|---|
| Workload | Training, inference |
| Synchronized capacity | 0, 25, 50, 75, 100% |
| Source strength | Five fault levels |
| Replication | Five seeded workload selections per combination |

50 combinations, 250 runs. Reuse the same trace selections across utility strengths. Report
median and range across seeds. Keep failed cases visible in the heatmaps.

### 3. Quantify the grid impact

- **Voltage.** 100 × |Vpu(t) − Vpu(t − 1 s)| in percentage points. Report p99, maximum, and
  minimum absolute bus voltage in pu.
- **Import ramp.** Change in POI MW over a rolling 1 s interval / 1 s. Report largest rise and
  drop, p99 magnitude and seconds above target.
- **Spectrum.** SciPy Welch, equal segment lengths in seconds, mean removed, ≤ 2 Hz. Report
  frequency resolution and recurring peaks in both IT and POI power.

### 4. Compare mitigation on matched traces

500 and 2,000 MVA cases with 50% and 100% synchronized training, all five seeds. Illustrative
5 MW/s import target, labelled as a study assumption.

1. **Stagger jobs.** Change start offsets; report any delay to job completion.
2. **Smooth UPS input.** First-order τ = 0.5, 1, 2, 5 s. Integrate (IT output − UPS input) for
   the buffer requirement. Hypothetical capability until vendor limits are known.
3. **BESS ramp limiting.** Ideal power and energy from the ramp-limited trajectory. Replay with
   5, 10, 20, 40 MW converters and 0.1, 0.5, 1, 5, 10 MWh batteries. 90% round-trip
   efficiency, SOC bounds, recharge policy. Check target at POI after losses.
4. **Combine controls.** Does staggering or UPS smoothing reduce required battery power?
   Account for each buffer separately; report ending SOC.

Rank by seconds above target, then show MW vs MWh trade-off for passing cases. Report when no
tested case passes. No cost rankings without equipment and operating cost data.

## Validation and limits

- Constant campus load: voltage and import stay constant after initialization.
- Small known load step: compare POI ΔV with ΔVpu ≈ −(RΔP + XΔQ)/V_LL² (source ohms, 3φ MW
  and MVAr, L-L kV) at light load; explain deviations at higher loading.
- Power balance: import + BESS discharge = UPS input + auxiliaries + transformer losses.
  Battery energy balance separately, incl. efficiency and recovery.
- Known sinusoid through the spectrum calculation and UPS filter: verify peak frequency and
  attenuation before using measured traces.

Quasi-static voltage and demand variation only. Not frequency stability, converter
interactions, harmonics or flicker compliance. Short windows support event-level sizing only.

## Build

DSS-Python (COM-style API on macOS), Polars, NumPy/SciPy, Matplotlib. Keep the engine version
and lockfile with the study.

**First milestone.** Two-case Markdown note: one-line, aligned-vs-staggered training plot,
corresponding POI voltage traces, and the independent voltage check. Expand to the full matrix
once the two cases are reproducible.

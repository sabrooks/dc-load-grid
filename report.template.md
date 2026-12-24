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
requirements. Built {{build_date}} from commit `{{commit}}`; every number below is generated from saved
results by `src/build_report.py`.*

---

## 1. Engineering summary

**Decision.** For each utility fault level tested, this table gives the simplest option that keeps
one-second utility import within **{{target}} MW/s** (illustrative target) in at least
{{pass_share}} of {{m3_n}} Monte Carlo realizations of a synchronized training campus. Options are tried
in this order: staggering, UPS smoothing, BESS, staggering + BESS, UPS + BESS. Within each, the
smallest setting that passes is chosen.

{{table:decision}}

*Remaining ΔV is the 1-s POI voltage change after the option: median p99 / P95 of the maximum, in % of
nominal. "Fails when" describes the realizations the option still misses.*

**Which cases warrant mitigation.** {{mitigation_needed}} The import ramp barely
depends on fault level: the campus draws the same power on any grid, so the same option passes at
{{m3_faults}}. These options also apply at 1,000 and 5,000 MVA, but this report gives their remaining
voltage variation only at the two fault levels simulated. **At 300 MVA (short-circuit ratio ≈ 2.5) a
fixed capacitor cannot hold voltage within limits,** so dynamic reactive support is needed before any
of these options is meaningful.

**Largest observed one-second POI voltage change, no mitigation** (all {{m2_runs}} baseline runs):

{{table:max_dv}}

**Key findings**

1. **Fault level sets the voltage impact; synchronization and diversity set the ramp.** For fully
   synchronized training, the median p99 one-second voltage change is {{dv_tr_100_5000}} % at
   5,000 MVA, {{dv_tr_100_1000}} % at 1,000 MVA and {{dv_tr_100_500}} % at 500 MVA.
2. **Independent jobs per hall matter as much as the synchronized share.** With no synchronization,
   splitting each hall among 16 independent jobs instead of one cuts the training voltage change
   {{m_ratio}}× (≈ √16).
3. **Synchronized job start and stop, not the training cycle, sets the battery size.** A synchronized
   start or stop is a {{ideal_p_100}} MW step (P95). No BESS alone within the brief's 5–40 MW range
   passes at 100 % synchronization. Staggering each hall by 1 s first cuts the requirement to
   {{ideal_p_100_stag}} MW, and then 40 MW passes in every realization.
4. **Scheduling is the cheapest lever, with one caveat.** Phase staggering of 1–2 s per hall (jobs
   finish 9–18 s later) gives the largest cut in voltage change and median time above target of any
   single control, with no hardware. On its own it passes only with diverse halls. The stagger step must
   avoid multiples of half the ~10 s training cycle.
5. **Ramp buffering needs high power and little energy.** The cheapest passing batteries run at
   80–400 C. At a typical lithium-ion rating (≤ {{c_rate_max}} C) the answer is 40 MW / 10 MWh, far
   more energy than the ramp target needs.

---

## 2. System and data

![Figure 1]({{fig1}})

**Figure 1.** Campus one-line with measurement points (blue) and control boundaries (dashed).

**Electrical model** (`model/campus.dss`, solved as successive DSS-Python snapshots):

| Element | Study assumption |
|---|---|
| Utility | 60 Hz Thévenin source, 1.0 pu open circuit, X/R = 10, three-phase fault level 300, 500, 1,000, 2,000 or 5,000 MVA at the POI |
| Transformer T1 | 150 MVA, 115/34.5 kV, Z = 10 %, R = 0.5 %, fixed tap, no-load losses neglected |
| UPS input | IT demand (ten 10 MW halls aggregated), 0.99 PF lag, constant P and Q within {{vmin}}–{{vmax}} pu |
| Facility overhead | 20 MW at 0.98 PF lag, fixed over the short windows; includes assumed conversion losses |
| BESS | 34.5 kV bus, unity PF, positive = discharge; SOC, efficiency and limits in the controller |
| Shunt capacitor | Fixed per fault level so the POI is 1.00 pu at {{cap_ref_mw}} MW (85 MW IT + 20 MW auxiliaries): {{cap_list}} |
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
| Training | {{n_train}} jobs: Llama 2 70B LoRA ({{n_lora}}) and Stable Diffusion ({{n_sd}}) on 2–16 nodes, {{train_hours}} h in total, native 0.2 s |
| Inference | {{n_inf}} Llama 3 70B online request-rate runs (~180 s each, single node), native 0.1 s; 2 Hz low-pass, then 5 Hz |
| Gaps | All {{n_node_logs}} training node logs and 3 inference logs checked. Median interval {{raw_dt_train}} s and {{raw_dt_inf}} s; largest gap {{raw_gap_max}} s. No window excluded |
| Scaling | Reference {{p_ref}} kW/node = median per-job peak (range 2.97–3.07 kW); hall MW = 10 MW × (kW/node ÷ {{p_ref}}) |
| Not measured | Memory, fans, NICs and PSU losses (GPU + CPU only), so fractional swings are conservative for wall power |
| Comparison only | The dataset's simulated DIPLOEE whole-facility profiles (1-min, one year); Section 3 |

Per-job details are in [Appendix A](#a-case-manifest).

---

## 3. Workload diversity

![Figure 2]({{fig2}})

**Figure 2.** One Monte Carlo draw of training and inference under three schedules, on common time and
MW axes. Fully aligned campuses follow a single job; independent halls average many.

**How the campus is assembled.** Each realization draws equal-duration contiguous windows from the
measured pool. Each hall gives a fraction *s* (synchronization) of its 10 MW to one campus-wide,
time-aligned job. The remaining 1 − *s* is split among *m* independently drawn jobs, each with a
random start and a ±2 % time stretch. Draws are shared across *s*, *m* and fault level, so cases
differ only by schedule. Pairwise hall correlation is measured separately; it falls from 1.0 at 100 %
sync to about 0 at 0 % sync.

**Variability that survives aggregation** (training, 1,000 MVA, median over {{m2_n}} realizations;
mean MW shown so utilization differences are visible):

{{table:diversity}}

**Comparison with the simulated facility profiles.** NLR's DIPLOEE profiles simulate whole-facility
scheduling at 1-minute resolution. Scaled to 100 MW, their 1-minute changes are compared with the
measured-trace campus over the same 60 s interval:

{{table:facility}}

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

![Figure 3]({{fig3}})

**Figure 3.** p99 one-second POI voltage change by synchronization and fault level, for 1, 4 and
16 independent jobs per hall. Bold is the median of {{m2_n}} realizations; small is the range.
Hatched cells keep failures visible: ⚑ is the share of realizations with steps outside the
constant-P,Q band, ✕ the share with non-converged steps.

**Base case (one independent job per hall): median p99 one-second POI voltage change, %**

*Training*

{{table:dv_training}}

*Inference*

{{table:dv_inference}}

- **Voltage change scales with 1/fault level from 5,000 to 1,000 MVA, then faster than that.**
  Weak-grid nonlinearity grows as the short-circuit ratio falls.
- **300 MVA:** {{n300_band}} of 3,000 runs left the constant-P,Q band (mostly overvoltage in light-load
  windows with the fixed capacitor) and {{n300_nonconv}} had non-converged steps. Treat these cells as
  "dynamic reactive support needed", not as voltage estimates.
- **The 100 % row is identical for every *m*.** With full synchronization no independent capacity is
  left to split, which is a built-in consistency check.
- **Medians are less stable than P95.** The p99 of a window is bimodal (it either catches a job start or
  stop, or not). The P95 across realizations converges within 2 % by 100 realizations; the median
  moves ±5–20 %. Use P95 for design ([milestone 2 note](docs/milestone2.md#5-checks)).

---

## 5. Recurring demand

![Figure 4]({{fig4}})

**Figure 4.** Welch power spectra (60 s Hann segments, 50 % overlap, mean removed, ≤ 2 Hz,
**{{freq_res}} Hz resolution**) of IT demand and POI import at 1,000 MVA. Each line is the mean of
{{m2_n}} realizations.

| Workload | Largest recurring peaks (100 % sync) | Source |
|---|---|---|
| Training | {{peaks_training}} | Harmonics of the Llama 2 LoRA 10.3 s cycle (0.097 Hz) and the Stable Diffusion ≈ 13 s cycle (0.077 Hz) |
| Inference | {{peaks_inference}} | Broadband; no strong periodic component |

**The utility sees every workload cycle.** POI import spectral density equals IT demand spectral density
× {{psd_ratio}}; the transformer does not filter anything, and only the change in losses adds to it.
Synchronized training puts 25–80× more spectral density at these frequencies than synchronized
inference. At 0 % sync, one job per hall, the density falls about 10×.

---

## 6. Mitigation

![Figure 5]({{fig5}})

**Figure 5.** The largest untreated one-second import ramp ({{fig5_case}}, realization
{{fig5_seed}}), with the time window held fixed for every control and extended 200 s to show recovery.
Panels: utility import, POI voltage, buffer power and stored energy change.

| Control | What it does in this event |
|---|---|
| Stagger 1 s/hall | Splits each synchronized edge into ten smaller edges. No buffer; jobs finish 9 s later |
| UPS smoothing, τ = 2 s | Exponential import with no hard ramp limit. The UPS batteries supply up to ~50 MW for a few seconds (hypothetical capability) |
| BESS 20 MW / 1 MWh | Holds the import ramp until the converter saturates at 20 MW, then import follows the load; the target is missed |
| Stagger + BESS | Import stays on a controlled ramp well inside the converter rating |
| Recovery | Recharge is capped at 20 % of rating and stays inside the ramp target, so it creates no second ramp |

**Comparison table:** every control family on the same {{m3_n}} realizations, {{comp_case}}.

{{table:comparison}}

---

## 7. Sizing and limits

![Figure 6]({{fig6}})

**Figure 6.** BESS converter MW versus usable MWh, colored by P95 seconds above the {{target}} MW/s
target. A green ring marks a pass; the star or arrow marks the ideal P95 requirement; gray shading marks
C-rates above {{c_rate_max}}.

**Ideal buffer requirement** (no power or energy limits; largest single charge or discharge
excursion; the same at every fault level):

{{table:ideal}}

**When the controller runs out**

- **Power, at 100 % synchronization.** A synchronized job start or stop needs about {{ideal_p_100}} MW
  (P95). No tested BESS alone passes (best: {{best_bess_100}} of realizations), and adding MWh does not
  help.
- **Energy, only at the smallest sizes.** Single excursions need tens to a few hundred kWh. A
  0.1 MWh unit (80 kWh usable) passes {{pass_bess40_01}} of realizations at 50 % sync; its misses hit an
  SOC limit.
- **Recharge.** Median ending SOC is {{soc_end_range}} for every passing BESS case. Each
  buffer is accounted separately; UPS energy is reported, not netted against the BESS.
- **Upstream controls cut the battery needed.** A 1 s stagger cuts the P95 ideal power from
  {{ideal_p_100}} to {{ideal_p_100_stag}} MW at 100 % sync. UPS smoothing at τ = 1 s cuts it to
  {{ideal_p_100_ups}} MW ([milestone 3 note](docs/milestone3.md)).

**Scope limits.** This is a quasi-static study of voltage and demand variation. It does not establish
frequency stability, converter interactions, harmonic distortion or flicker compliance. Windows of
170–600 s support event-level sizing only; sustained operation needs longer traces with repeated
recharge cycles. UPS smoothing is hypothetical until vendor limits are known. No cost ranking is made
because there is no equipment or operating cost data.

---

## Appendix

### A. Case manifest

**Studies**

{{table:studies}}

**Configuration** (`cases.toml`)

{{table:config}}

**Training jobs** (pool for all training cases; reference {{p_ref}} kW/node for every job; units: W
summed over GPU + CPU of all nodes in the job)

{{table:jobs}}

**Inference runs:** {{n_inf}} online request-rate runs, ids {{inf_ids}}. Each is ~180 s at 0.1 s; each
run is its own segment, so no window spans the unrecorded gap between runs.

### B. Equations

| Quantity | Definition |
|---|---|
| One-second voltage change | ΔV₁ₛ(t) = 100 · \|V_pu(t) − V_pu(t − 1 s)\|, % of nominal; reported as p99 and maximum per run |
| Import ramp | R(t) = [P_import(t) − P_import(t − 1 s)] / 1 s; seconds above target = Σ 𝟙(\|R\| > {{target}}) · Δt |
| Thévenin impedance | \|Z\| = kV² / MVA_sc, R = \|Z\| / √(1 + (X/R)²), X = R · (X/R) |
| Linear voltage estimate (brief) | ΔV_pu ≈ −(R ΔP + X ΔQ) / V_LL², with ohms, three-phase MW and MVAr and kV |
| Exact two-bus voltage | E²V² = (V² + a)² + b², a = RP + XQ, b = XP − RQ (per unit) |
| Operating-point estimate | dV = −[(V² + a) da + b db] / (V [2(V² + a) − E²]); reduces to the brief's formula at no load |
| Spectrum | Welch, Hann, {{seg_s}} s segments, 50 % overlap, constant detrend, density scaling (MW²/Hz), f ≤ 2 Hz |
| UPS smoothing | y[k] = y[k−1] + Δt/(τ + Δt) · (x[k] − y[k−1]); buffer = IT − UPS input; energy = −Σ buffer · Δt |
| BESS limiter | g[k] = g[k−1] + clip(d[k] − g[k−1], ±0.95 · R_target · Δt), d = load − P_rec; P_BESS = load − g, clipped by MW rating and SOC |
| Recharge | P_rec = clip(0.5 · P_rated · (SOC − 0.5), ±0.2 · P_rated) |
| Efficiency | η_c = η_d = √0.90; E[k] = E[k−1] − (P/η_d if P > 0 else P · η_c) · Δt |
| Ideal energy | Largest same-sign excursion of the unconstrained limiter; nameplate = max(discharge/0.4, charge/0.4) |

### C. Checks

{{table:checks}}

### D. Exclusions and deviations from the brief

| Item | Treatment and reason |
|---|---|
| Fixed 34.5 kV capacitor | Added: without it the 300 and 500 MVA design points fall outside the constant-P,Q band |
| Monte Carlo instead of 5 seeds | 100 realizations per combination (a superset of five seeds); median, range and P95 reported; independent jobs per hall *m* added as a study axis |
| Window length | 170 s in the baseline so inference windows never span gaps between runs; 600 s for training-only mitigation, to show recharge and recovery |
| Offline inference | Excluded: drops to ~0.75 kW/node at every benchmark run boundary appear to come from the benchmark harness, not from serving load |
| Simulated facility profiles | Used only as a 1-minute comparison (Section 3), never mixed with measured traces |
| 300 MVA | Reported, but flagged as outside what passive compensation can hold; no mitigation sizing |
| C-rate | Not enforced; flagged, and the smallest passing BESS at ≤ {{c_rate_max}} C reported separately |
| Not assessed | Frequency stability, converter interactions, harmonics, flicker compliance, cost |

### E. Reproduce

```sh
uv sync                                   # Python {{python}}, packages pinned in uv.lock
scripts/fetch_data.sh                     # NLR dataset v2, SHA-256 checked, ~1 GB (git-ignored)
uv run pytest                             # {{n_tests}} tests
uv run python src/run_study.py milestone1
uv run python src/run_study.py milestone2 # ~4 min
uv run python src/run_study.py milestone3 # ~6 min on 8 cores
uv run python src/build_milestone1.py && uv run python src/build_milestone2.py && uv run python src/build_milestone3.py
uv run python src/build_report.py         # writes README.md (this page) from report.template.md
uv run python src/simple_study.py         # docs/simple_study.md, ~10 s
```

| Item | Value |
|---|---|
| Engine | {{engine}} |
| Packages | DSS-Python {{dss_python}}, NumPy {{numpy}}, Polars {{polars}}, SciPy, Matplotlib |
| Data | {{data_url}} · SHA-256 `{{data_sha}}` |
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

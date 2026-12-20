# Milestone 3: mitigation and sizing

Which control keeps utility import within an illustrative **5 MW/s** one-second ramp target (a study
assumption), and what does it cost in buffer MW and MWh? All five controls are replayed on the same
training traces at **500 and 2,000 MVA**. All ratings and settings are study assumptions. Reproduce with:

```sh
scripts/fetch_data.sh
uv run python src/run_study.py milestone3     # ~6 min on 8 cores: 600 realizations x 64 network runs
uv run python src/build_milestone3.py
```

## Decision table

A control **passes** if utility import, measured at the POI after transformer losses, has 0 s above
5 MW/s in at least 95% of the 100 realizations. Options are tried from simplest to
most complex: staggering, UPS smoothing (hypothetical), BESS, staggering + BESS, UPS + BESS. Within each,
the smallest setting that passes is chosen.

| Fault level, MVA | Case | Untreated P95 s above target | Simplest passing option (share of realizations passing) | Remaining ΔV, %: median p99 / P95 max | Buffer | When it fails | Simpler options | Smallest passing BESS at ≤ 4 C |
|---|---|---|---|---|---|---|---|---|
| 500 | 50 % sync, 1 job/hall | 145 | **bess 40 MW/0.1 MWh** (99%) | 1.37 / 1.96 (was 3.57 / 5.21) | BESS 40 MW / 0.1 MWh nameplate (400 C); ends at 52% SOC (median) | 1/100 realizations miss, by up to 1.2 s (peak 18.1 MW/s); 0% at the MW rating, 100% at an SOC limit | best stagger: stagger 0.5 s passes 0%; best ups: UPS τ=5 s passes 34% | bess 40 MW/10 MWh (100%) |
| 500 | 100 % sync, 1 job/hall | 169 | **stagger+bess 40 MW/0.5 MWh** (100%) | 0.85 / 0.96 (was 6.72 / 8.55) | BESS 40 MW / 0.5 MWh nameplate (80 C); ends at 50% SOC (median); jobs finish up to 9 s later | no failing realization in 100 | best stagger: stagger 1 s passes 19%; best ups: UPS τ=5 s passes 13%; best bess: bess 40 MW/0.1 MWh passes 19% | stagger+bess 40 MW/10 MWh (100%) |
| 500 | 50 % sync, 16 jobs/hall | 130 | **stagger 2 s** (95%) | 0.43 / 0.81 (was 3.57 / 4.83) | none; jobs finish up to 18.0 s later | 5/100 realizations miss, by up to 0.6 s (peak 5.7 MW/s) | best ups: UPS τ=5 s passes 50% | bess 40 MW/10 MWh (100%) |
| 2,000 | 50 % sync, 1 job/hall | 145 | **bess 40 MW/0.1 MWh** (99%) | 0.25 / 0.35 (was 0.56 / 0.80) | BESS 40 MW / 0.1 MWh nameplate (400 C); ends at 52% SOC (median) | 1/100 realizations miss, by up to 1.2 s (peak 18.1 MW/s); 0% at the MW rating, 100% at an SOC limit | best stagger: stagger 0.5 s passes 0%; best ups: UPS τ=5 s passes 35% | bess 40 MW/10 MWh (100%) |
| 2,000 | 100 % sync, 1 job/hall | 169 | **stagger+bess 40 MW/0.5 MWh** (100%) | 0.13 / 0.13 (was 1.05 / 1.39) | BESS 40 MW / 0.5 MWh nameplate (80 C); ends at 50% SOC (median); jobs finish up to 9 s later | no failing realization in 100 | best stagger: stagger 1 s passes 19%; best ups: UPS τ=5 s passes 13%; best bess: bess 40 MW/0.1 MWh passes 19% | stagger+bess 40 MW/10 MWh (100%) |
| 2,000 | 50 % sync, 16 jobs/hall | 130 | **stagger 2 s** (95%) | 0.06 / 0.12 (was 0.56 / 0.75) | none; jobs finish up to 18.0 s later | 5/100 realizations miss, by up to 0.6 s (peak 5.7 MW/s) | best ups: UPS τ=5 s passes 51% | bess 40 MW/10 MWh (100%) |

**Reading the table**

- **The import ramp barely depends on fault level.** The campus draws nearly the same power whatever the
  grid strength, so the same option passes at 500 and 2,000 MVA. Fault level changes the *remaining
  voltage variation*: about 6× higher at 500 MVA than at 2,000 MVA.
- **At 100 % synchronization, the battery must cover the synchronized job start and stop**, about
  60–67 MW in one step. Even 40 MW alone does not pass. A 1 s stagger first cuts the step to a
  P95 of about 26 MW, and then a 40 MW BESS passes in every realization.
- **Staggering alone passes only with diverse halls** (16 jobs/hall, 2 s step). With one job per hall,
  each independent hall still ramps faster than the campus target allows.
- **Longer stagger steps help, up to about 2 s.** At 100 % sync the median time above target falls from
  48 s (0.5 s step) to 38 s (1 s) to 11 s (2 s).
  **A 5 s step is no better at the median (11 s) and worse in the tail.** Its P95 is
  84 s vs 43 s, its P95 peak ramp is 19.8 vs 9.0 MW/s,
  and with 16 jobs/hall it passes in 63% vs 95% of realizations. With 5 s steps,
  halls *h* and *h* + 2 are 10 s apart, about one 10.3 s LoRA cycle, so pairs of halls fall back into
  step. The stagger step should avoid multiples of half the training cycle.
- **Short UPS smoothing can make time above target worse** (median 141 s at τ = 0.5 s vs
  132 s untreated at 100 % sync), even though peak ramps fall. A large step stretched over
  a few seconds is still steeper than 5 MW/s, so it exceeds the target for longer. Only τ ≈ 5 s
  approaches the target.
- **The cheapest passing BESS is often 80–400 C,** far above typical lithium-ion ratings. The last
  column gives the smallest passing BESS at ≤ 4 C: 40 MW / 10 MWh in every case, with energy far
  beyond what the ramp target needs.

## Ideal buffer requirement

From the ramp-limited trajectory with no power or energy limits. Energy is the **largest single charge
or discharge excursion**, i.e. a run of same-sign battery power, including 90 % round-trip
efficiency. Nameplate is set so that excursion fits within 50 % → 10 % or 50 % → 90 % SOC.
The ideal limiter has no recharge, so its *cumulative* energy drifts over a 600 s window. That drift is
not a requirement, because the real controller recharges between excursions. The single-excursion value
is a lower bound; the real-BESS runs in Figure 6 decide pass or fail.

The ideal requirement depends only on campus load, so it is the same at 500 and 2,000 MVA.

| Case | BESS sees | Power, MW (median / P95) | Usable energy, kWh (median / P95) | C-rate at P95 (MW ÷ nameplate MWh) |
|---|---|---|---|---|
| 50 % sync, 1 job/hall | campus load | 29.0 / 33.3 | 40 / 81 | 329 |
| 50 % sync, 1 job/hall | load after 1 s stagger | 4.2 / 6.3 | 3 / 10 | 506 |
| 50 % sync, 1 job/hall | UPS input, τ = 1 s | 14.6 / 21.0 | 26 / 56 | 297 |
| 50 % sync, 16 jobs/hall | campus load | 27.3 / 31.1 | 36 / 72 | 344 |
| 50 % sync, 16 jobs/hall | load after 1 s stagger | 0.0 / 0.4 | 0 / 0 | – |
| 50 % sync, 16 jobs/hall | UPS input, τ = 1 s | 13.0 / 19.6 | 24 / 52 | 299 |
| 100 % sync, 1 job/hall | campus load | 59.7 / 66.7 | 127 / 289 | 185 |
| 100 % sync, 1 job/hall | load after 1 s stagger | 8.4 / 25.7 | 21 / 106 | 194 |
| 100 % sync, 1 job/hall | UPS input, τ = 1 s | 37.3 / 52.1 | 107 / 251 | 166 |

**Ramp-rate buffering is power-dominated.** Typical requirements are tens of MW with only tens to
hundreds of kWh, i.e. C-rates in the hundreds. A lithium-ion BESS sized at a typical 1–4 C rating for
the needed MW will have far more energy than the target requires. Supercapacitors, flywheels or UPS
batteries suit this better. Figure 6 shades C-rates above 4 in gray.

## Figure 5: what each control does during the same event

![Figure 5](../figures/milestone3/fig5_event_controls.png)

The window is fixed on the largest untreated 1-s import ramp (t = 80 s in a 600 s trace),
in the realization with the largest untreated ramp of the 500 MVA, 100 % sync
case. It runs from 40 s before to 200 s after, so recovery is visible.

- **BESS 20 MW:** import ramps at the limit until the converter saturates at 20 MW, then follows the load
  for the rest of each edge, so the target is missed. Recharge after the job ends is capped at 20 % of
  rating and stays below the target ramp: no second ramp.
- **UPS smoothing:** an exponential import with no hard ramp limit. Its time-above-target can be
  *longer* than untreated, because a large step is stretched but still steeper than 5 MW/s.
- **Staggering 1 s:** turns one synchronized edge into ten smaller ones. Adding the BESS then keeps the
  import on a ramp well inside the converter rating.

## Figure 6: BESS power vs energy

![Figure 6](../figures/milestone3/fig6_bess_sizing.png)

At 100 % synchronization the **converter rating** sets the result: undersized units hit their MW limit
at job start and stop. Moving right (more MWh) barely helps. Energy limits only bind at 0.1 MWh. At
50 % synchronization with one job per hall, the independent halls ramp too, so a BESS has to cover
them as well.

![Combinations](../figures/milestone3/m3_combinations.png)

![Upstream controls](../figures/milestone3/m3_upstream_controls.png)

**Do staggering or UPS smoothing reduce the battery needed?** Yes, by a lot. The right-hand panel
shows the P95 ideal BESS power after each upstream control. Staggering removes most of the
synchronized step. UPS smoothing reduces the requirement in proportion to τ. Each buffer is accounted
separately in the decision table.

## Ranking at 500 MVA (top 6 per case by P95 seconds above target)

| Case | Control | Median s above target | P95 s above target | Share passing | Median p99 ΔV, % |
|---|---|---|---|---|---|
| 50 % sync, 1 job/hall | ups+bess 40 MW/10 MWh | 0.0 | 0.0 | 100% | 1.03 |
| 50 % sync, 1 job/hall | stagger+bess 40 MW/10 MWh | 0.0 | 0.0 | 100% | 0.81 |
| 50 % sync, 1 job/hall | stagger+bess 20 MW/0.5 MWh | 0.0 | 0.0 | 100% | 0.81 |
| 50 % sync, 1 job/hall | ups+bess 40 MW/5 MWh | 0.0 | 0.0 | 100% | 1.03 |
| 50 % sync, 1 job/hall | stagger+bess 20 MW/10 MWh | 0.0 | 0.0 | 100% | 0.81 |
| 50 % sync, 1 job/hall | stagger+bess 40 MW/0.1 MWh | 0.0 | 0.0 | 100% | 0.81 |
| 50 % sync, 16 jobs/hall | stagger+bess 5 MW/0.1 MWh | 0.0 | 0.0 | 100% | 0.55 |
| 50 % sync, 16 jobs/hall | bess 40 MW/10 MWh | 0.0 | 0.0 | 100% | 1.39 |
| 50 % sync, 16 jobs/hall | stagger+bess 40 MW/5 MWh | 0.0 | 0.0 | 100% | 0.55 |
| 50 % sync, 16 jobs/hall | stagger+bess 5 MW/10 MWh | 0.0 | 0.0 | 100% | 0.55 |
| 50 % sync, 16 jobs/hall | stagger+bess 10 MW/10 MWh | 0.0 | 0.0 | 100% | 0.55 |
| 50 % sync, 16 jobs/hall | stagger+bess 40 MW/0.1 MWh | 0.0 | 0.0 | 100% | 0.55 |
| 100 % sync, 1 job/hall | bess ideal | 0.0 | 0.0 | 100% | 2.13 |
| 100 % sync, 1 job/hall | stagger+bess ideal | 0.0 | 0.0 | 100% | 0.84 |
| 100 % sync, 1 job/hall | stagger+bess 40 MW/10 MWh | 0.0 | 0.0 | 100% | 0.84 |
| 100 % sync, 1 job/hall | ups+bess ideal | 0.0 | 0.0 | 100% | 1.47 |
| 100 % sync, 1 job/hall | stagger+bess 40 MW/5 MWh | 0.0 | 0.0 | 100% | 0.85 |
| 100 % sync, 1 job/hall | stagger+bess 40 MW/1 MWh | 0.0 | 0.0 | 100% | 0.85 |

## Checks

| Check | Result |
|---|---|
| Battery energy balance with 90 % round-trip efficiency, SOC bounds, recharge (`tests/test_controls.py`) | Pass: ΔE = −Σ P/η_d + Σ P·η_c to 1e-12 MWh |
| Ideal limiter meets 0.95 × target; constant load needs no battery | Pass |
| UPS buffer: UPS input + buffer = IT demand; buffer energy = ∫(IT − UPS input) | Pass |
| Import + BESS discharge = UPS input + aux + transformer losses (Figure 5 series) | max error 1.8e-07 MW |
| Target judged at the POI after losses (controller margin 0.95) | 1,800 ideal runs: max 0.0 s above target, peak 4.80 MW/s at the POI |
| Non-converged network runs | 0 of 43,200 |
| Runs with steps outside the constant-P,Q band | 13: all at 500 MVA 100 % sync; campus bus above 1.10 pu at light load (POI max 1.074 pu) |

## Limits

- **600 s windows support event-level sizing only.** Sustained operation (repeated recharge, daily
  cycling, degradation) needs longer traces.
- **UPS smoothing is hypothetical:** lossless, no rating limits, until vendor limits are known.
- **The BESS controller is feed-forward** on measured campus load, with ideal measurement and no
  converter dynamics. Quasi-static only: no frequency, converter-interaction, harmonic or flicker
  conclusions.
- **No cost ranking:** there is no equipment or operating cost data.

## Reproducibility

| Item | Value |
|---|---|
| Data | NLR GenAI workload power profiles v2, DOI 10.7799/3025227 (training pool, 41 jobs) |
| Engine | DSS C-API Library version 0.14.5 revision 87d85c2622c8281b92255335bc7c09b11191b21d based on OpenDSS SVN 3723 [FPC 3.2.2] (64-bit build) MVMULT INCREMENTAL_Y CONTEXT_API PM 20240329033829 |
| Python packages | DSS-Python 0.15.7, Python 3.14.4, NumPy 2.5.5, Polars 2.2.0 |
| Configuration | `cases.toml` [milestone3] |
| Lockfile | `uv.lock` |

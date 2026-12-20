# Understanding the load data

Diagnostic plots of the measured NLR Kestrel traces, made with `uv run python src/explore_traces.py`.
These are for checking assumptions; they are not report figures.

**Units.** Power is GPU + CPU socket power per node, with 4 GPUs per node. Ramps are 1-s changes,
P(t) − P(t − 1 s), as **% of a 3.0 kW/node reference per second**. The reference is the median
per-job peak across all 41 training jobs (3.02 kW; range 2.97–3.07 kW). If a 10 MW hall = 3,333 nodes
at 3.0 kW, then **5 %/s equals the 5 MW/s import target for a fully synchronized 100 MW IT load**.
Every dashed line at ±5 %/s below is that target.

## Summary

| Workload | Jobs / runs | Sample | Hours | Mean kW/node | p99 \|ramp\| %/s | Max \|ramp\| %/s | Time above 5 %/s |
|---|---|---|---|---|---|---|---|
| Training · Llama 2 70B LoRA | 21 jobs (2–16 nodes) | 0.2 s | 19.1 | 2.55 | 23 | 70 | 24 % |
| Training · Stable Diffusion | 20 jobs (2–16 nodes) | 0.2 s | 35.7 | 2.50 | 61 | 70 | 13 % |
| Inference · offline batch | 1,200 runs (1 node) | 0.1 s | 13.2 | 2.71 | 49 | 77 | 11 % |
| Inference · online, request rate | 200 runs (1 node) | 0.1 s | 10.0 | 2.68 | 17 | 71 | 6 % |

With training start-up and shutdown removed, training p99 ramps are almost unchanged
(LoRA 23 %/s, SD 61 %/s). **The large ramps happen during training, not only when a job starts or stops.**

## 1. What a job looks like

![Trace gallery](../figures/explore/e1_trace_gallery.png)

- **Llama 2 LoRA training is a square wave.** Each node steps between about 2.35 and 3.0 kW every
  ~10.5 s, and each edge takes about 1.5 s. Fully synchronized on 100 MW, that is a ±11 MW swing at
  about 0.1 Hz with ~22 MW/s edges. This is the recurring cycle to look for in the spectrum (Figure 4).
- **Stable Diffusion training is mostly flat** at about 2.4 kW/node, with occasional ~20 s drops to
  0.75 kW. Near the end of the job it enters a different phase: a pulse train between 0.9 and 3.0 kW.
  That phase sets SD's high p99 ramp. Its purpose isn't documented in the dataset, so check the paper.
- **Offline inference** runs near 2.8 kW and drops to ~0.75 kW at every run boundary, about every
  50 s. These dips come from how the benchmark launches runs back to back. A production batch service
  may not do this, so treat them with care.
- **Online inference** at the request rates shown is nearly flat, at about 2.1 kW/node.
- **Both training jobs spend several minutes at 0.4–0.75 kW before ramping up.** This looks like
  model loading. It is the source of the "start-up" ramps.

## 2. Mean vs peak

![Load duration](../figures/explore/e2_load_duration.png)

Mean power is 83–90 % of the reference for every workload. **Scaled so the reference equals hall
rating, the IT load averages about 84–90 MW, not 100 MW.** The brief's 120 MW design point (100 MW IT +
20 MW overhead) is therefore near peak, not typical, operation. This matters for the operating-point
decision on the weak-grid cases.

## 3. Where ramps happen: ramp vs power draw

![Ramp vs power](../figures/explore/e3_ramp_vs_power.png)

Each panel is a 2-D histogram. The x-axis is power at the start of each 1-s interval; the y-axis is the
ramp over that second.

- **LoRA:** the dense clusters at ±20–25 %/s, between 2.3 and 3.0 kW, are the square-wave edges. They
  occur at normal operating power, not near idle.
- **SD:** the diagonal bands spanning 0.9 to 3.0 kW are the end-of-job pulse train, with 60–70 %/s
  swings.
- **Inference:** the bands from ~0.75 kW upward are run-boundary dips and recoveries. Steady serving
  sits inside ±5 %/s.
- The lines run diagonally because a 1-s ramp can't be larger than the distance to idle or to peak.
  The edges of each cloud are those physical limits.

## 4. How often the target would be exceeded

![Ramp exceedance](../figures/explore/e4_ramp_exceedance.png)

This is the fraction of time the |1-s ramp| exceeds each value, if every node in the campus ran the
same job in lockstep (100 % synchronization). At 5 %/s that is 6–24 % of the time, depending on
workload, and the dotted interior-only curves barely differ. **Mitigation is needed at high
synchronization for every workload measured.** The full study will show how much of this survives
partial synchronization and staggering.

## 5. Do swings survive as jobs get larger?

![Ramp vs nodes](../figures/explore/e5_ramp_vs_nodes.png)

- **LoRA:** p99 per-node ramp stays at 20–25 %/s from 2 to 16 nodes. Adding nodes does not smooth it.
- **SD:** ramps fall slightly with size, from 61 to 51 %/s.
- **Caveat:** the largest measured job is 16 nodes (64 GPUs). A 10 MW hall is about 3,300 nodes.
  Scaling one job up to hall size assumes the trend holds far beyond the data.

## 6. Are nodes inside a job synchronized?

![Node synchronization](../figures/explore/e6_node_sync.png)

These correlations use the raw per-node GPU logs at 0.2 s, with start-up and shutdown removed.

- **LoRA:** every pair of the 16 nodes correlates at r ≥ 0.994 on 1-s ramps. The nodes move as one.
- **SD:** median r = 0.995, but one node correlates with the rest at about 0.90. That node is slightly
  out of step, possibly a coordinating rank doing extra work.
- **Implication:** within a job, scaling one per-node trace linearly is justified. Diversity can come
  only *between* jobs, which is exactly what the study's synchronization variable controls.

## What this means for the study assumptions

| Assumption | Status | Action |
|---|---|---|
| Scale traces to the hall with a per-node reference | Supported: peak is consistent at 3.0 ± 0.05 kW/node | Use 3.0 kW/node and record it in `cases.toml` |
| Nodes within a job are synchronized | Supported: r ≥ 0.99 | Use one trace per job, scaled linearly |
| Job size doesn't matter beyond 16 nodes | Plausible but untested | State it as an extrapolation in the report |
| Start-up and shutdown drive the ramps | **Not supported**: in-job cycles dominate | Keep full jobs in analysis windows; don't trim |
| Traces represent hall power | Partly: GPU + CPU only | Memory, fans and PSU losses are missing. If they are roughly constant, real swings are a smaller fraction of wall power. Note as a conservative bias |
| Mean IT load ≈ rating | **No**: about 84–90 % | Report mean MW with every case, as the brief asks |
| Offline inference represents production | Uncertain: run-boundary dips are a harness artifact | Show offline both with and without boundary dips, or prefer online traces |

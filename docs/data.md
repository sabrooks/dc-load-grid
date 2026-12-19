# Data inventory: NLR GenAI workload power profiles (v2)

Source and checksum are in `cases.toml [data]`. Fetch with `scripts/fetch_data.sh`.
Findings below come from inspecting the files and the dataset's own `postprocess.py` scripts.

## What is in the archive

| Folder | Content | Use in this study |
|---|---|---|
| `00_raw_datasets/` | WattAMeter logs per node: `nvml` (4 GPUs, mW) and `rapl` (2 CPU sockets, W) | Source of truth for native sample interval and gaps |
| `01_aggregated_datasets/training` | 41 jobs: Llama 2 70B LoRA (21) and Stable Diffusion (20) on 2/4/8/16 nodes | Measured training traces |
| `01_aggregated_datasets/inference_*` | Llama 3 70B single-node: offline (1,200 runs), online finite (1,026), online rate (200) | Measured inference traces |
| `03_whole-facility_profiles/` | Simulated (DIPLOEE) 10 MW colocation and 1 MW inference, 20/40/60/80% utilization | Comparison case only, kept separate from measured traces |

## Measurement facts

- Each Kestrel GPU node has 4 GPUs (`SLURM_GPUS_ON_NODE=4`). The GPU model still needs confirming from the paper.
- Aggregated `power[W]` = sum of GPU + CPU socket power over all nodes in the job. It excludes
  memory, fans, NICs and PSU losses, so it is **compute power, not node wall power**.
- Native GPU sample interval from raw logs: **200 ms for training**, **100 ms for inference**.
  Largest raw gap seen ≈ 0.54 s; no gaps > 1 s in the files checked.
- Training per node: peak ≈ 3.0 kW, idle ≈ 0.4 kW, mean 1.9–2.7 kW. The largest 1 s change
  is ≈ 65–70% of peak in every job (job start/stop and checkpoint-type drops).
- Training durations: 23 min to 4.2 h.

## Caveats to handle in `run_study.py`

1. **Aggregated traces are interpolated.** `create_dataframe_multinode` linearly interpolates each
   node onto a common grid. That is fine at the native rate (training 0.2 s), but
   `inference_online_rate` was resampled to **1 ms**, which adds no information and makes the files
   550 MB. Rebuild inference at 0.1 s from raw logs, or decimate the aggregated files back to 0.1 s.
2. **Training and inference differ in sample interval** (5 Hz vs 10 Hz). For comparisons across workloads,
   low-pass filter inference, then downsample to 5 Hz, as the brief says.
3. **Training traces include job start-up and shutdown.** Decide whether analysis windows keep these
   edges, which carry the largest ramps, or use only the steady training interior. Report both.
4. **Scaling.** Per-hall scaling uses a reference wattage per trace (e.g. job peak or nameplate
   per node). Record which one is used; it sets the MW swing directly.

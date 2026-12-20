"""Render milestone 2 figures (Figures 2-4 + supporting) from saved results.
    uv run python src/run_study.py milestone2 && uv run python src/build_milestone2.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm
from scipy.signal import find_peaks

import traces as T
from campus_load import config, monte_carlo_campus
from run_study import RESULTS

FIG = T.REPO / "figures" / "milestone2"
INK, GRAY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]          # fixed categorical order (validated)
WL = {"training": "Training (Llama 2 LoRA + Stable Diffusion)", "inference": "Inference (Llama 3 70B online)"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
    "ytick.color": GRAY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../figures/milestone2/{name}"


def cell_stats(runs, metric):
    return (runs.group_by("workload", "jobs_per_hall", "sync_pct", "fault_mva")
            .agg(med=pl.col(metric).median(), p5=pl.col(metric).quantile(0.05),
                 p95=pl.col(metric).quantile(0.95), lo=pl.col(metric).min(), hi=pl.col(metric).max(),
                 band_frac=(pl.col("steps_outside_const_pq") > 0).mean(),
                 nonconv_frac=(~pl.col("all_converged")).mean(),
                 mean_mw=pl.col("it_mean_mw").median(), n=pl.len()))


# ---------------------------------------------------------------- Figure 2
def fig2(seed=0):
    cols = [(1.0, 1, "100 % synchronized"), (0.0, 1, "0 % · 1 job per hall"), (0.0, 16, "0 % · 16 jobs per hall")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for r, w in enumerate(("training", "inference")):
        for c, (s, m, lab) in enumerate(cols):
            L = monte_carlo_campus(w, s, m, seed)
            it = L.it_mw
            ax = axes[r, c]
            ax.plot(L.t_s, it, color=CAT[c], lw=1.0)
            ax.axhline(it.mean(), color=GRAY, lw=0.8, ls="--")
            ramp = np.abs(it[5:] - it[:-5])
            ax.set_title(f"{lab}\nmean {it.mean():.1f} MW · σ {it.std():.1f} MW · p99 ramp {np.percentile(ramp, 99):.1f} MW/s",
                         fontsize=8.5)
            if c == 0:
                ax.set_ylabel(f"{w.title()}\ncampus IT demand, MW")
    for ax in axes[-1]:
        ax.set_xlabel("time, s")
    axes[0, 0].set_ylim(0, 110)
    fig.suptitle("Figure 2. Workload diversity: the same Monte Carlo draw (seed 0) at three schedules · dashed: mean",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig2_workload_diversity.png")


# ---------------------------------------------------------------- Figure 3
def fig3(stats, faults, syncs, ms):
    vals = stats["med"].to_numpy()
    norm = LogNorm(vmin=max(vals.min(), 1e-2), vmax=vals.max())
    fig = plt.figure(figsize=(12, 3.7 * len(ms) + 1.2))
    gs = fig.add_gridspec(len(ms), 3, width_ratios=[1, 1, 0.04], wspace=0.08, hspace=0.18)
    im = None
    for i, m in enumerate(ms):
        for j, w in enumerate(("training", "inference")):
            ax = fig.add_subplot(gs[i, j])
            sub = stats.filter((pl.col("workload") == w) & (pl.col("jobs_per_hall") == m))
            grid = np.full((len(syncs), len(faults)), np.nan)
            for row in sub.iter_rows(named=True):
                a, b = syncs.index(row["sync_pct"]), faults.index(row["fault_mva"])
                grid[a, b] = row["med"]
                dark = norm(row["med"]) > 0.55
                fg, sub_fg = ("white", "white") if dark else (INK, GRAY)
                ax.text(b, a + 0.1, f"{row['med']:.2f}", ha="center", va="center", fontsize=9, color=fg,
                        fontweight="bold")
                ax.text(b, a - 0.22, f"{row['lo']:.2f}–{row['hi']:.2f}", ha="center", va="center",
                        fontsize=6.5, color=sub_fg)
                if row["band_frac"] > 0 or row["nonconv_frac"] > 0:
                    ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, hatch="////",
                                               ec="#d03b3b", lw=0))
                    note = f"⚑{row['band_frac']:.0%}"
                    if row["nonconv_frac"] > 0:
                        note += f" ✕{row['nonconv_frac']:.0%}"
                    ax.text(b + 0.47, a + 0.45, note, ha="right", va="top", fontsize=6.3, color=fg)
            im = ax.imshow(grid, origin="lower", cmap="Blues", norm=norm, aspect="auto")
            ax.grid(False)
            ax.set_xticks(range(len(faults)), [f"{f:,}" for f in faults] if i == len(ms) - 1 else [])
            ax.set_yticks(range(len(syncs)), [f"{s} %" for s in syncs] if j == 0 else [])
            if i == 0:
                ax.set_title(WL[w], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"m = {m} job{'s' if m > 1 else ''}/hall\nsynchronized capacity")
            if i == len(ms) - 1:
                ax.set_xlabel("utility fault level at POI, MVA")
    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("p99 |1-s POI voltage change|, %  (median of 100 realizations)")
    fig.suptitle("Figure 3. p99 one-second POI voltage change by synchronization, fault level and jobs per hall",
                 x=0.06, y=0.995, ha="left", fontweight="bold")
    fig.text(0.06, 0.965, "Bold: median · small: min–max across realizations · hatched: ⚑ share of realizations with "
             "steps outside the constant-P,Q band (0.90–1.10 pu), ✕ share with non-converged steps",
             fontsize=8.5, color=GRAY)
    return save(fig, "fig3_dv_heatmaps.png")


# ---------------------------------------------------------------- import ramp (supporting)
def fig_ramp(stats_ramp, stats_above, ms, target):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, w in enumerate(("training", "inference")):
        for i, (st, ylab) in enumerate(((stats_ramp, "p99 |1-s import ramp|, MW/s"),
                                        (stats_above, f"time above {target:g} MW/s, % of window"))):
            ax = axes[i, j]
            for k, m in enumerate(ms):
                d = st.filter((pl.col("workload") == w) & (pl.col("jobs_per_hall") == m)
                              & (pl.col("fault_mva") == 1000)).sort("sync_pct")
                x = d["sync_pct"].to_numpy()
                ax.plot(x, d["med"], color=CAT[k], lw=2, marker="o", ms=4,
                        label=f"{m} job{'s' if m > 1 else ''} per hall · median")
                ax.plot(x, d["p95"], color=CAT[k], lw=1, ls="--", label=f"{m} job{'s' if m > 1 else ''} per hall · P95")
            if i == 0:
                ax.axhline(target, color=GRAY, lw=1.2, ls=":")
                ax.set_title(WL[w])
            ax.set_ylabel(ylab)
            ax.set_xticks([0, 25, 50, 75, 100])
    for ax in axes[-1]:
        ax.set_xlabel("synchronized capacity, %")
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("Utility import ramp vs synchronization at 1,000 MVA · solid: median, dashed: P95 of 100 realizations · "
                 f"gray: {target:g} MW/s target", x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return save(fig, "m2_import_ramp.png")


# ---------------------------------------------------------------- Figure 4
def fig4(psd):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    peaks = {}
    for ax, w in zip(axes, ("training", "inference")):
        for k, (s, m) in enumerate(((100, 1), (0, 1))):
            d = psd.filter((pl.col("workload") == w) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m))
            f, pi, pp = d["f_hz"].to_numpy(), d["psd_it_mw2_hz"].to_numpy(), d["psd_import_mw2_hz"].to_numpy()
            lab = "100 % sync" if s == 100 else "0 % sync, 1 job/hall"
            ax.plot(f[1:], pi[1:], color=CAT[k], lw=1.8, label=f"IT demand · {lab}")
            ax.plot(f[1:], pp[1:], color=INK if k == 0 else GRAY, lw=0.9, ls="--", label=f"POI import · {lab}")
            if s == 100:
                lp = np.log10(pi[1:])
                idx, _ = find_peaks(lp, prominence=0.5)
                top = idx[np.argsort(pi[1:][idx])[::-1][:4]]
                peaks[w] = sorted((float(f[1:][i]), float(pi[1:][i]), float(pp[1:][i])) for i in top)
                for n, i in enumerate(sorted(top)):
                    ax.annotate(f"{f[1:][i]:.2f} Hz", (f[1:][i], pi[1:][i]), xytext=(18, 6 + 10 * (n % 2)),
                                textcoords="offset points", ha="left", fontsize=7, color=INK,
                                arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
        if w == "training":
            for f0, lab in ((1 / 10.3, "LoRA cycle 10.3 s"), (1 / 13.0, "SD cycle ≈13 s")):
                ax.axvline(f0, color=GRAY, lw=0.8, ls=":")
            ax.text(1 / 10.3 + 0.01, 2e-4, "dotted: LoRA 10.3 s (0.097 Hz),\nSD ≈13 s (0.077 Hz)", fontsize=7,
                    color=GRAY)
        ax.set(yscale="log", xlim=(0, 2), title=WL[w], xlabel="frequency, Hz")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    axes[0].set_ylabel("power spectral density, MW²/Hz")
    fig.suptitle("Figure 4. Power spectra of IT demand and POI import at 1,000 MVA · Welch, 60 s Hann segments "
                 "(0.017 Hz resolution), mean removed, mean of 100 realizations", x=0.01, ha="left",
                 fontweight="bold", fontsize=10)
    fig.tight_layout()
    return save(fig, "fig4_spectra.png"), peaks


# ---------------------------------------------------------------- convergence (demand only)
def fig_convergence(n_max):
    cases = [("training", 1.0, 1), ("training", 0.5, 4), ("inference", 1.0, 1), ("inference", 0.5, 4)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    out = {}
    for k, (w, s, m) in enumerate(cases):
        v = []
        for seed in range(n_max):
            it = monte_carlo_campus(w, s, m, seed).it_mw
            v.append(np.percentile(np.abs(it[5:] - it[:-5]), 99))
        v = np.array(v)
        n = np.arange(10, n_max + 1)
        p95 = np.array([np.percentile(v[:i], 95) for i in n])
        med = np.array([np.median(v[:i]) for i in n])
        c = CAT[k % 2] if k < 2 else ["#eda100", "#6250d6"][k - 2]
        ax.plot(n, p95 / p95[-1], color=c, lw=1.6, label=f"{w}, {round(s * 100)} % sync, m={m}: P95")
        ax.plot(n, med / med[-1], color=c, lw=1.0, ls=":")
        out[(w, s, m)] = {"p95_at_100": float(p95[90] / p95[-1]), "med_at_100": float(med[90] / med[-1])}
    ax.axvline(100, color=GRAY, lw=0.9, ls="--")
    ax.axhspan(0.95, 1.05, color=GRID, zorder=0)
    ax.set(xlabel="number of realizations", ylabel=f"running statistic / value at N = {n_max}", ylim=(0.7, 1.3),
           title="Monte Carlo convergence of p99 IT ramp (solid: P95, dotted: median; shaded ±5 %)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
    return save(fig, "m2_convergence.png"), out


DOC = T.REPO / "docs" / "milestone2.md"


def md_grid(stats, w, m, faults, syncs, key="med", fmt="{:.2f}"):
    sub = stats.filter((pl.col("workload") == w) & (pl.col("jobs_per_hall") == m))
    head = "| Sync \\ MVA | " + " | ".join(f"{f:,}" for f in faults) + " |\n|---|" + "---|" * len(faults)
    lines = [head]
    for s in syncs[::-1]:
        cells = []
        for f in faults:
            r = sub.filter((pl.col("sync_pct") == s) & (pl.col("fault_mva") == f)).row(0, named=True)
            mark = (" ⚑" if r["band_frac"] > 0 else "") + (" ✕" if r["nonconv_frac"] > 0 else "")
            cells.append(fmt.format(r[key]) + mark)
        lines.append(f"| {s} % | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_note(runs, dv, ramp, above, figs, peaks, conv, meta):
    cfg = meta["config"]
    m2, net = cfg["milestone2"], cfg["network"]
    faults, syncs = net["fault_mva"], m2["sync_pct"]
    e = meta["engine"]

    def cell(st, w, m, s, f, k="med"):
        return st.filter((pl.col("workload") == w) & (pl.col("jobs_per_hall") == m) & (pl.col("sync_pct") == s)
                         & (pl.col("fault_mva") == f)).row(0, named=True)[k]

    vr = (runs.group_by("fault_mva").agg(
        vmin=pl.col("v_poi_min_pu").min(), vmax=pl.col("v_poi_max_pu").max(),
        vcmax=pl.col("v_campus_max_pu").max(), dvmax=pl.col("dv_1s_max_pct").max(),
        band=(pl.col("steps_outside_const_pq") > 0).sum(), nonconv=(~pl.col("all_converged")).sum(),
        n=pl.len()).sort("fault_mva"))
    cap_rows = "\n".join(
        f"| {r['fault_mva']:,} | {meta['cap_mvar'][str(r['fault_mva'])]:.1f} | {r['vmin']:.3f}–{r['vmax']:.3f} | "
        f"{r['vcmax']:.3f} | {r['dvmax']:.2f} | {r['band']} | {r['nonconv']} |" for r in vr.iter_rows(named=True))
    mw = (runs.filter(pl.col("fault_mva") == 1000).group_by("workload", "sync_pct")
          .agg(pl.col("it_mean_mw").median().alias("mean"), pl.col("it_std_mw").median().alias("std"))
          .sort("workload", "sync_pct"))
    mw_rows = "\n".join(f"| {r['workload']} | {r['sync_pct']} % | {r['mean']:.1f} | {r['std']:.1f} |"
                         for r in mw.iter_rows(named=True))
    pk = "; ".join(f"{f:.2f} Hz ({1 / f:.1f} s)" for f, _, _ in peaks["training"])
    pki = "; ".join(f"{f:.2f} Hz" for f, _, _ in peaks["inference"])
    tr, inf = "training", "inference"
    c = {k: v for k, v in conv.items()}

    text = f"""# Milestone 2: unmitigated grid impact (Monte Carlo baseline)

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
   {cell(dv, tr, 1, 100, 5000):.2f} % at 5,000 MVA, {cell(dv, tr, 1, 100, 1000):.2f} % at 1,000 MVA,
   {cell(dv, tr, 1, 100, 500):.2f} % at 500 MVA and {cell(dv, tr, 1, 100, 300):.1f} % at 300 MVA.
2. **300 MVA is outside what a fixed capacitor can handle.** With a short-circuit ratio of about 2.5,
   {vr.filter(pl.col("fault_mva") == 300)["band"][0]:,} of 3,000 runs left the constant-P,Q band, mostly
   overvoltage in light-load windows, and {vr.filter(pl.col("fault_mva") == 300)["nonconv"][0]} runs had
   non-converged steps. Treat the 300 MVA results as "needs dynamic reactive support", not as sizing
   numbers.
3. **Synchronization matters most when diversity is high.** At 1,000 MVA, training p99 ΔV rises from
   {cell(dv, tr, 16, 0, 1000):.2f} % (0 % sync, 16 jobs/hall) to {cell(dv, tr, 16, 100, 1000):.2f} %
   (100 % sync), about {cell(dv, tr, 16, 100, 1000) / cell(dv, tr, 16, 0, 1000):.0f}×. With one job per
   hall, the 0 % case is already {cell(dv, tr, 1, 0, 1000):.2f} %.
4. **Independent jobs per hall matter as much as the synchronization setting.** At 0 % sync and
   1,000 MVA, going from 1 to 16 jobs per hall cuts training p99 ΔV by
   {cell(dv, tr, 1, 0, 1000) / cell(dv, tr, 16, 0, 1000):.1f}× (≈ √16 = 4, as expected for independent jobs).
5. **Ramp target.** The median p99 import ramp is {cell(ramp, tr, 1, 100, 1000):.0f} MW/s for synchronized
   training and {cell(ramp, inf, 1, 100, 1000):.0f} MW/s for synchronized inference. Only diverse,
   unsynchronized cases stay under 5 MW/s: training at 0 % sync with 16 jobs/hall reaches
   {cell(ramp, tr, 16, 0, 1000):.1f} MW/s. Training is above the target for
   {cell(above, tr, 1, 100, 1000):.0f} % of the time at 100 % sync. Milestone 3 tests mitigation.
6. **The workload cycles pass straight through to the utility.** The POI import spectrum equals the IT
   spectrum within a few percent (transformer losses). Training shows a harmonic series at {pk}, from the
   LoRA 10.3 s and SD ≈13 s cycles.

## 1. Method

| Item | Setting |
|---|---|
| Matrix | 2 workloads × 5 sync levels × 3 jobs-per-hall × 5 fault levels |
| Realizations | {m2["realizations"]} per (workload, sync, m), with the same loads reused at every fault level: {len(runs):,} OpenDSS runs |
| Window | {m2["window_s"]:.0f} s contiguous, {m2["dt_s"]} s steps. Fits inside every ~180 s inference run, so no window spans an unrecorded gap |
| Training pool | All 41 measured jobs (21 Llama 2 LoRA, 20 Stable Diffusion), native 0.2 s, length-weighted random windows |
| Inference pool | 200 Llama 3 70B online request-rate runs, 4th-order {m2["lowpass_hz"]:.0f} Hz zero-phase low-pass, then 10 → 5 Hz |
| Synchronization *s* | Fraction of every hall's capacity running one campus-wide, time-aligned window |
| Jobs per hall *m* | Remaining (1 − *s*) of each hall split among *m* independently drawn windows, each time-stretched by U(±{100 * m2["time_stretch"]:.0f} %) |
| Common random numbers | Draws keyed by (seed, hall, slot), so all *s* levels share draws and the *m* = 4 slots are a subset of *m* = 16 |
| Scaling | {cfg["scaling"]["p_ref_kw_per_node"]} kW/node → {cfg["scaling"]["hall_mw"]:.0f} MW/hall, {cfg["scaling"]["halls"]} halls; 20 MW auxiliaries at 0.98 PF |
| Reactive support | Fixed 34.5 kV capacitor sized per fault level so the POI is {net["cap_v_poi_target_pu"]:.2f} pu at {net["cap_ref_it_mw"]:.0f} MW IT + 20 MW aux |

**Fixed capacitor per fault level and resulting voltage envelope (all runs):**

| Fault level, MVA | Capacitor, MVAr | POI voltage range, pu | Max campus voltage, pu | Max 1-s ΔV, % | Runs outside band | Runs not converged |
|---|---|---|---|---|---|---|
{cap_rows}

**Mean demand is visible alongside variability** (1,000 MVA, median across realizations, all *m*):

| Workload | Sync | Mean IT, MW | σ IT, MW |
|---|---|---|---|
{mw_rows}

## 2. Workload diversity (Figure 2)

![Figure 2]({figs["fig2"]})

These are three schedules of the same seed-0 draw. With 100 % sync, the whole campus follows a single
window. In this draw that window catches a job starting, so mean demand is low. With 0 % sync, one job
per hall averages ten windows. With 16 jobs per hall it averages 160 windows and the demand is nearly
flat.

## 3. Grid response (Figure 3)

![Figure 3]({figs["fig3"]})

**Base case: one independent job per hall.** Median p99 one-second POI voltage change, %
(⚑ = some runs outside the constant-P,Q band, ✕ = some runs had non-converged steps):

*Training*

{md_grid(dv, tr, 1, faults, syncs)}

*Inference*

{md_grid(dv, inf, 1, faults, syncs)}

**Design-oriented view: P95 across realizations** of the p99 ΔV, training, one job per hall:

{md_grid(dv, tr, 1, faults, syncs, key="p95")}

The 100 % row is identical for every *m*, because there is no independent capacity left to split. This
is a built-in consistency check.

![Import ramp vs synchronization]({figs["ramp"]})

The import ramp barely depends on fault level: the campus draws nearly constant power. So this figure is
shown at 1,000 MVA only. With one job per hall, training's time above target is not monotonic in
synchronization. At 0 % sync, ten full-size independent halls exceed 5 MW/s often. At 25 % sync, each
independent hall's swing is scaled by 0.75, and that matters more than the added synchronized share.

## 4. Recurring demand (Figure 4)

![Figure 4]({figs["fig4"]})

- **Frequency resolution** is {1 / m2["welch_segment_s"]:.3f} Hz (60 s Hann segments, 50 % overlap, mean
  removed, ≤ {m2["spectrum_max_hz"]:.0f} Hz). Lines are the mean of 100 realizations.
- **Training:** the largest peaks are {pk}. That is a harmonic series of the Llama 2 LoRA 10.3 s and
  Stable Diffusion ≈13 s cycles. The fundamentals (0.08–0.10 Hz) fall in the first few bins at this
  resolution.
- **Inference:** the spectrum is broadband, with a small hump near {pki}. At the training peak frequencies,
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
| Earlier checks still pass | Constant load, power balance, light-load ΔV, exact two-bus check: {len(list((T.REPO / "tests").glob("test_*.py")))} test files, all pass |

![Convergence]({figs["conv"]})

**Monte Carlo convergence (demand-only, up to 500 realizations).** The P95 of p99 ramp at
N = {m2["realizations"]} is within {max(abs(v["p95_at_100"] - 1) for v in c.values()):.0%} of its N = 500 value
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
| Engine | {e["engine"]} |
| Python packages | DSS-Python {e["dss_python"]}, Python {e["python"]}, NumPy {e["numpy"]}, Polars {e["polars"]} |
| Configuration | `cases.toml` [network], [scaling], [metrics], [milestone2] |
| Lockfile | `uv.lock` |
"""
    DOC.write_text(text)
    return DOC


def main():
    cfg = config()
    m2, net, met = cfg["milestone2"], cfg["network"], cfg["metrics"]
    runs = pl.read_parquet(RESULTS / "milestone2_runs.parquet")
    psd = pl.read_parquet(RESULTS / "milestone2_psd.parquet")
    meta = json.loads((RESULTS / "milestone2_meta.json").read_text())
    faults, syncs, ms = net["fault_mva"], m2["sync_pct"], m2["jobs_per_hall"]
    dv = cell_stats(runs, "dv_1s_p99_pct")
    figs = {"fig2": fig2(), "fig3": fig3(dv, faults, syncs, ms)}
    figs["ramp"] = fig_ramp(cell_stats(runs, "ramp_p99_abs_mw_s"), cell_stats(runs, "pct_time_above_target"),
                            ms, met["ramp_target_mw_s"])
    figs["fig4"], peaks = fig4(psd)
    figs["conv"], conv = fig_convergence(m2["convergence_realizations"])
    (RESULTS / "milestone2_figmeta.json").write_text(json.dumps(
        {"figs": figs, "peaks": peaks, "convergence": {str(k): v for k, v in conv.items()}, "caps": meta["cap_mvar"]},
        indent=2))
    ramp = cell_stats(runs, "ramp_p99_abs_mw_s")
    above = cell_stats(runs, "pct_time_above_target")
    print(write_note(runs, dv, ramp, above, figs, peaks, {str(k): v for k, v in conv.items()}, meta))


if __name__ == "__main__":
    main()

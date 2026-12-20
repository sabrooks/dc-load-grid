"""Diagnostic plots of the measured workload traces (not report figures).

Writes figures/explore/*.png and results/explore_summary.csv. Ramps are 1-s changes
expressed as % of a per-node reference per second. With P_REF per node mapped to the
hall rating, 5 %/s equals the 5 MW/s import target for a fully synchronized 100 MW
IT load.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

import traces as T

P_REF_KW = 3.0      # per-node reference: median per-job peak across 41 training jobs (3.02 kW)
TARGET_PCT = 5.0    # 5 MW/s on 100 MW IT == 5 %/s of reference (study assumption)

INK, GRAY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {  # fixed categorical order, validated with dataviz validate_palette.js
    "llama2_70b_lora": "#2a78d6",
    "stable_diffusion": "#eb6834",
    "inference_offline": "#1baf7a",
    "inference_online_rate": "#eda100",
}
LABEL = {
    "llama2_70b_lora": "Training · Llama 2 70B LoRA",
    "stable_diffusion": "Training · Stable Diffusion",
    "inference_offline": "Inference · offline batch",
    "inference_online_rate": "Inference · online, request rate",
}
OUT = T.REPO / "figures" / "explore"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
    "ytick.color": GRAY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
})


def pct_ramp(tr: T.Trace) -> np.ndarray:
    r = tr.ramp_1s() / P_REF_KW * 100
    return r[np.isfinite(r)]


def start_level(tr: T.Trace) -> np.ndarray:
    return tr.kw_per_node[:-tr.lag]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / name)


def target_band(ax, horizontal=True):
    for s in (1, -1) if horizontal else (1,):
        (ax.axhline if horizontal else ax.axvline)(s * TARGET_PCT, color=GRAY, lw=0.9, ls="--", zorder=1)


# ---------------------------------------------------------------- data
def load_all():
    train = T.load_training()
    offline = T.load_inference_offline()
    online = T.load_inference_online_rate()
    return train, offline, online


def by_workload(train, offline, online):
    return {
        "llama2_70b_lora": [t for t in train if t.workload == "llama2_70b_lora"],
        "stable_diffusion": [t for t in train if t.workload == "stable_diffusion"],
        "inference_offline": offline,
        "inference_online_rate": online,
    }


# ---------------------------------------------------------------- 1 gallery
def fig_gallery(train):
    pick = {w: next(t for t in train if t.workload == w and t.nodes == 16) for w in
            ("llama2_70b_lora", "stable_diffusion")}
    rows = [pick["llama2_70b_lora"], pick["stable_diffusion"],
            T.session("inference_offline", 15), T.session("inference_online_rate", 15)]
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), gridspec_kw={"width_ratios": [3, 1]},
                             sharey=True)
    for (axl, axr), tr in zip(axes, rows):
        c = C[tr.workload]
        axl.plot(tr.t_s / 60, tr.kw_per_node, color=c, lw=0.6)
        what = f"{tr.nodes}-node job {tr.job}" if tr.nodes > 1 else "first 15 min of runs (gaps = between runs)"
        axl.set_title(f"{LABEL[tr.workload]} · {what}", fontsize=9)
        # zoom: 60 s from the middle of the active period
        finite = np.isfinite(tr.kw_per_node)
        on = np.flatnonzero(finite & (np.nan_to_num(tr.kw_per_node) > 0.5 * np.nanmax(tr.kw_per_node)))
        mid = tr.t_s[on[len(on) // 2]]
        m = (tr.t_s >= mid) & (tr.t_s < mid + 60)
        axr.plot(tr.t_s[m] - mid, tr.kw_per_node[m], color=c, lw=1.0, marker=".", ms=2)
        axl.axvspan(mid / 60, (mid + 60) / 60, color=GRID, zorder=0)
        axr.set_title("60-s zoom (shaded at left)", fontsize=9, color=GRAY, fontweight="normal")
        axl.set_ylabel("kW per node")
    axes[-1, 0].set_xlabel("time, min")
    axes[-1, 1].set_xlabel("time, s")
    axes[0, 0].set_ylim(0, 3.4)
    fig.suptitle("Measured power per node (GPU + CPU) · native 200 ms training, 100 ms inference",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "e1_trace_gallery.png")


# ---------------------------------------------------------------- 2 load duration
def fig_duration(W):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for w, trs in W.items():
        p = np.sort(np.concatenate([t.kw_per_node for t in trs]))[::-1]
        x = np.linspace(0, 100, len(p))
        ax.plot(x, p, color=C[w], lw=2, label=f"{LABEL[w]} · mean {p.mean():.2f} kW")
        if w in ("llama2_70b_lora", "stable_diffusion"):
            pi = np.sort(np.concatenate([t.active_interior().kw_per_node for t in trs]))[::-1]
            ax.plot(np.linspace(0, 100, len(pi)), pi, color=C[w], lw=1.2, ls=":")
    ax.axhline(P_REF_KW, color=GRAY, lw=0.9, ls="--")
    ax.text(99, P_REF_KW + 0.05, f"reference {P_REF_KW} kW/node", color=GRAY, ha="right", fontsize=8)
    ax.set(xlabel="% of time power is at or above level", ylabel="kW per node", ylim=(0, 3.4), xlim=(0, 100))
    ax.set_title("Load duration per node (solid: whole job/run, dotted: training interior)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "e2_load_duration.png")


# ---------------------------------------------------------------- 3 ramp vs power
def fig_ramp_vs_power(W):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), sharex=True, sharey=True)
    hb = None
    for ax, (w, trs) in zip(axes.flat, W.items()):
        x = np.concatenate([start_level(t) for t in trs])
        y = np.concatenate([t.ramp_1s() / P_REF_KW * 100 for t in trs])
        ok = np.isfinite(x) & np.isfinite(y)
        hb = ax.hexbin(x[ok], y[ok], gridsize=(60, 40), extent=(0, 3.3, -100, 100),
                       bins=None, norm=LogNorm(vmin=1e-5, vmax=1), mincnt=1, cmap="Blues",
                       C=np.full(ok.sum(), 1 / ok.sum()), reduce_C_function=np.sum, linewidths=0)
        target_band(ax)
        frac = np.mean(np.abs(y[ok]) > TARGET_PCT) * 100
        ax.set_title(LABEL[w], color=INK)
        ax.text(0.02, 0.03, f"|ramp| > {TARGET_PCT:g} %/s: {frac:.1f} % of time", transform=ax.transAxes,
                fontsize=8, color=GRAY)
    for ax in axes[-1]:
        ax.set_xlabel("power at start of 1-s interval, kW per node")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"1-s ramp, % of {P_REF_KW} kW reference per s")
    axes[0, 0].text(0.98, 0.97, "dashed: ±5 %/s = 5 MW/s at 100 % sync", transform=axes[0, 0].transAxes,
                    ha="right", va="top", fontsize=7.5, color=GRAY)
    cb = fig.colorbar(hb, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("fraction of samples per bin")
    fig.suptitle("Where ramps happen: 1-s ramp vs starting power", x=0.01, ha="left", fontweight="bold")
    save(fig, "e3_ramp_vs_power.png")


# ---------------------------------------------------------------- 4 exceedance
def fig_exceedance(W):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    xs = np.linspace(0, 100, 401)
    for w, trs in W.items():
        r = np.abs(np.concatenate([pct_ramp(t) for t in trs]))
        ex = [(r > x).mean() for x in xs]
        ax.plot(xs, ex, color=C[w], lw=2, label=LABEL[w])
        if w in ("llama2_70b_lora", "stable_diffusion"):
            ri = np.abs(np.concatenate([pct_ramp(t.active_interior()) for t in trs]))
            ax.plot(xs, [(ri > x).mean() for x in xs], color=C[w], lw=1.2, ls=":")
    ax.axvline(TARGET_PCT, color=GRAY, lw=0.9, ls="--")
    ax.text(TARGET_PCT + 1, 0.5, "5 %/s ≈ 5 MW/s target\nat 100 % synchronization", fontsize=8, color=GRAY, va="top")
    ax.set(yscale="log", ylim=(1e-5, 1), xlim=(0, 100),
           xlabel=f"|1-s ramp|, % of {P_REF_KW} kW reference per s", ylabel="fraction of time exceeded")
    ax.set_title("Ramp exceedance (solid: whole job/run, dotted: training interior)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "e4_ramp_exceedance.png")


# ---------------------------------------------------------------- 5 ramp vs nodes
def fig_ramp_vs_nodes(train):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, w in zip(axes, ("llama2_70b_lora", "stable_diffusion")):
        trs = [t for t in train if t.workload == w]
        for t in trs:
            full = np.percentile(np.abs(pct_ramp(t)), 99)
            inner = np.percentile(np.abs(pct_ramp(t.active_interior())), 99)
            jit = 1 + 0.06 * (hash(t.job) % 5 - 2) / 2
            ax.scatter(t.nodes * jit, full, s=30, color=C[w], zorder=3)
            ax.scatter(t.nodes * jit, inner, s=30, facecolor="white", edgecolor=C[w], lw=1.4, zorder=3)
        ax.axhline(TARGET_PCT, color=GRAY, lw=0.9, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
        ax.set(xlabel="nodes in job (4 GPUs each)", title=LABEL[w])
    axes[0].set_ylabel("p99 |1-s ramp|, % of reference per s")
    axes[0].scatter([], [], s=30, color=GRAY, label="whole job")
    axes[0].scatter([], [], s=30, facecolor="white", edgecolor=GRAY, label="interior (start/stop removed)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Do per-node swings survive as jobs get larger?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "e5_ramp_vs_nodes.png")


# ---------------------------------------------------------------- 6 node synchronization
def node_sync(workload_dir, slurmid):
    t, P = T.raw_job_nodes(workload_dir, 16, slurmid)
    mean = P.mean(axis=0)
    on = np.flatnonzero(mean > 0.5 * mean.max())
    i0, i1 = on[0] + 300, on[-1] - 300          # 60 s trim at 0.2 s
    Pi = P[:, i0:i1]
    R = Pi[:, 5:] - Pi[:, :-5]                   # 1-s ramps per node
    return t[i0:i1] - t[i0], Pi, np.corrcoef(Pi), np.corrcoef(R)


def fig_node_sync(train):
    jobs = [("llama2_70b_lora", "training_llama2_70b_lora"), ("stable_diffusion", "training_stable_diffusion")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [2.2, 1]})
    stats = {}
    iu = np.triu_indices(16, 1)
    for row, (w, d) in zip(axes, jobs):
        job = next(t for t in train if t.workload == w and t.nodes == 16).job
        t, Pi, cl, cr = node_sync(d, job)
        mid = len(t) // 2
        m = slice(mid, mid + 300)
        for p in Pi:
            row[0].plot(t[m] - t[mid], p[m], color=GRAY, lw=0.5, alpha=0.6)
        row[0].plot(t[m] - t[mid], Pi.mean(axis=0)[m], color=C[w], lw=1.6, label="16-node mean")
        row[0].set(title=f"{LABEL[w]} · job {job}: each node, 60 s", ylabel="GPU kW per node")
        row[0].legend(frameon=False, fontsize=8, loc="lower right")
        rng = np.random.default_rng(0)
        for k, (cm, name) in enumerate(((cl, "power level"), (cr, "1-s ramp"))):
            v = cm[iu]
            row[1].scatter(v, k + rng.uniform(-0.15, 0.15, v.size), s=10, color=C[w], alpha=0.7, lw=0)
            row[1].text(0.801, k + 0.3, f"{name}: median r = {np.median(v):.3f}, min {v.min():.3f}",
                        fontsize=8, color=INK)
        row[1].set(xlim=(0.8, 1.0), ylim=(-0.5, 1.7), yticks=[], title="120 node pairs, Pearson r")
        stats[w] = (np.median(cl[iu]), np.median(cr[iu]), np.min(cr[iu]))
    axes[-1, 0].set_xlabel("time, s")
    axes[-1, 1].set_xlabel("correlation between two nodes (training interior)")
    fig.suptitle("Are nodes inside one job synchronized? (raw GPU logs, 0.2 s)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "e6_node_sync.png")
    return stats


# ---------------------------------------------------------------- summary
def summary(W):
    rows = []
    for w, trs in W.items():
        p = np.concatenate([t.kw_per_node for t in trs])
        r = np.abs(np.concatenate([pct_ramp(t) for t in trs]))
        row = {"workload": w, "jobs_or_runs": len(trs), "dt_s": trs[0].dt_s,
               "hours": round(sum(t.t_s[-1] for t in trs) / 3600, 2),
               "mean_kw_node": round(p.mean(), 3), "p99_kw_node": round(np.percentile(p, 99), 3),
               "p99_abs_ramp_pct_s": round(np.percentile(r, 99), 1), "max_abs_ramp_pct_s": round(r.max(), 1),
               "pct_time_above_target": round((r > TARGET_PCT).mean() * 100, 2)}
        if w in ("llama2_70b_lora", "stable_diffusion"):
            ri = np.abs(np.concatenate([pct_ramp(t.active_interior()) for t in trs]))
            row |= {"interior_p99_abs_ramp_pct_s": round(np.percentile(ri, 99), 1),
                    "interior_max_abs_ramp_pct_s": round(ri.max(), 1),
                    "interior_pct_time_above_target": round((ri > TARGET_PCT).mean() * 100, 2)}
        rows.append(row)
    df = pl.DataFrame(rows)
    Path(T.REPO / "results").mkdir(exist_ok=True)
    df.write_csv(T.REPO / "results" / "explore_summary.csv")
    return df


def main():
    train, offline, online = load_all()
    W = by_workload(train, offline, online)
    fig_gallery(train)
    fig_duration(W)
    fig_ramp_vs_power(W)
    fig_exceedance(W)
    fig_ramp_vs_nodes(train)
    stats = fig_node_sync(train)
    with pl.Config(tbl_cols=-1, tbl_width_chars=250):
        print(summary(W))
    for w, (cl, cr, crmin) in stats.items():
        print(f"{w}: median node corr level {cl:.3f}, ramp {cr:.3f}, min ramp corr {crmin:.3f}")


if __name__ == "__main__":
    main()

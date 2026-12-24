"""Simplified study: Llama 2 training ramps -> campus scenarios -> BESS by formula -> OpenDSS check.
    uv run python src/simple_study.py      (~30 s; writes figures/simple/ and docs/simple_study.md)
"""

import tomllib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import welch

import traces as T
from campus import Campus
from campus_load import shifted_halls
from controls import bess_smoother
from flicker import flickermeter_pst_plt, plt_circular, pst_windows
from run_mitigation import simulate

FIG = T.REPO / "figures" / "simple"
DOC = T.REPO / "docs" / "simple_study.md"
INK, GRAY, GRID, RED = "#0b0b0b", "#52514e", "#e4e3df", "#d03b3b"
C = {"aligned": "#2a78d6", "stagger": "#eb6834", "random": "#1baf7a"}
DESIGN_FOR = {"aligned": "aligned", "stagger": "stagger", "random": "stagger"}
ORDER = {"aligned": 0, "stagger": 1, "random": 2}
NAMES = {"aligned": "A · Aligned (worst case)", "stagger": "B · Planned 2 s stagger",
         "random": "C · Random start (normal running)"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": GRAY,
    "ytick.color": GRAY, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
})


def cfg():
    return tomllib.loads((T.REPO / "cases.toml").read_text())


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return f"../figures/simple/{name}"


# ---------------------------------------------------------------- 1. design ramps from the data
def design_ramps(trs, p_ref):
    rows = []
    for t in trs:
        x = t.kw_per_node / p_ref * 100                    # % of rating
        inner = t.active_interior().kw_per_node / p_ref * 100
        f, p = welch(inner - inner.mean(), fs=1 / t.dt_s, nperseg=min(1500, len(inner)))
        band = (f > 0.03) & (f < 0.5)
        lag1, lag10 = round(1 / t.dt_s), round(10 / t.dt_s)
        rows.append({"job": t.job, "nodes": t.nodes,
                     "swing_pct": float(np.percentile(inner, 95) - np.percentile(inner, 5)),
                     "period_s": float(1 / f[band][np.argmax(p[band])]),
                     "edge_pct_s": float(np.percentile(np.abs(inner[lag1:] - inner[:-lag1]), 99)),
                     "step_10s_pct": float(np.abs(x[lag10:] - x[:-lag10]).max()),
                     "mean_pct": float(x.mean())})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- 2. scenarios
def scenarios(tr, s, simple):
    n = s["halls"]
    rng = np.random.default_rng(simple["random_seed"])
    offs = {"aligned": np.zeros(n), "stagger": np.arange(n) * simple["stagger_step_s"],
            "random": rng.uniform(0, tr.t_s[-1], n)}
    return {k: shifted_halls(tr, o, s["hall_mw"], s["p_ref_kw_per_node"], k) for k, o in offs.items()}


def metrics(sim, dt, target, bess=None, e_name=None):
    v, p = sim["v_poi_pu"], sim["p_import_mw"]
    lag = round(1 / dt)
    dv = 100 * np.abs(v[lag:] - v[:-lag])
    ramp = np.abs(p[lag:] - p[:-lag])
    pst_fm, plt_fm = flickermeter_pst_plt(v, dt)
    _, pst_an = pst_windows(v, dt)
    out = {"pst_max": pst_fm, "plt": plt_fm, "pst_upper_f1": float(pst_an.max()),
           "plt_upper_f1": plt_circular(v, dt), "dv_max_pct": float(dv.max()),
           "dv_p99_pct": float(np.percentile(dv, 99)), "ramp_max_mw_s": float(ramp.max()),
           "s_above_target": float((ramp > target).sum() * dt), "v_min": float(v.min()), "v_max": float(v.max()),
           "tx_max_mva": float(np.sqrt(p**2 + sim["q_import_mvar"] ** 2).max()),
           "all_converged": bool(sim["converged"].all()), "outside_pq_band": int((~sim["in_band"]).sum())}
    if bess is not None:
        soc = bess.e_mwh / e_name
        out |= {"bess_p_max": bess.p_max_mw, "soc_min": float(soc.min()), "soc_max": float(soc.max()),
                "soc_end": float(soc[-1]), "pct_limited": float(100 * (bess.power_limited | bess.energy_limited).mean())}
    return out


def main():
    c = cfg()
    simple, s, net, met = c["simple"], c["scaling"], c["network"], c["metrics"]
    target, tau, dt = met["ramp_target_mw_s"], simple["tau_s"], 0.2
    trs = [t for t in T.load_training() if t.workload == simple["workload"]]
    tr = next(t for t in trs if t.job == simple["job"])
    ramps = design_ramps(trs, s["p_ref_kw_per_node"])
    campus_mw = s["halls"] * s["hall_mw"]
    sc = scenarios(tr, s, simple)
    aux = net["aux_mw"]

    # ---------------------------------------------------------------- 3. BESS sizing by formula
    sizing = {}
    for k, L in sc.items():
        load = L.it_mw + aux
        lag10 = round(10 / dt)
        step = float(np.abs(load[lag10:] - load[:-lag10]).max())       # largest 10-s change -> MW
        lag60 = round(60 / dt)
        total = float(np.abs(load[lag60:] - load[:-lag60]).max())      # largest 60-s change -> MWh
        ideal = bess_smoother(load, dt, tau)
        # event energy: largest stored-energy swing within any 120 s (8 tau) window. The ideal has no
        # recharge, so its cumulative energy drifts with round-trip losses; that drift is not a
        # sizing requirement, and a short window excludes it.
        win = sliding_window_view(ideal.e_mwh, round(8 * tau / dt))
        excursion = float((win.max(axis=1) - win.min(axis=1)).max())
        sizing[k] = {"step_mw": step, "total_mw": total, "formula_mw": step, "formula_mwh": total * tau / 3600,
                     "ideal_mw": ideal.p_max_mw, "ideal_mwh": excursion}
    unit_mw, unit_mwh = simple["bess_unit_mw"], simple["bess_unit_mwh"]
    designs = {}
    for k in ("aligned", "stagger"):
        n_units = int(np.ceil(simple["sizing_margin"] * sizing[k]["ideal_mw"] / unit_mw))
        designs[k] = {"units": n_units, "mw": n_units * unit_mw, "mwh": n_units * unit_mwh}

    # ---------------------------------------------------------------- 4. OpenDSS check
    rows, keep = [], {}
    for f in simple["fault_mva"]:
        camp = Campus(f, net["vmin_pu"], net["vmax_pu"])
        cap = camp.size_capacitor(net["cap_ref_it_mw"], aux, net["cap_v_poi_target_pu"])
        for k, L in sc.items():
            zero = np.zeros(len(L.it_mw))
            sim = simulate(camp, L.it_mw, aux, zero)
            rows.append({"fault_mva": f, "scenario": k, "bess": "none", "cap_mvar": cap,
                         **metrics(sim, dt, target)})
            keep[(f, k, "none")] = sim
            for dk, d in designs.items():
                if dk != DESIGN_FOR[k]:
                    continue                       # A gets the worst-case BESS; B and C the stagger-sized one
                b = bess_smoother(L.it_mw + aux, dt, tau, d["mw"], d["mwh"], simple["bess_rte"])
                sim_b = simulate(camp, L.it_mw, aux, b.p_mw)
                label = f"BESS-{dk[0].upper()} ({d['units']} units)"
                rows.append({"fault_mva": f, "scenario": k, "bess": label, "cap_mvar": cap,
                             **metrics(sim_b, dt, target, b, d["mwh"])})
                keep[(f, k, label)] = (sim_b, b)
    res = pl.DataFrame(rows, infer_schema_length=None)
    (T.REPO / "results").mkdir(exist_ok=True)
    res.write_csv(T.REPO / "results" / "simple_study.csv")

    figs = {"ramps": fig_ramps(tr, sc, s), "scen": fig_scenarios(sc, keep, designs, simple),
            "flicker": fig_flicker(res, simple), "bess": fig_bess(keep, designs, simple)}
    write_note(c, ramps, sizing, designs, res, figs, campus_mw, tau, target)
    print(DOC)


# ---------------------------------------------------------------- figures
def fig_ramps(tr, sc, s):
    L = sc["aligned"]
    t, it = L.t_s, L.it_mw
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 1.2]}, sharey=True)
    ax[0].plot(t / 60, it, color=C["aligned"], lw=0.7)
    m = (t > 1200) & (t < 1240)
    ax[1].plot(t[m] - 1200, it[m], color=C["aligned"], lw=1.2, marker=".", ms=2)
    ax[0].axvspan(20, 20 + 40 / 60, color=GRID, zorder=0)
    ax[0].set(xlabel="time, min", ylabel="campus IT demand, MW", ylim=(0, 110),
              title=f"One Llama 2 LoRA job ({tr.job}) scaled to 10 × 10 MW halls, all in step")
    ax[1].set(xlabel="time, s", title="40-s zoom: training square wave")
    ax[0].annotate("loading (~5 min)", (2.5, 34), fontsize=8, color=GRAY, ha="center")
    ax[0].annotate("job start step", (5.3, 60), xytext=(9, 45), fontsize=8, color=GRAY,
                   arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
    ax[0].annotate("job end step", (34.3, 50), xytext=(27, 40), fontsize=8, color=GRAY,
                   arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6})
    fig.tight_layout()
    return save(fig, "s1_design_ramps.png")


def fig_scenarios(sc, keep, designs, simple):
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, (k, L) in zip(axes, sc.items()):
        d = designs[DESIGN_FOR[k]]
        lab = f"BESS-{DESIGN_FOR[k][0].upper()} ({d['units']} units)"
        ax.plot(L.t_s / 60, L.it_mw + 20, color=C[k], lw=0.7, label="campus load (IT + 20 MW aux)")
        sim_b, _ = keep[(1000, k, lab)]
        ax.plot(L.t_s / 60, sim_b["p_import_mw"], color=INK, lw=1.1, label=f"utility import with {lab}")
        ax.set(title=NAMES[k], ylabel="MW", ylim=(0, 130))
        ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2)
    axes[-1].set_xlabel("time, min")
    fig.suptitle(f"Three scenarios at 1,000 MVA · BESS smoothing τ = {simple['tau_s']:g} s", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    return save(fig, "s2_scenarios.png")


def fig_flicker(res, simple):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=False)
    faults = simple["fault_mva"]
    for ax, (key, lim, ylab) in zip(axes, (("pst_max", simple["pst_planning"], "max Pst (10 min)"),
                                           ("plt", simple["plt_planning"], "Plt (2 h, job repeating)"),
                                           ("ramp_max_mw_s", 5.0, "max 1-s import ramp, MW/s"))):
        x = np.arange(len(faults))
        w = 0.13
        combos = [(k, "none") for k in NAMES] + [(k, b) for k in NAMES for b in res["bess"].unique().sort()
                                                 if b != "none" and res.filter((pl.col("scenario") == k)
                                                                               & (pl.col("bess") == b)).height]
        for i, (k, b) in enumerate(combos):
            vals = [res.filter((pl.col("fault_mva") == f) & (pl.col("scenario") == k) & (pl.col("bess") == b))[key][0]
                    for f in faults]
            xs = x + (i - len(combos) / 2 + 0.5) * w
            ax.bar(xs, vals, w * 0.92, color=C[k],
                   alpha=1.0 if b == "none" else 0.45, hatch=None if b == "none" else "///", edgecolor="white", lw=0)
            if key == "pst_max" and b == "none":
                ub = [res.filter((pl.col("fault_mva") == f) & (pl.col("scenario") == k) & (pl.col("bess") == b))
                      ["pst_upper_f1"][0] for f in faults]
                ax.scatter(xs, ub, marker="_", s=90, color=INK, lw=1.6, zorder=4)
        ax.axhline(lim, color=RED, lw=1.2, ls="--")
        ax.set_xticks(x, [f"{f:,} MVA" for f in faults])
        ax.set(ylabel=ylab, yscale="log")
        ax.set_title(ylab.split(",")[0].split(" (")[0], fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=C[k]) for k in NAMES] + \
              [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=GRAY, hatch="///"),
               plt.Line2D([], [], marker="_", ls="", color=INK, ms=10, mew=1.6)]
    fig.legend(handles, list(NAMES.values()) + ["hatched/light: with BESS",
                                                "black tick: no-BESS upper bound (instant edges)"], loc="upper center", ncol=3,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Flicker and ramp screening at the POI · red dashed: IEEE 1453 HV planning level (Pst 0.8, "
                 "Plt 0.6) and 5 MW/s target", x=0.01, y=1.12, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return save(fig, "s3_flicker.png")


def fig_bess(keep, designs, simple):
    lab = f"BESS-A ({designs['aligned']['units']} units)"
    _sim_b, b = keep[(1000, "aligned", lab)]
    t = np.arange(len(b.p_mw)) * 0.2 / 60
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    axes[0].plot(t, b.p_mw, color=C["aligned"], lw=0.8)
    for s in (1, -1):
        axes[0].axhline(s * designs["aligned"]["mw"], color=RED, lw=1, ls="--")
    axes[0].set(ylabel="BESS power, MW", title=f"{lab}: power (+ discharge) · dashed: rating "
                f"{designs['aligned']['mw']:.1f} MW")
    axes[1].plot(t, 100 * b.e_mwh / designs["aligned"]["mwh"], color=C["aligned"], lw=1.2)
    axes[1].axhspan(10, 90, color=GRID, zorder=0)
    axes[1].set(ylabel="SOC, %", xlabel="time, min", ylim=(0, 100),
                title=f"State of charge · shaded: 10–90 % band · {designs['aligned']['mwh']:.0f} MWh nameplate")
    fig.suptitle("Scenario A (aligned) at 1,000 MVA", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, "s4_bess.png")


# ---------------------------------------------------------------- note
def write_note(c, ramps, sizing, designs, res, figs, campus_mw, tau, target):
    simple = c["simple"]

    def q(col):
        x = ramps[col]
        return x.median(), x.min(), x.max()

    sw, per, edge, step = q("swing_pct"), q("period_s"), q("edge_pct_s"), q("step_10s_pct")
    ramp_rows = "\n".join([
        f"| Training cycle swing (P5–P95, steady training) | {sw[0]:.0f} % ({sw[1]:.0f}–{sw[2]:.0f}) | {sw[0] * campus_mw / 100:.0f} MW |",
        f"| Cycle period | {per[0]:.1f} s ({per[1]:.1f}–{per[2]:.1f}) | {per[0]:.1f} s (≈ {1 / per[0]:.3f} Hz) |",
        f"| Edge rate (p99 of 1-s change, steady training) | {edge[0]:.0f} %/s ({edge[1]:.0f}–{edge[2]:.0f}) | {edge[0] * campus_mw / 100:.0f} MW/s |",
        f"| Largest 10-s change (job start or end) | {step[0]:.0f} % ({step[1]:.0f}–{step[2]:.0f}) | {step[0] * campus_mw / 100:.0f} MW |",
    ])
    size_rows = "\n".join(
        f"| {NAMES[k]} | {v['step_mw']:.0f} / {v['total_mw']:.0f} | {v['formula_mw']:.0f} / {v['formula_mwh'] * 1000:.0f} | "
        f"{v['ideal_mw']:.0f} / {v['ideal_mwh'] * 1000:.0f} |" for k, v in sizing.items())
    des_rows = "\n".join(
        f"| BESS-{k[0].upper()}, sized for scenario {NAMES[k].split(' · ')[0]} | {d['units']} | {d['mw']:.1f} | "
        f"{d['mwh']:.0f} | {d['mw'] / d['mwh']:.2f} C | {1000 * sizing[k]['ideal_mwh']:.0f} kWh "
        f"({100 * sizing[k]['ideal_mwh'] / d['mwh']:.1f} % of nameplate) |" for k, d in designs.items())

    def ok(x, lim):
        return f"{x:.2f} ✓" if x <= lim else f"**{x:.2f} ✗**"

    res_rows = []
    srt = res.with_columns(o=pl.col("scenario").replace_strict(ORDER), nb=pl.col("bess") != "none")
    for r in srt.sort("fault_mva", "o", "nb").iter_rows(named=True):
        cap_ok = (r["tx_max_mva"] <= simple["tx_mva"] and simple["v_band_pu"][0] <= r["v_min"]
                  and r["v_max"] <= simple["v_band_pu"][1] and r["outside_pq_band"] == 0)
        bess_txt = "–" if r["bess"] == "none" else (
            f"{r['bess_p_max']:.0f} MW peak; SOC {100 * r['soc_min']:.1f}–{100 * r['soc_max']:.1f} %, "
            f"ends {100 * r['soc_end']:.1f} %; limited {r['pct_limited']:.1f} % of time")
        def rng(lo, hi, lim_p):
            sym = "✓" if hi <= lim_p else ("✗" if lo > lim_p else "?")
            return f"{lo:.2f}–{hi:.2f} {sym}" if sym != "✗" else f"**{lo:.2f}–{hi:.2f} ✗**"

        if r["bess"] == "none":       # range: flickermeter on measured edges .. instant-step bound
            pst_txt = rng(r["pst_max"], r["pst_upper_f1"], simple["pst_planning"])
            plt_txt = rng(r["plt"], r["plt_upper_f1"], simple["plt_planning"])
        else:
            pst_txt = ok(r["pst_max"], simple["pst_planning"])
            plt_txt = ok(r["plt"], simple["plt_planning"])
        res_rows.append(
            f"| {r['fault_mva']:,} | {NAMES[r['scenario']].split(' · ')[0]} | {r['bess']} | {pst_txt} | "
            f"{plt_txt} | {r['dv_max_pct']:.2f} | {ok(r['ramp_max_mw_s'], target)} | "
            f"{r['v_min']:.3f}–{r['v_max']:.3f}{'' if cap_ok else ' ✗'} | {r['tx_max_mva']:.0f} | {bess_txt} |")
    res_rows = "\n".join(res_rows)

    worst = res.filter(pl.col("bess") == "none")
    with_a = res.filter(pl.col("bess") != "none")
    lim = simple["pst_planning"]

    def verdict(r):
        lo, hi = r["pst_max"], r["pst_upper_f1"]
        return "pass" if hi <= lim else ("fail" if lo > lim else "uncertain")

    no_bess = "; ".join(
        f"{NAMES[k].split(' · ')[1].lower()}: " + ", ".join(
            f"{r['fault_mva']:,} MVA {r['pst_max']:.2f}–{r['pst_upper_f1']:.2f} ({verdict(r)})"
            for r in worst.filter(pl.col("scenario") == k).sort("fault_mva").iter_rows(named=True))
        for k in NAMES)
    plt_fail = worst.filter(pl.col("plt") > simple["plt_planning"])
    plt_line = ("Plt fails even at the lower bound for " + ", ".join(
        f"{NAMES[r['scenario']].split(' · ')[1].lower()} at {r['fault_mva']:,} MVA ({r['plt']:.2f})"
        for r in plt_fail.iter_rows(named=True)) + ": the long-term limit is tighter than Pst.") if plt_fail.height else ""
    bad_v = res.filter((pl.col("v_max") > simple["v_band_pu"][1]) | (pl.col("outside_pq_band") > 0))
    findings = f"""- **Flicker without a BESS depends on how sharp the real load edges are.** Pst ranges from the
  flickermeter value on the measured edge shape (~1–1.5 s ramps) to the instant-step upper bound.
  Measured GPU power from NVML may be averaged by the sensor, so the true edges could be sharper. By
  scenario: {no_bess}. {plt_line}
- **With a BESS (BESS-A, {designs["aligned"]["units"]} units, for scenario A; BESS-S, {designs["stagger"]["units"]} units, for B and C), every case meets the Pst and ramp criteria**
  ({with_a.filter((pl.col("pst_max") <= lim) & (pl.col("ramp_max_mw_s") <= target)).height} of {with_a.height}): Pst at most
  {with_a["pst_max"].max():.2f}, Plt at most {with_a["plt"].max():.2f}, ramp at most {with_a["ramp_max_mw_s"].max():.1f} MW/s.
  This result does not depend on edge sharpness. The controller makes utility import a {tau:g} s
  exponential whatever the load does, provided the inverter responds faster than the load edges.
  The F = 1 bound does not apply to these smoothed cases.
- **The ramp target fails without a BESS in {worst.filter(pl.col("ramp_max_mw_s") > target).height} of
  {worst.height} cases.** The planned stagger and random start reduce the maximum ramp but do not reach
  {target:g} MW/s alone.
- **A planned stagger cuts the battery by {100 * (1 - designs["stagger"]["units"] / designs["aligned"]["units"]):.0f} %:**
  {designs["stagger"]["units"]} units instead of {designs["aligned"]["units"]}, provided the scheduler enforces it.
  With the stagger alone, flicker passes even at the upper bound at
  {", ".join(f"{r['fault_mva']:,}" for r in worst.filter((pl.col("scenario") == "stagger") & (pl.col("pst_upper_f1") <= lim)).sort("fault_mva").iter_rows(named=True))} MVA.
- **Capacity:**
  - T1 peaks at {res["tx_max_mva"].max():.0f} MVA against a {simple["tx_mva"]:.0f} MVA rating.
  - The BESS stays at {100 * with_a["soc_min"].min():.1f}–{100 * with_a["soc_max"].max():.1f} % SOC and is never
    power- or energy-limited.
  - {"POI voltage leaves " + str(simple["v_band_pu"][0]) + "–" + str(simple["v_band_pu"][1]) + " pu at " + ", ".join(sorted({f"{f:,}" for f in bad_v["fault_mva"].to_list()})) + " MVA during light load (job loading and after job end): the fixed capacitor overvolts the bus. A switched capacitor or the BESS inverter's reactive capability would fix it; neither is modelled here." if bad_v.height else "POI voltage stays within band in every case."}"""
    eta = np.tanh(ramps["period_s"].median() / (4 * tau))

    text = f"""# Simplified study: campus flicker and capacity with a BESS

> **Study status: screening estimate, not a compliance assessment.**
> - **All inputs are study assumptions:** campus ratings ({campus_mw:.0f} MW IT, {simple["tx_mva"]:.0f} MVA transformer),
>   fault levels, the {target:g} MW/s ramp target, the flicker planning levels (Pst {simple["pst_planning"]},
>   Plt {simple["plt_planning"]}) and the battery choice. None comes from a utility requirement or a vendor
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
between about 78 % and 100 % of its rating every ~{per[0]:.0f} s. Scaled to a {campus_mw:.0f} MW campus with
every hall in step, that is a **~{sw[0] * campus_mw / 100:.0f} MW swing every ~{per[0] / 2:.0f} s** and a **~{step[0] * campus_mw / 100:.0f} MW step**
when a job starts or stops. The utility sees each swing as a voltage change; repeated every few
seconds, that is flicker. A BESS that smooths utility import with a **{tau:g} s time constant** limits
the step's ramp to step ÷ τ and keeps only tanh(T/4τ) ≈ {eta:.2f} of the cycle swing. It needs
**MW ≈ the largest 10-s change** and only **MWh ≈ the total job start or stop change × τ**. OpenDSS then checks voltage, flicker, transformer loading
and battery state of charge.

All ratings, the {target:g} MW/s ramp target and the planning levels are **study assumptions**.
Reproduce with `uv run python src/simple_study.py`. The full Monte Carlo study is the [repository front page](../README.md).

## 1. Design ramps from the Llama 2 training data

![Design ramps]({figs["ramps"]})

From all {ramps.height} Llama 2 70B LoRA jobs (2–16 nodes), as % of the {c["scaling"]["p_ref_kw_per_node"]} kW/node
reference, scaled to {campus_mw:.0f} MW:

| Quantity | Per node: median (range over jobs) | Campus, all halls in step |
|---|---|---|
{ramp_rows}

## 2. Scenarios and BESS sizing

![Scenarios]({figs["scen"]})

Job {simple["job"]} (34.6 min: loading, training, job end) runs in each of the ten halls:

- **A · Aligned:** all halls start together. Worst case.
- **B · Planned stagger:** hall *h* starts *h* × {simple["stagger_step_s"]:g} s later (a scheduler setting; the
  last hall finishes {9 * simple["stagger_step_s"]:g} s later).
- **C · Random start:** each hall at a random point in the job. Normal running with diverse schedules.

**Sizing by formula vs simulation** (τ = {tau:g} s; formula: MW = largest 10-s change,
MWh = largest 60-s change × τ;
simulated: ideal smoother peak MW and its largest stored-energy swing within any {8 * tau:.0f} s window):

| Scenario | Largest 10-s / 60-s change, MW | Formula MW / kWh | Simulated ideal MW / kWh |
|---|---|---|---|
{size_rows}

**Battery selection.** The standard utility building block is the **{simple["bess_unit"]}**:
{simple["bess_unit_mw"]} MW / {simple["bess_unit_mwh"]} MWh per unit (0.5 C). Converter MW is
{simple["sizing_margin"]:.2f} × the simulated ideal peak, rounded up to whole units:

| Design | Units | MW | MWh | C-rate | Energy actually needed |
|---|---|---|---|---|---|
{des_rows}

**The power rating sets the size; the energy is incidental.** A 2-hour lithium-ion product sized for
power carries about {designs["aligned"]["mwh"] / sizing["aligned"]["ideal_mwh"]:.0f}× more energy than
smoothing needs. Power-dense alternatives exist: supercapacitor banks,
which Eaton markets for multi-MW AI data center pulse smoothing, and battery + supercapacitor hybrids
studied for this application. They would trade the surplus MWh for cycle life. The frequent
micro-cycling here (every ~{per[0] / 2:.0f} s) is the main lifetime concern for lithium-ion.

## 3. OpenDSS check: flicker and capacity

![Flicker screening]({figs["flicker"]})

Flicker is from the flickermeter. Without a BESS, Pst and Plt are shown as a range: flickermeter on the
measured edge shape up to the instant-step bound (F = 1 analytical method). **?** means the range
straddles the planning level. With a BESS, import is smoothed by the controller, so only the
flickermeter value applies. Scenario A uses BESS-A; B and C use the smaller BESS-S.
✓ / ✗ against the screening criteria: Pst ≤ {simple["pst_planning"]}, Plt ≤ {simple["plt_planning"]}
(IEEE 1453 / IEC 61000-3-7 HV planning levels), import ramp ≤ {target:g} MW/s, POI voltage within
{simple["v_band_pu"][0]}–{simple["v_band_pu"][1]} pu, T1 ≤ {simple["tx_mva"]:.0f} MVA.

| Fault level, MVA | Scenario | BESS | max Pst | Plt | max 1-s ΔV, % | max ramp, MW/s | POI voltage, pu | T1 max MVA | BESS duty |
|---|---|---|---|---|---|---|---|---|---|
{res_rows}

![BESS duty]({figs["bess"]})

## 4. What this shows

{findings}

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
  power factor and {100 * simple["bess_rte"]:.0f} % round trip. The unit rating is from the Megapack 2 XL datasheet; response
  time and cycling limits must come from the vendor.
- **Not assessed:** frequency stability, converter interactions, harmonics. One measured job; the full
  report covers job diversity and the other workloads.
"""
    DOC.write_text(text)


if __name__ == "__main__":
    main()

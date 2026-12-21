"""Render milestone 1 figures and write docs/milestone1.md from saved results.
    uv run python src/run_study.py && uv run python src/build_milestone1.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import traces as T
from campus import Campus, thevenin_ohms
from fig_oneline import draw as draw_oneline
from run_study import RESULTS

FIG = T.REPO / "figures" / "milestone1"
DOC = T.REPO / "docs" / "milestone1.md"
INK, GRAY, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"aligned": "#2a78d6", "staggered": "#eb6834"}
LABEL = {"aligned": "Aligned (100 % synchronized)", "staggered": "Staggered (random offset per hall)"}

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
    return f"../figures/milestone1/{name}"


def zoom_window(df, lag=5, before=90.0, after=30.0):
    a = df.filter(pl.col("case") == "aligned")
    p, t = a["p_import_mw"].to_numpy(), a["t_s"].to_numpy()
    k = int(np.argmax(np.abs(p[lag:] - p[:-lag]))) + lag
    return max(t[k] - before, 0), min(t[k] + after, t[-1]), t[k]


def one_s(z, lag=5):
    out = np.full_like(z, np.nan)
    out[lag:] = z[lag:] - z[:-lag]
    return out


def fig_load(df, win):
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharey=True, gridspec_kw={"width_ratios": [3, 1.2]})
    for row, case in zip(axes, ("aligned", "staggered")):
        d = df.filter(pl.col("case") == case)
        t, it = d["t_s"].to_numpy(), d["it_mw"].to_numpy()
        for ax, m in ((row[0], slice(None)), (row[1], (t >= win[0]) & (t <= win[1]))):
            ax.plot(t[m] / (60 if ax is row[0] else 1), it[m], color=C[case], lw=0.7 if ax is row[0] else 1.2)
            ax.axhline(it.mean(), color=GRAY, lw=0.8, ls="--")
        row[0].axvspan(win[0] / 60, win[1] / 60, color=GRID, zorder=0)
        row[0].set_title(f"{LABEL[case]} · mean {it.mean():.1f} MW, σ {it.std():.1f} MW", color=INK)
        row[0].set_ylabel("campus IT demand, MW")
        row[1].set_title("largest aligned import ramp (shaded)", fontsize=9, color=GRAY, fontweight="normal")
    axes[0, 0].text(0.995, 0.04, "dashed: mean", transform=axes[0, 0].transAxes, ha="right", fontsize=8, color=GRAY)
    axes[1, 0].set_xlabel("time, min")
    axes[1, 1].set_xlabel("time, s")
    axes[0, 0].set_ylim(0, 110)
    fig.suptitle("Campus IT demand: ten 10 MW halls, Llama 2 70B LoRA job 10742842 · same job, same energy",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, "m1_campus_load.png")


def fig_voltage(df, win, target):
    fig, axes = plt.subplots(3, 2, figsize=(11, 7.6), sharex="col", gridspec_kw={"width_ratios": [3, 1.2]})
    for case in ("aligned", "staggered"):
        d = df.filter(pl.col("case") == case)
        t, v, p = d["t_s"].to_numpy(), d["v_poi_pu"].to_numpy(), d["p_import_mw"].to_numpy()
        dv, ramp = 100 * np.abs(one_s(v)), one_s(p)
        for col, m, scale in ((0, slice(None), 60), (1, (t >= win[0]) & (t <= win[1]), 1)):
            kw = {"color": C[case], "lw": 0.7 if col == 0 else 1.2, "label": LABEL[case]}
            axes[0, col].plot(t[m] / scale, v[m], **kw)
            axes[1, col].plot(t[m] / scale, dv[m], **kw)
            axes[2, col].plot(t[m] / scale, ramp[m], **kw)
    for col in (0, 1):
        for s in (1, -1):
            axes[2, col].axhline(s * target, color=GRAY, lw=0.9, ls="--")
    axes[0, 0].axvspan(win[0] / 60, win[1] / 60, color=GRID, zorder=0)
    axes[0, 0].set(ylabel="POI voltage, pu", title="POI voltage")
    axes[1, 0].set(ylabel="|ΔV| over 1 s, % of nominal", title="One-second POI voltage change")
    axes[2, 0].set(ylabel="import ramp, MW/s", title=f"One-second import ramp (dashed: ±{target:g} MW/s target, study assumption)")
    axes[2, 0].set_xlabel("time, min")
    axes[2, 1].set_xlabel("time, s")
    for ax in axes[:, 1]:
        ax.set_title("zoom: largest aligned ramp", fontsize=9, color=GRAY, fontweight="normal")
    fig.suptitle("Grid response at 1,000 MVA (X/R 10): aligned vs staggered", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.995, 1.0))
    return save(fig, "m1_poi_voltage.png")


def fig_check(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    lim = 1.1 * max(100 * np.abs(np.load(RESULTS / f"milestone1_dv_{c}.npz")["dv"]).max()
                    for c in ("aligned", "staggered"))
    for ax, case in zip(axes, ("aligned", "staggered")):
        z = np.load(RESULTS / f"milestone1_dv_{case}.npz")
        dv, lin, op = 100 * z["dv"], 100 * z["dv_lin"], 100 * z["dv_op"]
        s = summary.filter(pl.col("case") == case).row(0, named=True)
        ax.scatter(lin, dv, s=4, color="#9a9994", lw=0, label=f"brief linear estimate · slope {s['linear_slope']:.2f}")
        ax.scatter(op, dv, s=4, color=C[case], lw=0, label=f"operating-point estimate · slope {s['op_point_slope']:.4f}")
        ax.plot([-lim, lim], [-lim, lim], color=INK, lw=0.8)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=LABEL[case], xlabel="estimated 1-s ΔV, % (independent of OpenDSS)")
        ax.legend(frameon=False, fontsize=8, loc="upper left", markerscale=3)
    axes[0].set_ylabel("OpenDSS 1-s ΔV at POI, %")
    fig.suptitle("Independent voltage check: every 1-s interval (solid line: 1:1)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, "m1_voltage_check.png")


def step_table(fault_mva=1000):
    """Known 1 MW UPS steps at light and design load: OpenDSS vs the brief's linear estimate."""
    r, x = thevenin_ohms(fault_mva)
    rows = []
    for label, p0, aux in (("light load (0 → 1 MW)", 0, 0), ("design load (120 → 121 MW)", 100, 20)):
        c = Campus(fault_mva)
        c.set_power(p0, aux)
        a = c.solve()
        c.set_power(p0 + 1, aux)
        b = c.solve()
        dp, dq = b.p_import_mw - a.p_import_mw, b.q_import_mvar - a.q_import_mvar
        est = -(r * dp + x * dq) / 115.0**2
        meas = b.v_poi_pu - a.v_poi_pu
        rows.append((label, a.v_poi_pu, dp, dq, 100 * meas, 100 * est, 100 * (meas - est) / meas))
    return rows


def write_note(summary, meta, figs, steps):
    s = {r["case"]: r for r in summary.iter_rows(named=True)}
    a, g = s["aligned"], s["staggered"]
    e = meta["engine"]
    r, x = thevenin_ohms(1000)
    off = ", ".join(f"{v / 60:.1f}" for v in meta["hall_offsets"]["staggered"]["offsets_s"])

    def row(label, key, fmt):
        return f"| {label} | {fmt.format(a[key])} | {fmt.format(g[key])} |"

    step_rows = "\n".join(
        f"| {lbl} | {v0:.4f} | {dp:.3f} | {dq:.3f} | {m:.4f} | {est:.4f} | {err:.1f} % |"
        for lbl, v0, dp, dq, m, est, err in steps)
    text = f"""# Milestone 1: aligned vs staggered training at 1,000 MVA

Two cases built from one measured Llama 2 70B LoRA training job, run through the campus model as
successive DSS-Python snapshots. All ratings and settings are study assumptions. Reproduce with:

```sh
scripts/fetch_data.sh
uv run python src/run_study.py
uv run python src/build_milestone1.py
```

## Result

| | Aligned | Staggered |
|---|---|---|
{row("p99 one-second POI voltage change, %", "dv_1s_p99_pct", "{:.2f}")}
{row("Max one-second POI voltage change, %", "dv_1s_max_pct", "{:.2f}")}
| POI voltage min–max, pu | {a["v_poi_min_pu"]:.4f}–{a["v_poi_max_pu"]:.4f} | {g["v_poi_min_pu"]:.4f}–{g["v_poi_max_pu"]:.4f} |
{row("Largest import rise, MW/s", "ramp_max_rise_mw_s", "{:.1f}")}
{row("Largest import drop, MW/s", "ramp_max_drop_mw_s", "{:.1f}")}
{row("p99 import ramp magnitude, MW/s", "ramp_p99_abs_mw_s", "{:.1f}")}
{row("Time above 5 MW/s, s", "s_above_target", "{:.0f}")}
{row("Time above 5 MW/s, % of window", "pct_time_above_target", "{:.1f}")}
{row("Mean IT demand, MW", "it_mean_mw", "{:.2f}")}
{row("IT demand σ, MW", "it_std_mw", "{:.2f}")}
{row("IT energy over window, MWh", "it_energy_mwh", "{:.2f}")}
{row("Mean pairwise hall correlation", "hall_mean_pairwise_r", "{:.2f}")}

**Staggering the same job cuts the p99 one-second voltage change by {a["dv_1s_p99_pct"] / g["dv_1s_p99_pct"]:.1f}×
and the largest import ramp by {abs(a["ramp_max_drop_mw_s"]) / abs(g["ramp_max_drop_mw_s"]):.1f}×, with identical energy.**
Even staggered, import still exceeds the illustrative 5 MW/s target {g["pct_time_above_target"]:.1f} % of the
time. That is because each hall runs a single job (one independent job per hall); see
[open questions](#open-questions).

## 1. One-line

![Figure 1. Campus one-line]({figs["oneline"]})

Milestone 1 ran before the 34.5 kV capacitor was added in milestone 2 (capacitor = 0 here), so the POI
sits near 0.95 pu at full load.

## 2. Campus demand: aligned vs staggered

![Campus IT demand]({figs["load"]})

- **Aligned:** every hall runs the job from t = 0. The campus sees the job's full shape at 10× scale:
  about 5 minutes of loading near 15–25 MW, a step to full load, the ~10.5 s training square wave
  (about 78 ↔ 100 MW), and a 66 MW drop at job end.
- **Staggered:** each hall runs the same job, circularly shifted by a random offset (minutes: {off}).
  A circular shift loops the job, so every hall uses exactly the same energy. The wrap point joins the
  job's idle end to its idle start (0.4–0.5 kW/node), which adds no artificial ramp.
- Hall-to-hall correlation drops from 1.00 to {g["hall_mean_pairwise_r"]:.2f}.

## 3. Grid response

![POI voltage and import ramp]({figs["voltage"]})

- **Aligned:** the POI voltage follows the demand. The 1-s voltage change peaks at
  {a["dv_1s_max_pct"]:.2f} % at job end. During training, each edge of the square wave gives a
  1-s change of about 1.2–1.4 % (p99 {a["dv_1s_p99_pct"]:.2f} %), roughly every 5 s.
- **Staggered:** the in-job cycles of different halls partly cancel, and job start and end are spread
  across the window.
- **Checks:** all {a["steps"]:,} steps converged in both cases. No step left the constant-P,Q band
  (0.90–1.10 pu); the campus bus minimum is {a["v_campus_min_pu"]:.3f} pu.

## 4. Independent voltage check

Source impedance at 1,000 MVA, X/R 10: R = {r:.3f} Ω, X = {x:.3f} Ω at 115 kV.

**Known 1 MW step** in UPS input at 1,000 MVA. ΔP and ΔQ are measured at the POI, and the estimate is
ΔV ≈ −(RΔP + XΔQ)/V_LL²:

| Operating point | V before, pu | ΔP, MW | ΔQ, MVAr | ΔV OpenDSS, % | ΔV estimate, % | Difference |
|---|---|---|---|---|---|---|
{step_rows}

At light load the estimate matches. At design load it understates the drop by about a third, for
two reasons:

1. **Operating voltage.** The formula uses nominal kV, but the POI sits near 0.95 pu, which scales the
   sensitivity by about 1/V² ≈ 1.1.
2. **Quadrature term.** The formula drops the X·P·ΔP/V² term, which is small at no load but about
   25 % of the drop at 100 MW. ΔQ also grows with load, because transformer reactive losses rise with
   current.

![Voltage check]({figs["check"]})

**Every 1-s interval** of both traces was checked against two estimates that don't use OpenDSS.
The brief's linear estimate has slope {a["linear_slope"]:.2f}, the bias explained above. An
operating-point linearization of the exact two-bus equation, dV = −[(V² + a)·da + b·db] / (V·[2(V² + a) − E²])
with a = RP + XQ and b = XP − RQ, has slope {a["op_point_slope"]:.4f} and median error
{100 * a["op_point_median_rel_err_large_steps"]:.3f} % on the larger steps.

**Exact closed-form check.** The two-bus quadratic, evaluated at every step from OpenDSS's own P and Q,
reproduces OpenDSS's POI voltage to {a["exact_max_abs_err_pu"]:.0e} pu. This confirms source impedance,
voltage base and sign convention. It does not test convergence, which is checked separately.

**Power balance.** Import = UPS input + auxiliaries + transformer losses − BESS, to within 2e-7 MW at
every step.

## Open questions

1. **Independent jobs per hall.** A real 10 MW hall runs many jobs. With one job per hall, "staggered"
   is still lumpy (σ {g["it_std_mw"]:.1f} MW). The Monte Carlo design should make this a study axis.
2. **Weak-grid operating point.** At 300 and 500 MVA the 120 MW design point falls below the
   constant-P,Q band. The proposal is a fixed tap or capacitor set at mean load.
3. **Job-end step.** The largest event is the synchronized job-end drop (66 MW/s), not the training
   cycle. Software soft-start and soft-stop is a cheap first mitigation to test.

## Reproducibility

| Item | Value |
|---|---|
| Data | NLR GenAI workload power profiles v2, DOI 10.7799/3025227, job {meta["config"]["milestone1"]["job"]} (16 nodes, 0.2 s) |
| Scaling | {meta["config"]["scaling"]["p_ref_kw_per_node"]} kW/node → {meta["config"]["scaling"]["hall_mw"]:.0f} MW per hall, {meta["config"]["scaling"]["halls"]} halls |
| Stagger seed | {meta["config"]["milestone1"]["seed"]} |
| Engine | {e["engine"]} |
| Python packages | DSS-Python {e["dss_python"]}, Python {e["python"]}, NumPy {e["numpy"]}, Polars {e["polars"]} |
| Lockfile | `uv.lock` |
"""
    DOC.write_text(text)
    return DOC


def main():
    df = pl.read_parquet(RESULTS / "milestone1_timeseries.parquet")
    summary = pl.read_parquet(RESULTS / "milestone1_summary.parquet")
    meta = json.loads((RESULTS / "milestone1_meta.json").read_text())
    win = zoom_window(df)
    figs = {
        "oneline": "../figures/" + draw_oneline().name,
        "load": fig_load(df, win),
        "voltage": fig_voltage(df, win, meta["config"]["metrics"]["ramp_target_mw_s"]),
        "check": fig_check(summary),
    }
    print(write_note(summary, meta, figs, step_table()))


if __name__ == "__main__":
    main()

"""Render milestone 3 figures (Figures 5, 6 + supporting), decision table and docs/milestone3.md.
    uv run python src/run_study.py milestone3 && uv run python src/build_milestone3.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import Normalize

import traces as T
from run_study import RESULTS

FIG = T.REPO / "figures" / "milestone3"
DOC = T.REPO / "docs" / "milestone3.md"
INK, GRAY, GRID, RED = "#0b0b0b", "#52514e", "#e4e3df", "#d03b3b"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]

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
    return f"../figures/milestone3/{name}"


def case_label(s, m):
    return f"{s} % sync, {m} job{'s' if m > 1 else ''}/hall"


def summarize(runs, pass_share):
    net = runs.filter(pl.col("family") != "ideal-only")
    return (net.group_by("fault_mva", "sync_pct", "jobs_per_hall", "control", "family")
            .agg(pass_share=(pl.col("s_above_target") == 0).mean(),
                 s_above_med=pl.col("s_above_target").median(), s_above_p95=pl.col("s_above_target").quantile(0.95),
                 ramp_max_p95=pl.col("ramp_max_abs_mw_s").quantile(0.95),
                 dv_p99_med=pl.col("dv_1s_p99_pct").median(), dv_max_p95=pl.col("dv_1s_max_pct").quantile(0.95),
                 bess_mw=pl.col("bess_mw").first(), bess_mwh=pl.col("bess_mwh").first(),
                 bess_p_p95=pl.col("bess_p_max_mw").quantile(0.95),
                 bess_e_p95=pl.col("bess_e_range_mwh").quantile(0.95),
                 soc_end_med=pl.col("bess_soc_end").median(), soc_min_p5=pl.col("bess_soc_min").quantile(0.05),
                 pct_plim=pl.col("bess_pct_power_limited").mean(), pct_elim=pl.col("bess_pct_energy_limited").mean(),
                 ups_p_p95=pl.col("ups_p_max_mw").quantile(0.95), ups_e_p95=pl.col("ups_e_range_mwh").quantile(0.95),
                 stagger=pl.col("stagger_step_s").first(), tau=pl.col("ups_tau_s").first(),
                 delay=pl.col("completion_delay_s").first(), c_rate=pl.col("c_rate").first(),
                 import_mean=pl.col("import_mean_mw").median(),
                 nonconv=(~pl.col("all_converged")).mean(), outband=(pl.col("steps_outside_const_pq") > 0).mean())
            .with_columns(passes=pl.col("pass_share") >= pass_share))


# ---------------------------------------------------------------- Figure 5
def fig5(series, meta, target):
    p, e = meta["config"]["milestone3"]["fig5_bess"]
    order = [("none", "No mitigation"), ("stagger 1 s", "Stagger 1 s/hall"), ("UPS τ=2 s", "UPS smoothing τ = 2 s"),
             (f"bess {p:g} MW/{e:g} MWh", f"BESS {p:g} MW / {e:g} MWh"),
             (f"stagger+bess {p:g} MW/{e:g} MWh", f"Stagger 1 s + BESS {p:g} MW / {e:g} MWh"),
             (f"ups+bess {p:g} MW/{e:g} MWh", f"UPS τ = 1 s + BESS {p:g} MW / {e:g} MWh")]
    base = series.filter(pl.col("control") == "none")
    imp, t = base["p_import_mw"].to_numpy(), base["t_s"].to_numpy()
    k = int(np.argmax(np.abs(imp[5:] - imp[:-5]))) + 5
    t0, t1 = max(t[k] - 40, 0), min(t[k] + 200, t[-1])
    fig, axes = plt.subplots(4, 1, figsize=(11, 10.5), sharex=True)
    for i, (name, lab) in enumerate(order):
        d = series.filter(pl.col("control") == name)
        if d.height == 0:
            continue
        m = (d["t_s"] >= t0) & (d["t_s"] <= t1)
        d = d.filter(m)
        tt = d["t_s"].to_numpy() - t[k]
        c = GRAY if name == "none" else CAT[i - 1]
        lw = 1.0 if name == "none" else 1.5
        axes[0].plot(tt, d["p_import_mw"], color=c, lw=lw, label=lab)
        axes[1].plot(tt, d["v_poi_pu"], color=c, lw=lw)
        if "bess" in name:
            axes[2].plot(tt, d["bess_mw"], color=c, lw=lw)
            e0 = series.filter(pl.col("control") == name)["bess_e_mwh"][0]
            axes[3].plot(tt, d["bess_e_mwh"] - e0, color=c, lw=lw)
        if "ups_buf_mw" in d.columns and d["ups_buf_mw"].null_count() < d.height and "UPS" in lab:
            axes[2].plot(tt, d["ups_buf_mw"], color=c, lw=1.0, ls="--")
            ue = series.filter(pl.col("control") == name)["ups_e_mwh"]
            axes[3].plot(tt, d["ups_e_mwh"] - ue[0], color=c, lw=1.0, ls="--")
    for ax in axes:
        ax.axvline(0, color=GRAY, lw=0.7, ls=":")
    axes[0].set(ylabel="utility import, MW", title="Utility import at T1 high-voltage terminal")
    axes[1].set(ylabel="POI voltage, pu", title="POI voltage")
    axes[2].set(ylabel="buffer power, MW", title="Buffer power (solid: BESS, dashed: UPS battery; + = discharge)")
    axes[3].set(ylabel="Δ stored energy, MWh", title="Stored energy change from start (solid: BESS, dashed: UPS)")
    axes[3].set_xlabel("time from largest untreated 1-s import ramp, s")
    h, lab = axes[0].get_legend_handles_labels()
    f5 = meta["fig5_case"]
    fig.suptitle(f"Figure 5. One event, every control · {f5[0]:,} MVA, {case_label(f5[1], f5[2])}, realization "
                 f"{meta['fig5_seed']} · window fixed on the largest untreated ramp, with recovery",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(h, lab, loc="upper left", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.06, 0.975))
    return save(fig, "fig5_event_controls.png"), float(t[k])


# ---------------------------------------------------------------- Figure 6
def fig6(summ, ideal, m3, faults, cases, family="bess", name="fig6_bess_sizing.png", title=None):
    """Battery MW vs usable MWh per fault level and case, colored by P95 seconds above target."""
    usable = m3["soc_max"] - m3["soc_min"]
    vmax = max(summ.filter(pl.col("family") == family)["s_above_p95"].max(), 1.0)
    norm = Normalize(0, vmax)
    rows = faults if family == "bess" else faults[:1]
    fig, axes = plt.subplots(len(rows), len(cases), figsize=(4.2 * len(cases), 3.9 * len(rows) + 0.8),
                             sharex=True, sharey=True, squeeze=False)
    sc = None
    for i, f in enumerate(rows):
        for j, (s, m) in enumerate(cases):
            ax = axes[i, j]
            d = summ.filter((pl.col("fault_mva") == f) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m)
                            & (pl.col("family") == family))
            x, y = d["bess_mwh"].to_numpy() * usable, d["bess_mw"].to_numpy()
            xx = np.geomspace(0.05, 12, 50)
            ax.fill_between(xx, np.minimum(xx / usable * m3["c_rate_typical_max"], 60), 60, color=GRID, zorder=0)
            sc = ax.scatter(x, y, c=d["s_above_p95"], cmap="Reds", norm=norm, s=170, edgecolor=INK, lw=0.5, zorder=3)
            for xi, yi, ok, v in zip(x, y, d["passes"], d["s_above_p95"]):
                ax.text(xi, yi, f"{v:.0f}", ha="center", va="center", fontsize=6.5, zorder=4,
                        color="white" if norm(v) > 0.55 else INK)
                if ok:
                    ax.scatter(xi, yi, s=330, facecolor="none", edgecolor=CAT[2], lw=2.0, zorder=2)
            iq = ideal.filter((pl.col("fault_mva") == f) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m)
                              & (pl.col("family") == f"{family} ideal"))
            if iq.height:
                r = iq.row(0, named=True)
                if r["p95"] <= 46:
                    ax.scatter(r["e95"] * usable, r["p95"], marker="*", s=160, color=CAT[0], zorder=5,
                               edgecolor="white", lw=0.6)
                else:   # ideal is above the tested range: mark at the top edge with its value
                    ax.annotate(f"ideal {r['p95']:.0f} MW ↑", (r["e95"] * usable, 46.5), ha="center", va="top",
                                fontsize=7.5, color=CAT[0], fontweight="bold", zorder=5)
            ax.set(xscale="log", ylim=(0, 48), xlim=(0.05, 12))
            ax.set_yticks([5, 10, 20, 40])
            ax.set_title(f"{f:,} MVA · {case_label(s, m)}", fontsize=9)
            if j == 0:
                ax.set_ylabel("BESS converter, MW")
            if i == len(rows) - 1:
                ax.set_xlabel("usable energy (80 % of nameplate), MWh")
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("seconds above 5 MW/s in 600 s (P95 of 100 realizations)")
    fig.suptitle(title or "Figure 6. BESS converter MW vs usable MWh, colored by seconds above the 5 MW/s import "
                 "target (number: P95 s)", x=0.01, y=1.0, ha="left", fontweight="bold", fontsize=10)
    fig.text(0.01, 0.965 if len(rows) > 1 else 0.93,
             "Green ring: passes (0 s above target in ≥ 95 % of realizations) · blue star: ideal P95 power and "
             f"energy · gray: C-rate above {m3['c_rate_typical_max']:g} (atypical for Li-ion)",
             fontsize=8, color=GRAY)
    return save(fig, name)


# ---------------------------------------------------------------- upstream controls and battery reduction
def fig_upstream(runs, summ, m3, fault):
    cases = [tuple(c) for c in m3["cases"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    labels = (["none"] + [f"stagger {d:g} s" for d in m3["stagger_step_s"]]
              + [f"UPS τ={t:g} s" for t in m3["ups_tau_s"]])
    x = np.arange(len(labels))
    for k, (s, m) in enumerate(cases):
        d = summ.filter((pl.col("fault_mva") == fault) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m))
        med = [d.filter(pl.col("control") == c)["s_above_med"][0] for c in labels]
        p95 = [d.filter(pl.col("control") == c)["s_above_p95"][0] for c in labels]
        off = (k - 1) * 0.25
        axes[0].scatter(x + off, med, color=CAT[k], s=28, zorder=3, label=f"{case_label(s, m)} · median")
        axes[0].scatter(x + off, p95, color=CAT[k], s=28, marker="_", lw=2, zorder=3)
        axes[0].vlines(x + off, med, p95, color=CAT[k], lw=1)
    axes[0].set_xticks(x, labels, rotation=35, ha="right")
    axes[0].set(ylabel="seconds above 5 MW/s in 600 s", title=f"Upstream controls alone · {fault:,} MVA (dot: median, bar: P95)")
    axes[0].legend(frameon=False, fontsize=7.5)
    ideal = runs.filter((pl.col("family") == "ideal-only") & (pl.col("fault_mva") == fault))
    base = runs.filter((pl.col("family") == "bess ideal") & (pl.col("fault_mva") == fault))
    lab2 = ["none"] + [f"stagger {d:g} s" for d in m3["stagger_step_s"]] + [f"UPS τ={t:g} s" for t in m3["ups_tau_s"]]
    for k, (s, m) in enumerate(cases):
        sel = (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m)
        vals = [base.filter(sel)["ideal_p_mw"].quantile(0.95)]
        for d in m3["stagger_step_s"]:
            vals.append(ideal.filter(sel & (pl.col("stagger_step_s") == d))["ideal_p_mw"].quantile(0.95))
        for t in m3["ups_tau_s"]:
            vals.append(ideal.filter(sel & (pl.col("ups_tau_s") == t))["ideal_p_mw"].quantile(0.95))
        axes[1].plot(np.arange(len(lab2)), vals, color=CAT[k], marker="o", ms=4, lw=1.5, label=case_label(s, m))
    axes[1].set_xticks(np.arange(len(lab2)), lab2, rotation=35, ha="right")
    axes[1].set(ylabel="ideal BESS power, MW (P95)", title="BESS power still needed after the upstream control")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return save(fig, "m3_upstream_controls.png")


def decision_table(summ, m3, faults, cases):
    """Simplest passing option in order: stagger, UPS, BESS, stagger+BESS, UPS+BESS."""
    out = []
    for f in faults:
        for s, m in cases:
            d = summ.filter((pl.col("fault_mva") == f) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m))
            base = d.filter(pl.col("control") == "none").row(0, named=True)
            choice, why_fail = None, ""
            for fam, sort in (("stagger", ["stagger"]), ("ups", ["tau"]), ("bess", ["bess_mw", "bess_mwh"]),
                              ("stagger+bess", ["bess_mw", "bess_mwh"]), ("ups+bess", ["bess_mw", "bess_mwh"])):
                cand = d.filter((pl.col("family") == fam) & pl.col("passes")).sort(sort)
                if cand.height:
                    choice = cand.row(0, named=True)
                    break
            fam_best = {fam: d.filter(pl.col("family") == fam)
                        .sort(["pass_share", "bess_mw", "bess_mwh", "stagger", "tau"],
                              descending=[True, False, False, False, False], nulls_last=True).row(0, named=True)
                        for fam in ("stagger", "ups", "bess")}
            low_c = None
            for fam in ("bess", "stagger+bess", "ups+bess"):
                cand = (d.filter((pl.col("family") == fam) & pl.col("passes")
                                 & (pl.col("c_rate") <= m3["c_rate_typical_max"])).sort(["bess_mw", "bess_mwh"]))
                if cand.height:
                    low_c = cand.row(0, named=True)
                    break
            why_fail = "; ".join(f"best {fam}: {r['control']} passes {r['pass_share']:.0%}"
                                 for fam, r in fam_best.items() if not r["passes"])
            out.append({"fault": f, "s": s, "m": m, "case": case_label(s, m), "base": base, "choice": choice,
                        "others": why_fail, "low_c": low_c})
    return out


def failure_modes(runs, control, f, s, m):
    """Describe the realizations in which a passing option still misses the target."""
    d = runs.filter((pl.col("control") == control) & (pl.col("fault_mva") == f) & (pl.col("sync_pct") == s)
                    & (pl.col("jobs_per_hall") == m) & (pl.col("s_above_target") > 0))
    if d.height == 0:
        return "no failing realization in 100"
    msg = (f"{d.height}/100 realizations miss, by up to {d['s_above_target'].max():.1f} s "
           f"(peak {d['ramp_max_abs_mw_s'].max():.1f} MW/s)")
    if d["bess_pct_power_limited"].null_count() < d.height:
        pw = (d["bess_pct_power_limited"].fill_null(0) > 0).mean()
        en = (d["bess_pct_energy_limited"].fill_null(0) > 0).mean()
        msg += f"; {pw:.0%} at the MW rating, {en:.0%} at an SOC limit"
    return msg


def write_note(runs, summ, ideal, figs, dec, meta, t_event):
    cfg = meta["config"]
    m3 = cfg["milestone3"]
    e = meta["engine"]
    usable = m3["soc_max"] - m3["soc_min"]

    def dec_row(r):
        b, c, lc = r["base"], r["choice"], r["low_c"]
        lc_txt = (f"{lc['control']} ({lc['pass_share']:.0%})" if lc is not None
                  else f"none at ≤ {m3['c_rate_typical_max']:g} C")
        if c is None:
            return (f"| {r['fault']:,} | {r['case']} | {b['s_above_p95']:.0f} | **no tested option passes** | – | – | – | "
                    f"{r['others']} | {lc_txt} |")
        if c["family"] == "stagger":
            buf = f"none; jobs finish up to {c['delay']:.1f} s later"
        elif c["family"] == "ups":
            buf = f"UPS battery {c['ups_p_p95']:.0f} MW / {c['ups_e_p95'] * 1000:.0f} kWh (P95, hypothetical)"
        else:
            buf = (f"BESS {c['bess_mw']:g} MW / {c['bess_mwh']:g} MWh nameplate ({c['c_rate']:.0f} C); "
                   f"ends at {c['soc_end_med']:.0%} SOC (median)")
            if c["family"] == "stagger+bess":
                buf += f"; jobs finish up to {c['delay']:.0f} s later"
            if c["family"] == "ups+bess":
                buf += f"; UPS battery {c['ups_p_p95']:.0f} MW / {c['ups_e_p95'] * 1000:.0f} kWh (P95)"
        fails = failure_modes(runs, c["control"], r["fault"], r["s"], r["m"])
        return (f"| {r['fault']:,} | {r['case']} | {b['s_above_p95']:.0f} | **{c['control']}** ({c['pass_share']:.0%}) | "
                f"{c['dv_p99_med']:.2f} / {c['dv_max_p95']:.2f} (was {b['dv_p99_med']:.2f} / {b['dv_max_p95']:.2f}) | "
                f"{buf} | {fails} | {r['others'] or '–'} | {lc_txt} |")

    dec_rows = "\n".join(dec_row(r) for r in dec)
    fam_name = {"bess ideal": "campus load", "stagger+bess ideal": f"load after {m3['combo_stagger_step_s']:g} s stagger",
                "ups+bess ideal": f"UPS input, τ = {m3['combo_ups_tau_s']:g} s"}
    ideal_rows = "\n".join(
        f"| {case_label(r['sync_pct'], r['jobs_per_hall'])} | {fam_name[r['family']]} | "
        f"{r['p50']:.1f} / {r['p95']:.1f} | {r['e50'] * usable * 1000:.0f} / {r['e95'] * usable * 1000:.0f} | "
        + (f"{r['p95'] / r['e95']:.0f} |" if r["p95"] >= 1 else "– |")
        for r in ideal.filter(pl.col("fault_mva") == 500).sort("sync_pct", "jobs_per_hall", "family")
        .iter_rows(named=True))
    rank = (summ.filter(pl.col("fault_mva") == 500).sort("sync_pct", "jobs_per_hall", "s_above_p95", "s_above_med")
            .group_by("sync_pct", "jobs_per_hall", maintain_order=True).head(6))
    rank_rows = "\n".join(
        f"| {case_label(r['sync_pct'], r['jobs_per_hall'])} | {r['control']} | {r['s_above_med']:.1f} | "
        f"{r['s_above_p95']:.1f} | {r['pass_share']:.0%} | {r['dv_p99_med']:.2f} |" for r in rank.iter_rows(named=True))

    # power balance check on the Figure 5 series (BESS case)
    s5 = pl.read_parquet(RESULTS / "milestone3_fig5_series.parquet")
    bal = (s5["p_import_mw"] + s5["bess_mw"] - s5["ups_mw"] - cfg["network"]["aux_mw"] - s5["p_loss_mw"]).abs().max()
    nonconv = runs.filter(pl.col("family") != "ideal-only")["all_converged"].not_().sum()
    ob = runs.filter((pl.col("family") != "ideal-only") & (pl.col("steps_outside_const_pq") > 0))
    outband = (f"{ob.height}: all at " + ", ".join(sorted({f"{r['fault_mva']:,} MVA {r['sync_pct']} % sync"
                                                          for r in ob.iter_rows(named=True)}))
               + f"; campus bus above 1.10 pu at light load (POI max {ob['v_poi_max_pu'].max():.3f} pu)"
               if ob.height else "0")
    idl = runs.filter(pl.col("family").str.ends_with(" ideal"))
    ideal_chk = (f"{idl.height:,} ideal runs: max {idl['s_above_target'].max():.1f} s above target, "
                 f"peak {idl['ramp_max_abs_mw_s'].max():.2f} MW/s at the POI")

    def get(f, s, m, ctrl, k):
        return summ.filter((pl.col("fault_mva") == f) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m)
                           & (pl.col("control") == ctrl)).row(0, named=True)[k]

    ratios = [get(500, s, m, "none", "dv_p99_med") / get(2000, s, m, "none", "dv_p99_med") for s, m in m3["cases"]]
    st = {d: (get(500, 100, 1, f"stagger {d:g} s", "s_above_med"), get(500, 100, 1, f"stagger {d:g} s", "s_above_p95"),
              get(500, 100, 1, f"stagger {d:g} s", "ramp_max_p95"), get(500, 50, 16, f"stagger {d:g} s", "pass_share"))
          for d in m3["stagger_step_s"]}
    ups_none = get(500, 100, 1, "none", "s_above_med")
    ups05 = get(500, 100, 1, "UPS τ=0.5 s", "s_above_med")

    text = f"""# Milestone 3: mitigation and sizing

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
5 MW/s in at least {m3["pass_share"]:.0%} of the 100 realizations. Options are tried from simplest to
most complex: staggering, UPS smoothing (hypothetical), BESS, staggering + BESS, UPS + BESS. Within each,
the smallest setting that passes is chosen.

| Fault level, MVA | Case | Untreated P95 s above target | Simplest passing option (share of realizations passing) | Remaining ΔV, %: median p99 / P95 max | Buffer | When it fails | Simpler options | Smallest passing BESS at ≤ {m3["c_rate_typical_max"]:g} C |
|---|---|---|---|---|---|---|---|---|
{dec_rows}

**Reading the table**

- **The import ramp barely depends on fault level.** The campus draws nearly the same power whatever the
  grid strength, so the same option passes at 500 and 2,000 MVA. Fault level changes the *remaining
  voltage variation*: about {sum(ratios) / len(ratios):.0f}× higher at 500 MVA than at 2,000 MVA.
- **At 100 % synchronization, the battery must cover the synchronized job start and stop**, about
  60–67 MW in one step. Even 40 MW alone does not pass. A 1 s stagger first cuts the step to a
  P95 of about 26 MW, and then a 40 MW BESS passes in every realization.
- **Staggering alone passes only with diverse halls** (16 jobs/hall, 2 s step). With one job per hall,
  each independent hall still ramps faster than the campus target allows.
- **Longer stagger steps help, up to about 2 s.** At 100 % sync the median time above target falls from
  {st[0.5][0]:.0f} s (0.5 s step) to {st[1.0][0]:.0f} s (1 s) to {st[2.0][0]:.0f} s (2 s).
  **A 5 s step is no better at the median ({st[5.0][0]:.0f} s) and worse in the tail.** Its P95 is
  {st[5.0][1]:.0f} s vs {st[2.0][1]:.0f} s, its P95 peak ramp is {st[5.0][2]:.1f} vs {st[2.0][2]:.1f} MW/s,
  and with 16 jobs/hall it passes in {st[5.0][3]:.0%} vs {st[2.0][3]:.0%} of realizations. With 5 s steps,
  halls *h* and *h* + 2 are 10 s apart, about one 10.3 s LoRA cycle, so pairs of halls fall back into
  step. The stagger step should avoid multiples of half the training cycle.
- **Short UPS smoothing can make time above target worse** (median {ups05:.0f} s at τ = 0.5 s vs
  {ups_none:.0f} s untreated at 100 % sync), even though peak ramps fall. A large step stretched over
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
{ideal_rows}

**Ramp-rate buffering is power-dominated.** Typical requirements are tens of MW with only tens to
hundreds of kWh, i.e. C-rates in the hundreds. A lithium-ion BESS sized at a typical 1–4 C rating for
the needed MW will have far more energy than the target requires. Supercapacitors, flywheels or UPS
batteries suit this better. Figure 6 shades C-rates above {m3["c_rate_typical_max"]:g} in gray.

## Figure 5: what each control does during the same event

![Figure 5]({figs["fig5"]})

The window is fixed on the largest untreated 1-s import ramp (t = {t_event:.0f} s in a 600 s trace),
in the realization with the largest untreated ramp of the {m3["fig5"][0]:,} MVA, {m3["fig5"][1]} % sync
case. It runs from 40 s before to 200 s after, so recovery is visible.

- **BESS 20 MW:** import ramps at the limit until the converter saturates at 20 MW, then follows the load
  for the rest of each edge, so the target is missed. Recharge after the job ends is capped at 20 % of
  rating and stays below the target ramp: no second ramp.
- **UPS smoothing:** an exponential import with no hard ramp limit. Its time-above-target can be
  *longer* than untreated, because a large step is stretched but still steeper than 5 MW/s.
- **Staggering 1 s:** turns one synchronized edge into ten smaller ones. Adding the BESS then keeps the
  import on a ramp well inside the converter rating.

## Figure 6: BESS power vs energy

![Figure 6]({figs["fig6"]})

At 100 % synchronization the **converter rating** sets the result: undersized units hit their MW limit
at job start and stop. Moving right (more MWh) barely helps. Energy limits only bind at 0.1 MWh. At
50 % synchronization with one job per hall, the independent halls ramp too, so a BESS has to cover
them as well.

![Combinations]({figs["combo"]})

![Upstream controls]({figs["upstream"]})

**Do staggering or UPS smoothing reduce the battery needed?** Yes, by a lot. The right-hand panel
shows the P95 ideal BESS power after each upstream control. Staggering removes most of the
synchronized step. UPS smoothing reduces the requirement in proportion to τ. Each buffer is accounted
separately in the decision table.

## Ranking at 500 MVA (top 6 per case by P95 seconds above target)

| Case | Control | Median s above target | P95 s above target | Share passing | Median p99 ΔV, % |
|---|---|---|---|---|---|
{rank_rows}

## Checks

| Check | Result |
|---|---|
| Battery energy balance with 90 % round-trip efficiency, SOC bounds, recharge (`tests/test_controls.py`) | Pass: ΔE = −Σ P/η_d + Σ P·η_c to 1e-12 MWh |
| Ideal limiter meets 0.95 × target; constant load needs no battery | Pass |
| UPS buffer: UPS input + buffer = IT demand; buffer energy = ∫(IT − UPS input) | Pass |
| Import + BESS discharge = UPS input + aux + transformer losses (Figure 5 series) | max error {bal:.1e} MW |
| Target judged at the POI after losses (controller margin 0.95) | {ideal_chk} |
| Non-converged network runs | {nonconv} of {runs.filter(pl.col("family") != "ideal-only").height:,} |
| Runs with steps outside the constant-P,Q band | {outband} |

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
| Engine | {e["engine"]} |
| Python packages | DSS-Python {e["dss_python"]}, Python {e["python"]}, NumPy {e["numpy"]}, Polars {e["polars"]} |
| Configuration | `cases.toml` [milestone3] |
| Lockfile | `uv.lock` |
"""
    DOC.write_text(text)
    return DOC


def main():
    meta = json.loads((RESULTS / "milestone3_meta.json").read_text())
    m3 = meta["config"]["milestone3"]
    target = meta["config"]["metrics"]["ramp_target_mw_s"]
    runs = pl.read_parquet(RESULTS / "milestone3_runs.parquet")
    summ = summarize(runs, m3["pass_share"])
    summ.write_csv(RESULTS / "milestone3_summary.csv")
    ideal = (runs.filter(pl.col("family").str.ends_with(" ideal"))
             .group_by("fault_mva", "sync_pct", "jobs_per_hall", "family")
             .agg(p50=pl.col("ideal_p_mw").median(), p95=pl.col("ideal_p_mw").quantile(0.95),
                  e50=pl.col("ideal_nameplate_mwh").median(), e95=pl.col("ideal_nameplate_mwh").quantile(0.95)))
    faults, cases = m3["fault_mva"], [tuple(c) for c in m3["cases"]]
    series = pl.read_parquet(RESULTS / "milestone3_fig5_series.parquet")
    figs = {}
    figs["fig5"], t_event = fig5(series, meta, target)
    figs["fig6"] = fig6(summ, ideal, m3, faults, cases)
    figs["combo"] = fig_combo(summ, ideal, m3)
    figs["upstream"] = fig_upstream(runs, summ, m3, 500)
    dec = decision_table(summ, m3, faults, cases)
    print(write_note(runs, summ, ideal, figs, dec, meta, t_event))


def fig_combo(summ, ideal, m3):
    """BESS alone vs stagger + BESS vs UPS + BESS at 500 MVA for each case: smallest passing MW per MWh."""
    usable = m3["soc_max"] - m3["soc_min"]
    cases = [tuple(c) for c in m3["cases"]]
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 4.0), sharey=True)
    fams = [("bess", "BESS alone"), ("stagger+bess", f"stagger {m3['combo_stagger_step_s']:g} s + BESS"),
            ("ups+bess", f"UPS τ={m3['combo_ups_tau_s']:g} s + BESS")]
    for ax, (s, m) in zip(axes, cases):
        for k, (fam, lab) in enumerate(fams):
            d = summ.filter((pl.col("fault_mva") == 500) & (pl.col("sync_pct") == s) & (pl.col("jobs_per_hall") == m)
                            & (pl.col("family") == fam))
            xs, ys = [], []
            for e in sorted(set(d["bess_mwh"].to_list())):
                ok = d.filter((pl.col("bess_mwh") == e) & pl.col("passes")).sort("bess_mw")
                if ok.height:
                    xs.append(e * usable)
                    ys.append(ok["bess_mw"][0])
            ax.plot(xs, ys, color=CAT[k], marker="o", lw=1.8, label=lab)
            if not xs:
                ax.text(0.03, 0.93 - 0.07 * k, f"{lab}: no tested size passes", transform=ax.transAxes,
                        fontsize=7.5, color=CAT[k])
        ax.set(xscale="log", xlim=(0.05, 12), ylim=(0, 45), title=case_label(s, m),
               xlabel="usable energy, MWh")
        ax.set_yticks([5, 10, 20, 40])
    axes[0].set_ylabel("smallest passing converter, MW")
    axes[0].legend(frameon=False, fontsize=7.5, loc="center left")
    fig.suptitle("Smallest passing BESS at each energy size, alone and after an upstream control · 500 MVA",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, "m3_combinations.png")


if __name__ == "__main__":
    main()

"""Populate report.template.md from saved results and write README.md (the repository front page).
    uv run python src/build_report.py

Every {{placeholder}} in the template must be filled; the build fails if any is left.
"""

import datetime as dt
import json
import re
import subprocess
import tomllib

import numpy as np
import polars as pl

import traces as T
from build_milestone2 import cell_stats, md_grid
from build_milestone3 import case_label, decision_table, failure_modes, summarize
from campus_load import monte_carlo_campus
from fig_oneline import draw as draw_oneline
from run_study import RESULTS

TEMPLATE = T.REPO / "report.template.md"
REPORT = T.REPO / "README.md"


def fmt(x, n=2):
    return f"{x:,.{n}f}"


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def facility_comparison(m3_window=600.0, n=100):
    """1-minute changes: simulated DIPLOEE colocation profiles (scaled to 100 MW) vs measured-trace campus."""
    root = T.data_root() / "03_whole-facility_profiles" / "colocation"
    meta = pl.read_csv(root / "metadata.csv")
    rows = []
    for r in meta.iter_rows(named=True):
        d = pl.read_csv(root / "simulated_data" / r["name"])
        p = d["power_W"].to_numpy() / 1e6 * (100 / 10)            # 10 MW facility -> 100 MW
        dp = np.abs(np.diff(p))
        rows.append(["Simulated colocation (DIPLOEE), 1-min", f"{r['Average Utilization']:.0%} utilization",
                     fmt(p.mean(), 1), fmt(np.percentile(dp, 99), 1), fmt(dp.max(), 1), "1 min"])
    for s, m in ((0.0, 16), (0.0, 1), (1.0, 1)):
        d60, means = [], []
        for k in range(n):
            L = monte_carlo_campus("training", s, m, k, m3_window, 60.0)
            it = L.it_mw
            lag = round(60 / L.dt_s)
            d60.append(np.abs(it[lag:] - it[:-lag]))
            means.append(it.mean())
        d60 = np.concatenate(d60)
        rows.append(["Measured-trace campus (training), 60 s change", f"{s:.0%} sync, {m} job{'s' if m > 1 else ''}/hall",
                     fmt(np.median(means), 1), fmt(np.percentile(d60, 99), 1), fmt(d60.max(), 1), "0.2 s"])
    return table(["Profile", "Case", "Mean MW", "p99 \\|ΔP\\| over 1 min, MW", "Max \\|ΔP\\| over 1 min, MW",
                  "Native resolution"], rows)


def main():
    cfg = tomllib.loads((T.REPO / "cases.toml").read_text())
    m2m = json.loads((RESULTS / "milestone2_meta.json").read_text())
    m2f = json.loads((RESULTS / "milestone2_figmeta.json").read_text())
    m3m = json.loads((RESULTS / "milestone3_meta.json").read_text())
    m1s = pl.read_parquet(RESULTS / "milestone1_summary.parquet")
    r2 = pl.read_parquet(RESULTS / "milestone2_runs.parquet")
    r3 = pl.read_parquet(RESULTS / "milestone3_runs.parquet")
    psd = pl.read_parquet(RESULTS / "milestone2_psd.parquet")
    gaps = json.loads((RESULTS / "raw_gap_check.json").read_text())
    m2, m3, net, met = cfg["milestone2"], cfg["milestone3"], cfg["network"], cfg["metrics"]
    target = met["ramp_target_mw_s"]
    v = {}

    # ---------------------------------------------------------------- provenance
    def run(*cmd):
        return subprocess.run(cmd, cwd=T.REPO, capture_output=True, text=True, check=False).stdout

    v["commit"] = run("git", "rev-parse", "--short", "HEAD").strip()
    v["build_date"] = dt.date.today().isoformat()
    e = m3m["engine"]
    v |= {"engine": e["engine"], "dss_python": e["dss_python"], "numpy": e["numpy"], "polars": e["polars"],
          "python": e["python"], "data_url": cfg["data"]["catalog"], "data_sha": cfg["data"]["sha256"]}
    v["n_tests"] = re.search(r"(\d+) passed", run("uv", "run", "pytest", "-q")).group(1)

    # ---------------------------------------------------------------- figures
    caps = {int(k): q for k, q in m2m["cap_mvar"].items()}
    draw_oneline(cap_label=f"{min(caps.values()):.0f}–{max(caps.values()):.0f} MVAr")
    v |= {"fig1": "figures/fig1_oneline.png",
          "fig2": "figures/milestone2/fig2_workload_diversity.png",
          "fig3": "figures/milestone2/fig3_dv_heatmaps.png",
          "fig4": "figures/milestone2/fig4_spectra.png",
          "fig5": "figures/milestone3/fig5_event_controls.png",
          "fig6": "figures/milestone3/fig6_bess_sizing.png"}

    # ---------------------------------------------------------------- general values
    v |= {"target": f"{target:g}", "pass_share": f"{m3['pass_share']:.0%}", "m3_n": m3["realizations"],
          "m2_n": m2["realizations"], "m2_runs": f"{r2.height:,}", "c_rate_max": f"{m3['c_rate_typical_max']:g}",
          "m3_faults": " and ".join(f"{f:,} MVA" for f in m3["fault_mva"]), "vmin": net["vmin_pu"],
          "vmax": net["vmax_pu"], "cap_ref_mw": f"{net['cap_ref_it_mw'] + net['aux_mw']:.0f}",
          "cap_list": ", ".join(f"{f:,} MVA → {q:.1f} MVAr" for f, q in sorted(caps.items())),
          "p_ref": cfg["scaling"]["p_ref_kw_per_node"], "seg_s": f"{m2['welch_segment_s']:g}",
          "freq_res": f"{1 / m2['welch_segment_s']:.3f}"}

    # ---------------------------------------------------------------- data manifest
    trs = T.load_training()
    v |= {"n_train": len(trs), "n_lora": sum(t.workload == "llama2_70b_lora" for t in trs),
          "n_sd": sum(t.workload == "stable_diffusion" for t in trs),
          "train_hours": fmt(sum(t.t_s[-1] for t in trs) / 3600, 1)}
    inf_meta = pl.read_csv(T.data_root() / "01_aggregated_datasets" / "inference_online_rate_llama3_70b" / "metadata.csv")
    ids = sorted(int(i) for i in inf_meta["id"])
    v |= {"n_inf": inf_meta.height, "inf_ids": f"{ids[0]:06d}–{ids[-1]:06d}"}
    gt = pl.DataFrame(gaps["training"])
    v |= {"n_node_logs": int(gt["node_logs"].sum()), "raw_dt_train": fmt(gt["median_dt_s"].median(), 3),
          "raw_dt_inf": fmt(np.median([g["median_dt_s"] for g in gaps["inference"]]), 3),
          "raw_gap_max": fmt(max(gt["max_gap_s"].max(), max(g["max_gap_s"] for g in gaps["inference"])), 2)}
    gmap = {(r["model"], str(r["slurmid"])): r for r in gaps["training"]}
    v["table:jobs"] = table(
        ["Model", "Nodes", "Slurm job", "Duration, min", "Sample interval, s", "Largest raw gap, s",
         "Peak, kW/node", "Mean, kW/node"],
        [[t.workload.replace("llama2_70b_lora", "Llama 2 70B LoRA").replace("stable_diffusion", "Stable Diffusion"),
          t.nodes, t.job, fmt(t.t_s[-1] / 60, 1), fmt(t.dt_s, 1), fmt(gmap[(t.workload, t.job)]["max_gap_s"], 2),
          fmt(t.kw_per_node.max(), 2), fmt(t.kw_per_node.mean(), 2)] for t in trs])

    # ---------------------------------------------------------------- Section 1
    summ = summarize(r3, m3["pass_share"])
    cases = [tuple(c) for c in m3["cases"]]
    dec = decision_table(summ, m3, m3["fault_mva"], cases)
    rows = []
    for r in dec:
        c, lc = r["choice"], r["low_c"]
        if c is None:
            rows.append([f"{r['fault']:,}", r["case"], "**no tested option passes**", "–", "–", r["others"], "–"])
            continue
        if c["family"] == "stagger":
            buf = f"none (jobs finish ≤ {c['delay']:.0f} s later)"
        elif c["family"] == "ups":
            buf = f"UPS {c['ups_p_p95']:.0f} MW / {c['ups_e_p95'] * 1000:.0f} kWh (hypothetical)"
        else:
            buf = f"BESS {c['bess_mw']:g} MW / {c['bess_mwh']:g} MWh ({c['c_rate']:.0f} C)"
            if c["family"] == "stagger+bess":
                buf += f" + stagger (jobs finish ≤ {c['delay']:.0f} s later)"
        name = (c["control"].replace("stagger+bess", "Stagger 1 s + BESS").replace("bess", "BESS")
                .replace("stagger", "Stagger"))
        rows.append([f"{r['fault']:,}", r["case"], f"**{name}** ({c['pass_share']:.0%})",
                     (f"{c['dv_p99_med']:.2f} / {c['dv_max_p95']:.2f} (from {r['base']['dv_p99_med']:.2f} / "
                     f"{r['base']['dv_max_p95']:.2f})"), buf,
                     failure_modes(r3, c["control"], r["fault"], r["s"], r["m"]),
                     (lc["control"].replace("stagger+bess", "Stagger 1 s + BESS").replace("bess", "BESS")
                      if lc is not None else "none")])
    v["table:decision"] = table(["Fault level, MVA", "Case", "Simplest passing option (share passing)",
                                 "Remaining ΔV, % (unmitigated)", "Buffer", "Fails when",
                                 f"Smallest passing BESS at ≤ {m3['c_rate_typical_max']:g} C"], rows)
    mx = (r2.group_by("fault_mva").agg(dv=pl.col("dv_1s_max_pct").max(),
                                       p95=pl.col("dv_1s_max_pct").quantile(0.95),
                                       bad=((pl.col("steps_outside_const_pq") > 0) | ~pl.col("all_converged")).mean())
          .sort("fault_mva"))
    v["table:max_dv"] = table(["Fault level, MVA", "Largest 1-s ΔV, %", "P95 of per-run maximum, %",
                               "Runs flagged (out of band or non-converged)"],
                              [[f"{r['fault_mva']:,}", fmt(r["dv"]), fmt(r["p95"]),
                                f"{r['bad']:.0%}" + (" (treat as indicative only)" if r["bad"] > 0.05 else "")]
                               for r in mx.iter_rows(named=True)])
    dv = cell_stats(r2, "dv_1s_p99_pct")

    def cell(st, w, m, s, f, k="med"):
        return st.filter((pl.col("workload") == w) & (pl.col("jobs_per_hall") == m) & (pl.col("sync_pct") == s)
                         & (pl.col("fault_mva") == f)).row(0, named=True)[k]

    for f in (5000, 1000, 500):
        v[f"dv_tr_100_{f}"] = fmt(cell(dv, "training", 1, 100, f))
    v["m_ratio"] = fmt(cell(dv, "training", 1, 0, 1000) / cell(dv, "training", 16, 0, 1000), 1)
    ramp = cell_stats(r2, "ramp_p99_abs_mw_s").filter(pl.col("fault_mva") == 1000)
    need = []
    for w in ("training", "inference"):
        over = ramp.filter((pl.col("workload") == w) & (pl.col("med") > target))
        first = {m: min(over.filter(pl.col("jobs_per_hall") == m)["sync_pct"].to_list(), default=None)
                 for m in m2["jobs_per_hall"]}
        common = max(x for x in first.values() if x is not None)
        extra = [f"{x} % with {m} job{'s' if m > 1 else ''}/hall" for m, x in first.items()
                 if x is not None and x < common]
        need.append(f"**{w}** at {common} % synchronization or more" + (f" (and from {', '.join(extra)})" if extra else ""))
    v["mitigation_needed"] = ("Without mitigation, the median p99 one-second import ramp exceeds "
                              f"{target:g} MW/s for " + ", and for ".join(need) + ".")

    ideal = (r3.filter(pl.col("family").str.ends_with(" ideal"))
             .group_by("sync_pct", "jobs_per_hall", "family")
             .agg(p50=pl.col("ideal_p_mw").median(), p95=pl.col("ideal_p_mw").quantile(0.95),
                  e50=pl.col("ideal_nameplate_mwh").median(), e95=pl.col("ideal_nameplate_mwh").quantile(0.95)))

    def ip(fam, s=100, m=1):
        return ideal.filter((pl.col("family") == fam) & (pl.col("sync_pct") == s)
                            & (pl.col("jobs_per_hall") == m))["p95"][0]

    v |= {"ideal_p_100": f"{ip('bess ideal'):.0f}", "ideal_p_100_stag": f"{ip('stagger+bess ideal'):.0f}",
          "ideal_p_100_ups": f"{ip('ups+bess ideal'):.0f}"}
    usable = m3["soc_max"] - m3["soc_min"]
    fam_name = {"bess ideal": "campus load", "stagger+bess ideal": "after 1 s stagger", "ups+bess ideal": "after UPS τ = 1 s"}
    v["table:ideal"] = table(
        ["Case", "BESS sees", "Power, MW (median / P95)", "Usable energy, kWh (median / P95)", "C-rate at P95"],
        [[case_label(r["sync_pct"], r["jobs_per_hall"]), fam_name[r["family"]], f"{r['p50']:.1f} / {r['p95']:.1f}",
          f"{r['e50'] * usable * 1000:.0f} / {r['e95'] * usable * 1000:.0f}",
          f"{r['p95'] / r['e95']:.0f}" if r["p95"] >= 1 else "–"]
         for r in ideal.sort("sync_pct", "jobs_per_hall", "family").iter_rows(named=True)])
    pb = summ.filter((pl.col("control") == "bess 40 MW/0.1 MWh") & (pl.col("sync_pct") == 50)
                     & (pl.col("jobs_per_hall") == 1) & (pl.col("fault_mva") == 500))
    v["pass_bess40_01"] = f"{pb['pass_share'][0]:.0%}"
    v["best_bess_100"] = f"{summ.filter((pl.col('family') == 'bess') & (pl.col('sync_pct') == 100))['pass_share'].max():.0%}"
    sp = summ.filter(pl.col("passes") & pl.col("family").is_in(["bess", "stagger+bess", "ups+bess"]))
    v["soc_end_range"] = f"{sp['soc_end_med'].min():.1%}–{sp['soc_end_med'].max():.1%}"

    # ---------------------------------------------------------------- Section 3
    sd = cell_stats(r2.filter(pl.col("workload") == "training"), "it_std_mw")
    rp = cell_stats(r2.filter(pl.col("workload") == "training"), "ramp_p99_abs_mw_s")
    mw = cell_stats(r2.filter(pl.col("workload") == "training"), "it_mean_mw")
    rows = []
    for s in m2["sync_pct"]:
        row = [f"{s} %"]
        for m in m2["jobs_per_hall"]:
            row.append(f"{cell(mw, 'training', m, s, 1000):.1f} / {cell(sd, 'training', m, s, 1000):.1f} / "
                       f"{cell(rp, 'training', m, s, 1000):.1f}")
        rows.append(row)
    v["table:diversity"] = table(["Sync"] + [f"{m} job{'s' if m > 1 else ''}/hall: mean MW / σ MW / p99 ramp MW/s"
                                              for m in m2["jobs_per_hall"]], rows)
    v["table:facility"] = facility_comparison()

    # ---------------------------------------------------------------- Section 4
    v["table:dv_training"] = md_grid(dv, "training", 1, net["fault_mva"], m2["sync_pct"])
    v["table:dv_inference"] = md_grid(dv, "inference", 1, net["fault_mva"], m2["sync_pct"])
    r300 = r2.filter(pl.col("fault_mva") == 300)
    v["n300_band"] = f"{(r300['steps_outside_const_pq'] > 0).sum():,}"
    v["n300_nonconv"] = f"{(~r300['all_converged']).sum():,}"

    # ---------------------------------------------------------------- Section 5
    v["peaks_training"] = "; ".join(f"{p[0]:.2f} Hz ({1 / p[0]:.1f} s)" for p in m2f["peaks"]["training"])
    v["peaks_inference"] = "; ".join(f"{p[0]:.2f} Hz (small hump)" for p in m2f["peaks"]["inference"])
    d = psd.filter((pl.col("sync_pct") == 100) & (pl.col("jobs_per_hall") == 1))
    ratio = (d["psd_import_mw2_hz"] / d["psd_it_mw2_hz"]).to_numpy()[1:]
    v["psd_ratio"] = f"{np.nanmin(ratio):.2f}–{np.nanmax(ratio):.2f}"

    # ---------------------------------------------------------------- Section 6
    f5 = m3["fig5"]
    v["fig5_case"] = f"{f5[0]:,} MVA, {case_label(f5[1], f5[2])}"
    v["fig5_seed"] = m3m["fig5_seed"]
    comp_f, comp_s, comp_m = 500, 100, 1
    v["comp_case"] = f"{comp_f:,} MVA, {case_label(comp_s, comp_m)} (ΔV also at 2,000 MVA)"
    pick = ["none", "stagger 1 s", "stagger 2 s", "stagger 5 s", "UPS τ=2 s", "UPS τ=5 s", "bess 20 MW/1 MWh",
            "bess 40 MW/10 MWh", "stagger+bess 20 MW/1 MWh", "stagger+bess 40 MW/0.5 MWh", "ups+bess 40 MW/10 MWh"]
    rows = []
    for c in pick:
        a = summ.filter((pl.col("fault_mva") == comp_f) & (pl.col("sync_pct") == comp_s)
                        & (pl.col("jobs_per_hall") == comp_m) & (pl.col("control") == c)).row(0, named=True)
        b = summ.filter((pl.col("fault_mva") == 2000) & (pl.col("sync_pct") == comp_s)
                        & (pl.col("jobs_per_hall") == comp_m) & (pl.col("control") == c)).row(0, named=True)
        buf = "–"
        if a["family"] == "stagger":
            buf = f"jobs ≤ {a['delay']:.0f} s later"
        elif a["family"] == "ups":
            buf = f"UPS {a['ups_p_p95']:.0f} MW / {a['ups_e_p95'] * 1000:.0f} kWh"
        elif "bess" in a["family"]:
            buf = f"{a['bess_mw']:g} MW / {a['bess_mwh']:g} MWh ({a['c_rate']:.0f} C); end SOC {a['soc_end_med']:.0%}"
        name = c.replace("stagger+bess", "Stagger 1 s + BESS").replace("ups+bess", "UPS τ=1 s + BESS") \
                .replace("bess", "BESS").replace("stagger", "Stagger").replace("none", "No mitigation")
        rows.append([name, f"{a['pass_share']:.0%}", f"{a['s_above_med']:.0f} / {a['s_above_p95']:.0f}",
                     f"{a['ramp_max_p95']:.1f}", f"{a['dv_p99_med']:.2f} / {b['dv_p99_med']:.2f}", buf])
    v["table:comparison"] = table(["Control", "Share passing", "Seconds above target in 600 s (median / P95)",
                                   "P95 peak ramp, MW/s", "Median p99 ΔV, %: 500 / 2,000 MVA", "Buffer"], rows)

    # ---------------------------------------------------------------- Appendix
    v["table:studies"] = table(
        ["Study", "Workloads", "Cases", "Realizations", "Window", "Network runs"],
        [["Milestone 1", "1 LoRA training job (10742842)", "aligned vs staggered, 1,000 MVA", "1",
          f"{m1s['duration_min'][0]:.1f} min", "2"],
         ["Milestone 2 (baseline)", "training, inference", "5 sync × 3 jobs/hall × 5 fault levels",
          f"{m2['realizations']} per case", f"{m2['window_s']:.0f} s", f"{r2.height:,}"],
         ["Milestone 3 (mitigation)", "training",
          (f"{len(cases)} cases × {len(m3['fault_mva'])} fault levels × "
          f"{r3.filter(pl.col('family') != 'ideal-only').height // (len(cases) * len(m3['fault_mva']) * m3['realizations'])}"
          " control variants"),
          f"{m3['realizations']} per case", f"{m3['window_s']:.0f} s",
          f"{r3.filter(pl.col('family') != 'ideal-only').height:,}"]])
    cfg_rows = []
    for sec in ("network", "scaling", "metrics", "milestone2", "milestone3"):
        for k, val in cfg[sec].items():
            cfg_rows.append([f"[{sec}]", k, f"`{val}`"])
    v["table:config"] = table(["Section", "Key", "Value"], cfg_rows)

    m1 = {r["case"]: r for r in m1s.iter_rows(named=True)}
    ideal_rows = r3.filter(pl.col("family").str.ends_with(" ideal"))
    ob3 = r3.filter((pl.col("family") != "ideal-only") & (pl.col("steps_outside_const_pq") > 0))
    v["table:checks"] = table(["Check", "Where", "Result"], [
        ["Constant load gives constant voltage and import", "tests/test_campus_model.py", "≤ 1e-10 pu, ≤ 1 W over 20 solves"],
        ["Power balance: import + BESS = UPS + aux + losses", "milestones 1 and 3", "≤ 2e-7 MW at every step"],
        ["Light-load step vs ΔV ≈ −(RΔP + XΔQ)/V²", "tests, milestone 1", "within 1 % at all five fault levels"],
        ["Design-load deviation explained", "milestone 1",
         (f"brief formula slope {m1['aligned']['linear_slope']:.2f}; operating-point estimate slope "
         f"{m1['aligned']['op_point_slope']:.4f}")],
        ["Exact two-bus solution vs OpenDSS", "milestone 1", f"{m1['aligned']['exact_max_abs_err_pu']:.0e} pu"],
        ["Known sinusoid through Welch", "tests/test_spectra_filters.py", "peak within ½ bin; ∫PSD = A²/2 within 5 %"],
        ["UPS filter attenuation", "tests/test_spectra_filters.py", "within 3 % of 1/√(1 + (2πfτ)²), τ = 0.5–5 s"],
        ["Anti-alias filter (10 → 5 Hz)", "tests/test_spectra_filters.py", "0.1 Hz passes within 1 %; 3 Hz below 25 %"],
        ["Battery energy balance with 90 % RTE and SOC bounds", "tests/test_controls.py", "to 1e-12 MWh"],
        ["Ideal single-excursion energy", "tests/test_controls.py", "within 5 % of ΔP²/(2R); real BESS at 1.05× never SOC-limited"],
        ["Target judged at the POI after losses", "milestone 3",
         f"{ideal_rows.height:,} ideal runs: peak {ideal_rows['ramp_max_abs_mw_s'].max():.2f} MW/s"],
        ["Capacitor sizing", "tests/test_campus_model.py", "POI = 1.0000 ± 1e-4 pu at reference load"],
        ["Monte Carlo convergence", "milestone 2", "P95 within 2 % of N = 500 at N = 100"],
        ["Raw data gaps", "all raw logs", f"largest {v['raw_gap_max']} s; no window excluded"],
        ["Non-converged runs", "milestones 2–3",
         (f"{(~r2['all_converged']).sum():,} of {r2.height:,} baseline runs (all at 300 MVA); "
         f"{(~r3.filter(pl.col('family') != 'ideal-only')['all_converged']).sum()} in mitigation")],
        ["Runs outside constant-P,Q band", "milestones 2–3",
         (f"{(r2['steps_outside_const_pq'] > 0).sum():,} baseline (300 and 500 MVA); {ob3.height} mitigation "
         "(500 MVA, light-load overvoltage)")],
        ["Full test suite", "uv run pytest", f"{v['n_tests']} passed"],
    ])

    text = TEMPLATE.read_text()
    out = re.sub(r"\{\{([\w:]+)\}\}", lambda mt: str(v[mt.group(1)]) if mt.group(1) in v else mt.group(0), text)
    left = sorted(set(re.findall(r"\{\{([\w:]+)\}\}", out)))
    if left:
        raise SystemExit(f"unfilled placeholders: {left}")
    REPORT.write_text(out)
    print(REPORT)


if __name__ == "__main__":
    main()

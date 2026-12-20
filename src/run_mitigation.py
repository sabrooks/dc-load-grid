"""Milestone 3: mitigation and sizing on matched training traces.

For every (fault level, sync, jobs per hall, realization) the same campus load is replayed through
each control, then through the network model, so differences come from the control alone.
    uv run python src/run_study.py milestone3
"""

import json
import os
import time
from multiprocessing import get_context

import numpy as np
import polars as pl

from campus import Campus
from campus_load import config, monte_carlo_campus
from controls import Buffer, bess_ramp_limiter, ups_smoothing

_CAMPUS: dict = {}


def _campus(fault: float, net: dict) -> Campus:
    """One OpenDSS circuit per process; rebuild only when the fault level changes."""
    if _CAMPUS.get("fault") != fault:
        c = Campus(fault_mva=fault, vmin_pu=net["vmin_pu"], vmax_pu=net["vmax_pu"])
        c.size_capacitor(net["cap_ref_it_mw"], net["aux_mw"], net["cap_v_poi_target_pu"])
        _CAMPUS.update(fault=fault, c=c)
    return _CAMPUS["c"]


def simulate(c: Campus, ups_mw: np.ndarray, aux_mw: float, bess_mw: np.ndarray) -> dict:
    n = len(ups_mw)
    out = {k: np.empty(n) for k in ("p_import_mw", "q_import_mvar", "v_poi_pu", "v_campus_pu", "p_loss_mw")}
    conv = np.empty(n, bool)
    band = np.empty(n, bool)
    for k in range(n):
        c.set_power(ups_mw[k], aux_mw, bess_mw[k])
        s = c.solve()
        out["p_import_mw"][k], out["q_import_mvar"][k] = s.p_import_mw, s.q_import_mvar
        out["v_poi_pu"][k], out["v_campus_pu"][k], out["p_loss_mw"][k] = s.v_poi_pu, s.v_campus_pu, s.p_loss_mw
        conv[k], band[k] = s.converged, s.in_const_pq_band
    out["converged"], out["in_band"] = conv, band
    return out


def grid_metrics(sim: dict, dt: float, target: float, window_s: float = 1.0) -> dict:
    lag = round(window_s / dt)
    v, p = sim["v_poi_pu"], sim["p_import_mw"]
    dv = 100 * np.abs(v[lag:] - v[:-lag])
    ramp = (p[lag:] - p[:-lag]) / window_s
    above = np.abs(ramp) > target
    return {
        "dv_1s_p99_pct": float(np.percentile(dv, 99)), "dv_1s_max_pct": float(dv.max()),
        "v_poi_min_pu": float(v.min()), "v_poi_max_pu": float(v.max()),
        "ramp_max_rise_mw_s": float(ramp.max()), "ramp_max_drop_mw_s": float(ramp.min()),
        "ramp_p99_abs_mw_s": float(np.percentile(np.abs(ramp), 99)),
        "ramp_max_abs_mw_s": float(np.abs(ramp).max()),
        "s_above_target": float(above.sum() * dt), "import_mean_mw": float(p.mean()),
        "all_converged": bool(sim["converged"].all()), "steps_outside_const_pq": int((~sim["in_band"]).sum()),
    }


def buffer_metrics(prefix: str, b: Buffer | None, e_nameplate: float | None = None, soc0: float = 0.5) -> dict:
    if b is None:
        return {f"{prefix}_p_max_mw": 0.0, f"{prefix}_e_range_mwh": 0.0}
    d = {f"{prefix}_p_max_mw": b.p_max_mw, f"{prefix}_e_range_mwh": b.e_range_mwh,
         f"{prefix}_e_net_mwh": float(b.e_mwh[-1] - (soc0 * e_nameplate if e_nameplate else 0.0))}
    if e_nameplate:
        soc = b.e_mwh / e_nameplate
        d |= {f"{prefix}_soc_end": float(soc[-1]), f"{prefix}_soc_min": float(soc.min()),
              f"{prefix}_soc_max": float(soc.max()),
              f"{prefix}_pct_power_limited": float(100 * b.power_limited.mean()),
              f"{prefix}_pct_energy_limited": float(100 * b.energy_limited.mean())}
    return d


def ideal_nameplate_mwh(b: Buffer, dt: float, rte: float, soc0: float, soc_min: float, soc_max: float) -> float:
    """Nameplate so the largest single discharge or charge excursion of the ideal limiter fits inside
    the SOC band from soc0. An excursion is a run of same-sign BESS power. The ideal limiter has no
    recharge, so its cumulative energy drifts over a window; the real controller recharges between
    excursions, so the single excursion is the meaningful (lower-bound) energy requirement."""
    eta = np.sqrt(rte)
    draw = np.where(b.p_mw > 0, b.p_mw / eta, b.p_mw * eta) * dt / 3600   # MWh from storage per step
    sign = np.sign(np.where(np.abs(b.p_mw) < 1e-6, 0, b.p_mw))
    edges = np.flatnonzero(np.diff(sign) != 0) + 1
    segs = [seg.sum() for seg in np.split(draw, edges) if len(seg)]
    dis = max([x for x in segs if x > 0], default=0.0)
    ch = max([-x for x in segs if x < 0], default=0.0)
    return max(dis / (soc0 - soc_min), ch / (soc_max - soc0))


def _bess(load, dt, m3, target, p=np.inf, e=np.inf):
    return bess_ramp_limiter(load, dt, target, p, e, m3["rte"], m3["soc0"], m3["soc_min"], m3["soc_max"],
                             m3["margin"], m3["recharge_gain"], m3["recharge_cap"])


def variants(task, keep_series=False):
    """Yield (control row fields, ups_mw, bess_mw, buffers) for every control on one realization."""
    cfg = config()
    m3, net, s = cfg["milestone3"], cfg["network"], cfg["scaling"]
    target = cfg["metrics"]["ramp_target_mw_s"]
    _, sync, m, seed = task
    W, lead, aux = m3["window_s"], m3["lead_s"], net["aux_mw"]
    halls = np.arange(s["halls"])

    def load(step=0.0):
        return monte_carlo_campus(m3["workload"], sync / 100, m, seed, W, lead, halls * step)

    base = load()
    dt = base.dt_s
    zero = np.zeros(len(base.it_mw))
    yield {"control": "none", "family": "none"}, base.it_mw, zero, {}

    stag = {d: load(d) for d in m3["stagger_step_s"]}
    for d, L in stag.items():
        yield ({"control": f"stagger {d:g} s", "family": "stagger", "stagger_step_s": d,
                "completion_delay_s": 9 * d}, L.it_mw, zero, {})

    ups = {tau: ups_smoothing(base.it_mw, dt, tau) for tau in m3["ups_tau_s"]}
    for tau, (ups_in, ub) in ups.items():
        yield {"control": f"UPS τ={tau:g} s", "family": "ups", "ups_tau_s": tau}, ups_in, zero, {"ups": ub}

    # BESS sees campus load at the 34.5 kV bus (UPS input + aux), for each upstream treatment
    upstream = {"bess": (base.it_mw, None, {}),
                "stagger+bess": (stag[m3["combo_stagger_step_s"]].it_mw, None,
                                 {"stagger_step_s": m3["combo_stagger_step_s"],
                                  "completion_delay_s": 9 * m3["combo_stagger_step_s"]}),
                "ups+bess": (*ups[m3["combo_ups_tau_s"]], {"ups_tau_s": m3["combo_ups_tau_s"]})}
    for fam, (ups_mw, ub, extra) in upstream.items():
        ideal = _bess(ups_mw + aux, dt, m3, target)
        yield ({"control": f"{fam} ideal", "family": f"{fam} ideal", **extra,
                "ideal_p_mw": ideal.p_max_mw,
                "ideal_nameplate_mwh": ideal_nameplate_mwh(ideal, dt, m3["rte"], m3["soc0"], m3["soc_min"],
                                                           m3["soc_max"])},
               ups_mw, ideal.p_mw, {"bess": ideal, **({"ups": ub} if ub is not None else {})})
        for p in m3["bess_mw"]:
            for e in m3["bess_mwh"]:
                b = _bess(ups_mw + aux, dt, m3, target, p, e)
                yield ({"control": f"{fam} {p:g} MW/{e:g} MWh", "family": fam, **extra, "bess_mw": p,
                        "bess_mwh": e, "c_rate": p / e},
                       ups_mw, b.p_mw, {"bess": b, "bess_e": e, **({"ups": ub} if ub is not None else {})})
    # Ideal BESS requirement after every stagger step and UPS time constant (no network run needed)
    for d, L in stag.items():
        b = _bess(L.it_mw + aux, dt, m3, target)
        yield ({"control": f"ideal after stagger {d:g} s", "family": "ideal-only", "stagger_step_s": d,
                "ideal_p_mw": b.p_max_mw,
                "ideal_nameplate_mwh": ideal_nameplate_mwh(b, dt, m3["rte"], m3["soc0"], m3["soc_min"], m3["soc_max"])},
               None, None, {})
    for tau, (ups_in, _) in ups.items():
        b = _bess(ups_in + aux, dt, m3, target)
        yield ({"control": f"ideal after UPS τ={tau:g} s", "family": "ideal-only", "ups_tau_s": tau,
                "ideal_p_mw": b.p_max_mw,
                "ideal_nameplate_mwh": ideal_nameplate_mwh(b, dt, m3["rte"], m3["soc0"], m3["soc_min"], m3["soc_max"])},
               None, None, {})


def run_task(task, keep=None):
    """All controls for one realization. keep: set of control names whose time series to return."""
    cfg = config()
    net, m3 = cfg["network"], cfg["milestone3"]
    target = cfg["metrics"]["ramp_target_mw_s"]
    fault, sync, m, seed = task
    c = _campus(fault, net)
    rows, series = [], {}
    for info, ups_mw, bess_mw, bufs in variants(task):
        row = {"fault_mva": fault, "sync_pct": sync, "jobs_per_hall": m, "seed": seed, **info}
        if ups_mw is not None:
            sim = simulate(c, ups_mw, net["aux_mw"], bess_mw)
            row |= grid_metrics(sim, 0.2, target)
            row |= buffer_metrics("ups", bufs.get("ups"))
            row |= buffer_metrics("bess", bufs.get("bess"), bufs.get("bess_e"), m3["soc0"])
            row["it_mean_mw"] = float(ups_mw.mean() + (bufs["ups"].p_mw.mean() if "ups" in bufs else 0.0))
            if keep and info["control"] in keep:
                series[info["control"]] = {"ups_mw": ups_mw, "bess_mw": bess_mw, **sim,
                                            "ups_buf_mw": bufs["ups"].p_mw if "ups" in bufs else None,
                                            "ups_e_mwh": bufs["ups"].e_mwh if "ups" in bufs else None,
                                            "bess_e_mwh": bufs["bess"].e_mwh if "bess" in bufs else None}
        rows.append(row)
    return (rows, series) if keep else rows


def run_milestone3(results_dir, engine_info) -> None:
    cfg = config()
    m3 = cfg["milestone3"]
    tasks = [(f, s, m, k) for f in m3["fault_mva"] for s, m in m3["cases"] for k in range(m3["realizations"])]
    workers = max(1, min(8, (os.cpu_count() or 2) - 2))
    t0 = time.perf_counter()
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for i, r in enumerate(pool.imap(run_task, tasks, chunksize=5)):
            rows.extend(r)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(tasks)} realizations, {time.perf_counter() - t0:.0f} s", flush=True)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(results_dir / "milestone3_runs.parquet")
    print(f"{len(tasks)} realizations, {df.filter(pl.col('family') != 'ideal-only').height:,} network runs "
          f"in {time.perf_counter() - t0:.0f} s with {workers} workers")

    # Figure 5 event: realization with the largest untreated 1-s import ramp in the chosen case
    f5, s5, m5 = m3["fig5"]
    pick = (df.filter((pl.col("fault_mva") == f5) & (pl.col("sync_pct") == s5) & (pl.col("jobs_per_hall") == m5)
                      & (pl.col("control") == "none"))
            .sort("ramp_max_abs_mw_s", descending=True).row(0, named=True))
    p, e = m3["fig5_bess"]
    keep = {"none", f"stagger {m3['combo_stagger_step_s']:g} s", "UPS τ=2 s", f"bess {p:g} MW/{e:g} MWh",
            f"stagger+bess {p:g} MW/{e:g} MWh", f"ups+bess {p:g} MW/{e:g} MWh"}
    _, series = run_task((f5, s5, m5, pick["seed"]), keep=keep)
    ts = []
    for name, d in series.items():
        n = len(d["p_import_mw"])
        cols = {"control": [name] * n, "t_s": np.arange(n) * 0.2}
        for k, v in d.items():
            if v is not None and k not in ("converged", "in_band"):
                cols[k] = v
        ts.append(pl.DataFrame(cols))
    pl.concat(ts, how="diagonal").write_parquet(results_dir / "milestone3_fig5_series.parquet")
    meta = {"engine": engine_info(), "fig5_seed": pick["seed"], "fig5_case": m3["fig5"],
            "config": {k: cfg[k] for k in ("network", "scaling", "metrics", "milestone3")}}
    (results_dir / "milestone3_meta.json").write_text(json.dumps(meta, indent=2))

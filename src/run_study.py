"""Run campus load cases through the OpenDSS model and write Parquet results.

    uv run python src/run_study.py milestone1   # one LoRA job at 1,000 MVA, aligned vs staggered
    uv run python src/run_study.py milestone2   # unmitigated Monte Carlo matrix
    uv run python src/run_study.py milestone3   # mitigation and sizing (parallel)
"""

import json
import platform
import sys
import time

import dss
import numpy as np
import polars as pl
from dss import DSS

import traces as T
from campus import Campus, thevenin_ohms
from campus_load import CampusLoad, config, milestone1_cases, monte_carlo_campus
from spectra import psd_mw2_per_hz

RESULTS = T.REPO / "results"


def run_case(load: CampusLoad, fault_mva: float, aux_mw: float, vmin: float, vmax: float,
             campus: Campus | None = None) -> pl.DataFrame:
    c = campus or Campus(fault_mva=fault_mva, vmin_pu=vmin, vmax_pu=vmax)
    it = load.it_mw
    rows = []
    for k in range(len(it)):
        c.set_power(ups_mw=it[k], aux_mw=aux_mw, bess_mw=0.0)
        s = c.solve()
        rows.append((s.converged, s.p_import_mw, s.q_import_mvar, s.s_tx_mva, s.v_poi_pu,
                     s.v_campus_pu, s.p_loss_mw, s.in_const_pq_band))
    a = list(zip(*rows))
    return pl.DataFrame({
        "case": load.name, "fault_mva": fault_mva, "t_s": load.t_s, "it_mw": it,
        "ups_mw": it, "aux_mw": aux_mw, "bess_mw": 0.0,
        "converged": a[0], "p_import_mw": a[1], "q_import_mvar": a[2], "s_tx_mva": a[3],
        "v_poi_pu": a[4], "v_campus_pu": a[5], "p_loss_mw": a[6], "in_const_pq_band": a[7],
    })


def thevenin_v_pu(p_mw, q_mvar, fault_mva, kv=115.0, x_r=10.0, e_pu=1.0, s_base=100.0):
    """Exact POI voltage magnitude for a Thevenin source feeding P + jQ (independent of OpenDSS).
    With u = V^2: u^2 + (2a - E^2) u + |Z|^2 |S|^2 = 0, a = R P + X Q (all per unit)."""
    r, x = (z / (kv**2 / s_base) for z in thevenin_ohms(fault_mva, kv, x_r))
    p, q = np.asarray(p_mw) / s_base, np.asarray(q_mvar) / s_base
    a = r * p + x * q
    b = e_pu**2 - 2 * a
    u = (b + np.sqrt(b**2 - 4 * (r**2 + x**2) * (p**2 + q**2))) / 2
    return np.sqrt(u)


def operating_point_dv(p_mw, q_mvar, v_pu, dp_mw, dq_mvar, fault_mva, kv=115.0, x_r=10.0, e_pu=1.0, s_base=100.0):
    """dV from the exact two-bus equation linearized at the operating point (per unit).
    From E^2 V^2 = (V^2 + a)^2 + b^2, a = R P + X Q, b = X P - R Q:
        dV = -[(V^2 + a) da + b db] / (V [2 (V^2 + a) - E^2])
    At no load (a = b = 0, V = E = 1) this reduces to the brief's dV = -(R dP + X dQ) / V_LL^2."""
    r, x = (z / (kv**2 / s_base) for z in thevenin_ohms(fault_mva, kv, x_r))
    p, q, dp, dq = (np.asarray(z) / s_base for z in (p_mw, q_mvar, dp_mw, dq_mvar))
    a, b = r * p + x * q, x * p - r * q
    da, db = r * dp + x * dq, x * dp - r * dq
    return -((v_pu**2 + a) * da + b * db) / (v_pu * (2 * (v_pu**2 + a) - e_pu**2))


def metrics(df: pl.DataFrame, load: CampusLoad, window_s: float, target: float) -> dict:
    dt = load.dt_s
    lag = round(window_s / dt)
    v = df["v_poi_pu"].to_numpy()
    p = df["p_import_mw"].to_numpy()
    it = load.it_mw
    dv = 100 * np.abs(v[lag:] - v[:-lag])
    ramp = (p[lag:] - p[:-lag]) / window_s
    return {
        "case": load.name,
        "fault_mva": int(df["fault_mva"][0]),
        "steps": len(df),
        "dt_s": dt,
        "duration_min": round(load.t_s[-1] / 60, 2),
        "all_converged": bool(df["converged"].all()),
        "steps_outside_const_pq": int((~df["in_const_pq_band"]).sum()),
        "it_mean_mw": float(it.mean()),
        "it_std_mw": float(it.std()),
        "it_min_mw": float(it.min()),
        "it_max_mw": float(it.max()),
        "it_energy_mwh": float(it.sum() * dt / 3600),
        "hall_mean_pairwise_r": load.mean_pairwise_corr(),
        "import_mean_mw": float(p.mean()),
        "dv_1s_p99_pct": float(np.percentile(dv, 99)),
        "dv_1s_max_pct": float(dv.max()),
        "v_poi_min_pu": float(v.min()),
        "v_poi_max_pu": float(v.max()),
        "v_campus_min_pu": float(df["v_campus_pu"].min()),
        "v_campus_max_pu": float(df["v_campus_pu"].max()),
        "ramp_max_rise_mw_s": float(ramp.max()),
        "ramp_max_drop_mw_s": float(ramp.min()),
        "ramp_p99_abs_mw_s": float(np.percentile(np.abs(ramp), 99)),
        "s_above_target": float((np.abs(ramp) > target).sum() * dt),
        "pct_time_above_target": float((np.abs(ramp) > target).mean() * 100),
        "tx_max_mva": float(df["s_tx_mva"].max()),
    }


def voltage_checks(df: pl.DataFrame, fault_mva: float, window_s: float, dt: float) -> dict:
    """Exact-phasor check on every step, and linear dV check on 1-s changes."""
    p, q = df["p_import_mw"].to_numpy(), df["q_import_mvar"].to_numpy()
    v = df["v_poi_pu"].to_numpy()
    v_exact = thevenin_v_pu(p, q, fault_mva)
    r, x = thevenin_ohms(fault_mva)
    lag = round(window_s / dt)
    dv = v[lag:] - v[:-lag]
    dv_lin = -(r * (p[lag:] - p[:-lag]) + x * (q[lag:] - q[:-lag])) / 115.0**2
    # Linearize at the midpoint of each 1-s interval.
    mid = lambda z: (z[lag:] + z[:-lag]) / 2
    dv_op = operating_point_dv(mid(p), mid(q), mid(v), p[lag:] - p[:-lag], q[lag:] - q[:-lag], fault_mva)
    big = np.abs(dv) > 0.25 * np.abs(dv).max()

    def rel(est):
        return float(np.median(np.abs(dv[big] - est[big]) / np.abs(dv[big])))

    return {
        "exact_max_abs_err_pu": float(np.abs(v - v_exact).max()),
        "linear_slope": float(np.polyfit(dv_lin, dv, 1)[0]),
        "linear_median_rel_err_large_steps": rel(dv_lin),
        "op_point_slope": float(np.polyfit(dv_op, dv, 1)[0]),
        "op_point_median_rel_err_large_steps": rel(dv_op),
        "v_exact": v_exact,
        "dv": dv,
        "dv_lin": dv_lin,
        "dv_op": dv_op,
    }


def engine_info() -> dict:
    return {"dss_python": dss.__version__, "engine": DSS.Version.split(";")[0],
            "python": platform.python_version(), "numpy": np.__version__, "polars": pl.__version__}


def run_milestone1() -> None:
    cfg = config()
    net, met, m = cfg["network"], cfg["metrics"], cfg["milestone1"]
    RESULTS.mkdir(exist_ok=True)
    frames, summary, checks = [], [], {}
    for load in milestone1_cases():
        df = run_case(load, m["fault_mva"], net["aux_mw"], net["vmin_pu"], net["vmax_pu"])
        chk = voltage_checks(df, m["fault_mva"], met["window_s"], load.dt_s)
        df = df.with_columns(pl.Series("v_poi_exact_pu", chk.pop("v_exact")))
        np.savez(RESULTS / f"milestone1_dv_{load.name}.npz", dv=chk.pop("dv"), dv_lin=chk.pop("dv_lin"),
                 dv_op=chk.pop("dv_op"))
        frames.append(df)
        summary.append(metrics(df, load, met["window_s"], met["ramp_target_mw_s"]) | chk)
        checks[load.name] = {"offsets_s": load.offsets_s.round(1).tolist()}
    pl.concat(frames).write_parquet(RESULTS / "milestone1_timeseries.parquet")
    pl.DataFrame(summary).write_parquet(RESULTS / "milestone1_summary.parquet")
    meta = {"engine": engine_info(), "config": {k: cfg[k] for k in ("network", "scaling", "metrics", "milestone1")},
            "hall_offsets": checks}
    (RESULTS / "milestone1_meta.json").write_text(json.dumps(meta, indent=2))
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=200, fmt_str_lengths=40):
        print(pl.DataFrame(summary).transpose(include_header=True, column_names="case"))


def run_milestone2() -> None:
    cfg = config()
    net, met, m2 = cfg["network"], cfg["metrics"], cfg["milestone2"]
    RESULTS.mkdir(exist_ok=True)
    keys = [(w, s / 100, m, k) for w in m2["workloads"] for s in m2["sync_pct"]
            for m in m2["jobs_per_hall"] for k in range(m2["realizations"])]
    t0 = time.perf_counter()
    loads = {key: monte_carlo_campus(*key) for key in keys}
    print(f"built {len(loads)} campus loads in {time.perf_counter() - t0:.1f} s")

    rows, caps, psd = [], {}, {}
    for fault in net["fault_mva"]:
        t0 = time.perf_counter()
        c = Campus(fault_mva=fault, vmin_pu=net["vmin_pu"], vmax_pu=net["vmax_pu"])
        caps[fault] = c.size_capacitor(net["cap_ref_it_mw"], net["aux_mw"], net["cap_v_poi_target_pu"])
        for (w, s, m, k), load in loads.items():
            df = run_case(load, fault, net["aux_mw"], net["vmin_pu"], net["vmax_pu"], campus=c)
            r = metrics(df, load, met["window_s"], met["ramp_target_mw_s"])
            r |= {"workload": w, "sync_pct": round(s * 100), "jobs_per_hall": m, "seed": k, "cap_mvar": caps[fault]}
            rows.append(r)
            if fault == 1000:
                f, p_it = psd_mw2_per_hz(load.it_mw, load.dt_s, m2["welch_segment_s"], m2["spectrum_max_hz"])
                _, p_imp = psd_mw2_per_hz(df["p_import_mw"].to_numpy(), load.dt_s, m2["welch_segment_s"],
                                          m2["spectrum_max_hz"])
                acc = psd.setdefault((w, round(s * 100), m), [f, 0.0, 0.0, 0])
                acc[1] += p_it
                acc[2] += p_imp
                acc[3] += 1
        print(f"{fault:5d} MVA: cap {caps[fault]:5.1f} MVAr, {len(loads)} runs in {time.perf_counter() - t0:.1f} s")

    pl.DataFrame(rows).write_parquet(RESULTS / "milestone2_runs.parquet")
    pl.concat([pl.DataFrame({"workload": w, "sync_pct": s, "jobs_per_hall": m, "f_hz": f,
                             "psd_it_mw2_hz": pi / n, "psd_import_mw2_hz": pp / n, "runs": n})
               for (w, s, m), (f, pi, pp, n) in psd.items()]).write_parquet(RESULTS / "milestone2_psd.parquet")
    meta = {"engine": engine_info(), "cap_mvar": caps,
            "config": {k: cfg[k] for k in ("network", "scaling", "metrics", "milestone2")}}
    (RESULTS / "milestone2_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    from run_mitigation import run_milestone3

    runs = {"milestone1": run_milestone1, "milestone2": run_milestone2,
            "milestone3": lambda: run_milestone3(RESULTS, engine_info)}
    runs[sys.argv[1] if len(sys.argv) > 1 else "milestone1"]()

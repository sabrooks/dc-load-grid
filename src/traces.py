"""Load NLR GenAI workload power traces and compute per-node, per-unit ramp metrics.

Aggregated `power[W]` is GPU + CPU socket power summed over all nodes in a job
(see docs/data.md). Everything here is normalized per node so jobs of different
size can be compared and scaled to a hall.
"""

import datetime as dt
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    with open(REPO / "cases.toml", "rb") as f:
        return REPO / tomllib.load(f)["data"]["root"]


@dataclass
class Trace:
    workload: str        # e.g. "llama2_70b_lora", "inference_online_rate"
    job: str             # slurm id or run id
    nodes: int
    dt_s: float
    t_s: np.ndarray
    kw_per_node: np.ndarray

    @property
    def lag(self) -> int:
        """Samples in one second."""
        return round(1.0 / self.dt_s)

    def ramp_1s(self) -> np.ndarray:
        """P(t) - P(t - 1 s) in kW/node per second, aligned to t[lag:]."""
        return self.kw_per_node[self.lag:] - self.kw_per_node[:-self.lag]

    def active_interior(self, frac: float = 0.5, trim_s: float = 60.0) -> "Trace":
        """Drop job start-up and shutdown: keep from first to last sample above frac x peak,
        trimmed by trim_s at each end."""
        on = np.flatnonzero(self.kw_per_node > frac * self.kw_per_node.max())
        i0 = on[0] + round(trim_s / self.dt_s)
        i1 = on[-1] - round(trim_s / self.dt_s)
        return Trace(self.workload, self.job, self.nodes, self.dt_s,
                     self.t_s[i0:i1] - self.t_s[i0], self.kw_per_node[i0:i1])


def _from_parquet(path: Path, workload: str, job: str, nodes: int, decimate_to_s: float | None = None) -> Trace:
    df = pl.read_parquet(path)
    t = df["timestep[s]"].to_numpy()
    p = df["power[W]"].to_numpy() / nodes / 1e3
    step = float(np.median(np.diff(t[:1000])))
    if decimate_to_s and decimate_to_s > step * 1.5:
        # Aggregates on a 1 ms grid are linear interpolations of ~100 ms samples; keep the
        # grid points that land on the 0.1 s lattice instead of filtering.
        k = round(decimate_to_s / step)
        t, p, step = t[::k], p[::k], decimate_to_s
    return Trace(workload, job, nodes, round(step, 4), t, p)


def load_training() -> list[Trace]:
    root = data_root() / "01_aggregated_datasets"
    meta = pl.read_csv(root / "training" / "metadata.csv")
    return [
        _from_parquet(root / r["path_save"], r["model"], str(r["slurmid"]), r["nodes"])
        for r in meta.iter_rows(named=True)
    ]


def load_inference_online_rate(limit: int | None = None) -> list[Trace]:
    root = data_root() / "01_aggregated_datasets" / "inference_online_rate_llama3_70b"
    meta = pl.read_csv(root / "metadata.csv").sort("start_time")
    rows = list(meta.iter_rows(named=True))[:limit]
    out = []
    for r in rows:
        path = root / "results" / Path(r["path_run"]).name
        tr = _from_parquet(path, "inference_online_rate", str(r["id"]), 1, decimate_to_s=0.1)
        out.append(tr)
    return out


def load_inference_offline(limit: int | None = None) -> list[Trace]:
    root = data_root() / "01_aggregated_datasets" / "inference_offline_llama3_70b"
    meta = pl.read_csv(root / "metadata.csv").sort("start_time")
    rows = list(meta.iter_rows(named=True))[:limit]
    return [
        _from_parquet(root / "results" / Path(r["path_run"]).name, "inference_offline",
                      f"{i:04d}", 1)
        for i, r in enumerate(rows)
    ]


SESSION_DIRS = {
    "inference_offline": ("inference_offline_llama3_70b", None),
    "inference_online_rate": ("inference_online_rate_llama3_70b", 0.1),
}


def session(workload: str, minutes: float = 15.0) -> Trace:
    """Consecutive single-node inference runs placed on their wall-clock start times.
    Gaps between runs are left as NaN (power between runs was not recorded)."""
    dirname, decimate = SESSION_DIRS[workload]
    root = data_root() / "01_aggregated_datasets" / dirname
    meta = pl.read_csv(root / "metadata.csv").with_columns(
        pl.col("start_time").str.to_datetime("%Y-%m-%d %H:%M:%S%.f")).sort("start_time")
    t0 = meta["start_time"][0]
    ts, ps = [], []
    for r in meta.iter_rows(named=True):
        off = (r["start_time"] - t0).total_seconds()
        if off > minutes * 60:
            break
        tr = _from_parquet(root / "results" / Path(r["path_run"]).name, workload, "", 1, decimate)
        ts += [tr.t_s + off, [np.nan]]
        ps += [tr.kw_per_node, [np.nan]]
    return Trace(workload, "session", 1, 0.1, np.concatenate(ts), np.concatenate(ps))


def read_nvml_log(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Raw WattAMeter GPU log -> (epoch seconds, node GPU kW summed over 4 GPUs)."""
    with open(path) as f:
        header = f.readline().lstrip("# ").split()
        gcols = [i for i, h in enumerate(header) if h.endswith("[mW]")]
        t, p = [], []
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            t.append(dt.datetime.strptime(parts[0], "%Y-%m-%d_%H:%M:%S.%f").timestamp())
            p.append(sum(float(parts[i]) for i in gcols) * 1e-6)
    return np.asarray(t), np.asarray(p)


def raw_job_nodes(workload_dir: str, nodes: int, slurmid: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-node GPU power for one job on a common 0.2 s grid: (t, kW[node, t])."""
    d = data_root() / "00_raw_datasets" / workload_dir / f"{nodes}node"
    files = sorted(d.glob(f"nvml_*slurmid_{slurmid}_*.log"))
    series = [read_nvml_log(f) for f in files]
    t0 = max(s[0][0] for s in series)
    t1 = min(s[0][-1] for s in series)
    grid = np.arange(t0, t1, 0.2)
    return grid - t0, np.vstack([np.interp(grid, t, p) for t, p in series])

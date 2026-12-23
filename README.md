# Grid impact of synchronized AI workloads

Quasi-static study of how a 100 MW IT campus with synchronized GPU workloads affects a
115 kV point of interconnection (POI), and whether job staggering, UPS input smoothing or
a BESS meets an import ramp target. Project brief: [docs/brief.md](docs/brief.md).

**Short version: [docs/simple_study.md](docs/simple_study.md)** (one workload, three scenarios, BESS check for flicker and capacity).

**Full report: [report.md](report.md)** (six figures, decision and comparison tables, reproducibility appendix).
Static figures are in `figures/`.

Progress:
- [Load data inventory](docs/data.md) and [what the traces show](docs/load_data.md)
- [Milestone 1: aligned vs staggered training at 1,000 MVA](docs/milestone1.md)
- [Milestone 2: unmitigated Monte Carlo baseline (Figures 2–4)](docs/milestone2.md)
- [Milestone 3: mitigation and sizing (Figures 5–6, decision table)](docs/milestone3.md)

## Setup (macOS, Apple Silicon or Intel)

```sh
uv sync            # creates .venv from uv.lock
uv run pytest      # model and voltage-check tests
scripts/fetch_data.sh                 # NLR dataset (~1 GB, git-ignored)
uv run python src/run_study.py milestone1 && uv run python src/build_milestone1.py
uv run python src/run_study.py milestone2 && uv run python src/build_milestone2.py   # ~4 min
uv run python src/run_study.py milestone3 && uv run python src/build_milestone3.py   # ~6 min, 8 cores
uv run python src/build_report.py                                                 # report.md from report.template.md
uv run python src/simple_study.py                                                 # docs/simple_study.md (~10 s)
```

OpenDSS runs through [DSS-Python](https://github.com/dss-extensions/DSS-Python), which ships
the DSS C-API engine as a native wheel. No Windows, COM or Wine needed. Record the engine
string (`DSS.Version`) with each result set.

## Layout

| Path | Purpose |
|---|---|
| `cases.toml` | Source ratings, trace IDs, seeds, controller settings, thresholds |
| `model/campus.dss` | Source, transformer, loads, BESS connection, voltage bases |
| `src/run_study.py` | Prepare traces, run cases, write Parquet to `results/` |
| `src/build_report.py` | Render figures and fill `report.template.md` → `report.md` |
| `data/raw/` | Kestrel downloads (git-ignored) |
| `results/` | Parquet outputs (git-ignored, regenerable) |
| `figures/` | Committed PNGs referenced by the report |

## License

Code and documentation: [MIT](LICENSE). The NLR dataset is not redistributed here. It is downloaded by
`scripts/fetch_data.sh` under its own terms ([data.nlr.gov/submissions/312](https://data.nlr.gov/submissions/312)).

All results are study estimates built on stated assumptions. See the status note at the top of
[docs/simple_study.md](docs/simple_study.md) before using any number for design or compliance.

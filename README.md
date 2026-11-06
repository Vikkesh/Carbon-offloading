# carbon_offloading

How much operational carbon can latency-bound applications save by placing their individual
steps across nearby edge sites and cloud regions in Europe, once network energy is counted, and
does a learned placement policy (GiPH) beat a simple slack-based rule?

The plan of record, every parameter with its source, and a glossary of all terms are in
[`docs/SCOPE.md`](docs/SCOPE.md). Deferred ideas are in [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md).

## Layout

```
src/carbon_offloading/
  data/        carbon traces, latency between regions, site catalogue
  workloads/   job structure, synthetic jobs from daggen, jobs from Alibaba call graphs, job types
  env/         the environment, the only place latency, energy and carbon are computed: sites and links,
               timing of a placed job, slack, carbon of a placed job
  methods/     placement methods: HEFT, slack-greedy (from HEFT's plan and from the whole-job plan), carbon-greedy,
               the whole-job rule, the fixed and random baselines, and the exact optimum (OR-Tools CP-SAT);
               GiPH to come
  experiments/ training/test split, job-size calibration, and the experiments (E0 so far)
  parameters.py  model values from docs/SCOPE.md §5.3, each with its source
scripts/       entry points (fetch data, build daggen, repair Alibaba call graphs, run experiments)
configs/       experiment configs
results/       experiment outputs with their exact config (not committed)
tests/         unit tests (mirror src/)
third_party/   downloaded third-party code: daggen, CASPER, GiPH (not committed); our patches to it
data/raw/      downloaded data with provenance.json (not committed)
data/processed/  CASPER's repaired call graphs (not committed)
docs/          SCOPE, FUTURE_WORK, PAPERS_REFERRED (the paper behind each method), scoping report
dev_logs/      detailed log of each large change
```

## Setup

Python 3.12 on Linux with `gcc` and `make`.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
```

CASPER, the tool that repairs the Alibaba call graphs, needs the pandas it was released with, so it
gets its own environment:

```
python3 -m venv .venv-casper
.venv-casper/bin/pip install -r requirements-casper.txt
```

GiPH, the learned method, needs Python 3.8 with PyTorch 1.13 and DGL 0.9.1, so it gets its own environment,
`.venv-giph`. uv installs Python 3.8; uv, that Python and uv's download cache all stay inside the project, in
`.uv/` (not committed). The commands are at the top of `requirements-giph.txt` (CPU build of PyTorch, about
1.2 GB in all). GiPH's code imports our simulator from `src/` unchanged. Run GiPH code with
`DGLBACKEND=pytorch` set, so DGL doesn't write a config file into your home folder. To check our simulator
under Python 3.8:

```
DGLBACKEND=pytorch .venv-giph/bin/python -m pytest -p no:cacheprovider \
  --ignore=tests/test_methods_exact.py --ignore=tests/test_analysis_summary.py --ignore=tests/test_experiments_runner.py
```

## Step 1: data pipeline

```
.venv/bin/python scripts/fetch_data.py            # downloads ~45 MB at pinned versions; writes provenance.json files
.venv/bin/python scripts/build_daggen.py          # builds daggen with our patch and checks a fixed seed reproduces
.venv-casper/bin/python scripts/repair_alibaba.py # repairs the Alibaba call graphs (~20-30 min, one process per file)
.venv/bin/python -m pytest                        # loader and generator tests
```

Alibaba jobs are then built on the fly from the repaired call graphs with
`carbon_offloading.workloads.alibaba.load_jobs(seed, mindata, maxdata)`.

What gets downloaded (licences and checksums are recorded in `data/raw/provenance.json` and
`third_party/provenance.json`):

| Input | Source |
|---|---|
| Hourly carbon intensity, 2020–2022 (2022 used) | EuroSys'24 artifact, `umassos/decarbonization-potential` (data from Electricity Maps) |
| Round-trip times between Google Cloud regions | same artifact |
| Alibaba microservice call graphs, 2021 (two ~11 MB files of a reshuffled copy, CC0) | Harvard Dataverse, Huye et al. (doi:10.7910/DVN/RXIC9Z); original: `alibaba/clusterdata`, cluster-trace-microservices-v2021 |
| daggen source | `frs69wq/daggen` |
| CASPER source (no licence file: fetched, never redistributed) | `docc-lab/casper` |
| GiPH source (MIT), used unmodified | `uidmice/placement-rl` |

## Step 2: E0 quick checks

```
.venv/bin/python scripts/run_e0.py   # both checks, under a second; writes results/e0/results.json
```

Check A: how often moving one step to a greener site beats the carbon of moving its data. Check B: how
often the cleanest site changes. Results and interpretation: `dev_logs/e0_quick_checks.md`.

## Step 3: the environment

```
.venv/bin/python scripts/calibrate_job_size.py   # job-size multiplier (~25 s); writes results/calibration/job_size.json
```

The calibrated value is pinned in `src/carbon_offloading/parameters.py`; rerun the script if any timing
input changes. Design and verification: `dev_logs/environment.md`.

## Running an experiment

```
.venv/bin/python scripts/run_experiment.py --config configs/<name>.json
```

A config names the test sets (`daggen`, `alibaba`, `small-10`, `small-15`), the setups (`main`, `random`), the
methods (as in `src/carbon_offloading/methods/registry.py`), the allowance `alpha`, the network energy the
methods assume (`plan_e_net`) and the one carbon is scored with (`score_e_net`), `edge_cores` and `workers`.
Use 2 workers when the exact optimum runs (it uses 8 threads per job). Results go to `results/<name>/`:
`cases.csv` (one row per case and method), `summary.csv` and `run.json` (config, parameters, software, code
commit, and data and third-party code versions).

## Status

Steps 1 and 2 of the build order (`docs/SCOPE.md` §16) are done: the data pipeline and the E0 quick
checks, where neither stop trigger fired. Step 3, the environment, has its time and carbon models, HEFT
and the job-size multiplier built and tested. In step 4, all the simple methods and the exact optimum's solver
are built and tested (`dev_logs/methods.md`). Next is the evaluation harness.

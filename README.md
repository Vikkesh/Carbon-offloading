# Carbon-aware placement of interactive job tasks

Code, results and trained models for the paper *Carbon-Aware Placement of Interactive Job Tasks Across Edge Devices
and Cloud*.

An interactive request, such as opening a product page, is a job of 10 to 50 dependent tasks. This project asks how
much operational carbon is saved by choosing a site for every task, across a phone, five edge sites and five cloud
regions in Europe. Every plan has to finish within 1.25 times the makespan of HEFT, the standard fast schedule, and the
energy of moving data is counted.

## Main results

Median carbon saving against HEFT on 2,712 unseen test hours (8,136 cases per workload):

| Method | Synthetic jobs (daggen) | Real call graphs (Alibaba) | Within the latency limit |
|---|---|---|---|
| **Slack-greedy from the whole-job plan** | **65.5%** | **76.1%** | 100% / 100% |
| GiPH-carbon, learned (mean of 3 seeds) | 64.7% | 75.3% | 100% / 100% |
| Whole job on the greenest site | 61.8% | 74.4% | 100% / 100% |
| Slack-greedy from HEFT's plan | 37.1% | 36.8% | 100% / 100% |

The paper calls slack-greedy from the whole-job plan **WholeSlack** (`slack-greedy-whole-job` in the code and results),
and slack-greedy from HEFT's plan **HEFT-Slack** (`slack-greedy`). The code calls a task a step.

On small jobs, slack-greedy from the whole-job plan reaches 89.5% (10 tasks) and 88.6% (15 tasks) of the saving of a
proven optimum. It plans a 20-task job in a median of 34 ms.

## Reproduce the headline in minutes

Python 3.12 on Linux with `gcc` and `make`:

```
git clone https://github.com/Vikkesh/Carbon-offloading.git && cd Carbon-offloading
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/python scripts/fetch_data.py      # about 45 MB
.venv/bin/python scripts/build_daggen.py
.venv/bin/python scripts/run_experiment.py --config configs/quick-check.json   # about 4 minutes on 4 processes
```

This runs the daggen half of the main experiment (73,224 plans) without GiPH and the exact optimum, and writes
`results/quick-check/summary.csv`. It gives the daggen column above. In our check from a fresh clone, every plan's
carbon was identical to the published run's. It needs neither the Alibaba call graphs nor GiPH's environment. If
Harvard Dataverse, which hosts the call graphs, is unreachable, `fetch_data.py` says so and still downloads everything
else.

## Check the paper's numbers without running anything

The summaries behind the paper are in `results/`, each with a `run.json` that records its exact config, parameters,
software and code version.

| Paper | File |
|---|---|
| Main results: savings, share within the limit, planning time | `results/paper/tables/main_comparison.csv`, `giph_seeds.csv` |
| Share of the optimum's saving | `results/paper/tables/c3_share.csv` |
| Gain over whole-job placement, savings off the critical path | `results/paper/tables/c1.csv`, `critical_path.csv` |
| Break-even network energy | `results/paper/tables/c2_break_even.csv` |
| GiPH against slack-greedy, new job shapes, training changes | `results/paper/tables/c3_verdict.csv`, `c3_new_shapes.csv`, `giph_versions.csv` |
| Robustness: network energy, capacity, clean zones, random sites, number of sites | `summary.csv` in `results/e3-*`, `e5-*`, `e6a-*`, `e6b`, `e9-setups-*` |
| Latency allowance | `summary.csv` in `results/e8-alpha*` |
| Carbon gap | `results/e6b/gap_summary.csv` |

The nine trained GiPH models (8 KB each) are `model.pt` in `results/giph/*-lr0.003-seed*` and, for GiPH's original
update, `results/giph-before-return-normalisation/carbon-lr0.03-seed*`. The per-case files are too large for the
repository (877 MB in all) and are written again by the steps below.

## Documentation

[`docs/MODEL.md`](docs/MODEL.md) has the setting, every formula, every parameter with its source, the methods, the
changes to GiPH and the experiments. Comments in the code cite sections of the project's internal plan,
`docs/SCOPE.md`. Sections 4 to 7 have the same numbers in `docs/MODEL.md`.

## Layout

```
src/carbon_offloading/
  data/        carbon traces, latency between regions, site catalogue
  workloads/   job structure, synthetic jobs from daggen, jobs from Alibaba call graphs, job types
  env/         the environment, the only place latency, energy and carbon are computed: sites and links,
               timing of a placed job, slack, carbon of a placed job
  methods/     placement methods: HEFT, slack-greedy (from HEFT's plan and from the whole-job plan), carbon-greedy,
               whole job on the greenest site, the fixed and random baselines, the exact optimum (OR-Tools CP-SAT),
               and GiPH with its carbon-blind twin (methods/giph/, run in GiPH's environment; their plans are read
               back through methods/stored.py)
  experiments/ training/test split, test cases, GiPH's training cases, job-size calibration, the runner
  analysis/    summaries of results, the claims' numbers (C1 to C4), and the tables and figures
  parameters.py  model values, each with its source
scripts/       entry points (fetch data, build daggen, repair Alibaba call graphs, run experiments)
configs/       experiment configs
results/       summaries, run records, tables and trained models
tests/         unit tests (mirror src/)
docs/MODEL.md  model reference
third_party/   our patch to daggen, and provenance of the downloaded code: daggen, CASPER, GiPH (not committed)
data/raw/      provenance of the downloaded data (the data is not committed)
```

## Full setup

The main environment is the one above. CASPER, the tool that repairs the Alibaba call graphs, needs the pandas it was released with, so it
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
under Python 3.8, leaving out the tests that need ortools, pandas or matplotlib, which only the main environment
has:

```
DGLBACKEND=pytorch .venv-giph/bin/python -m pytest -p no:cacheprovider \
  --ignore=tests/test_methods_exact.py --ignore=tests/test_analysis_summary.py --ignore=tests/test_experiments_runner.py \
  --ignore=tests/test_analysis_break_even.py --ignore=tests/test_analysis_carbon_gap.py \
  --ignore=tests/test_analysis_figures.py --ignore=tests/test_analysis_giph_runs.py \
  --ignore=tests/test_analysis_optimum.py --ignore=tests/test_analysis_practical_rule.py \
  --ignore=tests/test_analysis_sizes.py --ignore=tests/test_analysis_tables.py
```

## Step 1: data pipeline

```
.venv/bin/python scripts/fetch_data.py            # downloads ~45 MB at pinned versions; writes provenance.json files
.venv/bin/python scripts/build_daggen.py          # builds daggen with our patch and checks a fixed seed reproduces
.venv-casper/bin/python scripts/repair_alibaba.py # repairs the Alibaba call graphs (~20-30 min, one process per file)
.venv/bin/python -m pytest                        # tests that need a missing input are skipped, and say which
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

Check A: how often moving one task to a greener site beats the carbon of moving its data. Check B: how
often the cleanest site changes.

## Step 3: the environment

```
.venv/bin/python scripts/calibrate_job_size.py   # job-size multiplier (~25 s); writes results/calibration/job_size.json
```

The calibrated value is pinned in `src/carbon_offloading/parameters.py`; rerun the script if any timing
input changes.

## Training GiPH

GiPH and its carbon-blind twin train in GiPH's environment, one process per model and seed, one CPU thread each
(more threads were slower; each process needs under 1 GB of memory). `configs/giph.json` trains for up to
20,000 runs, checks the model on the whole validation slice every 1,000 runs, keeps the check with the highest
mean gain over the starting plan, stops after 5 checks in a row without a new best, and saves its progress every
100 runs.

Each model's learning rate is chosen on seed 0, in two rounds of separate processes:

```
DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph_rounds.py --config configs/giph.json --round 1 --processes 4
DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph_rounds.py --config configs/giph.json --round 2 --processes 5
```

Round 1 trains seed 0 of GiPH-carbon and of the twin at learning rates 0.003, 0.01 and 0.03, plus one comparison
training of GiPH-carbon without the carbon "what if" input (7 trainings). Round 2 first checks the comparison and
stops if GiPH did better without the input; otherwise it picks each model's rate (`results/giph/learning_rates.json`)
and trains seeds 1 and 2 at it, plus GiPH-carbon's seed 0 at its chosen rate without the "what if" input (5
trainings, at about 0.6 GB each). If the comparison training without the input did better, round 2 stops unless
`configs/giph.json` records the author's decision (`author_decision`). At the end it compares the input at the chosen
rate, and stops for the author if GiPH did better without it.

A training whose numbers go invalid (NaN or infinity) ends there and keeps its best check; its `run.json`
records where, under `invalid_numbers`. If the laptop is switched off or a training stops, run the same command
again: finished trainings are skipped,
and stopped ones carry on from their last save (at most 100 runs back) and end exactly as if they had never
stopped. To start a training over, delete its folder. The original version (GiPH's own update, without our two training changes) has its own config, whose round 1 is
the first round 1; its round 2 (seeds 1 and 2, validation only for now):

```
DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph_rounds.py --config configs/giph-before-return-normalisation.json --round 2 --processes 5
```

One training on its own:

```
DGLBACKEND=pytorch .venv-giph/bin/python scripts/train_giph.py --config configs/giph.json \
  --objective carbon --learning-rate 0.01 --seed 0     # --objective makespan for the twin; --device cuda on a GPU
```

Results go to `results/giph/<objective>-lr<rate>-seed<k>/`: `log.jsonl` (a line per training run and per check),
`checkpoints/run_<n>.pt`, `model.pt` (the kept check) and `run.json` (with the kept check under `kept` and the
sessions it ran in under `sessions`). While a training runs, `resume.pt` (31 KB) holds its last save; it is
removed when the training finishes. The first round 1, run before GiPH's return normalisation was switched on
(2026-11-09), is kept in `results/giph-before-return-normalisation/`, and the stopped rerun with normalisation alone
in `results/giph-return-normalisation/`. At the cap, one training takes about
7–13 hours on one core of the development laptop (cool to hot, from the 1 November trial's speeds), so all 11,
four at a time, take about 1–1.7 days of running.

### GiPH's runs-per-job check

On the validation slice, each of the six final models makes ten runs per case, seeded as at test time, and the best of
the first 1, 2, 5 and 10 runs is compared (`docs/MODEL.md` 6.2, change 7). Run the six side by side in GiPH's
environment, then summarise in the main one:

```
for t in carbon-lr0.003-seed0 carbon-lr0.003-seed1 carbon-lr0.003-seed2 makespan-lr0.003-seed0 makespan-lr0.003-seed1 makespan-lr0.003-seed2; do
  DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_runs_per_job.py --config configs/giph.json --training $t &
done; wait
.venv/bin/python scripts/summarise_runs_per_job.py --results results/giph
```

This writes `results/giph/runs-per-job/` (one CSV and run record per model, and `summary.csv`), and says whether 5
or 10 runs add more than half a point of median saving over 2, averaged over GiPH-carbon's seeds.

## Running an experiment

GiPH is tested in E2 and E6b. Its plans are made first, in GiPH's
environment, one model at a time on six worker processes, with the approved list in `configs/giph-test-plans.json`:
E2 and E6b for all nine tested models. This takes about 43 hours:

```
DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_test_plans.py --config configs/giph-test-plans.json
```

Each plan goes to `results/<experiment>/plans/<method>.jsonl`, under the model's name: `giph-seed<k>`,
`giph-carbon-blind-seed<k>` or `giph-original-seed<k>`. Each plan is keyed by a fingerprint of the exact problem GiPH
was given, so the runner scores it only on that case. If the laptop is switched off, run the same command again:
finished plans are skipped, and the one that was stopped carries on from the cases already planned. One plan on its
own:

```
DGLBACKEND=pytorch .venv-giph/bin/python scripts/giph_plans.py --config configs/e2.json \
  --model results/giph/carbon-lr0.003-seed0/model.pt --objective carbon --name giph-seed0 --workers 6
```

Once the plans are made, add the methods' names to the experiment's config and run it:

```
.venv/bin/python scripts/run_experiment.py --config configs/<name>.json
```

A config names the test sets (`daggen`, `alibaba`, `small-10`, `small-15`, and E9's `daggen-10`, `daggen-30`,
`daggen-40`, `daggen-50`), the setups (`main`, `random`), the
methods (as in `src/carbon_offloading/methods/registry.py`), the allowance `alpha`, the network energy
`e_net` (kWh/GB, which methods plan with and carbon is scored with), `edge_cores`, `workers` and, for E6a,
`removed_zones` (zones whose edge sites and cloud regions the setups go without) and, for E9, `setup_size` (edge
sites and cloud regions per random setup).
Use 2 workers when the exact optimum runs (it uses 8 threads per job). The configs for E2, E3, E5 and E8
(`configs/e2.json`, `e3-*.json`, `e5-*.json`, `e8-*.json`) hold one condition each; those ending in `-optimum` run
the exact optimum alone on its small-job set, so they never need re-running when GiPH's plans are added. For E6b,
`scripts/summarise_gap.py --results results/e6b` adds each case's carbon gap within reach and writes
`gap_summary.csv`. For E9, `scripts/summarise_sizes.py --results results/e2` writes E2's Alibaba results per size
band (`alibaba_by_size.csv`). For C3, `scripts/summarise_optimum.py --results results/<name> --optimum
results/<name>-optimum` writes each method's share of the optimum (`share_of_optimum.csv`). For C2,
`scripts/break_even.py` writes the break-even network energy of each job type's tasks on E2's daggen and Alibaba
test cases in the main setup (`results/break-even/summary.csv`, with its `run.json`). For C4,
`scripts/optimum_plans.py --config configs/e2-optimum.json` stores the exact optimum's plans for its small-job set
(`results/e2-optimum/plans/exact-optimum.jsonl`, about 80 minutes on two workers); run again after a stop, it
carries on. Then `scripts/practical_rule.py --results results/e2-optimum` writes the share of the optimum's saving
that the tasks passing C4's rule carry (`practical_rule.csv`, with ρ*'s quartiles in `practical_rule.json`). Results
go to `results/<name>/`:
`cases.csv` (one row per case and method, with the seconds each method took to plan), `summary.csv` and
`run.json` (config, parameters, software, code commit, and data and third-party code versions).

## Tables and figures

Once the experiments and the summaries above have run, two scripts make the result tables and figures from
the result files alone:

```
.venv/bin/python scripts/make_tables.py     # results/paper/tables/*.csv, about 15 s
.venv/bin/python scripts/make_figures.py    # results/paper/figures/*.pdf and *.png, about 5 s
```

The tables give savings and shares in percent, with GiPH's seeds as their mean and their lowest and highest, and
every seed in `giph_seeds.csv`. Each figure's numbers are in the tables. Each method keeps one colour in every
figure.

## Licence and third-party material

The code is under the [MIT licence](LICENSE). The patch in `third_party/patches/` changes daggen and stays under
daggen's licence, LGPL-2.1. Third-party code and data are downloaded at pinned versions and never redistributed here.
Their sources, licences and checksums are in `data/raw/provenance.json` and `third_party/provenance.json`.

To cite this repository, use [`CITATION.cff`](CITATION.cff).

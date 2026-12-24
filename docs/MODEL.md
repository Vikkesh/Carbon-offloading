# Model reference

The setting, formulas, parameters, methods and experiments behind the code, with the source of every value.

Comments in the code cite sections as `docs/SCOPE.md 5.4` or `SCOPE.md 6.2`. That is the project's internal plan,
which is not published. This file is its public counterpart and **keeps the same numbers for sections 4 to 7**, so
`SCOPE.md 5.4` is section 5.4 here. Sections above 7 in a comment refer to internal notes.

## 4. System setting

### 4.1 Main setup

| Role | Sites |
|---|---|
| User device | A budget phone in London, sending one job at a time |
| Edge sites | London (GB), Paris (FR), Brussels (BE), Amsterdam (NL), Frankfurt (DE), 8 cores each |
| Cloud regions | Google Cloud europe-west9 Paris, europe-west1 Belgium, europe-west3 Frankfurt, europe-north1 Finland, europe-west6 Zurich, cores not limiting |

Mean 2022 grid carbon in gCO2e/kWh: France 99, Finland 147, Switzerland 152, Belgium 171, Great Britain 235,
Netherlands 398, Germany 481.

### 4.2 Random setups

Setups of the main setup's size drawn from ten grid zones (GB, FR, BE, NL, DE, CH, FI, IT-NO, PL, ES): the London edge
site, 4 of the other 9 edge sites and 5 of the 10 cloud regions, one setup per test hour.

### 4.3 Workloads

- **Synthetic jobs (daggen).** 20-task DAGs with the shape values of MRLCO's dataset.
- **Real job shapes (Alibaba).** Call graphs of the 2021 microservice trace, repaired with CASPER. Only requests CASPER
  repairs completely, with 10 to 50 tasks, are used. `rpc` and `http` calls become tasks. Cache, database and
  user-defined calls are folded into the task that made them. Message-queue calls are left out, as nobody waits for
  them. A service that calls others becomes a start task and a finish task that always share a site. A service that
  calls nothing is one task. So tasks = 2 × (services that call others) + (services that call nothing).
- **Job types.** Every job is scaled to three communication-to-computation ratios (section 5.4).

### 4.4 Time scale

Jobs finish in about a second while grid carbon changes hourly, so methods decide where tasks run, never when.

### 4.5 Where tasks may run

Every task can run on every site, as with serverless functions deployed in several regions. For applications with
services tied to one place, the savings are an upper bound.

## 5. Models

Latency, energy and carbon are computed only in `src/carbon_offloading/env/`, so every method is judged by the same
model.

### 5.1 Time model

A job is a DAG. Task *v* needs *w_v* operations, and arrow (*u*, *v*) carries *D_uv* bytes. Plan *x* puts task *v* on
site *x(v)*, whose cores each run *f* operations per second.

| Quantity | Rule |
|---|---|
| Transfer time | *c_uv* = 0 on one site, otherwise RTT ÷ 2 + *D_uv* ÷ bandwidth of the link. Links are not shared (standard HEFT) |
| Round trip | 5 ms within a city, otherwise the measured Google Cloud round trip between the two regions, averaged over both directions. An edge site uses the region of its own grid zone |
| Ready time | *r_v* = max over parents *u* of (*F_u* + *c_uv*). First tasks wait for the job's input from the phone |
| Start time | *S_v* = the earliest moment from *r_v* on at which a core of the site is idle for the whole task. A task may fill an idle gap (HEFT's insertion rule). Tasks are processed in HEFT's priority order in every plan |
| Finish time | *F_v* = *S_v* + *w_v* ÷ *f*, on one core |
| Makespan | *M(x)* = the time the last result is back on the phone |
| Latency allowance | A plan is valid if *M(x)* ≤ α × *M*(HEFT's plan), with α = 1.25 fixed before any result was seen |
| Paired tasks | The start and finish tasks of an Alibaba service always share a site and move together |

### 5.2 Carbon model

Software Carbon Intensity (ISO/IEC 21031), per job run, operational carbon only.

| Quantity | Rule |
|---|---|
| Server energy | *E_v* = run time × 3.75 W × PUE of the site |
| Network energy | *D_uv* in GB × *e_net*, for arrows between two sites |
| Phone energy | 1.5 W per busy core, plus the radio at 1.536 W while sending and 1.25 W while receiving |
| Job carbon in hour *t* | *C(x)* = Σ_v *E_v* · *I_x(v)(t)* + Σ_arrows between sites *D_uv* · *e_net* · ½(*I_x(u)(t)* + *I_x(v)(t)*) + phone energy · *I_GB(t)* |
| *I* | Hourly average location-based intensity, lifecycle variant, 2022, UTC, in gCO2e/kWh |

Network energy uses the mean intensity of the two ends because the route is unknown. Embodied carbon is left out
because placement doesn't change it.

### 5.3 Parameters and sources

Values are set in `src/carbon_offloading/parameters.py` and `src/carbon_offloading/data/sites.py`.

| Parameter | Value | Source |
|---|---|---|
| Grid carbon | Hourly, 2022 | Electricity Maps, through the EuroSys'24 artifact of Sukprasert et al. |
| Round trips between regions | 6 to 39 ms from London | Google Cloud measurements in the same artifact |
| Round trip within a city | 5 ms | Value used by Sukprasert et al. |
| Server power per busy core | 3.75 W, Intel Cascade Lake at full load | Cloud Carbon Footprint, `GcpFootprintEstimationConstants.ts` at commit `f584c549` |
| Server core speed | 2.8 GHz at 1 operation per cycle, a convention that cancels out | Google Compute Engine CPU platforms |
| Edge PUE | 1.54 | Industry average, Uptime Institute Global Data Center Survey 2025 |
| Cloud PUE | europe-west1 1.09, europe-west4 1.07, europe-north1 1.09, others 1.1 | Google's published values, through Cloud Carbon Footprint |
| Network energy *e_net* | 0, 0.008 (main) and 0.06 kWh/GB | Mytton et al. 2024. Cloud Carbon Footprint. Aslan et al. 2018 |
| Phone core speed | 1.6 times slower than a server core | Geekbench 5 single-core, 544 (MediaTek Dimensity 700, CPU-Monkey) against 888 (Google Cloud N2, Cloud Mercato) |
| Phone cores | 2 fast cores | MediaTek Dimensity 700 |
| Phone CPU power | 1.5 W per busy core | Halpern, Zhu and Reddi, HPCA 2016 |
| Phone radio power | 1.536 W sending, 1.25 W receiving | Liu and Choi, POMACS 2023, Table 4 |
| Phone bandwidth | 15 Mbps up, 60 Mbps down | Ofcom, UK home broadband performance: median download 59.4 Mbps in March 2022, median upload 10.7 Mbps in March 2022 and 18.4 Mbps in March 2023 |
| Bandwidth between sites | 10 Gbps | Phanekham et al., GLOBECOM 2022 and IEEE Transactions on Networking 2025 |
| Edge capacity | 8 cores, varied to 2 and 32 | Assumption, varied in E5 |
| Job types | Communication-to-computation ratio 0.1, 1 and 10 | Values from the HEFT paper |
| Median job | 1 s under HEFT | Nielsen's response-time limit for keeping the flow of thought |
| daggen settings | fat 0.4 to 0.8, density 0.4 to 0.9, regular 0.5, jump 1, sizes 2048 to 11264, mixed cost models | MRLCO's dataset for the shape, daggen's defaults for the rest |
| CP-SAT | OR-Tools 9.15, 8 threads in repeatable mode, 10-minute cap per job | Measured on design-time jobs. Every reported case was proven optimal |
| GiPH | Embedding size 10, hidden size 16, discount 0.97, 2 moves per task, learning rate 0.003, entropy weight 0.01 | GiPH's defaults. Learning rate chosen on validation data. Entropy weight from A3C |

### 5.4 Workload and evaluation formulas

| Entry | Rule |
|---|---|
| daggen sizes | Data size *n* = ⌊U(2048, 11264) ÷ 1024⌋ × 1024. Work = *a·n²*, 2*a·n²*·log₂*n* or *n³*, with *a* = U(64, 512). An arrow carries its parent's *n*² × 8 bytes. First tasks receive and last tasks return *n*² × 8 bytes |
| Alibaba sizes | The trace records no sizes, so each service draws one size by daggen's rules. A calling service splits its work equally over its two tasks |
| Communication-to-computation ratio (CCR) | Average sending time of the arrows at 15 Mbps ÷ average computing time of the tasks on a server core. All data of a job is multiplied by one factor to reach the type's ratio |
| Job-size multiplier | One factor, 1.0092 × 10⁻³, multiplies the work and data of every job. It gives HEFT a median makespan of 1 s over 900 design-time jobs |
| HEFT priority | rank(*v*) = mean run time + max over children *c* of (mean transfer time + rank(*c*)). Means are over the setup's sites, phone included |
| Slack | Latest start − earliest start in the current plan. The latest start comes from a backward pass from the plan's makespan. A task with zero slack is critical |
| Saving | 1 − *C*(plan) ÷ *C*(HEFT's plan), for the same job and hour. Medians over all cases, differences in points |
| Saving split by task | Each task gets the change in its own carbon plus a Shapley share of the change on each of its arrows. The shares add up to the saving |
| Break-even network energy | For a task moved alone from the London edge site *h* to site *d*: *e*\* = max over *d* of [*E(h)·I_h* − *E(d)·I_d*] ÷ [GB on its arrows × ½(*I_h* + *I_d*)] |
| Carbon gap | 1 − min over the setup's servers of PUE × *I* ÷ (London edge PUE × *I_GB*) |
| Share of the optimum | A method's mean saving ÷ the optimum's mean saving, on the same small jobs |
| GiPH's reward | 100 × (carbon before the move − carbon after it) ÷ *C*(HEFT's plan). The carbon-blind twin uses makespans |
| GiPH's update | Minimise −Σ log π(move) × return − 0.01 × Σ entropy. The return is the discounted sum of later rewards less the mean reward so far, rescaled in each run to mean 0 and spread 1 |

## 6. Methods

All methods share one interface (`methods/interface.py`) and act only through the environment.

| Method | Name in the results | What it does | Follows |
|---|---|---|---|
| HEFT | `heft` | Highest rank first, each task where it finishes earliest | Topcuoglu, Hariri and Wu, IEEE TPDS 2002 |
| Slack-greedy from the whole-job plan | `slack-greedy-whole-job` | Whole job on the cleanest site that meets the allowance, then the greedy pass below | CaWoSched's greedy pass, applied to the whole-job plan |
| Slack-greedy from HEFT's plan | `slack-greedy` | Visits each task once, least slack first, and moves it to the site with the lowest job carbon if the allowance holds and carbon strictly falls | CaWoSched, Schweisgut et al., ICPP 2025, choosing sites instead of start times |
| Whole job, greenest site | `whole-job` | All tasks on the lowest-carbon site that meets the allowance, or HEFT's plan if none does | Baseline |
| Carbon-greedy | `carbon-greedy` | Slack-greedy from HEFT's plan without the allowance | Baseline |
| Fixed baselines | `all-local`, `all-nearest-edge`, `all-nearest-cloud`, `random` | As named, without the allowance | Baselines |
| Exact optimum | `exact-optimum` | The proven lowest-carbon plan for jobs of 10 and 15 tasks | CP-SAT, Google OR-Tools |
| GiPH-carbon | `giph-seed<k>` | A graph neural network trained by reinforcement learning improves a plan one move at a time | Hu et al., MLSys 2023, official code used unmodified |
| Carbon-blind twin | `giph-carbon-blind-seed<k>` | The same with a makespan reward | Control |
| Original GiPH update | `giph-original-seed<k>` | GiPH-carbon without changes 9 and 10 below | Control |

### 6.1 GiPH's official code

`uidmice/placement-rl` at commit `427cace` (MIT). A run makes 2 moves per task, each drawn from the policy's
probabilities. A move can't leave a task in place or repeat the task moved last. The result is the best plan seen.

### 6.2 Changes to GiPH

GiPH's files stay unmodified. The changes are in `src/carbon_offloading/methods/giph/`.

1. **Reward:** carbon saved per move instead of latency saved.
2. **Allowance:** a drawn move that breaks the allowance is refused, with reward 0.
3. **Inputs:** GiPH's 10 timing features from our simulator, plus carbon and capacity features, including the exact change
   in the job's carbon for every option.
4. **Training:** one model for all conditions, up to 20,000 runs, a check on 600 validation cases every 1,000 runs. The
   check with the highest mean gain is kept, and training stops after 5 checks without a new best.
5. **Paired tasks:** the two tasks of a service move together.
6. **Starting plan:** every run starts from the whole-job plan, which counts as a plan seen.
7. **Test runs:** two runs per job, the better plan kept, as in GiPH's own testing.
8. **Numerical safety:** PyTorch's anomaly detection is off, and training ends cleanly at the first invalid number.
9. **Return normalisation:** GiPH's own switched-off option, switched on.
10. **Entropy bonus:** weight 0.01.

GiPH's training settles early at every learning rate tried: its choices become nearly certain within a few thousand
runs and its validation gain falls back. Each training keeps its best check.

## 7. Experiments

**Data split.** Days 1 to 21 of every month of 2022 are for design and training, and the remaining days only for
testing: 2,712 test hours. Every test hour gets one new daggen job and one Alibaba request, each in three job types:
8,136 cases per workload. The Alibaba test jobs are the latest 2,712 usable requests, and earlier ones are held back
for training. 913 test jobs have a call-graph shape that no held-back request has. The exact optimum has its own set:
300 test hours with one 10-task and one 15-task job in three types, 1,800 cases. All comparisons are paired.

| Experiment | What changes from E2 | Config |
|---|---|---|
| E2, main | α = 1.25, 0.008 kWh/GB, 8 cores per edge site, main setup | `e2.json`, `e2-optimum.json` |
| E3, network energy | 0 and 0.06 kWh/GB | `e3-*.json` |
| E4, job types | E2 split by job type | none, read from E2 |
| E5, capacity | 2 and 32 cores per edge site | `e5-*.json` |
| E6a, clean zones | Without France. Without France, Finland and Switzerland | `e6a-*.json` |
| E6b, unseen setups | A random setup for every test hour | `e6b.json` |
| E8, allowance | α = 1.0, 1.1, 1.5 and 2.0 | `e8-*.json` |
| E9, scale | 2 to 10 edge sites and as many cloud regions. 10 to 50 tasks | `e9-*.json` |

GiPH is tested in E2 and E6b, because planning takes it seconds per job.

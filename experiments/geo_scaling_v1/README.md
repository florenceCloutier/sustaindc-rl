# Geo-distributed scaling results (v1, December 2026)

Test results of every routing and planning method on fleets of 5 to 500 data centers. These are the numbers behind the poster and website plots: CO2 and unfinished jobs relative to the baseline, and decision time per step.

## Summary

- **Every method cuts CO2 by 16–32%** relative to running each job at its origin. **Every method cuts jobs that miss their deadline by 91–99%.**
- **At 500 data centers, only the regional MPC and the dual methods finish while staying low on both CO2 and missed deadlines.** The dual (Dantzig-Wolfe) gives −23.4% CO2 and −99.2% unfinished jobs, in 59 s per step on 32 cores. Computed with one core per site, that drops to 5.8 s.
  - The joint MPCs (bundled and option 1) did not finish at 500: a single step hit the 900 s time limit.
  - The unbundled MPC is out of reach from 20 data centers on.
- **Where it finishes, bundled MPC has the lowest CO2** (−29% to −31%). It misses 2–10× more deadlines than option 1, the regional MPC or the dual.
- **Option 1, the regional MPC and the three dual methods reach nearly the same plan** (within 0.3% CO2 at each size). Their decision times differ by orders of magnitude. The regional MPC's slowest step at 500 (959 s) exceeds the 15-minute budget; its mean is 84 s.
- **The PPO router** (forecast inputs, per-site credit) sits between merit routing and the LP methods on CO2:
  - it beats merit by 2–4% at 20 and 50 data centers, and ties it elsewhere;
  - it misses more deadlines than every LP method;
  - it is the fastest method that plans (6.3 s per step at 500).

## Setup

- **Episodes.** One day starting in July 2023 (month index 6), seeds 1–3. For a given seed, every method sees the same jobs, CO2 intensity (CI) and weather. Utilization target 0.5. Arrivals stop about 10 h before the end, so every deadline falls inside the episode.
- **Information (all methods except Origin).** Exact current state. Future CI from each region's forecaster, as the median. Future weather is taken as the same time yesterday. Future arrivals come from the arrival forecaster: median work per slack class and hour, over the next 12 h.
- **Metrics.**
  - CO2 is the whole fleet's emissions.
  - *Unfinished jobs* are jobs that missed their deadline (`sla_violations`). No job is ever dropped or left unstarted.
  - *Decision time* is wall-clock time per 15-minute step on the cores listed. Runs at 5 sites used 4 cores; all other sizes used 32. The mean is over all 96 steps of the day, including the last hours, when no new jobs arrive and steps are cheap.
- **Cluster.** Narval (Digital Research Alliance of Canada). Raw case files: `$SCRATCH/sustaindc-rl_results/geo_scaling_runs/v1/<method>/` on Narval.

| name here | `geo_scaling.py` method | what decides routing |
|---|---|---|
| Origin | `origin` | Every job stays at its origin site (baseline). |
| Merit | `merit_fc` | Greedy: the lowest marginal CO2 now, per site. |
| MPC bundled | `mpc_fc_step_med` | One joint LP over all sites; forecast arrivals bundled per step. |
| MPC unbundled | `mpc_fc_step_med_nobundle` | The joint LP with every real and forecast job on its own. |
| MPC option 1 | `mpc_fc_class_med` | The joint LP with jobs bundled per slack class. |
| Regional MPC | `mpc_region_fc_class_med` | Option 1 over regions instead of sites. |
| Dual option 1 | `dual_fc_class_med` | Dantzig-Wolfe decomposition of option 1; the site LPs run in parallel. |
| Dual, subgradient | `sg_fc_class_med` | Lagrangian dual with subgradient price updates. |
| ADMM | `admm_fc_class_med` | ADMM with site QPs (not run at 500: cancelled, the slowest). |
| PPO router | `ppo_fc:<run>` | A learned router (PPO, per-site credit, merit features); `best.pt` of the matching size. |

After routing, every method uses the same execution layer. Each site plans its own start shares, battery and setpoint with its LP, then starts jobs earliest-deadline-first within those shares.

## Tables

Values are means per day over seeds 1–3. Percent changes are ratios of the 3-seed totals. An empty cell means the run was not made. "× time limit" means the run did not finish (see below).

**CO2, tonnes per day**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | 11.85 | 63.09 | 168.96 | 331.83 | 619.77 | 1519.13 |
| Merit | 8.53 | 49.76 | 130.46 | 262.47 | 498.74 | 1277.40 |
| MPC bundled | 8.32 | 44.87 | 115.88 | 235.69 |  | × time limit |
| MPC unbundled | 8.03 | × time limit |  |  |  |  |
| MPC option 1 | 9.13 | 47.00 | 121.15 | 241.88 |  | × time limit |
| Regional MPC | 9.13 | 47.04 | 121.19 | 242.00 |  | 1161.88 |
| Dual option 1 (Dantzig-Wolfe) | 9.13 | 46.90 | 121.30 | 241.82 |  | 1163.49 |
| Dual, subgradient | 9.03 | 46.96 | 121.34 | 241.79 |  | 1160.55 |
| ADMM | 8.97 | 47.29 | 124.20 | 249.50 |  |  |
| PPO router | 8.56 | 47.62 | 127.31 | 265.24 | 493.21 | 1216.14 |

**CO2 change vs Origin**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | — | — | — | — | — | — |
| Merit | -28.1% | -21.1% | -22.8% | -20.9% | -19.5% | -15.9% |
| MPC bundled | -29.8% | -28.9% | -31.4% | -29.0% |  | × time limit |
| MPC unbundled | -32.2% | × time limit |  |  |  |  |
| MPC option 1 | -23.0% | -25.5% | -28.3% | -27.1% |  | × time limit |
| Regional MPC | -23.0% | -25.4% | -28.3% | -27.1% |  | -23.5% |
| Dual option 1 (Dantzig-Wolfe) | -23.0% | -25.7% | -28.2% | -27.1% |  | -23.4% |
| Dual, subgradient | -23.8% | -25.6% | -28.2% | -27.1% |  | -23.6% |
| ADMM | -24.3% | -25.0% | -26.5% | -24.8% |  |  |
| PPO router | -27.8% | -24.5% | -24.6% | -20.1% | -20.4% | -19.9% |

**Unfinished jobs per day (missed their deadline)**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | 2,028 | 6,281 | 19,476 | 50,609 | 86,287 | 222,117 |
| Merit | 39 | 545 | 730 | 799 | 2,091 | 5,978 |
| MPC bundled | 95 | 106 | 730 | 1,758 |  | × time limit |
| MPC unbundled | 77 | × time limit |  |  |  |  |
| MPC option 1 | 54 | 49 | 173 | 365 |  | × time limit |
| Regional MPC | 54 | 68 | 184 | 354 |  | 2,938 |
| Dual option 1 (Dantzig-Wolfe) | 57 | 75 | 177 | 400 |  | 1,763 |
| Dual, subgradient | 65 | 70 | 154 | 385 |  | 1,880 |
| ADMM | 104 | 232 | 640 | 1,389 |  |  |
| PPO router | 110 | 358 | 486 | 1,650 | 3,317 | 9,503 |

**Unfinished jobs change vs Origin**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | — | — | — | — | — | — |
| Merit | -98.1% | -91.3% | -96.3% | -98.4% | -97.6% | -97.3% |
| MPC bundled | -95.3% | -98.3% | -96.3% | -96.5% |  | × time limit |
| MPC unbundled | -96.2% | × time limit |  |  |  |  |
| MPC option 1 | -97.3% | -99.2% | -99.1% | -99.3% |  | × time limit |
| Regional MPC | -97.3% | -98.9% | -99.1% | -99.3% |  | -98.7% |
| Dual option 1 (Dantzig-Wolfe) | -97.2% | -98.8% | -99.1% | -99.2% |  | -99.2% |
| Dual, subgradient | -96.8% | -98.9% | -99.2% | -99.2% |  | -99.2% |
| ADMM | -94.9% | -96.3% | -96.7% | -97.3% |  |  |
| PPO router | -94.6% | -94.3% | -97.5% | -96.7% | -96.2% | -95.7% |

**Decision time per step, mean over the day (s)**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | — | — | — | — | — | — |
| Merit | 0.04 | 0.43 | 1.17 | 2.68 | 7.43 | 39 |
| MPC bundled | 0.26 | 4.36 | 40 | 178 |  | × time limit |
| MPC unbundled | 19 | × time limit |  |  |  |  |
| MPC option 1 | 0.23 | 2.60 | 13 | 52 |  | × time limit |
| Regional MPC | 0.22 | 1.76 | 2.93 | 5.99 |  | 84 |
| Dual option 1 (Dantzig-Wolfe) | 0.54 | 1.35 | 3.00 | 6.26 |  | 59 |
| Dual, subgradient | 3.54 | 3.79 | 7.68 | 16 |  | 93 |
| ADMM | 57 | 51 | 119 | 204 |  |  |
| PPO router | 0.07 | 0.46 | 0.99 | 1.48 | 2.45 | 6.32 |

**Decision time per step, slowest step over the 3 seeds (s)**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Origin (baseline) | — | — | — | — | — | — |
| Merit | 0.1 | 1.2 | 5.6 | 19 | 67 | 419 |
| MPC bundled | 1.1 | 49 | 638 | 919 |  | × time limit |
| MPC unbundled | 230 | × time limit |  |  |  |  |
| MPC option 1 | 0.8 | 9.1 | 51 | 367 |  | × time limit |
| Regional MPC | 0.8 | 6.0 | 15 | 46 |  | 959 |
| Dual option 1 (Dantzig-Wolfe) | 2.3 | 4.2 | 11 | 31 |  | 515 |
| Dual, subgradient | 15 | 16 | 28 | 86 |  | 690 |
| ADMM | 216 | 215 | 402 | 857 |  |  |
| PPO router | 0.2 | 0.7 | 1.7 | 3.2 | 5.8 | 19 |

**Dual methods: one core per site (computed critical path, s)**

| method | 5 | 20 | 50 | 100 | 200 | 500 |
|---|---:|---:|---:|---:|---:|---:|
| Dual option 1 (Dantzig-Wolfe) | 0.52 | 1.05 | 1.35 | 1.94 |  | 5.80 |
| Dual, subgradient | 4.06 | 5.05 | 6.34 | 10 |  | 13 |
| ADMM | 72 | 85 | 131 | 137 |  |  |

The computed figure covers the routing (coordination) stage only. It is the sum over decomposition rounds of the slowest site's solve, plus the master solves, averaged over steps. It leaves out the per-site planning LPs that follow, which also run one per site.

## Runs that did not finish

See `one_step_probes.csv`.

| method | size | evidence |
|---|---|---|
| MPC bundled | 500 | One-step test (seed 1): the joint LP hit the 900 s limit, 929 s for the step, with 604k variables. |
| MPC option 1 | 500 | One-step test (seed 1): the joint LP hit the 900 s limit, 922 s for the step. |
| MPC unbundled | 20 | Probe of the first 8 steps: timed out. Earlier notes call this out of memory, but the stored probe only records a timeout. |
| ADMM | 500 | Cancelled: the slowest method at every smaller size. |

The full-day runs at 200 sites cover only Origin, Merit and PPO.

## PPO router

- **Training.** On days disjoint from the test month: start days within ±7 days of the start of months 1–4 and 7–10. Validation is 3 fixed episodes in month index 5, and `best.pt` is the checkpoint with the lowest validation CO2 plus lateness penalty.
- **Checkpoint used.** The best checkpoint came early (iterations 5–10) at every size; later iterations drifted back toward merit. The n500 run was stopped at iteration 27 of 40, with its best checkpoint at iteration 5.
- **Method write-up:** network, observations, per-site advantage and loss.
- **Code.** Training is `train_geo_ppo_planner.py` and the policy is `geo_ppo_planner.py`. The v4 options used here (`--site_credit`, `--merit_feats`, `--record_frac` and reward/return normalization) are on branch `florence/ppo_planner` and not yet on main.

| size | episodes per iteration | iterations | fraction of jobs recorded |
|---:|---:|---:|---:|
| 5 | 32 | 30 | 1 |
| 20 | 48 | 30 | 1 |
| 50 | 64 | 60 | 1 |
| 100 | 48 | 60 | 1 |
| 200 | 40 | 50 | 0.25 |
| 500 | 20 | 27 (stopped) | 0.03 |

## Files and reproduction

- `runs.csv` has one row per method, size and seed: CO2, energy, unfinished jobs, late job-hours, mean wait, decision time (mean and max), the dual's computed one-core-per-site time, cores, and the source run directory.
- `one_step_probes.csv` holds the one-step and probe timings behind the "did not finish" entries.
- To regenerate `runs.csv` on Narval:

```
python scripts/collect_geo_scaling.py $SCRATCH/sustaindc-rl_results/geo_scaling_runs/v1 experiments/geo_scaling_v1/runs.csv
```

- To run one case:

```
python geo_scaling.py --scenario n20 --month 6 --seed 1 --days 1 --methods origin,dual_fc_class_med --out_dir <dir>
```

# Diffusion router (Fast T2T + CADO) for GeoJobsDC

A learned stage-1 router for `GeoJobsDC(routing='site_queue')`: at every 15-min epoch it routes the arriving jobs to
site queues; stage 2 (each site's own LP: start times, battery, cooling) is the forecast-only planners' execution,
unchanged. Everything is opt-in (`diffusion/`, new scenario names, new flags); no existing method changes behavior.

## Protocol

* **Test set**: the July-day episodes of the scaling runs (`geo_scaling.py --year 2023 --month 6 --days 1 --util 0.5
  --seed 1|2|3`; random start drawn by the first site's `draw_start()` under the seeded `np.random`). In the AU-NSW
  clock shared by n5, n20, n50, n500: seed 1 2023-06-26 18:00, seed 2 2023-07-07 01:00, seed 3 2023-06-27 18:00.
  Their arrivals come from job-trace block days 29, 30, 39, 40. All three are guard-free for the arrival forecaster.
* **Training**: 1-day episodes on an hourly grid that fit the year and the forecasters' history, do not overlap a
  test episode in absolute time, use none of the test block days (same job pattern), and are guard-free
  (`diffusion/split.py`): 4,344 hourly starts on 196-209 days per training fleet.
* **Forecasts only**: CI forecaster (median, q0.1, q0.9; current step measured), yesterday's weather (energy lines),
  the arrival forecaster (`step_median_jobs`). Never the true future, in labels or at test time.
* **Caveat**: the Alibaba trace repeats a 49-day block, so job patterns of test days also occur on training days at
  other block positions' neighbours; the exact test block days are excluded.

## Instances (`diffusion/graph.py`)

Bipartite graph per epoch: this step's arrivals x sites. Edges: rigid jobs only to their origin; others to the
sites that pass the planners' admission test at the epoch start (fits at its latest start with the queue at latest
starts); a job admitted nowhere keeps every site. Optional top-k pruning by estimated marginal CO2. Features: job (6),
site (71: static, queue, 12 h of free capacity / CI q0.1, q0.5, q0.9 / energy-line slope), edge (6: size, is origin,
admitted, marginal CO2 now / at best start / difference). Each instance stores a self-contained snapshot (running
load, queue, CI forecast and energy lines over the window) so it can be decoded and costed offline.

Sizes (arrivals per epoch, training days): n5 mean 229 (p99 1,459), n20 1,084, n50 2,883, n500 ~29k (extrapolated);
edges without pruning n5 1.1k, n50 144k, n500 ~14M (top-k pruning needed at n50 / n500).

## Decoder (`diffusion/decode.py`)

Jobs in latest-start order; rigid to origin; otherwise the highest-scoring admitted site; admitted nowhere -> the site
that overflows least. The same rule as `merit_fc` / `ppo_fc` / B1's per-job route: with merit scores it reproduces
`ForecastMeritPolicy.route`, with B1's shares B1's route (tests). Deterministic given the scores.

## Labels (`diffusion/labels.py`)

B1 forecast-only per-job (`mpc_fc_step_med_nobundle`) drives the training episodes; per epoch: the instance, B1's
routing, its joint-LP objective (metadata), fractionality, merit's routing, evaluator costs, and `b1_fallback` (B1
hit its 900 s limit and fell back to merit: excluded from training). Training fleets: n5 (AU-NSW, AU-VIC, BR-SP,
CA-ON, CL-SIC) + opt-in `v5eu`, `v4us`, `v5za` (the other 10 regions), so all 15 regions appear in training. The
new fleets use the same site generator as n5 (`make_sites`: each site's capacity drawn from 0.5 / 1 / 2 MW, plus
cooling configuration and battery), with seeds chosen so each fleet totals 5 MW like n5 (n5: 2, 0.5, 1, 1, 0.5 MW;
v5eu: 0.5, 1, 1, 0.5, 2; v4us: 2, 0.5, 2, 0.5; v5za: 2, 0.5, 0.5, 1, 1). Similar total capacity gives similar
arrivals per epoch, which keeps B1 under its solve limit. So every training fleet mixes site capacities, as the test
fleets n20 / n50 / n500 do (n500: 152 / 173 / 175 sites of 0.5 / 1 / 2 MW). dcc15 dropped: B1 per-job times out on every epoch at 15 sites.

Pilot (n5, 6 episodes, 330 instances): B1 27 s per epoch (median 14, max 215); 1.1% of jobs have split shares; 0
fallbacks; B1 and merit differ on 55% of jobs; ~230 CPU-h for 30k instances.

## Evaluator (`diffusion/evaluator.py`) and the label-quality check

CO2 over the window + lateness (`late_kg` per late load-step, as the PPO env). Stage 2 approximations: `edf` (start
when a job fits, battery idle, envelope setpoint), `greedy` (each job at its cheapest feasible start in its slack),
`evaluate_fc` (EDF with the forecast job nodes routed by merit). Under `edf`, B1 was cheaper than merit on only 40% of
pilot instances.

Replay check (`diffusion/replay.py`): real simulator, deep copies at sampled epochs, B1 vs merit routing for the
epoch, then merit or B1 continuation with the real stage 2. Results: see the report section below.

## Model and training (`diffusion/model.py`, `diffusion/fast_t2t.py`, `diffusion/train.py`)

Reimplemented in plain PyTorch (no PyG) from DIFUSCO (Edward-Sun/DIFUSCO, MIT), T2T (Thinklab-SJTU/T2TCO, MIT) and
Fast T2T (Thinklab-SJTU/Fast-T2T, MIT); CADO (arXiv 2602.08210) has no released code.

* Backbone: anisotropic GNN with edge gating, sum aggregation, layer norm, per-layer time embedding on edges,
  zero-initialized per-layer edge output MLP; hidden 256, 12 layers (DIFUSCO / Fast T2T defaults).
* Diffusion: Bernoulli per edge, T = 1000, beta linear 1e-4 .. 0.02 (DIFUSCO categorical).
* Fast T2T consistency loss: t ~ U{1..T}, t2 = floor(0.5 t); CE(f(x_t), x0) + CE(f(x_t2), x0) ('truncate' boundary).
* Inference: 1 or 2 steps from Bern(0.5); cost-guided rewrite at t = 0.2 T with c1 = c2 = 50 and an expected
  marginal-CO2 surrogate in place of the TSP distance term.
* Training: AdamW lr 2e-4, weight decay 1e-4, cosine decay, gradient clipping 1.0; checkpoint selection by decoded
  evaluator cost on held-out training episodes.
* CADO (`diffusion/cado.py`): REINFORCE over the denoising steps, label-centered reward -(decoded cost - label cost),
  LoRA rank 2 on the input layer and the first 11 GNN layers, full fine-tuning of the last GNN layer and the output
  layer, lr 1e-5. **Assumptions** (unstated in the paper): LoRA alpha = 2 x rank = 4, Adam. The reported model uses
  the capacity-priced cost (`--evaluator priced_b0.5`) in the reward; see Results.

### Deviations

* Two node types (separate input MLPs); linear input embeddings of the problem features instead of TSP coordinate /
  distance sine embeddings; the noisy edge value enters as a feature.
* Rewrite cost term: expected marginal CO2 of the routing (per job, probabilities normalized over its edges).
* Gradient clipping (1.0) added for stability.

## Results: diffusion + CADO (capacity-priced reward)

### Model

* **Reward.** CADO's per-epoch cost is the `edf` evaluator plus a look-ahead charge for the cheap capacity a routing
  uses up (`evaluator.evaluate_priced`, `capacity_prices`). At each step of the window the fleet's expected load is
  max(committed load, 0.5 x total capacity). Filling sites in merit order up to that load gives a clearing rate; each
  MW used at a site cheaper than the clearing site is charged the difference (0 at sites above it). The charge is
  weighted by beta = 0.5. It needs only the instance, so the label files are used unchanged.
* **Why this reward** (`diffusion/reward_check.py`, `reward_check_report.py`). The check covered 40 epochs of 10
  training episodes on n5, v5eu, v4us and v5za. Each epoch had about 7.6 distinct routings: B1, merit, the supervised
  router and 5 CADO samples. Each was replayed 12 h in the real simulator, with the router continuing to route.
  Share of routing pairs ordered like the replay (0.5 = chance):

  | reward | 3 h | 6 h | 12 h |
  |---|---:|---:|---:|
  | `edf` (original CADO reward) | 0.60 | 0.46 | 0.47 |
  | `priced_b0.5` | 0.65 | 0.54 | 0.53 |
  | ceiling (merit-continuation replay as predictor) | 0.66 | 0.57 | 0.61 |

  Per-epoch paired difference (priced - edf): +0.05 (t = 1.6) at 3 h, +0.08 (t = 2.0) at 6 h, +0.06 (t = 1.5) at 12 h.
  The ceiling is low because one epoch's routing changes the next 6-12 h by only about 1.5% of CO2.
* **Training.** Initialized from the supervised model `sup_v1`; 6,546 training / 752 validation instances (n5, v5eu,
  v4us, v5za labels); 512 samples per epoch, batch 64, 700 epochs. Decoding and costing run in 9 worker processes
  (`--workers 9`; results identical to serial). 58 min on 1 GPU (Mila), commit 54862ad, model
  `results_cluv/diffusion/models/cado_priced`.
  * Continuing for 700 more epochs (`cado_priced_c`) left validation flat and test CO2 unchanged at n5 / n20 (-25.9%
    vs -26.0% at n20), so the 700-epoch model is the one reported.

### Test results (July-day episodes, seeds 1-3)

Settings match the scaling runs: `geo_scaling.py --year 2023 --month 6 --days 1 --util 0.5 --seed 1|2|3
--time_limit 900`, `--workers` 4 at n5 and 32 otherwise, per-site LP stage 2. Method `diffusion_cado_s1`: 1
consistency step, no guided rewrite. n50 / n100 / n500 add top-8 edge pruning (`_k8`). Conventions follow
`experiments/geo_scaling_v1` (the baselines' table): CO2 change = ratio of the 3-seed totals vs Origin (Origin from
that table's `runs.csv`); missed deadlines = `sla_violations` (jobs that missed their deadline); decision time = mean
wall-clock seconds per 15-min step over the 96 steps.

| fleet | CO2, t/day | CO2 vs Origin | missed deadlines / day | decision time / step (s) |
|---|---:|---:|---:|---:|
| n5 | 8.34 | -29.6% | 94 | 0.12 |
| n20 | 46.73 | -25.9% | 327 | 1.08 |
| n50 | 123.41 | -27.0% | 889 | 1.69 |
| n100 | 247.89 | -25.3% | 1,404 | 2.97 |
| n500 | 1,188.99 | -21.7% | 10,160 | 17.05 |

Per seed (1 / 2 / 3):

| fleet | CO2 vs Origin | missed deadlines | decision time (s) |
|---|---|---|---|
| n5 | -20.7 / -37.1 / -32.5% | 279 / 2 / 0 | 0.12 / 0.10 / 0.15 |
| n20 | -24.1 / -26.7 / -27.3% | 977 / 3 / 2 | 0.99 / 0.81 / 1.43 |
| n50 | -24.3 / -26.9 / -29.8% | 1,743 / 0 / 924 | 1.70 / 1.31 / 2.07 |
| n100 | -22.4 / -25.1 / -28.5% | 4,055 / 97 / 59 | 2.84 / 2.40 / 3.66 |
| n500 | -18.9 / -22.4 / -24.2% | 30,467 / 11 / 1 | 15.06 / 12.24 / 23.85 |

* **Missed deadlines come mostly from seed 1.** At n500, a diagnostic run of the supervised router on seed 1
  (`diffusion/diag_late.py`) traced its misses to one burst of arrivals in episode hour 2, when the fleet was nearly
  full. About 70% of the late jobs fit at no site before their deadline. A router that sees only the current step's
  jobs cannot leave room for such a burst; the planners that use forecast arrivals over 12 h can.
* **Timing.** All diffusion runs used CPUs on nibi and Mila. The baselines' table was run on narval, also on 32
  cores but on different processors, so small timing differences are not meaningful.
* **Statistics.** Three seeds; differences under about 1 point of CO2 are within seed-to-seed noise.
* Raw case files: `results_cluv/geo_scaling_runs/diffusion_v2/cado_priced/cado/case_n<size>_m6_u0.5_n0.0_s<seed>.json`
  (n5 on Mila; n20-n500 on nibi).

## Compute

* Labels: 1 CPU per episode (`python -m diffusion.labels`), one job per episode. The cluster launchers used for the
  reported runs (cluv round-robin over narval / nibi / mila: labels, replay, GPU training, July-day evaluation) need
  the uv / cluv setup and live on branch `charlotte/diffusion` (`scripts/cluv/submit_*.sh`).
* CADO (reported model), on one GPU: `python -m diffusion.cado --init results_cluv/diffusion/models/sup_v1 --data
  results_cluv/diffusion/labels/v1 --out results_cluv/diffusion/models/cado_priced --evaluator priced_b0.5 --epochs
  700 --workers 9`.
* Reward check: `python -m diffusion.reward_check --scenario <fleet> --seed <s> --epochs <t> ... --model
  results_cluv/diffusion/models/sup_v1 --out results_cluv/diffusion/reward_check/v1` per episode (1 CPU; the run
  used n5 seeds 1-4 and v5eu / v4us / v5za seeds 1-2, epochs 6, 18, 30, 42), then `python -m
  diffusion.reward_check_report results_cluv/diffusion/reward_check/v1`.
* GPU: CPU torch (`requirements.txt`) stays the default. For training on GPU, install the CUDA build of the same
  version in a separate environment: `pip install torch==2.0.0 --index-url https://download.pytorch.org/whl/cu118`.
* The Mila login node is heavily throttled for torch (a 3200x64x64 matmul takes 6 ms): run training and tests on
  compute nodes.

## Corrections

* Commit 4d3ce38 (top-k pruning fix) says the training fleets have equal-capacity sites. They do not: n5 and the
  v5eu / v4us / v5za fleets mix 0.5 / 1 / 2 MW sites (see Labels). The fix itself stands: ranking candidates by
  marginal CO2 per unit of site load favours small sites; only pruned instances (n50, n500) were affected.

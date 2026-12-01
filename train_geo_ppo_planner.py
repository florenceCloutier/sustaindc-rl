"""Train PPO as the router of the forecast-only planners (geo_ppo_planner.PPOPlannerPolicy), with the execution layer
it is evaluated with (every site's own LP each step), on days disjoint from the test episodes.

Data split (2023, 1-day episodes, start hour uniform, as GeoJobsDC draws them):
    train       starts within +-7 days of the start of months --train_months (default Feb-May, Aug-Nov)
    validation  --n_val fixed episodes of --val_month (default 5: starts on days 144-158); best.pt = lowest
                validation CO2 + late_kg x late work
    test        not used here: month 6 (starts on days 174-188), seeds 1-3, through geo_scaling.py --methods
                ppo_fc:<run_dir>, the same cases as the planners
Episodes whose arrival forecasts would target the arrival forecaster's training days are skipped (it refuses them).
The workload trace has 49 distinct days repeated through the year, so test-day workloads also appear in training
days (that is a property of the data, not of the split).

    python train_geo_ppo_planner.py --scenario n5 --iters 3 --episodes 1 --n_val 1           # smoke
    python train_geo_ppo_planner.py --scenario n5 --iters 300 --episodes 4 --out_dir <dir>
"""
import argparse
import datetime
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())

import numpy as np
import torch

from utils.utils_cf import get_init_day

STEPS_PER_DAY = 96


def episode_days(month, days_per_episode):
    """Start days GeoJobsDC draws for a month (sustaindc_env: its first day +-7, within the year)."""
    d0 = get_init_day(month)
    last = 364 - int(days_per_episode) - 1
    return list(range(max(0, d0 - 7), min(last, d0 + 7) + 1))


def make_ok(geo, fb):
    """(day, hour) -> True if no arrival forecast of that episode targets the forecaster's training days.
    Every step of the episode counts, the drain period included: arrivals stop there, but the planners still ask
    for the forecast bundles (and observe the forecaster) at every step, and it raises on any such origin."""
    def ok(day, hour):
        utc0 = int(day * STEPS_PER_DAY + hour * 4 - geo.utc_offsets[0] * 4)
        n = fb.trace['n_steps']
        for o in sorted({int(((utc0 + t) % n) // 4) - 1 for t in range(geo.horizon)}):
            if fb._on_training_days(o):
                return False
        return True
    return ok


def draw(rng, days, ok, tries=200):
    for _ in range(tries):
        d, h = int(rng.choice(days)), int(rng.integers(24))
        if ok(d, h):
            return d, h
    raise RuntimeError('no episode start clear of the forecaster training days')


_CTX = {}     # geo, policy and network, inherited by the forked episode workers


def _episode(job):
    """One episode in a worker: ('train', seed, day, hour) -> the collect() batch as numpy; ('eval' | 'merit', ...)
    -> (CO2 kg, late work, late jobs) with the greedy network or merit routing."""
    import torch
    from geo_ppo_planner import collect, run_episode
    torch.set_num_threads(1)
    kind, seed, d, h = job
    geo, pol, net = _CTX['geo'], _CTX['pol'], _CTX['net']
    if kind == 'train':
        ep = collect(geo, pol, net, seed, d, h)
        return {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in ep.items()}
    pol.router, pol.greedy, pol.record = (net if kind == 'eval' else 'merit'), True, False
    m, _ = run_episode(geo, pol, seed=seed, init_day=d, init_hour=h)
    return m['co2_kg'], m['reward_late'], m['sla_violations']


def run_episodes(jobs, envs):
    """The episodes of `jobs`, in `envs` forked processes (each inherits the current network)."""
    if envs <= 1 or len(jobs) <= 1:
        return [_episode(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context('fork').Pool(min(envs, len(jobs))) as pool:
        return pool.map(_episode, jobs)


def main():
    from forecast.arrival_bundles import ForecastBundles
    from geo_jobs import GeoJobsDC
    from geo_ppo_planner import PPOPlannerPolicy, job_dim, late_kg_of, obs_dim, precompute_lines
    from geo_ppo_planner import ppo_update
    from geo_rl_jobs import RouterNet
    from geo_scenarios import site_configs
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='n5')
    p.add_argument('--days', type=int, default=1)
    p.add_argument('--util', type=float, default=0.5)
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--train_months', default='1,2,3,4,7,8,9,10')
    p.add_argument('--val_month', type=int, default=5)
    p.add_argument('--n_val', type=int, default=3)
    p.add_argument('--obs_hours', type=int, default=12)
    p.add_argument('--hidden', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--ent_coef', type=float, default=0.01)
    p.add_argument('--max_jobs', type=int, default=400000, help='routed jobs per PPO update (uniform subset; 0: all)')
    p.add_argument('--iters', type=int, default=300)
    p.add_argument('--episodes', type=int, default=4, help='episodes per PPO update')
    p.add_argument('--eval_every', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--envs', type=int, default=4, help='episodes collected in parallel (forked processes)')
    p.add_argument('--workers', type=int, default=1,
                   help='processes for the per-site LPs (stage 2) when --envs 1 (a pool worker cannot fork)')
    p.add_argument('--lines_cache', default=os.path.join(os.environ.get('SCRATCH', '.'), 'sustaindc-rl_results',
                                                         'ppo_planner', 'lines_cache.pkl'),
                   help='energy lines of every weather of the year, per site type (computed once, shared by runs)')
    p.add_argument('--out_dir', default='')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    run_dir = args.out_dir or os.path.join('results', 'geo_ppo_planner',
                                           f"{args.scenario}_{datetime.datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    geo = GeoJobsDC({'sites': site_configs(args.scenario, year=args.year), 'month': args.val_month,
                     'days_per_episode': args.days, 'target_util': args.util, 'routing': 'site_queue'})
    random.seed(0)
    np.random.seed(0)
    geo.reset()
    fb = ForecastBundles('step_median_class')
    fb.reset(geo)
    ok = make_ok(geo, fb)
    train_days = sorted({d for m in map(int, args.train_months.split(',')) for d in episode_days(m, args.days)})
    test_days = set(episode_days(6, args.days))
    assert not test_days & set(train_days), 'training days overlap the test episodes'
    val_rng = np.random.default_rng(12345)
    val = [draw(val_rng, episode_days(args.val_month, args.days), ok) for _ in range(args.n_val)]

    N = geo.n_sites
    net = RouterNet(obs_dim(N, args.obs_hours), job_dim(N), N, args.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    cfg = {**vars(args), 'obs_dim': obs_dim(N, args.obs_hours), 'job_dim': job_dim(N), 'n_sites': N,
           'n_params': sum(q.numel() for q in net.parameters()), 'val_episodes': val, 'n_train_days': len(train_days),
           'method': 'geo_ppo_planner.PPOPlannerPolicy'}
    json.dump(cfg, open(os.path.join(run_dir, 'config.json'), 'w'), indent=1)
    pol = PPOPlannerPolicy(cache_lines=True, workers=args.workers if args.envs <= 1 else 1,
                           obs_hours=args.obs_hours)
    late_kg = late_kg_of(geo)
    t0 = time.time()
    n_new = precompute_lines(geo, workers=max(args.envs, args.workers), path=args.lines_cache)
    cfg['lines_precompute_s'] = time.time() - t0
    print(f"{N} sites, obs {cfg['obs_dim']}, job feats {cfg['job_dim']}, {cfg['n_params']} parameters, "
          f"{len(train_days)} training start days, validation {val}; energy lines: {n_new} new weathers in "
          f"{cfg['lines_precompute_s']:.0f}s ({args.lines_cache}) -> {run_dir}", flush=True)
    _CTX.update(geo=geo, pol=pol, net=net)
    val_jobs = lambda kind: [(kind, 10000 + k, d, h) for k, (d, h) in enumerate(val)]  # noqa: E731

    def evaluate():
        net.eval()
        rows = run_episodes(val_jobs('eval'), args.envs)
        net.train()
        return np.mean(rows, axis=0)

    # the routing-only reference on the validation episodes, for the learning curve
    merit = float(np.mean([r[0] for r in run_episodes(val_jobs('merit'), args.envs)]))
    cfg['val_merit_co2_kg'] = merit
    json.dump(cfg, open(os.path.join(run_dir, 'config.json'), 'w'), indent=1)
    print(f'validation, merit routing: {merit:.1f} kg', flush=True)

    curve, best, t_start, seed = [], np.inf, time.time(), args.seed * 100000
    for it in range(1, args.iters + 1):
        t0 = time.time()
        jobs = []
        for _ in range(args.episodes):
            seed += 1
            jobs.append(('train', seed, *draw(rng, train_days, ok)))
        batch = [{k: (torch.from_numpy(v) if isinstance(v, np.ndarray) and k not in ('rew', 'val') else v)
                  for k, v in ep.items()} for ep in run_episodes(jobs, args.envs)]
        t_collect = time.time() - t0
        info = ppo_update(net, opt, batch, ent_coef=args.ent_coef, max_jobs=args.max_jobs or None)
        row = {'iter': it, 'wall_s': time.time() - t_start, 'collect_s': t_collect,
               'update_s': time.time() - t0 - t_collect,
               'train_co2_kg': float(np.mean([b['co2_kg'] for b in batch])),
               'train_late': float(np.mean([b['late'] for b in batch])),
               'train_sla': float(np.mean([b['metrics']['sla_violations'] for b in batch])),
               'jobs_routed': float(np.mean([len(b['act']) for b in batch])), **info}
        if it % args.eval_every == 0 or it == args.iters:
            co2, late, sla = evaluate()
            row.update({'val_co2_kg': float(co2), 'val_late': float(late), 'val_sla': float(sla)})
            score = co2 + late_kg * late
            if score < best:
                best = score
                torch.save(net.state_dict(), os.path.join(run_dir, 'best.pt'))
        curve.append(row)
        torch.save(net.state_dict(), os.path.join(run_dir, 'last.pt'))
        json.dump(curve, open(os.path.join(run_dir, 'curve.json'), 'w'), indent=1)
        print(f"it {it:4d} {row['wall_s']:7.0f}s train co2 {row['train_co2_kg']:9.1f} sla {row['train_sla']:6.1f}"
              + (f" | val co2 {row['val_co2_kg']:9.1f} sla {row['val_sla']:6.1f} (merit {merit:.1f})"
                 if 'val_co2_kg' in row else ''), flush=True)


if __name__ == '__main__':
    main()

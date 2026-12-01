"""Checks for geo_ppo_planner.py (n5, 1-day July 2023 episode, seed 1):

1. Routing is the only difference: PPOPlannerPolicy(router='merit') reproduces ForecastMeritPolicy (IndexPolicy.route
   with merit scores + the planners' LP execution) step for step: same routes, CO2 and late jobs.
2. The cached energy lines (cache_lines=True, used in training) equal the planners' (envelope_lines per site).
3. The observation has the documented size and is finite; it is built at the current step only.
4. The log-probabilities recorded while sampling equal RouterNet.logits recomputed by ppo_update (masked softmax), and
   every sampled site passed the admission test.
5. The episode guard: July episodes do not touch the arrival forecaster's training days.

    python tests/verify_ppo_planner.py
"""
import os
import random
import sys
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from geo_jobs import GeoJobsDC
from geo_ppo_planner import (ForecastMeritPolicy, PPOPlannerPolicy, collect, job_dim, obs_dim, run_episode)
from geo_rl_jobs import RouterNet
from geo_scenarios import site_configs

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def make_geo():
    return GeoJobsDC({'sites': site_configs('n5', year=2023), 'month': 6, 'days_per_episode': 1,
                      'target_util': 0.5, 'routing': 'site_queue'})


class Logged:
    """Wraps a policy to log its routes."""

    def __init__(self, pol):
        self.pol, self.routes = pol, []
        orig = pol.route

        def route(geo):
            r = orig(geo)
            self.routes.append(r.copy())
            return r
        pol.route = route


def main():
    geo = make_geo()
    # 1. merit through PPOPlannerPolicy == the planners' merit routing
    ref = Logged(ForecastMeritPolicy())
    m_ref, _ = run_episode(geo, ref.pol, seed=1)
    day, hour = geo.start
    new = Logged(PPOPlannerPolicy(router='merit', cache_lines=True))
    m_new, _ = run_episode(geo, new.pol, seed=1, init_day=day, init_hour=hour)
    same = len(ref.routes) == len(new.routes) and all(np.array_equal(a, b) for a, b in zip(ref.routes, new.routes))
    check('merit routes identical', same, f'{len(ref.routes)} steps')
    check('merit CO2 and late jobs identical', m_ref['co2_kg'] == m_new['co2_kg']
          and m_ref['sla_violations'] == m_new['sla_violations'],
          f"{m_ref['co2_kg']:.3f} vs {m_new['co2_kg']:.3f} kg, {m_ref['sla_violations']} vs {m_new['sla_violations']} late")

    # 2. cached lines == planners' lines (both policies were reset on the same episode)
    ok = all(np.array_equal(a, b) for a, b in zip(ref.pol.lines_ext, new.pol.lines_ext)) and \
        np.array_equal(ref.pol.best_stpt, new.pol.best_stpt)
    check('cached energy lines identical', ok)

    # 3. observation
    pol = new.pol
    random.seed(1)
    np.random.seed(1)
    geo.reset(day, hour)
    pol.reset(geo)
    for _ in range(8):
        geo.step(pol.act(geo))
    glob, jobs = pol.features.observe(geo)
    check('observation size and finite', glob.shape == (obs_dim(5),) and np.isfinite(glob).all()
          and jobs.shape[1] == job_dim(5) and np.isfinite(jobs).all(), f'obs {glob.shape}, jobs {jobs.shape}')

    # 4. sampled log-probabilities == ppo_update's recomputation
    torch.manual_seed(0)
    net = RouterNet(obs_dim(5), job_dim(5), 5, 64)
    pol = PPOPlannerPolicy(cache_lines=True)
    ep = collect(geo, pol, net, seed=2, init_day=day, init_hour=hour)
    with torch.no_grad():
        lp = torch.distributions.Categorical(logits=net.logits(ep['glob'], ep['jobs'], ep['mask'], ep['step'])) \
            .log_prob(ep['act'])
    err = float((lp - ep['logp']).abs().max()) if len(lp) else 0.0
    check('recorded log-probs match the update', err < 1e-4, f'{len(lp)} routed jobs, max |diff| {err:.2e}')
    admitted = bool(ep['mask'][torch.arange(len(ep['act'])), ep['act']].all()) if len(lp) else True
    check('sampled sites all admitted', admitted)
    check('one observation per step', ep['glob'].shape[0] == len(ep['rew']) == ep['metrics']['steps'],
          f"{ep['glob'].shape[0]} steps, CO2 {ep['co2_kg']:.1f} kg")

    # 5. episode guard
    ok = pol.features.episode_ok(geo)
    check('July episode clear of forecaster training days', ok)
    print('ALL PASS' if all(RESULTS) else 'SOME FAILED')


if __name__ == '__main__':
    main()

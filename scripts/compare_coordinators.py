"""Compare the distributed coordinators on ONE routing decision against the exact joint LP.

The episode (geo_scenarios n<N>, July 2023, seed) is warmed up for --warmup steps with `merit`, then the option-1
routing problem of that step (this step's arrivals + the forecast class bundles of the next 12 h, forecast CI and
weather) is solved by:
    joint        ForecastMPCPolicy's joint LP (the optimum, V*)
    dw           Dantzig-Wolfe (ForecastDualPolicy.coordinate; cold start)
    sg           subgradient, adaptive per-bundle steps (default)
    sg_polyak    subgradient, target-level Polyak steps           (geo_subgrad.py, branch florence/dual_decomp_subgrads)
    sg_dimin     subgradient, diminishing steps
    admm         ADMM, sharing form                   (geo_admm.py, branch florence/admm)
Each coordinator's routing phi is priced exactly: every site's LP re-solved with its shares fixed at phi
(SiteLP.solve), summed = J(phi) >= V*. Reported: J(phi) / V* - 1, rounds, site LP solves, coordinator time, slowest
site per round summed (the parallel time), and, before normalization, max_b |1 - sum_i phi_ib| (feasibility).
Methods whose module is not on this branch are skipped.

    python scripts/compare_coordinators.py --scenario n5 --warmup 8 --methods joint,dw,sg,sg_polyak,sg_dimin,admm
"""
import argparse
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())
import numpy as np
from scipy.optimize import linprog

KW = dict(window_h=24, levels=4, admission='latest', future_arrivals='step_median_class')


def make(name, **extra):
    """A coordinator object (ForecastDualPolicy subclass) or None if its module is not on this branch."""
    from geo_mpc_forecast import ForecastDualPolicy
    if name == 'dw':
        return ForecastDualPolicy(warm='none', **KW, **extra)
    if name == 'sg' or name.startswith('sg_'):
        try:
            from geo_subgrad import SubgradientDualPolicy
        except ImportError:
            return None
        return SubgradientDualPolicy(warm='none', step={'sg': 'adaptive', 'sg_polyak': 'polyak', 'sg_dimin': 'diminishing'}[name],
                                     **KW, **extra)
    if name == 'admm':
        try:
            from geo_admm import ADMMPolicy
        except ImportError:
            return None
        return ADMMPolicy(warm='none', **KW, **extra)
    raise ValueError(name)


def adopt(m, base, init_keys):
    """Give coordinator m the state base built in reset() (forecasts, energy lines: costly), not its config."""
    for k, v in base.__dict__.items():
        if k not in init_keys:
            setattr(m, k, v)
    m.stats = {k: (list(v) if isinstance(v, list) else v) for k, v in base.stats.items()}
    m.last_lam = {}
    return m


def price(base, geo, groups, bids, phi):
    """J(phi): every site's LP with its shares fixed at phi[i] (sum of optimal values)."""
    total = 0.0
    for i in range(geo.n_sites):
        lp = base._site_lp(geo, i, bundle=[groups[b] for b in bids])
        v, _ = lp.solve({k: float(phi[i, k]) for k in range(len(bids))})
        total += v
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='n5')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--methods', default='joint,dw,sg,sg_polyak,sg_dimin,admm')
    p.add_argument('--max_rounds', type=int, default=200)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--extra', default='{}', help='JSON keyword arguments for every coordinator, e.g. {"feas_tol": 1e-4}')
    p.add_argument('--out', default='')
    args = p.parse_args()
    from geo_job_baselines import JobRouter
    from geo_jobs import GeoJobsDC
    from geo_mpc import JointMPCPolicy
    from geo_mpc_forecast import ForecastDualPolicy
    from geo_scenarios import site_configs

    geo = GeoJobsDC({'sites': site_configs(args.scenario, year=2023), 'month': 6, 'days_per_episode': 1,
                     'target_util': 0.5, 'routing': 'site_queue'})
    random.seed(args.seed)
    np.random.seed(args.seed)
    geo.reset()
    r = JobRouter('merit')
    r.reset(geo)
    for _ in range(args.warmup):
        geo.step({'route': r.route(geo), 'starts': None, 'sites': None})
    init_keys = set(ForecastDualPolicy(**KW).__dict__)
    base = ForecastDualPolicy(warm='none', **KW)
    t0 = time.time()
    base.reset(geo)
    print(f'{args.scenario}: {geo.n_sites} sites, t={geo.t}, setup {time.time() - t0:.0f}s', flush=True)
    groups = base._bundles(geo)
    groups = {**groups, **base.future.bundles(geo, geo.t, len(base.edges) + 1)}
    bids = list(groups)
    rec = {'scenario': args.scenario, 'seed': args.seed, 't': int(geo.t), 'n_sites': geo.n_sites, 'bundles': len(bids),
           'methods': {}}

    t0 = time.time()
    lps, bids_j, c, A_ub, b_ub, A_eq, b_eq, bounds, iphi, off = JointMPCPolicy.joint_lp(base, geo, groups)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')
    assert res.status == 0 and bids_j == bids, res.message
    v_star = float(res.fun)
    rec['V_star'] = v_star
    rec['methods']['joint'] = {'excess': 0.0, 'seconds': time.time() - t0, 'rounds': 1, 'vars': int(c.size)}
    print(f'joint: V* {v_star:.6g} ({time.time() - t0:.1f}s, {c.size} vars)', flush=True)

    for name in args.methods.split(','):
        if name == 'joint':
            continue
        m = make(name, max_rounds=args.max_rounds, workers=args.workers, **json.loads(args.extra))
        if m is None:
            print(f'{name}: not on this branch, skipped')
            continue
        adopt(m, base, init_keys)
        t0 = time.time()
        bids_m, phi, _, _, info = m.coordinate(geo, groups)
        secs = time.time() - t0
        tot = phi.sum(axis=0)
        J = price(base, geo, groups, bids_m, phi / np.where(tot > 0, tot, 1.0))
        out = {'excess': J / v_star - 1.0, 'seconds': secs, 'rounds': int(info['rounds']),
               'site_lps': int(info.get('site_lps', 0)), 'parallel_s': float(info['site_s'] + info['master_s']),
               'converged': bool(info['converged']), 'unrouted': float(info.get('unrouted', 0.0)),
               'gap': float(info['gap']), 'trace': info.get('trace')}
        rec['methods'][name] = out
        print(f"{name}: J/V*-1 = {out['excess']:+.2e}, rounds {out['rounds']}, site LPs {out['site_lps']}, "
              f"{secs:.1f}s ({out['parallel_s']:.1f}s parallel), converged {out['converged']}, "
              f"unrouted {out['unrouted']:.2e}", flush=True)
    if args.out:
        with open(args.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()

"""Compare routing methods on GeoJobsDC(routing='site_queue') across network sizes: CO2, SLA, time per decision,
and the screening statistics.

Methods (all on the same episode: same jobs, CI and weather for a given seed):
    origin, greedy_ci, merit   JobRouter (geo_job_baselines.py), earliest-deadline-first starts, no battery / cooling
    index                      IndexPolicy: every site uses its nominal CI forecast (the truth when --sigma24 0)
    screen                     ScreenedIndexPolicy: nominal + box everywhere, refined forecast on boundary sites only
    screen_lin                 screen with exact linear index intervals (sufficiency/screen.py, interval='linear')
    screen_meas                screen_lin, but boundary segments send one projected difference each instead of the
                               site's whole refined forecast (refine='measure'; sites failing the linearity guard
                               still get the whole forecast)
    index_full                 every site uses the refined forecast and the fine curve (full information)
    mpc                        B1, JointMPCPolicy (nominal forecasts): joint LP every 15-min step over this step's
                               actual arrivals; --time_limit caps each joint solve. (Results before 2026-11-28 named
                               'mpc' are what is now mpc_hourly.)
    mpc_pasthour               B1 every 15 min, but with the past hour's arrivals as a stand-in bundle
    mpc_hourly                 B1 as originally: joint LP hourly, past hour's arrivals as the bundle
    mpc_full                   mpc with the refined forecasts
    mpc_arr_q90 / _med         mpc + forecast future arrivals of the next 12 h as LP input (forecast/arrival_bundles.py:
                               the window model's conformal 0.9 bound / its median); they shape the plan, route nothing
    mpc_arr_oracle             mpc + the TRUE future arrivals, aggregated the same way (upper bound, not deployable)
    dual                       price-coordinated routing (geo_dual.py): Dantzig-Wolfe on B1's joint LP, each site
                               solving only its own LP; reaches B1's optimum
    dual_w<warm>[_r<k>]        dual warm-started (warm = last: the previous hour's prices; index: the index policy's
                               clearing prices; both), at most k rounds (dual_r<k>: cold, at most k rounds)
    dual_screen                dual + screening (sufficiency/dual_screen.py): refined forecasts only for the sites
                               whose answer to the prices changes within their forecast box
    dual_full                  dual with refined forecasts at every site (full information)
    <planner>_15m              index, screen, index_full, dual, dual_screen or dual_full re-planning its routing every
                               15 min on this step's actual arrivals instead of hourly on the past hour's (B1's
                               cadence): the index family rebuilds its cost curves every step, the duals coordinate
                               every step
    mpc_region_fc_<fut>[_merit]  regional MPC (geo_mpc_regional.py): the forecast-only joint LP over REGIONS (sites of a
                               region pooled into one), each region's share split among its sites by capacity share
                               (_merit: by marginal CO2 inside the region); <fut> as for mpc_fc_ (class_med = option 1)
    admm_fc_class_med[_rho<x>][_r<k>]  sharing ADMM (geo_admm.py): the same problem and site LPs as dual_fc_class_med,
                               each site a QP (its LP + a proximal term on its shares, Clarabel), the coordinator only
                               averages; rho0 = x (default 1), at most k rounds (default 200)
    ppo:<run_dir>              B3, a router trained by train_geo_job_ppo.py (best checkpoint of the run); oracle CI,
                               EDF execution: not comparable with the forecast-only planners
    ppo_sample:<run_dir>       B3 with each job's site sampled from the policy instead of the argmax (seeded by the
                               episode seed)
    ppo_fc:<run_dir>           PPO as the router of the forecast-only planners (geo_ppo_planner.py, trained by
                               train_geo_ppo_planner.py): their forecasts, admission and per-site LP execution
    merit_fc                   the same loop with merit routing (lowest marginal CO2 now among admitted sites): the
                               routing-only reference
    diffusion[_cado][_s<n>][_gs<r>][_k<k>][_h<pct>]  the Fast T2T router (diffusion/policy.py) in the same loop: n consistency
                               steps (default 1), r guided rewrites, top-k edge pruning; model from --diffusion_model
                               (supervised) or --diffusion_model_cado
    <router>+jmpc              an unmodified router (greedy_ci, merit, ppo:<run_dir>, ...) with jmpc (geo_jmpc.py) as
                               every site's scheduler and controller: job-level MPC (CEM over start times, battery
                               planned around the resulting load, naive terminal value, cooling held at 15 C); settings
                               with --jmpc 'H=16,samples=256,...'
    <router>+jmpc_plan         the same, but the router (greedy_ci, merit) tests room against jmpc's planned occupancy
                               (geo_jmpc.route_with_plan) instead of running + queued load now
and, with --bound, the hindsight LP bound (geo_lp_oracle geo_time, battery + cooling envelope) for "captured":
    captured(m) = (origin - m) / (origin - bound)
--bounds adds more bounds, comma separated, each <site_flex>[@<setpoint C>], e.g. 'battery+cooling,battery@15' (the
second matches jmpc: battery flexible, cooling held at 15 C); captured is reported against each.

Lower levels differ between methods: the routers run with earliest-deadline-first starts and idle battery / held
setpoint (NOOP), router+jmpc rows with jmpc, and the LP methods with their own site LPs (battery + cooling envelope).
So router+jmpc vs the LP methods compares complete methods with different lower levels.

Protocol (--protocol):
    random      (default) one episode per process, random start near --month, seed --seed (as before)
    test_weeks  the 12 test episodes of geo_protocol.py: the last 7 days of each month (first site's local standard
                time; December moved back to fit the data year), seed 90000 + month index for every method; --week k
                (0-11) runs one of them (e.g. one Slurm array task per week), default all 12. Keep --days 7 (the
                default); a shorter --days runs the first days of each week (smoke tests).
                Training of anything learned uses days 1-21 only (geo_protocol.train_week_ranges).

Run from the repo root, e.g.
    python geo_scaling.py --scenario dccluster5 --days 2 --methods origin,merit,index,screen,mpc --bound   # smoke
    python geo_scaling.py --scenario n50 --days 7 --sigma24 0.1 --methods merit,index,screen,mpc --time_limit 900
    python geo_scaling.py --scenario dccluster5 --protocol test_weeks --week 0 \
        --methods origin,greedy_ci,merit,greedy_ci+jmpc,merit+jmpc --bounds battery+cooling,battery@15
One process per case (e.g. a Slurm array), then  python geo_scaling.py --combine <out_dir>
"""
import argparse
import datetime
import glob
import json
import os
import random
import re
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.getcwd())

import numpy as np


def make_geo(args, month=None):
    from geo_jobs import GeoJobsDC
    from geo_scenarios import site_configs
    return GeoJobsDC({'sites': site_configs(args.scenario, year=args.year),
                      'month': args.month if month is None else month,
                      'days_per_episode': args.days, 'target_util': args.util, 'sla_multiplier': args.sla_multiplier,
                      'rigid_fraction': args.rigid_fraction, 'routing': 'site_queue',
                      'record_steps': bool(getattr(args, 'trace', False))})


def make_method(name, args):
    """('router', JobRouter), ('policy', act-policy) or ('jmpc', RouterWithJMPC)."""
    from geo_job_baselines import JOB_ROUTERS, JobRouter
    if name.endswith('+jmpc') or name.endswith('+jmpc_plan'):
        from geo_jmpc import RouterWithJMPC, make_jmpc
        base, _, tag = name.rpartition('+')
        kind, router = make_method(base, args)
        if kind != 'router':
            raise ValueError(f'{name}: jmpc pairs with a router (origin, greedy_ci, merit, ppo:<dir>), not {kind!r}')
        return 'jmpc', RouterWithJMPC(router, make_jmpc(args.jmpc), plan_room=tag == 'jmpc_plan')
    if name.endswith('_15m'):   # an hourly planner re-planning its routing every 15 min
        base = name[:-len('_15m')]
        if base not in ('index', 'screen', 'index_full', 'dual', 'dual_screen', 'dual_full'):
            raise ValueError(f'{name}: _15m applies to index, screen, index_full, dual, dual_screen, dual_full')
        if base.startswith('dual'):
            a = argparse.Namespace(**vars(args))
            a.cadence_15m = True
            return make_method(base, a)
        import types
        from geo_mpc import JointMPCPolicy
        kind, policy = make_method(base, args)
        policy.coord_every = 1                       # cost curves rebuilt every step (IndexPolicy.act)
        policy.arrivals = 'current'                  # ... for this step's actual arrivals, not the past hour's
        policy._bundles = types.MethodType(JointMPCPolicy._bundles, policy)
        return kind, policy
    kw = {'window_h': args.window_h, 'levels': args.levels, 'admission': args.admission}
    if getattr(args, 'cadence_15m', False):          # duals: B1's cadence, every step on this step's actual arrivals
        kw.update(coord_every=1, arrivals='current')
    fc = {'sigma24': args.sigma24, 'rho': args.rho, 'fc_seed': args.seed}
    if name in JOB_ROUTERS:
        return 'router', JobRouter(name)
    if name in ('index', 'screen', 'index_full', 'screen_lin', 'screen_meas'):
        from sufficiency.screen import ScreenedIndexPolicy
        mode = {'index': 'nominal', 'index_full': 'refine_all'}.get(name, 'screen')
        extra = {'screen_lin': {'interval': 'linear'},
                 'screen_meas': {'interval': 'linear', 'refine': 'measure'}}.get(name, {})
        return 'policy', ScreenedIndexPolicy(mode=mode, levels_fine=args.levels_fine, n_samples=args.n_samples, **fc, **kw,
                                             **extra)
    if name in ('mpc', 'mpc_full', 'mpc_hourly', 'mpc_pasthour', 'mpc_arr_oracle', 'mpc_arr_med') or \
            re.fullmatch(r'mpc_arr_q\d+', name):
        from geo_mpc import JointMPCPolicy
        cadence = {'mpc_hourly': dict(coord_every=4, arrivals='past_hour'),
                   'mpc_pasthour': dict(coord_every=1, arrivals='past_hour')}.get(name, dict(coord_every=1,
                                                                                       arrivals='current'))
        fut = {'mpc_arr_oracle': 'oracle', 'mpc_arr_med': 'median'}.get(name)
        if name.startswith('mpc_arr_q'):
            fut = name[len('mpc_arr_'):]                      # q<percentile>, e.g. q70, q90, q95
        if fut:
            cadence['future_arrivals'] = fut
            cadence['arrival_model'] = args.arrival_model
        return 'policy', JointMPCPolicy(time_limit=args.time_limit, forecast='refined' if name == 'mpc_full' else 'nominal',
                                        **cadence, **fc, **kw)
    if name in ('dual_fc_step_med', 'dual_fc_class_med', 'index_fc'):   # decomposed planners on forecasts only
        from geo_mpc_forecast import ForecastDualPolicy, ForecastIndexPolicy
        w = {'workers': args.workers}
        if name.startswith('dual'):
            fut = 'step_median_class' if name == 'dual_fc_class_med' else 'step_median'
            return 'policy', ForecastDualPolicy(future_arrivals=fut, warm='last', time_limit=args.time_limit, **w, **kw)
        return 'policy', ForecastIndexPolicy(mode='nominal', **w, **kw)
    if name == 'mpc_fc_class_med':   # option 1: one forecast bundle per slack class over the 12 h
        from geo_mpc_forecast import ForecastMPCPolicy
        return 'policy', ForecastMPCPolicy(future_arrivals='step_median_class', time_limit=args.time_limit,
                                           workers=args.workers, **kw)
    if name == 'mpc_fc_step_med_nobundle':   # no bundles anywhere: every real, queued and FORECAST job on its own
        from geo_mpc_forecast import ForecastMPCPolicy
        return 'policy', ForecastMPCPolicy(future_arrivals='step_median_jobs', per_job=True,
                                           time_limit=args.time_limit, workers=args.workers, **kw)
    m = re.fullmatch(r'mpc_fc_(step_med|med|q\d+)(_jobs)?', name)
    if m:   # forecasts only: CI forecaster, yesterday's weather, workload forecaster; _jobs: every job on its own
        from geo_mpc_forecast import ForecastMPCPolicy
        fut = {'med': 'median', 'step_med': 'step_median'}.get(m.group(1), m.group(1))
        return 'policy', ForecastMPCPolicy(future_arrivals=fut, per_job=bool(m.group(2)), time_limit=args.time_limit,
                                           arrival_model=args.arrival_model, workers=args.workers, **kw)
    m = re.fullmatch(r'mpc_region_fc_(class_med|step_med|med|q\d+)(_merit)?', name)
    if m:   # regional MPC: joint LP over regions, per-site execution
        from geo_mpc_regional import RegionalMPCPolicy
        fut = {'med': 'median', 'step_med': 'step_median', 'class_med': 'step_median_class'}.get(m.group(1), m.group(1))
        return 'policy', RegionalMPCPolicy(future_arrivals=fut, within='merit' if m.group(2) else 'share',
                                           time_limit=args.time_limit, arrival_model=args.arrival_model,
                                           workers=args.workers, **kw)
    m = re.fullmatch(r'admm_fc_class_med(?:_rho([\d.]+))?(?:_r(\d+))?', name)
    if m:   # ADMM on forecasts only (option 1's problem)
        from geo_admm import ADMMPolicy
        extra = {'max_rounds': int(m.group(2))} if m.group(2) else {}
        if m.group(1):
            extra['rho0'] = float(m.group(1))
        return 'policy', ADMMPolicy(warm='last', time_limit=args.time_limit, workers=args.workers, **extra, **kw)
    if name == 'dual_fc':
        from geo_dual_fc import DualForecastPolicy
        return 'policy', DualForecastPolicy(time_limit=args.time_limit, **fc, **kw)
    if name in ('dual_screen', 'dual_full'):
        from sufficiency.dual_screen import DualScreenPolicy
        return 'policy', DualScreenPolicy(mode=name.split('_')[1], time_limit=args.time_limit, **fc, **kw)
    m = re.fullmatch(r'dual(?:_w(last|index|both))?(?:_r(\d+))?', name)
    if m:
        from geo_dual import DualPolicy
        extra = {'warm': m.group(1) or 'none'}
        if m.group(2):
            extra['max_rounds'] = int(m.group(2))
        return 'policy', DualPolicy(time_limit=args.time_limit, **fc, **kw, **extra)
    if name == 'merit_fc':
        from geo_ppo_planner import ForecastMeritPolicy
        return 'policy', ForecastMeritPolicy(workers=args.workers, **kw)
    m = re.fullmatch(r'diffusion(_cado)?(?:_s(\d+))?(?:_gs(\d+))?(?:_k(\d+))?(?:_h(\d+))?', name)
    if m:   # the Fast T2T router (diffusion/policy.py): learned stage 1, the planners' admission and LP execution
        from diffusion.policy import DiffusionRouterPolicy
        model_dir = args.diffusion_model_cado if m.group(1) else args.diffusion_model
        if not model_dir:
            raise ValueError(f'{name}: pass --diffusion_model{"_cado" if m.group(1) else ""} <run dir>')
        return 'policy', DiffusionRouterPolicy(model_dir, steps=int(m.group(2) or 1), rewrites=int(m.group(3) or 0),
                                               k=int(m.group(4)) if m.group(4) else None,
                                               headroom=int(m.group(5)) / 100 if m.group(5) else 1.0,
                                               workers=args.workers)
    if name.startswith('ppo_fc:'):
        from geo_ppo_planner import PPOPlannerPolicy
        return 'policy', PPOPlannerPolicy.load(name[len('ppo_fc:'):], workers=args.workers, **kw)
    if name.startswith('ppo:'):
        from geo_rl_jobs import PPORouter
        return 'router', PPORouter.load(name[4:], sigma24=args.sigma24, rho=args.rho, fc_seed=args.seed)
    if name.startswith('ppo_sample:'):           # B3 with sampled (not argmax) routes, seeded by the episode seed
        from geo_rl_jobs import PPORouter
        return 'router', PPORouter.load(name[len('ppo_sample:'):], greedy=False, sample_seed=args.seed,
                                        sigma24=args.sigma24, rho=args.rho, fc_seed=args.seed)
    raise ValueError(f'Unknown method {name!r}')


def run_method(geo, name, args, start=None, log_path=None):
    """start: (init_day, init_hour) for a pinned episode (test_weeks), None = random start. log_path: where a jmpc
    method writes its per-site, per-step search log (CSV)."""
    from geo_index import run_index_episode
    from geo_job_baselines import run_queue_episode
    from sufficiency.screen import screen_summary
    kind, m = make_method(name, args)
    t0 = time.time()
    if kind == 'jmpc':
        from geo_jmpc import run_jmpc_episode
        out = run_jmpc_episode(geo, m, args.seed, start)
        out['jmpc'] = m.jmpc.describe()
        if log_path:
            from geo_jmpc import LOG_COLUMNS
            with open(log_path, 'w') as f:
                f.write(','.join(LOG_COLUMNS) + '\n')
                f.writelines(','.join(v if isinstance(v, str) else f'{v:.6g}' for v in row) + '\n'
                             for row in m.jmpc.log)
    elif kind == 'router':
        out = run_queue_episode(geo, m, args.seed, start=start)
        d = np.array(getattr(m, 'decision_seconds', []) or [np.nan])
        out.update({'decision_s_mean': float(np.nanmean(d)), 'decision_s_max': float(np.nanmax(d))})
    else:
        out = run_index_episode(geo, m, args.seed, start)
        out.update(screen_summary(m))
        from sufficiency.dual_screen import dscreen_summary
        out.update(dscreen_summary(m))
        if m.stats.get('dw_rounds'):
            st = m.stats
            out.update({'dw_rounds_mean': float(np.mean(st['dw_rounds'])), 'dw_rounds_max': int(np.max(st['dw_rounds'])),
                        'dw_gap_max': float(np.max(st['dw_gap'])), 'dw_unrouted_max': float(np.max(st['dw_unrouted'])),
                        'dw_parallel_s_mean': float(np.mean(st['dw_site_s'])) + float(np.mean(st['dw_master_s'])),
                        'dw_total_s_mean': float(np.mean(st['dw_total_s']))})
            if st.get('dw_site_lps'):
                out.update({'dw_site_lps_per_hour': float(np.mean(st['dw_site_lps'])),
                            'dw_warm_s_mean': float(np.mean(st['dw_warm_s'])),
                            'dw_converged_frac': float(np.mean(st['dw_converged'])),
                            'dw_master_fail': int(st['dw_master_fail']), 'dw_master_msg': st['dw_master_msg']})
        if 'joint_s' in m.stats:
            js = np.array(m.stats['joint_s'] or [np.nan])
            out.update({'joint_vars_max': int(max(m.stats['joint_vars'] or [0])), 'joint_s_mean': float(np.nanmean(js)),
                        'joint_s_max': float(np.nanmax(js)), 'timeouts': m.stats['timeouts']})
        # per-step timings (for the scaling figure): whole decision, stage 1 (routing), stage 2 (site LPs), and the
        # dual's coordination (computed ideal parallel time, measured wall time, rounds)
        st = m.stats
        out['timing'] = {k: [float(v) for v in st[k]] for k in
                         ('decision_seconds', 'stage1_s', 'stage2_s', 'joint_s', 'dw_site_s', 'dw_master_s',
                          'dw_wall_s', 'dw_rounds', 'joint_vars') if st.get(k)}
        out['timing']['setup_lines_s'] = st.get('setup_lines_s')
        if st.get('decode_flags'):      # diffusion router: jobs per decoder outcome (diffusion/decode.py flags 0-3)
            out['decode_flags'] = np.sum(st['decode_flags'], axis=0).astype(int).tolist()
        out['workers'] = int(getattr(m, 'workers', 1))
    log = geo.step_log()
    if log is not None and getattr(args, 'trace_dir', None):
        os.makedirs(args.trace_dir, exist_ok=True)
        np.savez_compressed(os.path.join(args.trace_dir, f'trace_{args.scenario}_s{args.seed}_{name}.npz'), **log)
    out['seconds'] = time.time() - t0
    return out


def run_bound(geo, args, spec='battery+cooling', start=None):
    """Hindsight LP bound on the episode of args.seed (start: pinned start or None). spec: <site_flex>[@<setpoint>]."""
    from geo_lp_oracle import solve_bound
    flex, _, stpt = spec.partition('@')
    random.seed(args.seed)
    np.random.seed(args.seed)
    geo.reset(*(start or (None, None)))
    r = solve_bound(geo, 'geo_time', verbose=False, site_flex=flex, setpoint=float(stpt) if stpt else None)
    r.pop('util', None)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='dccluster5', help='geo_scenarios name: dccluster5, dcc15, n50, n200s1, ...')
    p.add_argument('--methods', default='origin,merit,index,screen')
    p.add_argument('--month', type=int, default=6)
    p.add_argument('--util', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--days', type=int, default=7)
    p.add_argument('--year', type=int, default=2023)
    p.add_argument('--sla_multiplier', type=float, default=1.5)
    p.add_argument('--rigid_fraction', type=float, default=0.0)
    p.add_argument('--sigma24', type=float, default=0.0, help='CI forecast error (log sd) at 24 h lead')
    p.add_argument('--rho', type=float, default=0.3, help='refined forecast error / nominal')
    p.add_argument('--window_h', type=float, default=24)
    p.add_argument('--levels', type=int, default=4)
    p.add_argument('--levels_fine', type=int, default=8)
    p.add_argument('--n_samples', type=int, default=0, help='extra random CI draws per site for the index intervals')
    p.add_argument('--admission', default='latest', choices=('plan', 'latest'),
                   help="routing admission of the LP methods (geo_index.IndexPolicy); 'latest' meets deadlines")
    p.add_argument('--time_limit', type=float, default=None, help='seconds per hourly joint LP (mpc)')
    p.add_argument('--bound', action='store_true')
    p.add_argument('--bounds', default='', help="extra bounds, comma separated <site_flex>[@<setpoint>], e.g. "
                   "'battery+cooling,battery@15'")
    p.add_argument('--jmpc', default='', help="jmpc settings for <router>+jmpc methods, e.g. 'H=16,samples=256'")
    p.add_argument('--protocol', default='random', choices=('random', 'test_weeks'))
    p.add_argument('--week', type=int, default=-1, help='test_weeks: run only week k (0-11); default all')
    p.add_argument('--arrival_model', default=None,
                   help='window workload forecaster for the mpc_arr_* methods (default trained_models/forecast/'
                        'workload_windows; must hold the quantiles the methods ask for)')
    p.add_argument('--diffusion_model', default='', help='run dir of a trained diffusion router (diffusion/train.py)')
    p.add_argument('--diffusion_model_cado', default='', help='run dir of the CADO fine-tuned diffusion router')
    p.add_argument('--workers', type=int, default=1,
                   help='forecast planners (mpc_fc_*, dual_fc_*): processes for the per-site LPs (stage 2, setup, '
                        'and the dual\'s pricing); set OMP_NUM_THREADS=1')
    p.add_argument('--trace', action='store_true',
                   help='save a per-step log (CI, load, battery, setpoint, CO2, routing) as <out_dir>/traces/*.npz')
    p.add_argument('--out_dir', default='')
    p.add_argument('--combine', default='')
    args = p.parse_args()
    if args.combine:
        return combine(args.combine)

    out_dir = args.out_dir or os.path.join('results', 'geo_scaling', datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    args.trace_dir = os.path.join(out_dir, 'traces') if args.trace else None
    if args.protocol == 'test_weeks':
        return run_test_weeks(args, out_dir)
    name = f'case_{args.scenario}_m{args.month}_u{args.util}_n{args.sigma24}_s{args.seed}.json'
    run_case(args, os.path.join(out_dir, name), f'[{args.scenario} m{args.month} u{args.util} sigma{args.sigma24} s{args.seed}]')


def run_test_weeks(args, out_dir):
    """The 12 test episodes of geo_protocol.py (or --week k): one case file per week, same seed for every method."""
    import copy
    from geo_protocol import test_weeks
    geo0 = make_geo(args)
    weeks = test_weeks(geo0, args.year)        # start days for 7-day weeks; --days < 7 runs their first days (tests)
    del geo0
    todo = range(12) if args.week < 0 else [args.week]
    for k in todo:
        w = weeks[k]
        a = copy.copy(args)
        a.seed, a.month = w['seed'], w['month'] - 1           # GeoJobsDC months are 0-based
        name = f"case_{a.scenario}_tw{w['month']:02d}_u{a.util}_n{a.sigma24}_s{a.seed}.json"
        tag = f"[{a.scenario} test week {w['date']} u{a.util} sigma{a.sigma24} s{a.seed}]"
        run_case(a, os.path.join(out_dir, name), tag, start=(w['day'], w['hour']), week=w)


def run_case(args, path, tag, start=None, week=None):
    case = {'args': vars(args), 'methods': {}}
    if os.path.exists(path):                      # resume: keep the methods already done
        case = json.load(open(path))
    if week is not None:
        case['week'] = week
    t0 = time.time()
    geo = make_geo(args)
    case['n_sites'], case['build_s'] = geo.n_sites, time.time() - t0
    print(f'{tag} {geo.n_sites} sites, built in {case["build_s"]:.0f}s', flush=True)
    for meth in filter(None, args.methods.split(',')):
        if meth in case['methods']:
            continue
        log_path = path[:-len('.json')] + '_' + re.sub(r'[^A-Za-z0-9_+.-]', '_', meth) + '_jmpc_log.csv' \
            if meth.endswith('+jmpc') else None
        m = run_method(geo, meth, args, start, log_path)
        case['methods'][meth] = m
        extra = ''.join(f', {k} {m[k]:.3g}' for k in ('boundary_site_frac', 'forecast_frac_refined', 'scalars_per_hour',
                                                      'forecast_values_per_hour', 'linear_item_frac', 'joint_s_max',
                                                      'dw_rounds_mean', 'dw_parallel_s_mean', 'dw_gap_max',
                                                      'ds_rounds_mean', 'ds_lps_per_site_hour', 'ds_parallel_s_mean')
                        if k in m)
        print(f"{tag} {meth:>12}: {m['co2_kg']:10.1f} kg, sla {m['sla_violations']}, decision "
              f"{m['decision_s_mean']:.3f}s mean / {m['decision_s_max']:.2f}s max, {m['seconds']:.0f}s{extra}", flush=True)
        json.dump(case, open(path, 'w'), indent=1)
    if args.bound and 'bound' not in case:
        case['bound'] = run_bound(geo, args, start=start)
        print(f"{tag} bound: {case['bound']['co2_kg']:.1f} kg ({case['bound']['solve_s']:.0f}s)", flush=True)
        json.dump(case, open(path, 'w'), indent=1)
    for spec in filter(None, args.bounds.split(',')):
        case.setdefault('bounds', {})
        if spec in case['bounds']:
            continue
        t0 = time.time()
        case['bounds'][spec] = b = run_bound(geo, args, spec, start)
        b['seconds'] = time.time() - t0
        print(f"{tag} bound {spec}: {b['co2_kg']:.1f} kg (build {b['build_s']:.0f}s, solve {b['solve_s']:.0f}s)",
              flush=True)
        json.dump(case, open(path, 'w'), indent=1)
    report(case)
    print(f'Saved {path}')


def case_bounds(case):
    """{label: bound kg} of a case: 'bound' (--bound) and each --bounds spec."""
    out = {}
    if case.get('bound', {}).get('co2_kg') is not None:
        out['bound'] = case['bound']['co2_kg']
    for spec, b in case.get('bounds', {}).items():
        out[spec] = b.get('co2_kg')
    return out


def report(case):
    ms = case['methods']
    if 'origin' not in ms:
        return
    base = ms['origin']['co2_kg']
    bounds = case_bounds(case)
    for k, m in ms.items():
        cap = ''.join(f", captured[{lbl}] {(base - m['co2_kg']) / (base - b):5.1%}"
                      for lbl, b in bounds.items() if b and base > b)
        print(f"  {k:>12}: {100 * (m['co2_kg'] / base - 1):+6.2f}% vs origin{cap}")


def load_cases(out_dir):
    """case_*.json in out_dir and its subfolders (e.g. one per method group of scripts/geo/test_weeks.sh); files with
    the same name (the same episode) are merged: their methods and bounds are combined."""
    merged = {}
    for f in sorted(glob.glob(os.path.join(out_dir, '**', 'case_*.json'), recursive=True)):
        c = json.load(open(f))
        key = os.path.basename(f)
        if key not in merged:
            merged[key] = c
            continue
        m = merged[key]
        m['methods'].update(c.get('methods', {}))
        if 'bound' in c:
            m['bound'] = c['bound']
        if c.get('bounds'):
            m.setdefault('bounds', {}).update(c['bounds'])
    return [merged[k] for k in sorted(merged)]


def combine(out_dir):
    cases = load_cases(out_dir)
    rows = []
    for c in cases:
        a = c['args']
        base = c['methods'].get('origin', {}).get('co2_kg')
        bound = c.get('bound', {}).get('co2_kg')
        for k, m in c['methods'].items():
            row = {'scenario': a['scenario'], 'n_sites': c['n_sites'], 'month': a['month'], 'util': a['util'],
                   'sigma24': a['sigma24'], 'seed': a['seed'], 'method': k, 'co2_kg': m['co2_kg'],
                   'sla_violations': m['sla_violations'], 'decision_s_mean': m['decision_s_mean'],
                   'decision_s_max': m['decision_s_max']}
            if base:
                row['pct_vs_origin'] = 100 * (m['co2_kg'] / base - 1)
            if base and bound and base > bound:
                row['captured'] = (base - m['co2_kg']) / (base - bound)
            for key in ('boundary_site_frac', 'boundary_item_frac', 'forecast_frac_refined', 'measurements_mean',
                        'joint_s_max', 'timeouts', 'coarse_site_s_max'):
                if key in m:
                    row[key] = m[key]
            if 'week' in c or c.get('bounds'):         # test_weeks / --bounds: captured against every bound
                row['seconds'] = m.get('seconds')
                for lbl, b in case_bounds(c).items():
                    if base and b and base > b:
                        row[f'captured[{lbl}]'] = (base - m['co2_kg']) / (base - b)
                if 'week' in c:
                    row['week_date'] = c['week']['date']
                    row['test_month'] = c['week']['month']
                for key in ('jmpc_plan_s_mean', 'jmpc_plan_s_max', 'jmpc_queue_mean', 'jmpc_queue_max',
                            'jmpc_improve_frac', 'jmpc_improve_rel_mean', 'jmpc_winner_cem', 'jmpc_winner_prev',
                            'jmpc_winner_now', 'jmpc_winner_latest'):
                    if key in m:
                        row[key] = m[key]
            rows.append(row)
    json.dump(rows, open(os.path.join(out_dir, 'rows.json'), 'w'), indent=1)
    if any('week' in c for c in cases):
        return test_week_tables(cases, rows, out_dir)
    keys = ['scenario', 'n_sites', 'sigma24', 'method', 'pct_vs_origin', 'captured', 'sla_violations',
            'decision_s_mean', 'boundary_site_frac', 'forecast_frac_refined']
    print(' '.join(f'{k[:12]:>12}' for k in keys))
    for r in sorted(rows, key=lambda r: (r['n_sites'], r['sigma24'], r['method'])):
        print(' '.join(f"{r[k]:>12.4g}" if isinstance(r.get(k), float) else f"{str(r.get(k, '')):>12}" for k in keys))
    print(f'Saved {out_dir}/rows.json ({len(rows)} rows from {len(cases)} cases)')


def test_week_tables(cases, rows, out_dir):
    """Per-month rows and the mean over the test weeks: % vs origin, captured against each bound, SLA violations,
    runtime."""
    wk = [r for r in rows if 'week_date' in r]
    methods = list(dict.fromkeys(r['method'] for r in wk))
    labels = list(dict.fromkeys(lbl for c in cases if 'week' in c for lbl in case_bounds(c)))
    months = sorted({r['test_month'] for r in wk})
    get = {(r['test_month'], r['method']): r for r in wk}
    show = {m: re.sub(r'(ppo(?:_sample)?):[^+]*', r'\1', m) for m in methods}   # ppo:<run dir> -> ppo
    w = max(12, max(len(v) for v in show.values()) + 1)

    def table(title, key, fmt):
        print(f'\n{title}')
        print(f"{'week':>11} " + ' '.join(f'{show[m]:>{w}}' for m in methods))
        for mo in months:
            date = next(r['week_date'] for r in wk if r['test_month'] == mo)
            print(f'{date:>11} ' + ' '.join(f"{fmt(get[(mo, m)].get(key)):>{w}}" if (mo, m) in get else f"{'':>{w}}"
                                            for m in methods))
        means = []
        for m in methods:
            v = [get[(mo, m)][key] for mo in months if (mo, m) in get and get[(mo, m)].get(key) is not None]
            means.append(fmt(float(np.mean(v))) + f' ({len(v)})' if v else '')
        print(f"{'mean (n)':>11} " + ' '.join(f'{x:>{w}}' for x in means))

    pct = lambda x: '' if x is None else f'{x:+.2f}%'
    share = lambda x: '' if x is None else f'{100 * x:.1f}%'
    num = lambda x: '' if x is None else f'{x:.0f}'
    sec = lambda x: '' if x is None else f'{x:.0f}s'
    table('CO2 vs origin (EDF + NOOP)', 'pct_vs_origin', pct)
    for lbl in labels:
        table(f'Captured share vs bound [{lbl}]: (origin - m) / (origin - bound)', f'captured[{lbl}]', share)
    table('SLA violations', 'sla_violations', num)
    table('Runtime per episode', 'seconds', sec)
    bnd = [(c['week']['date'], lbl, b.get('seconds', b.get('build_s', 0) + b.get('solve_s', 0)), b['co2_kg'])
           for c in cases if 'week' in c for lbl, b in
           ([('bound', c['bound'])] if 'bound' in c else []) + list(c.get('bounds', {}).items())]
    if bnd:
        print('\nBounds (kg, seconds):')
        for d, lbl, t, kg in bnd:
            print(f'  {d} {lbl:>18}: {kg:10.1f} kg  {t:6.0f}s')
    print('\nNote: routers run with earliest-deadline-first starts and NOOP sites, <router>+jmpc with jmpc as the site '
          'scheduler / controller, the LP methods (index, screen, index_full, mpc, dual*) with their own site LPs '
          '(battery + cooling envelope): rows compare complete methods with different lower levels.')
    print(f'Saved {out_dir}/rows.json ({len(rows)} rows from {len(cases)} cases)')


if __name__ == '__main__':
    main()

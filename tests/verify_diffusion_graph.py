"""Checks for the diffusion router's instance graph, decoder, evaluator, split and label extraction (diffusion/).

    python tests/verify_diffusion_graph.py            # ~10 min on one CPU (one B1 epoch included)
    python tests/verify_diffusion_graph.py --fast     # without the B1 epoch
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, merit_scores, scores_from_heatmap  # noqa: E402
from diffusion.evaluator import evaluate  # noqa: E402
from diffusion.graph import EDGE_FEATS, JOB_FEATS, SITE_FEATS, admission_profile, build_instance, snap_of  # noqa: E402

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def make(scenario='n5', rigid=0.0):
    from geo_scaling import make_geo
    a = argparse.Namespace(scenario=scenario, month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                           rigid_fraction=rigid, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                           seed=1, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None, workers=1, jmpc='',
                           trace=False)
    return make_geo(a), a


def edges_expected(inst, prof):
    """The feasible pairs, recomputed independently of graph.py's code path."""
    J, N = inst['job_size'].shape
    exp = np.zeros((J, N), dtype=bool)
    cap = float(inst['snap_cap'])
    for k in range(J):
        if inst['job_rigid'][k]:
            exp[k, inst['job_origin'][k]] = True
            continue
        last = int(max(np.floor(inst['job_ls'][k] + 1e-9), 0))
        span = int(np.ceil(inst['job_dur'][k] - 1e-9))
        for i in range(N):
            exp[k, i] = prof[i, last:last + span].max(initial=0.0) + inst['job_size'][k, i] <= cap + 1e-12
        if not exp[k].any():
            exp[k] = True
    return exp


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fast', action='store_true')
    args = p.parse_args()
    from geo_ppo_planner import ForecastMeritPolicy

    # --- merit loop on n5 with some rigid jobs: graph, decoder vs ForecastMeritPolicy.route, evaluator ----------------
    geo, _ = make('n5', rigid=0.2)
    pol = ForecastMeritPolicy()
    random.seed(1)
    np.random.seed(1)
    geo.reset(200, 10)
    pol.reset(geo)
    n_ok_route = n_steps = 0
    insts = []
    edge_ok = feat_ok = rigid_ok = one_ok = True
    eval_ok = True
    for _ in range(6):
        if len(geo.arrivals()):
            inst = build_instance(pol, geo)
            insts.append(inst)
            J, N = inst['job_size'].shape
            prof = admission_profile(snap_of(inst), int(np.ceil(inst['job_ls'].max() + inst['job_dur'].max())) + 2)
            got = np.zeros((J, N), dtype=bool)
            got[inst['edge_index'][0], inst['edge_index'][1]] = True
            edge_ok &= np.array_equal(got, edges_expected(inst, prof))
            feat_ok &= all(np.isfinite(inst[k]).all() for k in ('job_feat', 'site_feat', 'edge_feat'))
            feat_ok &= (inst['job_feat'].shape[1], inst['site_feat'].shape[1], inst['edge_feat'].shape[1]) == \
                (JOB_FEATS, SITE_FEATS, EDGE_FEATS)
            # decoder with merit scores == the merit planner's own routing at this state
            mine = decode(inst, merit_scores(inst, pol.A[:, geo.t]))
            theirs = pol.route(geo)
            n_ok_route += int(np.array_equal(mine, theirs))
            n_steps += 1
            # decoder from a random heatmap: rigid at origin, one site per job, only candidate edges
            rng = np.random.default_rng(geo.t)
            r = decode(inst, scores_from_heatmap(inst, rng.random(inst['edge_index'].shape[1])))
            rigid_ok &= bool(np.all(r[inst['job_rigid']] == inst['job_origin'][inst['job_rigid']]))
            one_ok &= bool(len(r) == J and np.all((r >= 0) & (r < N)) and got[np.arange(J), r].all())
            c1, c2 = evaluate(inst, theirs), evaluate(inst, theirs)
            eval_ok &= c1 == c2 and np.isfinite(c1[0]) and c1[1] > 0
            geo.route(theirs)
        else:
            geo.route(pol.route(geo))
        pol._plan_only(geo)
        geo.step({'route': None, 'starts': pol.starts(geo), 'sites': pol.site_actions(geo)})
    check('graph: edges are exactly the feasible job-site pairs (rigid: origin; admitted; else all)', edge_ok)
    check('graph: features finite, dimensions as declared', feat_ok)
    check('decoder with merit scores == ForecastMeritPolicy.route', n_ok_route == n_steps, f'{n_ok_route}/{n_steps}')
    check('decoder: rigid jobs at origin', rigid_ok)
    check('decoder: exactly one candidate site per job', one_ok)
    check('evaluator: deterministic, finite, positive CO2', eval_ok)

    # --- label files: pack / savez / unpack round trip with ragged arrays (different windows W per epoch) ---------
    import tempfile
    from diffusion.labels import pack, unpack
    recs = [{**x, 'b1_cost': np.float64(1.5), 'epoch': np.int64(e)} for e, x in enumerate(insts)]
    with tempfile.TemporaryDirectory() as d:
        np.savez_compressed(os.path.join(d, 'x.npz'), **pack(recs))
        back = unpack(dict(np.load(os.path.join(d, 'x.npz'))))
    same = len(back) == len(recs) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) and
                                          np.asarray(a[k]).shape == np.asarray(b[k]).shape
                                          for a, b in zip(recs, back) for k in a)
    check('labels: pack/savez/unpack round trip (ragged windows)', same,
          f"W per epoch {sorted({int(x['snap_W']) for x in insts})}")

    # --- evaluator: overloading one site costs more than spreading (lateness priced) ------------------------------
    inst_last = inst
    J, N = inst_last['job_size'].shape
    pile = np.zeros(J, dtype=np.int64)
    spread = decode(inst_last, merit_scores(inst_last, np.zeros(N)))
    check('evaluator: piling every job on one site is not cheaper than an admitted routing',
          evaluate(inst_last, pile)[0] >= evaluate(inst_last, spread)[0] - 1e-9 or J < 3)

    # --- split: test episodes as geo_scaling draws them; training starts avoid them --------------------------------
    from diffusion.split import arrival_block_days, test_episodes, train_starts, utc0_of
    tests = test_episodes(geo)
    check('split: test starts = seeds 1-3 July-day draws (doy, hour)', [(e['day'], e['hour']) for e in tests] ==
          [(176, 18), (187, 1), (177, 18)], str([(e['day'], e['hour']) for e in tests]))
    keep, _ = train_starts(geo, tests)
    blocks = set().union(*[set(e['block_days']) for e in tests])
    span = geo.horizon
    clash = [s for s in keep if arrival_block_days(geo, utc0_of(geo, *s)) & blocks
             or any(utc0_of(geo, *s) < e['utc0'] + span and e['utc0'] < utc0_of(geo, *s) + span for e in tests)]
    check('split: no training start overlaps a test episode or uses its block days', not clash and len(keep) > 0,
          f'{len(keep)} starts')

    # --- training fleets: n5 + v5eu + v4us + v5za cover every region; their split uses the ABSOLUTE test instants -------
    from geo_scenarios import dcc_regions, site_configs
    from diffusion.split import make_scenario_geo, reference_tests
    regs = {c['location'].split(':')[1] for sc in ('n5', 'v5eu', 'v4us', 'v5za') for c in site_configs(sc, 2023)}
    check('scenarios: n5 + v5eu + v4us + v5za cover all imported regions', regs == set(dcc_regions(2023)),
          f'{len(regs)} regions')
    ref = reference_tests()
    geo_eu = make_scenario_geo('v5eu')
    keep_eu, _ = train_starts(geo_eu)
    clash = [s for s in keep_eu if any(utc0_of(geo_eu, *s) < e['utc0'] + span and e['utc0'] < utc0_of(geo_eu, *s) + span
                                       for e in ref)]
    check('split: v5eu (DE-LU clock) avoids the n5-clock test instants', not clash and len(keep_eu) > 0,
          f'{len(keep_eu)} starts')

    # --- top-k pruning on a mixed-capacity fleet (n20): candidates = the job's k cheapest sites by estimated kg among
    # its feasible ones; a job fitting at no candidate goes to the cheapest site where it fits -----------------------
    from diffusion.graph import marginal_co2, admitted, jobs_block, snapshot
    geo20, _ = make('n20')
    pol20 = ForecastMeritPolicy()
    random.seed(2)
    np.random.seed(2)
    geo20.reset(200, 10)
    pol20.reset(geo20)
    while not len(geo20.arrivals()):
        geo20.route(pol20.route(geo20))
        geo20.step({'route': None, 'starts': None, 'sites': None})
    kk = 3
    full, pr = build_instance(pol20, geo20), build_instance(pol20, geo20, k=kk)
    fj, fi = full['edge_index']
    pj, pi = pr['edge_index']
    kgf = pr['fallback_kg']
    ok = True
    for k in range(full['job_size'].shape[0]):
        cand = fi[fj == k]
        best = cand[np.argsort(kgf[k, cand], kind='stable')[:kk]]
        ok &= set(pi[pj == k]) == set(best)
    caps = {c['datacenter_capacity_mw'] for c in geo20.site_configs}
    check('graph: top-k pruning keeps each job\'s k cheapest feasible sites by estimated kg', ok,
          f'k={kk}, {len(pj)} / {len(fj)} edges, capacities {sorted(caps)}')
    # fallback: score only one (deliberately infeasible-looking) candidate per job; decoded sites must fit or be overflow
    zero = np.full(pr['job_size'].shape, -np.inf)
    zero[pj, pi] = 0.0
    r, nfb = decode(pr, zero, return_fallbacks=True)
    check('decoder: pruned instance decodes one site per job (fallback by kg)', len(r) == pr['job_size'].shape[0]
          and (r >= 0).all(), f'{nfb} fallbacks')

    # --- label extraction: decode(B1 shares) == B1's own routing on one epoch -------------------------------------
    if not args.fast:
        from geo_scaling import make_method
        geo2, a = make('n5')
        _, b1 = make_method('mpc_fc_step_med_nobundle', a)
        random.seed(3)
        np.random.seed(3)
        geo2.reset(*keep[len(keep) // 3])
        b1.reset(geo2)
        while not len(geo2.arrivals()):
            geo2.route(b1.route(geo2))
            geo2.step({'route': None, 'starts': None, 'sites': None})
        inst = build_instance(b1, geo2)
        b1._replan(geo2)
        route = b1.route(geo2)
        arr = geo2.arrivals()
        S = np.stack([b1.share.get(int(j), np.full(geo2.n_sites, np.nan)) for j in arr])
        has = ~np.isnan(S).any(axis=1)
        sc = np.where(has[:, None], np.nan_to_num(S), merit_scores(inst, b1.A[:, geo2.t]))
        check('labels: decode(B1 shares) reproduces B1 routing', np.array_equal(decode(inst, sc), route),
              f'{int(np.sum(decode(inst, sc) == route))}/{len(route)} jobs, joint obj recorded '
              f"{'joint_obj' in b1.stats}")
    print(f'{sum(RESULTS)}/{len(RESULTS)} checks passed')
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == '__main__':
    main()

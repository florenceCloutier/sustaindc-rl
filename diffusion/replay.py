"""Label-quality check: is B1's routing of an epoch really cheaper than merit's? Real simulator, real stage 2.

For a label episode (diffusion/labels.py: same scenario, seed and start, so the same states as the label files), B1
drives the episode as in labelling. At each requested epoch t (with arrivals) the simulator and the policy are deep-
copied and continued four ways: the epoch's arrivals routed by B1 or by merit (decode.py on the same instance), then
H steps with a fixed continuation policy, merit or B1, the same for both routings. Stage 2 is the B1 policy's own
per-site LP execution every step (the forecast-only planners' stage 2), in every branch. Random states are restored
before each branch, so the branches differ only by the epoch's routing (and its consequences).

Recorded per epoch: CO2 (kg) and late load-steps 3, 6 and 12 h after the epoch for the 4 branches; the evaluator
verdicts on the same instance (EDF, greedy stage 2, and EDF with the forecast job nodes routed by merit,
evaluator.evaluate_fc); whether B1's routing equals the label file's (determinism check).

    python -m diffusion.replay --scenario n5 --seed 1 --epochs 0 12 24 36 48 --out results_cluv/diffusion/replay/v1
"""
import argparse
import copy
import glob
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, merit_scores  # noqa: E402
from diffusion.evaluator import evaluate, evaluate_fc, forecast_jobs  # noqa: E402
from diffusion.graph import build_instance  # noqa: E402
from diffusion.labels import LABEL_METHOD, SEED_BASE, training_start, unpack  # noqa: E402

MARKS_H = (3, 6, 12)


def step_once(geo, pol, route):
    """Route this step's arrivals, run stage 2, step; returns (co2 kg, late load-steps, truncated)."""
    geo.route(route)
    pol._plan_only(geo)
    _, _, _, truncated, info = geo.step({'route': None, 'starts': pol.starts(geo), 'sites': pol.site_actions(geo)})
    co2 = sum(c['bat_CO2_footprint'] for c in info['sites']) / 1e3
    a = geo.active
    wait = a[(geo.status[a] == 1) & (geo.latest_start[a] < geo.t)]
    late = float(geo.size[wait, geo.site[wait]].sum()) if len(wait) else 0.0
    return co2, late, truncated


def continuation_route(geo, pol, cont):
    if cont == 'b1':
        if geo.t % pol.coord_every == 0:
            pol._replan(geo)
        return pol.route(geo)
    if not len(geo.arrivals()):
        return np.zeros(0, dtype=np.int64)
    inst = build_instance(pol, geo)
    return decode(inst, merit_scores(inst, pol.A[:, geo.t]))


def branch(geo, pol, route, cont, H, rng_state):
    """Deep copies of (geo, pol): route the epoch with `route`, then H - 1 steps with the continuation policy."""
    np.random.set_state(rng_state[0])
    random.setstate(rng_state[1])
    g, p = copy.deepcopy((geo, pol))
    co2, late = [], []
    c, lt, done = step_once(g, p, route)
    co2.append(c)
    late.append(lt)
    while len(co2) < H and not done:
        c, lt, done = step_once(g, p, continuation_route(g, p, cont))
        co2.append(c)
        late.append(lt)
    return np.array(co2), np.array(late)


def run(scenario, seed, epochs, H, out_dir, label_dir=None):
    from geo_scaling import make_geo, make_method
    a = argparse.Namespace(scenario=scenario, month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                           rigid_fraction=0.0, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                           seed=SEED_BASE + seed, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None,
                           workers=1, jmpc='', trace=False)
    geo = make_geo(a)
    d, h = training_start(geo, SEED_BASE + seed)
    _, pol = make_method(LABEL_METHOD, a)
    random.seed(a.seed)
    np.random.seed(a.seed)
    geo.reset(d, h)
    pol.reset(geo)
    pilot = {}
    if label_dir:
        for f in glob.glob(os.path.join(label_dir, f'{scenario}_s{seed}.npz')):
            pilot = {int(r['epoch']): r for r in unpack(dict(np.load(f)))}
    todo, rows = set(int(e) for e in epochs), []
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{scenario}_s{seed}_e{"-".join(str(e) for e in sorted(todo))}.json')
    while todo and geo.t <= max(todo):
        t = geo.t
        if t in todo and len(geo.arrivals()):
            t0 = time.time()
            inst = build_instance(pol, geo)
            inst_fc = build_instance(pol, geo, W=4 * max(MARKS_H) + 48)
            n_to = pol.stats.get('timeouts', 0)
            pol._replan(geo)
            fallback = pol.stats.get('timeouts', 0) > n_to
            b1 = pol.route(geo)
            A_now = pol.A[:, t]
            mer = decode(inst, merit_scores(inst, A_now))
            fc = forecast_jobs(copy.deepcopy(pol.future).bundles(geo, t, len(pol.edges) + 1))
            ev = {'edf': [evaluate(inst, b1)[0], evaluate(inst, mer)[0]],
                  'greedy': [evaluate(inst, b1, 'greedy')[0], evaluate(inst, mer, 'greedy')[0]],
                  'fc': [evaluate_fc(inst_fc, b1, fc, A_now)[0], evaluate_fc(inst_fc, mer, fc, A_now)[0]]}
            rng_state = (np.random.get_state(), random.getstate())
            res = {}
            for rname, route in (('b1', b1), ('merit', mer)):
                for cont in ('merit', 'b1'):
                    co2, late = branch(geo, pol, route, cont, H, rng_state)
                    marks = sorted({hh for hh in MARKS_H + (24,) if 4 * hh <= H} | {H // 4})
                    res[f'{rname}|{cont}'] = {f'{hh}h': {'co2': float(co2[:4 * hh].sum()), 'late': float(late[:4 * hh].sum()),
                                                        'steps': int(min(len(co2), 4 * hh))} for hh in marks}
            np.random.set_state(rng_state[0])
            random.setstate(rng_state[1])
            p = pilot.get(t)
            rows.append({'t': t, 'jobs': int(len(b1)), 'differ_jobs': int(np.sum(b1 != mer)), 'fallback': bool(fallback),
                         'n_forecast_jobs': int(len(fc['dur'])), 'evaluators': ev, 'replay': res,
                         'matches_label_file': None if p is None else bool(np.array_equal(p['b1_route'], b1)),
                         'b1_route': b1.tolist(),
                         'seconds': time.time() - t0})
            print(json.dumps({k: rows[-1][k] for k in ('t', 'jobs', 'differ_jobs', 'matches_label_file', 'seconds')}),
                  {k: round(v['6h']['co2'], 2) for k, v in res.items()}, flush=True)
            json.dump({"scenario": scenario, "seed": seed, "start": [int(d), int(h)], "H_steps": H,
                       'rows': rows}, open(path, 'w'), indent=1)
            todo.discard(t)
            route = b1
        else:
            if t in todo:
                todo.discard(t)                  # no arrivals at that epoch
            if geo.t % pol.coord_every == 0:
                pol._replan(geo)
            route = pol.route(geo)
        _, _, done = step_once(geo, pol, route)
        if done:
            break
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='n5')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, nargs='+', required=True)
    p.add_argument('--hours', type=int, default=max(MARKS_H))
    p.add_argument('--out', required=True)
    p.add_argument('--label_dir', default=None, help='label files of the same episodes (determinism check)')
    args = p.parse_args()
    print(run(args.scenario, args.seed, args.epochs, 4 * args.hours, args.out, args.label_dir))


if __name__ == '__main__':
    main()

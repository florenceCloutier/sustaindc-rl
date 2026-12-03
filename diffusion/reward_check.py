"""Reward check (before training CADO on a new reward): does a one-epoch reward rank routings like the real simulator?

For a label episode (same scenario, seed and start as diffusion/labels.py, so the same states as CADO's training
instances), B1 drives the episode as in labelling. At each requested epoch with arrivals, K candidate routings of the
epoch's arrivals are built on the same instance:

    b1        the label (B1's routing)
    merit     lowest marginal CO2 now (decode.py)
    router    the supervised model, deterministic decode of its heatmap (1 consistency step, as at test)
    sample_j  CADO's actions: x0 ~ Bern(p) of the same heatmap, decoded with scores x0 + 1e-3 p (cado.py), j < n_samples

and each is replayed in the real simulator (deep copies, random states restored, B1's per-site LP stage 2 every step)
for H steps under two continuation policies, the same for every candidate: merit and the router (the deployed policy;
CADO's reward should rank routings by what happens when the router keeps routing). Duplicate routings are replayed
once.

Saved per epoch: the instance (graph.py dict, short window as in the label files; and a long-window copy plus the
forecast jobs for evaluator.evaluate_fc) as npz, and a json row with the candidates' routes and replayed CO2 / late
load-steps at 3, 6 and 12 h. Rewards are scored offline from the saved files (diffusion/reward_check_report.py), so a
new reward needs no new simulation.

    python -m diffusion.reward_check --scenario n5 --seed 1 --epochs 8 20 32 \
        --model results_cluv/diffusion/models/sup_v1 --out results_cluv/diffusion/reward_check/v1
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, merit_scores, scores_from_heatmap  # noqa: E402
from diffusion.evaluator import forecast_jobs  # noqa: E402
from diffusion.fast_t2t import BernoulliDiffusion, infer  # noqa: E402
from diffusion.graph import build_instance  # noqa: E402
from diffusion.labels import LABEL_METHOD, SEED_BASE, training_start  # noqa: E402
from diffusion.model import batch_graphs  # noqa: E402
from diffusion.replay import MARKS_H, step_once  # noqa: E402

CONTS = ('merit', 'router')


class Router:
    """The supervised model as a deterministic router (as DiffusionRouterPolicy, k=None, 1 step) and as CADO's
    sampler."""

    def __init__(self, model_dir):
        from diffusion.policy import load_model
        self.model, _ = load_model(model_dir, 'cpu')
        self.diff = BernoulliDiffusion()

    def heatmap(self, inst, seed):
        g, _ = batch_graphs([inst])
        return infer(self.model, self.diff, g, 1, seed=seed).numpy()

    def route(self, inst, seed):
        return decode(inst, scores_from_heatmap(inst, self.heatmap(inst, seed)))


def cont_route(geo, pol, cont, router):
    if not len(geo.arrivals()):
        return np.zeros(0, dtype=np.int64)
    inst = build_instance(pol, geo)
    if cont == 'merit':
        return decode(inst, merit_scores(inst, pol.A[:, geo.t]))
    return router.route(inst, seed=int(geo.t))


def branch(geo, pol, route, cont, router, H, rng_state):
    np.random.set_state(rng_state[0])
    random.setstate(rng_state[1])
    g, p = copy.deepcopy((geo, pol))
    co2, late = [], []
    c, lt, done = step_once(g, p, route)
    co2.append(c)
    late.append(lt)
    while len(co2) < H and not done:
        c, lt, done = step_once(g, p, cont_route(g, p, cont, router))
        co2.append(c)
        late.append(lt)
    return np.array(co2), np.array(late)


def candidates(inst, b1, A_now, router, t, n_samples, seed):
    p = router.heatmap(inst, seed=t)
    cands = {'b1': b1, 'merit': decode(inst, merit_scores(inst, A_now)),
             'router': decode(inst, scores_from_heatmap(inst, p))}
    gen = torch.Generator().manual_seed(seed * 100003 + t)
    for j in range(n_samples):
        a = torch.bernoulli(torch.as_tensor(p), generator=gen).numpy()
        cands[f'sample_{j}'] = decode(inst, scores_from_heatmap(inst, a + 1e-3 * p))
    return cands


def run(scenario, seed, epochs, H, out_dir, model_dir, n_samples):
    from geo_scaling import make_geo, make_method
    a = argparse.Namespace(scenario=scenario, month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                           rigid_fraction=0.0, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                           seed=SEED_BASE + seed, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None,
                           workers=1, jmpc='', trace=False)
    router = Router(model_dir)
    geo = make_geo(a)
    d, h = training_start(geo, SEED_BASE + seed)
    _, pol = make_method(LABEL_METHOD, a)
    random.seed(a.seed)
    np.random.seed(a.seed)
    geo.reset(d, h)
    pol.reset(geo)
    todo, rows = set(int(e) for e in epochs), []
    os.makedirs(out_dir, exist_ok=True)
    tag = f'{scenario}_s{seed}_e{"-".join(str(e) for e in sorted(todo))}'
    path = os.path.join(out_dir, f'{tag}.json')
    marks = sorted({hh for hh in MARKS_H if 4 * hh <= H} | {H // 4})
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
            A_now = np.asarray(pol.A[:, t], float)
            fc = forecast_jobs(copy.deepcopy(pol.future).bundles(geo, t, len(pol.edges) + 1))
            cands = candidates(inst, b1, A_now, router, t, n_samples, seed)
            np.savez_compressed(os.path.join(out_dir, f'{scenario}_s{seed}_t{t}.npz'),
                                **{f'i_{k}': v for k, v in inst.items()}, **{f'f_{k}': v for k, v in inst_fc.items()},
                                **{f'fc_{k}': v for k, v in fc.items()}, A_now=A_now)
            rng_state = (np.random.get_state(), random.getstate())
            uniq, res = {}, {}
            for name, route in cands.items():
                key = route.tobytes()
                if key in uniq:                        # identical routing: same replay
                    res[name] = res[uniq[key]]
                    continue
                uniq[key] = name
                res[name] = {}
                for cont in CONTS:
                    co2, late = branch(geo, pol, route, cont, router, H, rng_state)
                    res[name][cont] = {f'{hh}h': {'co2': float(co2[:4 * hh].sum()), 'late': float(late[:4 * hh].sum()),
                                                  'steps': int(min(len(co2), 4 * hh))} for hh in marks}
            np.random.set_state(rng_state[0])
            random.setstate(rng_state[1])
            rows.append({'t': t, 'jobs': int(len(b1)), 'fallback': bool(fallback), 'late_kg': float(inst['snap_late_kg']),
                         'routes': {k: v.tolist() for k, v in cands.items()},
                         'distinct': len(uniq), 'replay': res, 'seconds': time.time() - t0})
            print(json.dumps({k: rows[-1][k] for k in ('t', 'jobs', 'distinct', 'fallback', 'seconds')}),
                  {k: round(v['router'][f'{marks[-1]}h']['co2'], 1) for k, v in res.items()}, flush=True)
            json.dump({'scenario': scenario, 'seed': seed, 'start': [int(d), int(h)], 'H_steps': H,
                       'model': model_dir, 'rows': rows}, open(path, 'w'), indent=1)
            todo.discard(t)
            route = b1
        else:
            if t in todo:
                todo.discard(t)                        # no arrivals at that epoch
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
    p.add_argument('--model', required=True, help='supervised run dir (config.json, best.pt): CADO init')
    p.add_argument('--n_samples', type=int, default=5)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    print(run(args.scenario, args.seed, args.epochs, 4 * args.hours, args.out, args.model, args.n_samples))


if __name__ == '__main__':
    main()

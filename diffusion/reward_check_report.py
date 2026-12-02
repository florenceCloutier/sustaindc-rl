"""Score one-epoch rewards against the reward-check replays (diffusion/reward_check.py), offline from the saved files.

Target per epoch and candidate: replayed CO2 + late_kg x late load-steps over h hours, under the merit or the router
continuation, or their mean. Per epoch (non-fallback, >= 3 distinct routings), over the distinct candidates:

    pair acc     share of candidate pairs the reward orders like the target (pairs with a target difference > tol)
    vs label     share of candidates whose "better than B1's routing" verdict matches the target's (CADO's label-
                 centered reward only uses this comparison's sign and size)
    spearman     rank correlation of reward and target

averaged over epochs (+- standard error). Ceiling: the merit-continuation target used as the reward for the router-
continuation target (how far the truth itself depends on what happens next); a reward cannot be expected to agree
with one continuation more than the other continuation does. Rewards: edf, greedy, fc (evaluator.py) and priced_b<beta>
(evaluate_priced).

    python -m diffusion.reward_check_report results_cluv/diffusion/reward_check/v1
"""
import argparse
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.evaluator import capacity_prices, evaluate, evaluate_fc, evaluate_priced  # noqa: E402

BETAS = (0.25, 0.5, 1.0, 2.0)


def load(root):
    eps = []
    for f in sorted(glob.glob(os.path.join(root, '*.json'))):
        z = json.load(open(f))
        for r in z['rows']:
            npz = os.path.join(root, f'{z["scenario"]}_s{z["seed"]}_t{r["t"]}.npz')
            if r['fallback'] or r['distinct'] < 3 or not os.path.exists(npz):
                continue
            eps.append({**r, 'scenario': z['scenario'], 'seed': z['seed'], 'npz': npz})
    return eps


def rewards(ep):
    z = dict(np.load(ep['npz']))
    inst = {k[2:]: v for k, v in z.items() if k.startswith('i_')}
    inst_fc = {k[2:]: v for k, v in z.items() if k.startswith('f_')}
    fc = {k[3:]: v for k, v in z.items() if k.startswith('fc_')}
    pr = capacity_prices(inst)
    out = {}
    for name, route in ep['routes'].items():
        r = np.asarray(route, dtype=np.int64)
        base = evaluate_priced(inst, r, beta=0.0, prices=pr)
        out[name] = {'edf': base[0], 'greedy': evaluate(inst, r, 'greedy')[0],
                     'fc': evaluate_fc(inst_fc, r, fc, z['A_now'])[0],
                     **{f'priced_b{b:g}': base[0] + b * base[3] for b in BETAS}}
    return out


def target(ep, name, cont, h):
    if cont == 'mean':
        return np.mean([target(ep, name, c, h) for c in ('merit', 'router')])
    x = ep['replay'][name][cont][h]
    return x['co2'] + ep['late_kg'] * x['late']


def scores(rew, tgt, names, tol):
    """pair acc, vs-label acc, spearman for one epoch (rew, tgt: dict name -> value)."""
    from scipy.stats import spearmanr
    pairs = [(a, b) for a, b in combinations(names, 2) if abs(tgt[a] - tgt[b]) > tol]
    pa = np.mean([np.sign(rew[a] - rew[b]) == np.sign(tgt[a] - tgt[b]) for a, b in pairs]) if pairs else np.nan
    others = [n for n in names if n != 'b1' and abs(tgt[n] - tgt['b1']) > tol]
    vl = np.mean([(rew[n] < rew['b1']) == (tgt[n] < tgt['b1']) for n in others]) if others else np.nan
    x, y = [rew[n] for n in names], [tgt[n] for n in names]
    sp = spearmanr(x, y).correlation if np.std(x) > 0 and np.std(y) > 0 else np.nan
    return pa, vl, sp


def fmt(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return f'{"n/a":>13}'
    return f'{np.mean(v):+.2f}+-{np.std(v) / np.sqrt(len(v)):.2f}'.rjust(13)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--hours', nargs='+', default=['3h', '6h', '12h'])
    p.add_argument('--tol', type=float, default=0.5, help='kg: target differences below this are ties (skipped)')
    args = p.parse_args()
    eps = load(args.root)
    print(f'{len(eps)} epochs, {len({(e["scenario"], e["seed"]) for e in eps})} episodes, '
          f'{np.mean([e["distinct"] for e in eps]):.1f} distinct routings per epoch, '
          f'{np.mean([e["jobs"] for e in eps]):.0f} jobs per epoch')
    R = [rewards(e) for e in eps]
    names_all = list(R[0][next(iter(R[0]))].keys())
    for h in args.hours:
        print(f'\n== {h}: pair acc | vs label | spearman   (mean +- s.e. over epochs; chance: 0.5 | 0.5 | 0)')
        for cont in ('router', 'merit', 'mean'):
            print(f'  target: {cont} continuation')
            rows = {}
            for rn in names_all + ['CEILING']:
                acc = []
                for e, rw in zip(eps, R):
                    names = list(dict.fromkeys(n for n in e['routes'] if e['replay'][n] is not None))
                    names = [n for n in names if e['routes'][n] not in [e['routes'][m] for m in names[:names.index(n)]]]
                    tgt = {n: target(e, n, cont, h) for n in names}
                    if rn == 'CEILING':
                        if cont == 'mean':
                            continue
                        other = 'merit' if cont == 'router' else 'router'
                        rew = {n: target(e, n, other, h) for n in names}
                    else:
                        rew = {n: rw[n][rn] for n in names}
                    acc.append(scores(rew, tgt, names, args.tol))
                if acc:
                    rows[rn] = np.array(acc)
            for rn, a in rows.items():
                print(f'    {rn:>14} ' + ' '.join(fmt(a[:, j]) for j in range(3)))
    # how much the candidates differ at all
    d = [np.ptp([target(e, n, 'router', '12h') for n in e['routes']]) / max(target(e, 'b1', 'router', '12h'), 1e-9)
         for e in eps]
    print(f'\nspread of the replayed 12 h cost across candidates (router cont.): median {100 * np.median(d):.2f}% of B1\'s')


if __name__ == '__main__':
    main()

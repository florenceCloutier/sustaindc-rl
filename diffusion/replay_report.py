"""Summary of the label-quality replays (diffusion/replay.py): is B1's routing of an epoch cheaper than merit's in the
real simulator, does the verdict depend on the continuation policy, and which evaluator ranks them like the replays.

    python -m diffusion.replay_report results_cluv/diffusion/replay/v1 --labels results_cluv/diffusion/labels/pilot/n5
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOURS = ('3h', '6h', '12h')
CONTS = ('merit', 'b1')


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(spearmanr(x, y).correlation)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--labels', default=None)
    p.add_argument('--late_kg', type=float, default=1000.0, help='kg per late load-step (n5: 2 x 1e3 x 0.25 x 2 MW)')
    args = p.parse_args()
    rows = []
    for f in sorted(glob.glob(os.path.join(args.root, '*.json'))):
        z = json.load(open(f))
        for r in z['rows']:
            rows.append({**r, 'seed': z['seed'], 'steps_h': z['H_steps']})
    rows = [r for r in rows if not r['fallback']]
    print(f'{len(rows)} replayed epochs (fallback epochs excluded), {len({r["seed"] for r in rows})} episodes; '
          f'jobs routed differently by B1 and merit: mean {np.mean([r["differ_jobs"] for r in rows]):.0f} of '
          f'{np.mean([r["jobs"] for r in rows]):.0f}')
    if args.labels:                                    # determinism: replayed B1 routing == label file's
        from diffusion.labels import unpack
        lab = {}
        for f in glob.glob(os.path.join(args.labels, '*.npz')):
            seed = int(os.path.basename(f).split('_s')[1].split('.')[0])
            for r in unpack(dict(np.load(f))):
                lab[(seed, int(r['epoch']))] = r['b1_route']
        m = [np.array_equal(lab[(r['seed'], r['t'])], np.array(r['b1_route'])) if 'b1_route' in r
             else bool(r.get('matches_label_file')) for r in rows if (r['seed'], r['t']) in lab]
        print(f'determinism: replayed B1 routing == label file on {sum(m)}/{len(m)} epochs')
    # replay verdicts: B1 - merit (kg CO2, and with lateness priced), per continuation and horizon
    D = {}
    print('\nreplay, B1 - merit (negative = B1 better), CO2 kg:')
    print(f'{"":>16} ' + ' '.join(f'{h:>34}' for h in HOURS))
    for c in CONTS:
        line = []
        for h in HOURS:
            co2 = np.array([r['replay'][f'b1|{c}'][h]['co2'] - r['replay'][f'merit|{c}'][h]['co2'] for r in rows])
            late = np.array([r['replay'][f'b1|{c}'][h]['late'] - r['replay'][f'merit|{c}'][h]['late'] for r in rows])
            base = np.array([r['replay'][f'merit|{c}'][h]['co2'] for r in rows])
            D[(c, h)] = co2 + args.late_kg * late
            line.append(f'mean {co2.mean():+7.2f} ({100 * np.mean(co2 / base):+.3f}%) B1 better {100 * np.mean(co2 < 0):3.0f}%')
        print(f'{"cont. " + c:>16} ' + ' '.join(f'{x:>34}' for x in line))
        lt = [np.mean([r['replay'][f'b1|{c}'][h]['late'] - r['replay'][f'merit|{c}'][h]['late'] for r in rows]) for h in HOURS]
        print(f'{"  late diff":>16} ' + ' '.join(f'{x:>34.3f}' for x in lt))
    for h in HOURS:
        a, b = np.sign(D[('merit', h)]), np.sign(D[('b1', h)])
        print(f'verdict (B1 better or not, CO2 + late) same under both continuations at {h}: {100 * np.mean(a == b):.0f}% '
              f'of epochs; Spearman between continuations {spearman(D[("merit", h)], D[("b1", h)]):+.2f}')
    # evaluators vs replay
    print('\nevaluators vs replay (B1 - merit): sign agreement / Spearman, per continuation at 6 h and 12 h')
    for name in ('edf', 'greedy', 'fc'):
        e = np.array([r['evaluators'][name][0] - r['evaluators'][name][1] for r in rows])
        cells = []
        for c in CONTS:
            for h in ('6h', '12h'):
                y = D[(c, h)]
                cells.append(f'{c}/{h}: {100 * np.mean(np.sign(e) == np.sign(y)):3.0f}% / {spearman(e, y):+.2f}')
        print(f'  {name:>6}: B1 better {100 * np.mean(e < 0):3.0f}% | ' + ' | '.join(cells))


if __name__ == '__main__':
    main()

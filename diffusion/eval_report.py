"""Phase 7 table: the diffusion router variants on the July-day episodes, next to the existing scaling runs (read
only, not rerun): CO2 vs origin per seed (origin from the scaling runs' case files: same episodes), late starts, mean
decision time per step.

    python -m diffusion.eval_report --diffusion results_cluv/geo_scaling_runs/diffusion_v1 \
        --baselines results_cluv/geo_scaling_runs/v1
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

SIZES = ('n5', 'n20', 'n50', 'n100', 'n500')


def load(root, tag=None):
    d = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(root, '**', 'case_*.json'), recursive=True):
        c = json.load(open(f))
        n = os.path.basename(f).split('case_')[1].split('_m6')[0]
        s = int(f.split('_s')[-1][:-5])
        rel = os.path.relpath(os.path.dirname(f), root).split(os.sep)[0]
        for m, v in c['methods'].items():
            name = f'{rel}/{m}' if tag is None else m
            d[(n, s)][name] = v
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--diffusion', required=True)
    p.add_argument('--baselines', required=True)
    args = p.parse_args()
    D, B = load(args.diffusion), load(args.baselines, tag='base')
    for n in SIZES:
        names = sorted({m for (nn, s), v in D.items() if nn == n for m in v} |
                       {m for (nn, s), v in B.items() if nn == n for m in v})
        if not any(nn == n for nn, _ in D):
            continue
        print(f'\n== {n}: CO2 vs origin per seed 1/2/3 (mean) | late starts | decision s/step')
        for m in names:
            rows, pct = [], []
            for s in (1, 2, 3):
                v = D.get((n, s), {}).get(m) or B.get((n, s), {}).get(m)
                o = B.get((n, s), {}).get('origin')
                rows.append(v)
                pct.append(100 * (v['co2_kg'] / o['co2_kg'] - 1) if v and o else np.nan)
            if not any(rows):
                continue
            ok = [r for r in rows if r]
            src = 'diffusion' if any(m in D.get((n, s), {}) for s in (1, 2, 3)) else 'scaling run'
            print(f"  {m:42s} {' '.join('%+6.1f' % x for x in pct)}  ({np.nanmean(pct):+6.1f}%) | late "
                  f"{[r['sla_violations'] if r else None for r in rows]} | {np.mean([r['decision_s_mean'] for r in ok]):.2f}s"
                  f"  [{src}]")


if __name__ == '__main__':
    main()

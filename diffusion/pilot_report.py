"""Summary of a label pilot (diffusion/labels.py output): solve times, label fractionality and diversity, B1 vs merit
under the evaluator, and the projected cost of a full dataset.

    python -m diffusion.pilot_report results_cluv/diffusion/labels/pilot --target n5=30000 dcc15=10000
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.labels import unpack  # noqa: E402


def load(scenario_dir):
    recs, metas = [], []
    for f in sorted(glob.glob(os.path.join(scenario_dir, '*.npz'))):
        recs += unpack(dict(np.load(f)))
        metas.append(json.load(open(f[:-4] + '.json')))
    return recs, metas


def summarize(name, recs, metas, target):
    if not recs:
        print(f'== {name}: no records yet')
        return
    J = np.array([len(r['job_job_id']) for r in recs])
    E = np.array([r['edge_index'].shape[1] for r in recs])
    rep = np.array([float(r['replan_s']) for r in recs])
    build = np.array([float(r['build_s']) for r in recs])
    ev = np.array([float(r['eval_s']) for r in recs])
    frac = np.array([int(r['frac_jobs']) for r in recs])
    smin = np.array([float(r['share_max_min']) for r in recs])
    b1, me = np.array([float(r['b1_cost']) for r in recs]), np.array([float(r['merit_cost']) for r in recs])
    b1co2, meco2 = np.array([float(r['b1_co2']) for r in recs]), np.array([float(r['merit_co2']) for r in recs])
    b1l, mel = np.array([float(r['b1_late']) for r in recs]), np.array([float(r['merit_late']) for r in recs])
    lp = np.array([float(r['lp_obj_kg']) for r in recs])
    N = int(recs[0]['n_sites'])
    routes = np.concatenate([r['b1_route'] for r in recs])
    mroutes = np.concatenate([r['merit_route'] for r in recs])
    origin = np.concatenate([r['job_origin'] for r in recs])
    diff = b1 - me
    rel = diff / me
    ep_s = np.array([m['seconds'] for m in metas])
    per_inst_h = ep_s.sum() / len(recs) / 3600
    print(f'== {name}: {len(metas)} episodes, {len(recs)} instances ({len(recs) / len(metas):.0f} per episode), '
          f'{N} sites')
    print(f'  jobs/instance mean {J.mean():.0f} median {np.median(J):.0f} max {J.max()} | edges mean {E.mean():.0f} '
          f'max {E.max()}')
    print(f'  B1 replan s: mean {rep.mean():.1f} median {np.median(rep):.1f} p90 {np.percentile(rep, 90):.1f} max '
          f'{rep.max():.1f} | build {build.mean():.3f}s, evaluate both routings {ev.mean():.3f}s')
    print(f'  fractionality: instances with any split job {100 * (frac > 0).mean():.0f}%, split jobs '
          f'{frac.sum()}/{J.sum()} ({100 * frac.sum() / J.sum():.2f}%), min largest share {smin.min():.2f}')
    share = np.bincount(routes, minlength=N) / len(routes)
    ent = -np.sum(share[share > 0] * np.log(share[share > 0])) / np.log(N)
    print(f'  diversity: B1 site shares {np.round(share, 3).tolist()} (normalized entropy {ent:.2f}); to origin '
          f'{100 * np.mean(routes == origin):.0f}%; same site as merit {100 * np.mean(routes == mroutes):.0f}%; '
          f'instances where B1 == merit on every job {100 * np.mean([np.array_equal(r["b1_route"], r["merit_route"]) for r in recs]):.0f}%')
    print(f'  evaluator: B1 cost <= merit on {100 * np.mean(diff <= 1e-9):.0f}% of instances, strictly lower '
          f'{100 * np.mean(diff < -1e-9):.0f}%, higher {100 * np.mean(diff > 1e-9):.0f}% '
          f'(B1 - merit: mean {diff.mean():+.2f} kg, median {np.median(rel) * 100:+.3f}%, p10 {np.percentile(rel, 10) * 100:+.3f}%, '
          f'p90 {np.percentile(rel, 90) * 100:+.3f}%)')
    print(f'    CO2 part B1 - merit mean {np.mean(b1co2 - meco2):+.2f} kg; late load-steps B1 {b1l.mean():.3f} vs merit '
          f'{mel.mean():.3f}; LP objective (metadata) mean {np.nanmean(lp):.0f} kg')
    if target:
        print(f'  projected: {target} instances ~ {target * per_inst_h:.0f} CPU-h ({per_inst_h * 3600:.0f} s per '
              f'instance incl. stepping), ~{int(np.ceil(target / (len(recs) / len(metas))))} episodes')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--target', nargs='*', default=[])
    args = p.parse_args()
    targets = dict(t.split('=') for t in args.target)
    for d in sorted(glob.glob(os.path.join(args.root, '*'))):
        if os.path.isdir(d):
            sc = os.path.basename(d)
            recs, metas = load(d)
            summarize(sc, recs, metas, int(targets.get(sc, 0)))


if __name__ == '__main__':
    main()

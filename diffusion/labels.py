"""Label generation: B1 forecast-only per-job (mpc_fc_step_med_nobundle, geo_mpc_forecast.ForecastMPCPolicy(per_job=
True)) drives 1-day training episodes, so the states follow the labeling policy. Training starts come from diffusion.split.train_starts (any guard-free day that
neither overlaps a July-day test episode nor uses one of their 49-day job-block days). At every epoch with arrivals it
records:

    the instance (graph.py, built before routing), B1's routing for each arriving job (its route(): largest planned
    share among admitted sites; reproduced by decode.decode with B1's shares as scores), its joint LP objective
    (metadata, kg incl. the LP's lateness / overflow penalties and the 24 h fluid plan), b1_fallback (True when the
    joint LP hit its time limit or failed: B1's route() then falls back to merit; such epochs are excluded from
    training), how fractional its shares
    were, the merit routing at the same state, and both routings' evaluator costs (evaluator.py): the label cost for
    CADO's Label-Centered Reward is the evaluator cost of B1's routing.

One output file per episode: <out_dir>/<scenario>_s<seed>.npz with the
epoch records packed (ragged arrays concatenated + offsets, see pack / unpack) and <...>.json with the episode's
metadata (start, git commit, timings).

    python -m diffusion.labels --scenario n5 --seeds 1 2 --out_dir results_cluv/diffusion/labels/pilot
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.decode import decode, merit_scores  # noqa: E402
from diffusion.evaluator import evaluate  # noqa: E402
from diffusion.graph import build_instance  # noqa: E402

LABEL_METHOD = 'mpc_fc_step_med_nobundle'
SAVE_EVERY = 10                   # checkpoint the episode's records every this many epochs
SEED_BASE = 700000                  # label episode seeds: SEED_BASE + seed (far from test seeds 90000 + k)


_STARTS = {}


def training_start(geo, seed):
    """A usable training start (day, hour) for this label seed: uniform over diffusion.split.train_starts (guard-free,
    no overlap with the July-day test episodes, none of their 49-day block days)."""
    from diffusion.split import train_starts
    key = (geo.n_sites, geo.site_configs[0]['location'], geo.horizon)
    if key not in _STARTS:
        _STARTS[key] = train_starts(geo)[0]
    keep = _STARTS[key]
    rng = np.random.default_rng([seed, 4241])
    return keep[int(rng.integers(len(keep)))]


def pack(records):
    """List of dicts of arrays (same keys) -> flat dict for np.savez: per key, every record's array raveled and
    concatenated (key), the offsets into it (key__off) and each record's shape (key__shape, padded with -1). Arrays
    may differ in every dimension between records (e.g. the snapshot window W)."""
    out = {}
    for key in records[0]:
        arrs = [np.asarray(r[key]) for r in records]
        nd = max(a.ndim for a in arrs)
        out[key] = np.concatenate([a.ravel() for a in arrs]) if arrs else np.zeros(0)
        out[key + '__off'] = np.r_[0, np.cumsum([a.size for a in arrs])].astype(np.int64)
        out[key + '__shape'] = np.array([list(a.shape) + [-1] * (nd - a.ndim) for a in arrs], dtype=np.int64
                                        ).reshape(len(arrs), nd)
    return out


def unpack(z):
    """Inverse of pack: list of dicts of arrays (0-d arrays for scalars)."""
    keys = [k for k in z.keys() if not (k.endswith('__off') or k.endswith('__shape'))]
    n = len(z[keys[0] + '__off']) - 1
    recs = []
    for e in range(n):
        r = {}
        for k in keys:
            o, shp = z[k + '__off'], z[k + '__shape'][e]
            r[k] = z[k][o[e]:o[e + 1]].reshape(tuple(int(d) for d in shp if d >= 0))
        recs.append(r)
    return recs


def run_episode(scenario, seed, out_dir, max_epochs=None, k=None, year=2023):
    from geo_scaling import make_geo, make_method
    a = argparse.Namespace(scenario=scenario, month=6, util=0.5, days=1, year=year, sla_multiplier=1.5,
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
    recs, t_start = [], time.time()
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'{scenario}_s{seed}')

    def save(rs):          # atomic: a partial file never replaces a good one
        if rs:
            np.savez_compressed(base + '.tmp.npz', **pack(rs))
            os.replace(base + '.tmp.npz', base + '.npz')

    n_mismatch = 0
    while True:
        arr = geo.arrivals()
        rec = None
        if len(arr):
            t0 = time.time()
            inst = build_instance(pol, geo, k=k)
            build_s = time.time() - t0
            t0 = time.time()
            n_obj = len(pol.stats.get('joint_obj', []))
            n_to = pol.stats.get('timeouts', 0)
            pol._replan(geo)
            replan_s = time.time() - t0
            solved = len(pol.stats.get('joint_obj', [])) > n_obj
            lp_obj = pol.stats['joint_obj'][-1] / 1e3 if solved else np.nan
            # B1 hit its solve limit (or failed): its route() silently falls back to merit -> flag, exclude from training
            fallback = (not solved) or pol.stats.get('timeouts', 0) > n_to
            route = pol.route(geo)
            share = getattr(pol, 'share', {})
            S = np.stack([share[int(j)] if int(j) in share else np.full(geo.n_sites, np.nan) for j in arr])
            has = ~np.isnan(S).any(axis=1)
            A_now = pol.A[:, geo.t]
            b1_scores = np.where(has[:, None], np.nan_to_num(S), merit_scores(inst, A_now))
            dec, fb = decode(inst, b1_scores, return_fallbacks=True)
            n_mismatch += int(np.sum(dec != route))
            mer = decode(inst, merit_scores(inst, A_now))
            t0 = time.time()
            b1c = evaluate(inst, route)
            mc = evaluate(inst, mer)
            eval_s = time.time() - t0
            mx = np.nanmax(np.where(has[:, None], S, np.nan), axis=1) if has.any() else np.zeros(0)
            mx = mx[has] if has.any() else mx
            rec = {**inst, 'b1_route': route.astype(np.int64), 'b1_share': np.nan_to_num(S).astype(np.float32),
                   'merit_route': mer.astype(np.int64), 'lp_obj_kg': np.float64(lp_obj),
                   'b1_fallback': np.bool_(fallback), 'replan_s': replan_s,
                   'b1_cost': b1c[0], 'b1_co2': b1c[1], 'b1_late': b1c[2], 'merit_cost': mc[0], 'merit_co2': mc[1],
                   'merit_late': mc[2], 'frac_jobs': np.int64((mx < 0.99).sum()),
                   'share_max_min': np.float64(mx.min()) if len(mx) else np.float64(1.0),
                   'epoch': np.int64(geo.t), 'b1_fallbacks': np.int64(fb), 'build_s': build_s, 'eval_s': eval_s}
            recs.append(rec)
            if len(recs) % SAVE_EVERY == 0:
                save(recs)
            geo.route(route)
            if max_epochs is not None and len(recs) >= max_epochs:      # smoke runs: stop once enough epochs
                break
            print(f"[{scenario} s{seed}] t {geo.t:3d} jobs {len(arr):4d} edges {inst['edge_index'].shape[1]:5d} "
                  f"replan {replan_s:6.1f}s build {build_s:5.2f}s eval {eval_s:5.2f}s | B1 {b1c[0]:9.2f} merit "
                  f"{mc[0]:9.2f} kg | frac {rec['frac_jobs']} | decode==B1 {int(np.sum(dec == route))}/{len(arr)}",
                  flush=True)
        else:
            if geo.t % pol.coord_every == 0:
                pol._replan(geo)
            geo.route(pol.route(geo))
        if geo.t % pol.plan_every == 0:
            pol._plan_only(geo)
        _, _, _, truncated, _ = geo.step({'route': None, 'starts': pol.starts(geo), 'sites': pol.site_actions(geo)})
        if truncated:
            break
    save(recs)
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    meta = {'scenario': scenario, 'seed': seed, 'episode_seed': a.seed, 'start': {'day': int(d), 'hour': int(h)}, 'label_method': LABEL_METHOD, 'k': k, 'epochs': len(recs), 'commit': commit,
            'seconds': time.time() - t_start, 'decode_mismatch_jobs': n_mismatch,
            'fallback_epochs': int(sum(bool(r['b1_fallback']) for r in recs)),
            'episode_metrics': {kk: float(v) for kk, v in geo.episode_metrics().items()
                                if isinstance(v, (int, float, np.floating, np.integer))}}
    json.dump(meta, open(base + '.json', 'w'), indent=1)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', default='n5')
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--max_epochs', type=int, default=None)
    p.add_argument('--k', type=int, default=None, help='top-k edge pruning (default none)')
    args = p.parse_args()
    for s in args.seeds:
        print(json.dumps(run_episode(args.scenario, s, args.out_dir, args.max_epochs, args.k)), flush=True)


if __name__ == '__main__':
    main()

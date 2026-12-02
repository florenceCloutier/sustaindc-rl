"""Diagnostic (not a reported method): why the router degrades on large fleets. On the first test steps of a July-day
episode, compares the router's decoded routing with simple rules decoded by the same admission test, all scored by
the offline EDF evaluator (evaluator.py), and inference on the whole graph vs on chunks of `chunk` jobs (a graph
with training-like node degrees). Stops after `n_steps` routing steps.

    python -m diffusion.diag_scale --scenario n500 --seed 1 --model <run dir> --k 8 --n_steps 6
"""
import argparse
import time

import numpy as np
import torch

from diffusion.decode import decode, merit_scores, scores_from_heatmap
from diffusion.evaluator import evaluate
from diffusion.fast_t2t import infer
from diffusion.model import batch_graphs
from diffusion.graph import build_instance


class Stop(Exception):
    pass


def sub_instance(inst, rows):
    """The instance restricted to jobs `rows` (site features unchanged)."""
    J = inst['job_size'].shape[0]
    out = {k: (v[rows] if k.startswith('job_') and hasattr(v, 'shape') and v.shape[:1] == (J,) else v)
           for k, v in inst.items()}
    jj, ii = inst['edge_index']
    m = np.isin(jj, rows)
    remap = np.full(J, -1)
    remap[rows] = np.arange(len(rows))
    out['edge_index'] = np.stack([remap[jj[m]], ii[m]])
    out['edge_feat'] = inst['edge_feat'][m]
    return out, m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenario', default='n500')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--model', required=True)
    p.add_argument('--k', type=int, default=0)
    p.add_argument('--n_steps', type=int, default=6)
    p.add_argument('--chunk', type=int, default=100)
    p.add_argument('--workers', type=int, default=4)
    a0 = p.parse_args()
    import geo_scaling
    from diffusion.policy import DiffusionRouterPolicy
    args = argparse.Namespace(scenario=a0.scenario, month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                              rigid_fraction=0.0, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                              seed=a0.seed, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None,
                              workers=a0.workers, jmpc='', trace=False, trace_dir=None, diffusion_model=a0.model,
                              diffusion_model_cado='', protocol='random', week=-1, bound=False, bounds='')
    k = a0.k or None
    done = [0]
    orig_route = DiffusionRouterPolicy.route

    def route(self, geo):
        arr = geo.arrivals()
        if not len(arr):
            return orig_route(self, geo)
        inst = build_instance(self, geo, k=k)
        J, N = inst['job_size'].shape
        jj, ii = inst['edge_index']
        g, _ = batch_graphs([inst], self.device)
        t0 = time.time()
        pw = infer(self.model, self.diff, g, 1, seed=self.seed + geo.t).cpu().numpy()
        t_model = time.time() - t0
        pc = np.zeros_like(pw)                                     # chunked inference
        for c in range(0, J, a0.chunk):
            rows = np.arange(c, min(c + a0.chunk, J))
            si, m = sub_instance(inst, rows)
            gs, _ = batch_graphs([si], self.device)
            pc[m] = infer(self.model, self.diff, gs, 1, seed=self.seed + geo.t).cpu().numpy()
        mco2 = np.full((J, N), -np.inf)
        mco2[jj, ii] = -inst['edge_feat'][:, 4]
        routes = {'diffusion': decode(inst, scores_from_heatmap(inst, pw)),
                  'diffusion_chunked': decode(inst, scores_from_heatmap(inst, pc)),
                  'mco2_best': decode(inst, mco2),
                  'merit_now': decode(inst, merit_scores(inst, self.A[:, geo.t])),
                  'origin': inst['job_origin'].astype(np.int64)}
        cost = {n: evaluate(inst, r)[0] for n, r in routes.items()}
        deg = np.bincount(ii, minlength=N)
        # heatmap sharpness: per job, top edge prob and normalized share of the top edge
        S = scores_from_heatmap(inst, pw)
        Sm = np.where(np.isfinite(S), S, 0)
        top = Sm.max(1)
        share = top / np.maximum(Sm.sum(1), 1e-12)
        ne = np.isfinite(S).sum(1)
        print(f'[t={geo.t}] J={J} N={N} E={len(jj)} edges/job {ne.mean():.1f} site degree mean {deg.mean():.0f} '
              f'max {deg.max()} | p top mean {top.mean():.3f}, top share {share.mean():.3f} (uniform '
              f'{(1 / ne).mean():.3f}) | model {t_model:.2f}s', flush=True)
        base = cost['origin']
        print('   cost vs origin (kg): ' + ', '.join(f'{n} {c - base:+.1f}' for n, c in cost.items()) +
              f' | origin {base:.1f}', flush=True)
        print('   agreement with mco2_best: ' + ', '.join(
            f'{n} {np.mean(r == routes["mco2_best"]):.2f}' for n, r in routes.items()), flush=True)
        done[0] += 1
        if done[0] >= a0.n_steps:
            raise Stop
        return routes['diffusion']

    DiffusionRouterPolicy.route = route
    geo = geo_scaling.make_geo(args)
    name = 'diffusion_s1' + (f'_k{k}' if k else '')
    try:
        geo_scaling.run_method(geo, name, args)
    except Stop:
        pass


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()

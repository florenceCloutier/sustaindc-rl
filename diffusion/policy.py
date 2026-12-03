"""DiffusionRouterPolicy: the trained Fast T2T model as the stage-1 router of the forecast-only planners' loop.

Same information, admission and execution as merit_fc / ppo_fc / the forecast-only planners (geo_ppo_planner.
_ForecastLoop): each 15-min step, the arriving jobs' instance (diffusion/graph.py) -> heatmap (1 or 2 consistency
steps, optional guided rewrites) -> decode.py (the planners' admission test, deterministic) -> route. Starts,
battery and cooling are left to the per-site LP stage, unchanged. Opt-in: method names in geo_scaling.py

    diffusion[_s<steps>][_gs<rewrites>][_k<top-k>]      with --diffusion_model <run dir> (config.json, best.pt)
    diffusion_cado[...]                                  with --diffusion_model_cado <run dir>
    ..._h<pct>                                           admission headroom (decode.py), e.g. _h95

Rewrites (Fast T2T's gradient search) are accepted only when the evaluator (edf, offline from the instance) says the
decoded routing got cheaper, as Fast T2T keeps the best solution. stats['stage1_s'] = model + decoding time per step;
stats['model_s'] / ['decode_s'] split it.
"""
import json
import os
import time

import numpy as np
import torch

from diffusion.decode import decode, scores_from_heatmap
from diffusion.evaluator import evaluate
from diffusion.fast_t2t import BernoulliDiffusion, guided_rewrite, infer
from diffusion.graph import EDGE_FEATS, JOB_FEATS, SITE_FEATS, build_instance
from diffusion.model import EdgeDiffusionGNN, batch_graphs, edge_labels
from geo_ppo_planner import _ForecastLoop


def load_model(run_dir, device='cpu', name='best.pt'):
    cfg = json.load(open(os.path.join(run_dir, 'config.json')))
    a = cfg['args']
    model = EdgeDiffusionGNN(JOB_FEATS, SITE_FEATS, EDGE_FEATS, a['hidden'], a['layers'], agg=a.get('agg', 'sum'),
                             edge_kg=a.get('edge_kg', False))
    state = torch.load(os.path.join(run_dir, name), map_location=device)
    model.load_state_dict(state.get('model', state) if isinstance(state, dict) and 'model' in state else state)
    return model.to(device).eval(), cfg


class DiffusionRouterPolicy(_ForecastLoop):
    def __init__(self, model_dir, steps=1, rewrites=0, k=None, device=None, seed=0, headroom=1.0, **kw):
        super().__init__(**kw)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.cfg = load_model(model_dir, self.device)
        self.diff = BernoulliDiffusion()
        self.steps, self.rewrites, self.k, self.seed = int(steps), int(rewrites), k, int(seed)
        self.headroom = float(headroom)

    def reset(self, geo):
        super().reset(geo)
        self.stats.update({'model_s': [], 'decode_s': [], 'rewrites_accepted': 0, 'decode_flags': []})
        self.job_flags = {}             # job id -> decoder flag (decode.py return_flags) of its routing

    def route(self, geo):
        t0 = time.time()
        arr = geo.arrivals()
        if not len(arr):
            self.stats['stage1_s'].append(time.time() - t0)
            return np.zeros(0, dtype=np.int64)
        inst = build_instance(self, geo, k=self.k)
        tm = time.time()
        g, _ = batch_graphs([inst], self.device)
        p = infer(self.model, self.diff, g, self.steps, seed=self.seed + geo.t).cpu().numpy()
        self.stats['model_s'].append(time.time() - tm)
        td = time.time()
        route, flags = decode(inst, scores_from_heatmap(inst, p), headroom=self.headroom, return_flags=True)
        if self.rewrites:
            best = evaluate(inst, route)[0]
            for r in range(self.rewrites):
                x0 = edge_labels(inst, route).to(self.device)
                p2 = guided_rewrite(self.model, self.diff, g, x0, seed=self.seed + 1000 * (r + 1) + geo.t).cpu().numpy()
                cand, cflags = decode(inst, scores_from_heatmap(inst, p2), headroom=self.headroom, return_flags=True)
                c = evaluate(inst, cand)[0]
                if c < best - 1e-9:
                    best, route, flags = c, cand, cflags
                    self.stats['rewrites_accepted'] += 1
        self.stats['decode_flags'].append(np.bincount(flags, minlength=4).tolist())
        self.job_flags.update(zip(np.asarray(arr).tolist(), flags.tolist()))
        self.stats['decode_s'].append(time.time() - td)
        self.stats['stage1_s'].append(time.time() - t0)
        return route

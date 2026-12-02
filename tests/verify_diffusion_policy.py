"""Integration checks for the diffusion router policy (diffusion/policy.py) inside the forecast-only loop.

Uses an untrained tiny model saved to a temporary run directory (plumbing only, not quality).
    python tests/verify_diffusion_policy.py          # a few minutes on a compute node
"""
import argparse
import json
import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from diffusion.graph import EDGE_FEATS, JOB_FEATS, SITE_FEATS  # noqa: E402
from diffusion.model import EdgeDiffusionGNN  # noqa: E402

RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f': {detail}' if detail else ''), flush=True)


def main():
    from geo_scaling import make_geo, make_method
    with tempfile.TemporaryDirectory() as d:
        torch.manual_seed(0)
        m = EdgeDiffusionGNN(JOB_FEATS, SITE_FEATS, EDGE_FEATS, hidden=32, layers=2)
        torch.save(m.state_dict(), os.path.join(d, 'best.pt'))
        json.dump({'args': {'hidden': 32, 'layers': 2}}, open(os.path.join(d, 'config.json'), 'w'))
        a = argparse.Namespace(scenario='n5', month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                               rigid_fraction=0.2, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                               seed=1, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None, workers=1,
                               jmpc='', trace=False, diffusion_model=d, diffusion_model_cado='')
        geo = make_geo(a)
        kinds = {n: make_method(n, a)[0] for n in ('diffusion', 'diffusion_s2', 'diffusion_s1_gs1', 'diffusion_s2_k3')}
        check('geo_scaling: diffusion method names parse to policies', set(kinds.values()) == {'policy'}, str(kinds))
        _, pol = make_method('diffusion_s2_gs1_k3', a)
        random.seed(1)
        np.random.seed(1)
        geo.reset(200, 10)
        pol.reset(geo)
        ok_route = ok_rigid = True
        for _ in range(3):
            arr = geo.arrivals()
            r = pol.route(geo)
            ok_route &= len(r) == len(arr) and bool(np.all((r >= 0) & (r < geo.n_sites)))
            ok_rigid &= bool(np.all(r[geo.rigid[arr]] == geo.origin[arr][geo.rigid[arr]]))
            geo.route(r)
            pol._plan_only(geo)
            geo.step({'route': None, 'starts': pol.starts(geo), 'sites': pol.site_actions(geo)})
        check('policy: one valid site per arriving job', ok_route)
        check('policy: rigid jobs at their origin', ok_rigid)
        check('policy: stage-1 timing recorded (model + decode)', len(pol.stats['stage1_s']) == 3 and
              len(pol.stats['model_s']) >= 1, f"stage1 {np.round(pol.stats['stage1_s'], 3).tolist()}")
    print(f'{sum(RESULTS)}/{len(RESULTS)} checks passed')
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == '__main__':
    main()

"""Time ONE decision of the diffusion router (as scripts/one_step_timing.py does for the LP planners).

The July-day episode (geo_scaling.py settings: --year 2023 --month 6 --days 1 --util 0.5, the given seed) is warmed up
for `--warmup` steps with the fast `merit` router and the simulator's default execution, so the sites have running
jobs and arrivals have built up; then the diffusion policy is reset on that state and one decision (act: routing +
the per-site LPs) is timed, then a second one after one more step. Before the timed decision, one untimed routing
call warms up the device (CUDA initialization, kernel selection), so the timing is that of a running controller.

Recorded: decision_s (whole act), stage1_s (routing: instance + model + decoding; diffusion/policy.py), model_s,
stage2_s (the per-site LPs, `--workers` processes), arrivals, edges, device. Appends one JSON line to --out.

    python -m diffusion.one_step_timing --scenario n500 --method diffusion_cado_s1_k8 \
        --diffusion_model_cado results_cluv/diffusion/models/cado_priced --workers 16 --out <jsonl>
"""
import argparse
import json
import os
import random
import resource
import sys
import time
import warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def last(st, k):
    v = st.get(k)
    return float(v[-1]) if v else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenario', required=True)
    p.add_argument('--method', required=True, help='diffusion method name as in geo_scaling.py')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--warmup', type=int, default=8)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--diffusion_model', default='results_cluv/diffusion/models/sup_v1')
    p.add_argument('--diffusion_model_cado', default='')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    from geo_job_baselines import JobRouter
    from geo_scaling import make_geo, make_method
    a = argparse.Namespace(scenario=args.scenario, year=2023, month=6, days=1, util=0.5, sla_multiplier=1.5,
                           rigid_fraction=0.0, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                           seed=args.seed, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None,
                           workers=args.workers, jmpc='', trace=False, diffusion_model=args.diffusion_model,
                           diffusion_model_cado=args.diffusion_model_cado)
    rec = {'scenario': args.scenario, 'method': args.method, 'seed': args.seed, 'workers': args.workers,
           'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}
    t0 = time.time()
    geo = make_geo(a)
    random.seed(args.seed)
    np.random.seed(args.seed)
    geo.reset()
    rec['n_sites'] = geo.n_sites
    warm = JobRouter('merit')
    warm.reset(geo)
    for _ in range(args.warmup):
        geo.step({'route': warm.route(geo), 'starts': None, 'sites': None})
    rec['build_and_warmup_s'] = time.time() - t0
    _, pol = make_method(args.method, a)
    t0 = time.time()
    pol.reset(geo)
    rec['policy_reset_s'] = time.time() - t0
    pol.route(geo)                                   # untimed: device warm-up on this very instance
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    for tag in ('first', 'second'):
        rec[f'{tag}_arrivals'] = int(len(geo.arrivals()))
        t0 = time.time()
        act = pol.act(geo)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        st = pol.stats
        rec[f'{tag}_decision_s'] = time.time() - t0
        rec[f'{tag}_stage1_s'] = last(st, 'stage1_s')
        rec[f'{tag}_model_s'] = last(st, 'model_s')
        rec[f'{tag}_stage2_s'] = last(st, 'stage2_s')
        if tag == 'first':
            geo.step(act)
    rec['peak_rss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()

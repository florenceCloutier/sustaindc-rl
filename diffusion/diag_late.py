"""Diagnostic (not a reported method): where a diffusion-router episode's late starts come from. Runs one July-day
episode exactly as geo_scaling.py does (same args), then saves every job's arrival, deadline, start, end, site,
origin and the decoder outcome of its routing (decode.py flags: 0 best candidate within the admission limit,
1 best candidate only within full capacity (headroom), 2 cheapest fitting non-candidate, 3 no site fits) to
<out>/late_<scenario>_s<seed>_<method>.npz, and prints late starts broken down by decoder outcome, arrival hour,
destination region, site capacity and site utilization at arrival.

    python -m diffusion.diag_late --scenario n500 --seed 1 --method diffusion_s1_k8 --model <run dir> --out <dir>
"""
import argparse
import os

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenario', default='n500')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--method', default='diffusion_s1_k8')
    p.add_argument('--model', required=True)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--out', required=True)
    a0 = p.parse_args()
    import geo_scaling
    from diffusion.policy import DiffusionRouterPolicy
    args = argparse.Namespace(scenario=a0.scenario, month=6, util=0.5, days=1, year=2023, sla_multiplier=1.5,
                              rigid_fraction=0.0, window_h=24, levels=4, admission='latest', sigma24=0.0, rho=0.3,
                              seed=a0.seed, levels_fine=8, n_samples=0, time_limit=900, arrival_model=None,
                              workers=a0.workers, jmpc='', trace=True, trace_dir=os.path.join(a0.out, 'traces'),
                              diffusion_model=a0.model, diffusion_model_cado='', protocol='random', week=-1,
                              bound=False, bounds='')
    pols = []
    orig_reset = DiffusionRouterPolicy.reset

    def reset(self, geo):
        pols.append(self)
        return orig_reset(self, geo)

    DiffusionRouterPolicy.reset = reset
    geo = geo_scaling.make_geo(args)
    m = geo_scaling.run_method(geo, a0.method, args)
    pol = pols[-1]
    n = geo.n_jobs
    started = geo.status[:n] >= 2
    late = started & (geo.end_step[:n] > geo.deadline[:n] + 1e-9)
    flag = np.full(n, -1, dtype=np.int8)
    for j, f in pol.job_flags.items():
        if j < n:
            flag[j] = f
    site = np.asarray(geo.site[:n])
    reg = np.asarray(geo.site_region)
    cap = np.asarray(geo.capacity_mw, dtype=float)
    os.makedirs(a0.out, exist_ok=True)
    path = os.path.join(a0.out, f'late_{a0.scenario}_s{a0.seed}_{a0.method}.npz')
    np.savez_compressed(path, arrival=geo.arrival[:n], deadline=geo.deadline[:n], start=geo.start_step[:n],
                        end=geo.end_step[:n], site=site, origin=geo.origin[:n], status=geo.status[:n],
                        dur=geo.dur[:n], power_w=geo.power_w[:n], flag=flag, late=late, site_region=reg,
                        capacity_mw=cap, regions=np.array(geo.log_regions), util=np.array(geo.util_history))
    print(f"\n{a0.method}: CO2 {m['co2_kg']:.0f} kg, late {m['sla_violations']} ({late.sum()} recounted) of "
          f"{started.sum()} started, decoder flags {m.get('decode_flags')}  -> {path}")
    names = {-1: 'not routed by the policy', 0: 'best candidate', 1: 'candidate over headroom',
             2: 'cheapest fitting non-candidate', 3: 'no site fits (overflow)'}
    print('late by decoder outcome:')
    for f in range(-1, 4):
        sel = flag == f
        if sel.any():
            print(f'  {names[f]:32s} jobs {sel.sum():8d}  late {late[sel].sum():7d} ({late[sel].mean():.2%})')
    hr = (geo.arrival[:n] // 4).astype(int)
    print('late by arrival hour (episode hours): ' + ' '.join(f'{h}:{late[hr == h].sum()}' for h in range(24)
                                                              if late[hr == h].any()))
    print('late by destination region:')
    for r, name in enumerate(geo.log_regions):
        sel = started & (reg[site] == r)
        if sel.any():
            print(f'  {name:12s} jobs {sel.sum():8d}  late {late[sel].sum():7d} ({late[sel].mean():.2%})')
    print('late by site capacity: ' + ', '.join(f'{c} MW {late[cap[site] == c].sum()} ({late[started & (cap[site] == c)].mean():.2%})'
                                                for c in np.unique(cap)))
    U = np.array(geo.util_history)
    if len(U):
        st = np.clip(geo.arrival[:n].astype(int), 0, len(U) - 1)
        ua = U[st, site]
        edges = [0, 0.8, 0.9, 0.95, 0.98, 1.01]
        print('late by destination utilization at arrival step: ' + ', '.join(
            f'[{lo:.2f},{hi:.2f}) {late[started & (ua >= lo) & (ua < hi)].sum()}' for lo, hi in zip(edges, edges[1:])))
    wait = (geo.start_step[:n] - geo.arrival[:n])[late]
    slack = (geo.deadline[:n] - geo.arrival[:n] - geo.dur[:n])[late]
    if late.any():
        print(f'late jobs: wait steps median {np.median(wait):.1f} (p90 {np.percentile(wait, 90):.1f}); slack steps '
              f'median {np.median(slack):.1f}; overshoot steps median '
              f'{np.median((geo.end_step[:n] - geo.deadline[:n])[late]):.1f}')


if __name__ == '__main__':
    main()

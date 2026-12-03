"""Collect the geo scaling test episodes (geo_scaling.py case JSONs) into one CSV, one row per method, size and seed.

    python scripts/collect_geo_scaling.py $SCRATCH/sustaindc-rl_results/geo_scaling_runs/v1 experiments/geo_scaling_v1/runs.csv

Reads <root>/<run dir>/case_n*_m*_s*.json. A method that appears in several run dirs (the origin baseline is rerun
next to every method) is kept once per (size, seed): the episodes are identical. ppo_fc:<run dir> is written as ppo_fc.
Standard library only, so it runs on a login node.
"""
import csv
import glob
import json
import os
import sys

FIELDS = ['method', 'n_sites', 'seed', 'month', 'co2_kg', 'energy_mwh', 'it_mwh', 'hvac_mwh', 'jobs',
          'sla_violations', 'sla_violation_rate', 'late_job_hours', 'jobs_unstarted', 'mean_wait_h',
          'decision_s_mean', 'decision_s_max', 'dw_parallel_s_mean', 'workers', 'run_dir']


def main(root, out):
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, '*', 'case_n*_m*_s*.json'))):
        d = json.load(open(f))
        a = d['args']
        for m, v in d['methods'].items():
            if not isinstance(v, dict) or 'co2_kg' not in v:
                continue
            name = 'ppo_fc' if m.startswith('ppo_fc') else m
            key = (name, int(a['scenario'][1:]), int(a['seed']))
            rows.setdefault(key, {**{k: v.get(k, '') for k in FIELDS}, 'method': name, 'n_sites': key[1],
                                  'seed': key[2], 'month': a['month'], 'run_dir': os.path.basename(os.path.dirname(f))})
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for k in sorted(rows):
            w.writerow(rows[k])
    print(f'{len(rows)} rows -> {out}')


if __name__ == '__main__':
    main(*sys.argv[1:3])

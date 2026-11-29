"""Single-DC MPCPolicy regression: eval_compare.py with the default `mpc` spec must give the same per-step actions and
metrics as the reference recorded before job-level MPC (jmpc, geo_jmpc.py) was added (commit ae84f8b):

    python eval_compare.py --policy noop --policy mpc --n_episodes 1 --seed 1000 --location az --days_per_episode 2

Reference: tests/golden/mpc_single_dc_az_2d_s1000/{decisions.csv.gz,episodes.csv}.
Run from the repo root: python tests/verify_mpc_single_dc_regression.py  (~1 min)
"""
import os
import subprocess
import sys
import tempfile

import pandas as pd

GOLD = os.path.join('tests', 'golden', 'mpc_single_dc_az_2d_s1000')
results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))


with tempfile.TemporaryDirectory() as out:
    cmd = [sys.executable, 'eval_compare.py', '--policy', 'noop', '--policy', 'mpc', '--n_episodes', '1', '--seed',
           '1000', '--location', 'az', '--days_per_episode', '2', '--out_dir', out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    new_d = pd.read_csv(os.path.join(out, 'decisions.csv.gz'))
    new_e = pd.read_csv(os.path.join(out, 'episodes.csv'))
ref_d = pd.read_csv(os.path.join(GOLD, 'decisions.csv.gz'))
ref_e = pd.read_csv(os.path.join(GOLD, 'episodes.csv'))

print('Single-DC MPCPolicy regression (az, 2 days, seed 1000)')
for pol in ('noop', 'mpc'):
    a, b = ref_d[ref_d.policy == pol], new_d[new_d.policy == pol]
    same_len = len(a) == len(b)
    check(f'{pol}: same number of steps', same_len, f'{len(a)} vs {len(b)}')
    if same_len:
        acts = ['act_ls', 'act_dc', 'act_bat']
        diff = (a[acts].values != b[acts].values).any(axis=1).sum()
        check(f'{pol}: identical actions at every step', diff == 0, f'{diff} steps differ')
        co2 = (a['co2_g'].values - b['co2_g'].values)
        check(f'{pol}: identical per-step CO2', abs(co2).max() == 0, f'max diff {abs(co2).max():.3g} g')
    ea, eb = ref_e[ref_e.policy == pol].iloc[0], new_e[new_e.policy == pol].iloc[0]
    check(f'{pol}: identical episode CO2', ea['co2'] == eb['co2'], f"{ea['co2']} vs {eb['co2']}")
print(f'{sum(results)}/{len(results)} checks passed')
sys.exit(0 if all(results) else 1)

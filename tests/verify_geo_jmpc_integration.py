"""End-to-end check of router+jmpc and the matching bound through geo_scaling.py (2-day episode, 3 sites, the first
days of the January test week). Run from the repo root: python tests/verify_geo_jmpc_integration.py  (~10 min)"""
import glob
import json
import os
import subprocess
import sys
import tempfile

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))


with tempfile.TemporaryDirectory() as out:
    cmd = [sys.executable, 'geo_scaling.py', '--scenario', 'n3', '--days', '2', '--protocol', 'test_weeks', '--week',
           '0', '--methods', 'origin,greedy_ci+jmpc,merit+jmpc', '--bounds', 'battery@15', '--jmpc', 'samples=32,iters=2',
           '--out_dir', out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print('\n'.join(l for l in r.stdout.splitlines() if 'Warn' not in l))
    check('geo_scaling.py --protocol test_weeks runs', r.returncode == 0, r.stderr[-500:] if r.returncode else '')
    files = glob.glob(os.path.join(out, 'case_*.json'))
    check('one case file for the week', len(files) == 1, str([os.path.basename(f) for f in files]))
    if files:
        c = json.load(open(files[0]))
        check('week pinned to 2023-01-25 with seed 90000', c['week']['date'] == '2023-01-25' and c['args']['seed'] == 90000)
        ms = c['methods']
        check('rows origin, greedy_ci+jmpc, merit+jmpc', set(ms) == {'origin', 'greedy_ci+jmpc', 'merit+jmpc'})
        check('every method ran the same jobs', len({m['jobs'] for m in ms.values()}) == 1,
              str({k: m['jobs'] for k, m in ms.items()}))
        check('no job left unstarted', all(m['jobs_unstarted'] == 0 for m in ms.values()))
        b = c.get('bounds', {}).get('battery@15', {})
        check('matching bound (battery, 15 C) solved', b.get('status') == 0 and b.get('setpoint') == 15.0,
              f"{b.get('co2_kg')} kg")
        check('bound below every method', all(b.get('co2_kg', 1e18) <= m['co2_kg'] for m in ms.values()))
        check('jmpc stats recorded', all('jmpc_plan_s_mean' in ms[k] for k in ('greedy_ci+jmpc', 'merit+jmpc')))
        logs = glob.glob(os.path.join(out, '*_jmpc_log.csv'))
        n = [sum(1 for _ in open(f)) - 1 for f in logs]
        check('per-site, per-step search logs (2 days x 96 x 3 sites each)', len(logs) == 2 and all(x == 192 * 3 for x in n),
              str(n))
    r2 = subprocess.run([sys.executable, 'geo_scaling.py', '--combine', out], capture_output=True, text=True)
    print(r2.stdout)
    check('--combine prints the per-month tables', r2.returncode == 0 and 'Captured share vs bound [battery@15]' in r2.stdout,
          r2.stderr[-300:])
print(f'{sum(results)}/{len(results)} checks passed')
sys.exit(0 if all(results) else 1)

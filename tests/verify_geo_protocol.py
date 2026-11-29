"""Checks for the geo test protocol and training split (geo_protocol.py).
Run from the repo root: python tests/verify_geo_protocol.py  (needs the DCcluster-Opt data, ~2 min)"""
import os
import random
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from geo_jobs import GeoJobsDC
from geo_protocol import (GEO_TEST_SEED, draw_train_start, in_train_period, test_weeks, train_start_choices,
                          train_week_ranges)
from geo_scenarios import site_configs

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))


geo = GeoJobsDC({'sites': site_configs('dccluster5', 2023), 'month': 6, 'days_per_episode': 7, 'target_util': 0.5,
                 'routing': 'site_queue'})

print('1. Test weeks: last 7 days of each month, 00:00 (first site clock), December clamped to Dec 24 (dccluster5)')
weeks = test_weeks(geo, 2023)
expect = ['2023-01-25', '2023-02-22', '2023-03-25', '2023-04-24', '2023-05-25', '2023-06-24', '2023-07-25',
          '2023-08-25', '2023-09-24', '2023-10-25', '2023-11-24', '2023-12-24']
check('12 weeks on the intended dates', [w['date'] for w in weeks] == expect, ', '.join(w['date'] for w in weeks))
check('only December is clamped', [w['clamped'] for w in weeks] == [False] * 11 + [True])
check('seeds GEO_TEST_SEED + month index, distinct', [w['seed'] for w in weeks] == list(range(GEO_TEST_SEED, GEO_TEST_SEED + 12)))
check('single-site clock: December not clamped', test_weeks(None, 2023)[11]['date'] == '2023-12-25')

print('2. Each test episode starts where intended and has the same jobs every time it is reset with its seed')
from geo_lp_oracle import exo_traces
for w in (weeks[0], weeks[5], weeks[11]):
    sigs = []
    for _ in range(2):
        random.seed(w['seed']); np.random.seed(w['seed'])
        geo.reset(w['day'], w['hour'])
        sigs.append((geo.n_jobs, geo.arrival.copy(), geo.power_w.copy(), geo.origin.copy(), geo.dur.copy()))
        start_ok = geo.start == (w['day'], 0)
        fits = len(exo_traces(geo, geo.horizon)[0]['ci']) == geo.horizon
    same = sigs[0][0] == sigs[1][0] and all(np.array_equal(a, b) for a, b in zip(sigs[0][1:], sigs[1][1:]))
    check(f"month {w['month']}: start {geo.start}, data covers every site, identical jobs on re-reset",
          start_ok and fits and same, f'{sigs[0][0]} jobs')

print('3. Training (days 1-21) and test weeks do not overlap; neither covers days 22 .. test week')
rng = train_week_ranges(2023)
overlap = [m for m, r in rng.items() if not r['train'][1] < r['test'][0]]
check('train range ends before the test week in every month', not overlap, f'overlap in {overlap}')
test_days = {w['day'] + k for w in weeks for k in range(7)}
train_days = {d for r in rng.values() for d in range(r['train'][0], r['train'][1] + 1)}
check('no day is both training and test', not (test_days & train_days))

print('4. B3 --train_weeks: every training and eval episode a run would use lies in days 1-21 of its month')
for days in (1, 2, 7):
    ch = train_start_choices(days, 2023, geo.hour_shift)
    check(f'{days}-day episodes: every candidate start inside the training period',
          all(in_train_period(d, h, days, 2023) for _, d, h in ch), f'{len(ch)} candidates')
# seeds of train_geo_job_ppo.py: training seed*100000 + 1.. (here seeds 0..3, 2000 episodes each), eval 10000+k
seeds = [s * 100000 + k for s in range(4) for k in range(1, 2001)] + list(range(10000, 10020))
starts = [draw_train_start(sd, 2, 2023, geo.hour_shift) for sd in seeds]
bad = [s for s in starts if not in_train_period(s[1], s[2], 2, 2023)]
check('2-day episodes: all drawn starts inside the training period', not bad, f'{len(seeds)} seeds, {len(bad)} bad')
months = np.bincount([s[0] for s in starts], minlength=13)[1:]
check('all 12 months are drawn', (months > 0).all(), f'per month {months.tolist()}')
check('starts are deterministic per seed', draw_train_start(5, 2, 2023, geo.hour_shift) == draw_train_start(5, 2, 2023, geo.hour_shift))
check('test seeds are disjoint from these training / eval seeds', not (set(seeds) & {w['seed'] for w in weeks}))
geo2 = GeoJobsDC({'sites': site_configs('dccluster5', 2023), 'days_per_episode': 2, 'routing': 'site_queue'})
ok = True
for sd in seeds[:3] + seeds[-3:]:
    m, d, h = draw_train_start(sd, 2, 2023, geo2.hour_shift)
    random.seed(sd); np.random.seed(sd)
    geo2.reset(d, h)
    ok &= geo2.start == (d, h)   # no day shift by GeoSustainDC.reset
check('GeoJobsDC.reset keeps the drawn start (no day bump)', ok)

print(f'{sum(results)}/{len(results)} checks passed')
sys.exit(0 if all(results) else 1)

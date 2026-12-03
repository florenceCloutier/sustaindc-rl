"""Train / test split for the diffusion router.

Test set: the July-day episodes of the existing scaling runs (scripts/slurm/submit_scaling_runs.sh,
scripts/cluv/submit_july_day.sh): geo_scaling.py --year 2023 --month 6 --days 1 --util 0.5 --seed 1|2|3, random start
(geo_scaling.run_case with start=None: random.seed / np.random.seed(seed), then geo.reset(), so the first site's
draw_start() picks (day, hour) in the first site's clock; the same for every scenario of a given seed).

Training: 1-day episodes starting on an hourly grid (first site's clock) that
    * fit in the data year at every site and leave the forecasters their history (7 days of CI before the start at
      every site, geo_mpc_forecast.ForecastInputs),
    * do not overlap any test episode in time,
    * do not use any day of the 49-day job block that a test episode's arrivals come from (same job pattern),
    * are guard-free: no arrival forecast targets the forecaster's training block days (ForecastBundles' guard,
      as ForecastFeatures.episode_ok).
All checks are arithmetic on the clock (GeoJobsDC: utc0 = day * 96 + hour * 4 - utc_offset[0] * 4), no stepping.

    test_episodes(geo)          [{'seed', 'day', 'hour', 'utc0', 'block_days'}] for seeds 1-3
    train_starts(geo)           [(day, hour)] usable training starts
    python -m diffusion.split --scenarios n5 n20 n50 dcc15     # counts per scenario
"""
import argparse
import calendar
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TEST_SEEDS = (1, 2, 3)
TEST_MONTH, TEST_DAYS, TEST_UTIL, YEAR = 6, 1, 0.5, 2023
STEPS_PER_DAY = 96
HIST_DAYS = 7
BLOCK_DAYS = 49



def year_days(year):
    return 366 if calendar.isleap(year) else 365


def fits(day, hour, hour_shift, days, year):
    """True if an episode of `days` days starting at (day, hour) in the first site's clock stays inside the data
    year at every site (each site starts at day, hour + its shift in its own clock). As geo_protocol.fits."""
    start = day * 24 + hour + np.asarray(hour_shift, dtype=float)
    return bool(start.min() >= 0 and (start.max() + 24 * days) <= 24 * year_days(year))

def make_scenario_geo(scenario, days=TEST_DAYS, month=TEST_MONTH):
    from geo_scaling import make_geo
    a = argparse.Namespace(scenario=scenario, month=month, util=TEST_UTIL, days=days, year=YEAR, sla_multiplier=1.5,
                           rigid_fraction=0.0)
    return make_geo(a)


def utc0_of(geo, day, hour):
    return int(day * STEPS_PER_DAY + hour * 4 - geo.utc_offsets[0] * 4)


def arrival_block_days(geo, utc0):
    """Block days of the trace hours an episode's arrivals come from (arrival steps [0, horizon - drain))."""
    n = geo.trace['n_steps']
    t = np.arange(geo.horizon - geo.drain_steps)
    hours = ((utc0 + t) % n) // 4
    return set(((hours // 24) % BLOCK_DAYS).tolist())


def test_episodes(geo, seeds=TEST_SEEDS):
    """The July-day test episodes (first site's clock), as geo_scaling.run_case draws them."""
    out = []
    for s in seeds:
        random.seed(s)
        np.random.seed(s)
        geo.reset()
        d, h = geo.start
        u = utc0_of(geo, d, h)
        out.append({'seed': s, 'day': int(d), 'hour': int(h), 'utc0': u,
                    'block_days': sorted(arrival_block_days(geo, u))})
    return out


def _guard(geo):
    from forecast.arrival_bundles import ForecastBundles
    f = ForecastBundles('step_median_jobs')
    f.reset(geo)
    n = geo.trace['n_steps']
    T = geo.horizon - geo.drain_steps

    def ok(utc0):
        return not any(f._on_training_days(int(((utc0 + t) % n) // 4) - 1) for t in range(T))
    return ok


_REF = {}


def reference_tests(scenario='n5'):
    """The test episodes in absolute time (utc0) and their block days, from a test scenario's clock (n5, n20, n50
    and n500 share it: AU-NSW first). Training fleets with another first site must avoid THESE instants."""
    if scenario not in _REF:
        _REF[scenario] = test_episodes(make_scenario_geo(scenario))
    return _REF[scenario]


def train_starts(geo, tests=None, year=YEAR):
    """Usable 1-day training starts (day, hour) on an hourly grid (geo's first-site clock), and a dict of why the
    others were dropped. tests: default the reference test episodes (absolute utc0, reference_tests())."""
    tests = tests if tests is not None else reference_tests()
    test_blocks = set().union(*[set(e['block_days']) for e in tests])
    span = geo.horizon                                     # steps of one episode (arrivals + drain)
    test_iv = [(e['utc0'], e['utc0'] + span) for e in tests]
    guard_ok = _guard(geo)
    shift = np.asarray(geo.hour_shift, dtype=float)
    keep, drop = [], {'year_or_history': 0, 'overlaps_test': 0, 'test_block_day': 0, 'guarded': 0}
    days = TEST_DAYS
    for day in range(year_days(year)):
        for hour in range(24):
            first_local = day * 24 + hour + shift                   # each site's start, its own clock (hours)
            if not fits(day, hour, geo.hour_shift, days, year) or first_local.min() < 24 * HIST_DAYS:
                drop['year_or_history'] += 1
                continue
            u = utc0_of(geo, day, hour)
            if any(u < b and a < u + span for a, b in test_iv):
                drop['overlaps_test'] += 1
                continue
            if arrival_block_days(geo, u) & test_blocks:
                drop['test_block_day'] += 1
                continue
            if not guard_ok(u):
                drop['guarded'] += 1
                continue
            keep.append((day, hour))
    return keep, drop


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scenarios', nargs='+', default=['n5'])
    args = p.parse_args()
    import datetime as dt
    for sc in args.scenarios:
        geo = make_scenario_geo(sc)
        tests = reference_tests()
        keep, drop = train_starts(geo, tests)
        n_days = len({d for d, _ in keep})
        midnight = sum(1 for d, h in keep if h == 0)
        date = lambda d: (dt.date(YEAR, 1, 1) + dt.timedelta(days=d)).isoformat()   # noqa: E731
        print(f"{sc}: first site {geo.site_configs[0]['location']} | test episodes (n5 clock) "
              + ', '.join(f"s{e['seed']} {date(e['day'])} {e['hour']:02d}:00 (block days {e['block_days']})"
                          for e in tests))
        print(f"  usable 1-day training starts: {len(keep)} hourly starts on {n_days} distinct days "
              f"({midnight} days usable from 00:00) | dropped {drop}", flush=True)


if __name__ == '__main__':
    main()

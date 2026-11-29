"""Fixed train / test split of episode start days for the geo job experiments (GeoJobsDC, geo_scaling.py).

Clock: every day below is in the FIRST site's local standard time, the clock GeoJobsDC.reset(init_day, init_hour) uses
(the other sites start at the same instant in their own local standard time). Days are 0-based days of the data year.

    test weeks      one per month: 7 days starting at 00:00 seven days before the end of the month (the month's last 7
                    days), e.g. 2023-01-25 .. 2023-01-31. If a site would run past the end of the data year (the
                    sites east of the first one start later in their own clock: dccluster5's AU-NSW is 18 h ahead of
                    US-CAL-CISO), the start moves back one day at a time until every site fits: with dccluster5 the
                    December week starts on Dec 24 (Dec 24 00:00 - Dec 31 00:00 in the first site's clock).
    training period days 1-21 of every month (whole episodes inside it: [day 1 00:00, day 22 00:00)).
    neither         the days between day 21 and the test week (none of them is used).

Seeds: test episode k (k = 0..11, January..December) uses GEO_TEST_SEED + k for every method, so the job copies,
origins and sizes are the same for every method (paired comparison). Training seeds (train_geo_job_ppo.py:
seed * 100000 + 1, 2, ...; eval 10000 + k) stay well below it.

    from geo_protocol import test_weeks, train_week_ranges, draw_train_start
    for w in test_weeks(geo):                 # [{'month': 1, 'day': 24, 'hour': 0, 'seed': 90000, 'date': ...}, ...]
        ...
"""
import calendar
import datetime as dt
import functools

import numpy as np

GEO_TEST_SEED = 90000
TRAIN_LAST_DAY = 21       # training period: days 1..21 of each month
TEST_DAYS = 7
MONTHS = range(1, 13)


def year_days(year):
    return 366 if calendar.isleap(year) else 365


def doy(year, month, day):
    """0-based day of year of a calendar date."""
    return dt.date(year, month, day).timetuple().tm_yday - 1


def fits(day, hour, hour_shift, days, year):
    """True if an episode of `days` days starting at (day, hour) in the first site's clock stays inside the data
    year at every site (each site starts at day, hour + its shift in its own clock)."""
    start = day * 24 + hour + np.asarray(hour_shift, dtype=float)
    return bool(start.min() >= 0 and (start.max() + 24 * days) <= 24 * year_days(year))


def test_weeks(geo=None, year=2023, days=TEST_DAYS, hour_shift=None):
    """The 12 test episodes (one per month). hour_shift: per-site offsets in hours relative to the first site
    (default geo.hour_shift; [0] without geo). Returns dicts: month, day (0-based doy), hour (0), seed, date, clamped."""
    shift = hour_shift if hour_shift is not None else (geo.hour_shift if geo is not None else [0.0])
    out = []
    for k, m in enumerate(MONTHS):
        last = calendar.monthrange(year, m)[1]
        d = doy(year, m, last - days + 1)
        d0 = d
        while not fits(d, 0, shift, days, year):
            d -= 1
            if d < doy(year, m, 1):
                raise ValueError(f'No {days}-day test week in month {m} fits the data year for these sites')
        out.append({'month': m, 'day': d, 'hour': 0, 'seed': GEO_TEST_SEED + k, 'clamped': d != d0,
                    'date': (dt.date(year, 1, 1) + dt.timedelta(days=d)).isoformat()})
    return out


def train_week_ranges(year=2023):
    """Per month, the training period as 0-based doy [first, last] (days 1..21) and the test week days, e.g. for
    later training code: {month: {'train': (first, last), 'test': (first, last)}} (test before any clamping)."""
    out = {}
    for m in MONTHS:
        last = calendar.monthrange(year, m)[1]
        out[m] = {'train': (doy(year, m, 1), doy(year, m, TRAIN_LAST_DAY)),
                  'test': (doy(year, m, last - TEST_DAYS + 1), doy(year, m, last))}
    return out


def train_start_choices(days, year=2023, hour_shift=(0.0,)):
    """All (month, day, hour) starts whose whole episode lies in days 1..21 of its month (first site's clock), on an
    hourly grid, and fits the data year at every site."""
    return list(_train_start_choices(float(days), int(year), tuple(float(h) for h in hour_shift)))


@functools.lru_cache(maxsize=None)
def _train_start_choices(days, year, hour_shift):
    out = []
    for m, r in train_week_ranges(year).items():
        lo, hi = r['train']
        end = (hi + 1) * 24                       # day 22 00:00 in hours
        for h in range(lo * 24, end - int(round(24 * days)) + 1):
            d, hh = divmod(h, 24)
            if fits(d, hh, hour_shift, days, year):
                out.append((m, d, hh))
    if not out:
        raise ValueError(f'No {days}-day episode fits inside days 1-{TRAIN_LAST_DAY} of any month')
    return tuple(out)


def draw_train_start(seed, days, year=2023, hour_shift=(0.0,)):
    """A training-period start (month, day, hour) drawn from `seed` (month uniform, then start uniform): deterministic
    per seed, independent of the global random state (the episode itself is still seeded by the caller)."""
    rng = np.random.default_rng([seed, 7919])
    ch = train_start_choices(days, year, hour_shift)
    months = sorted({c[0] for c in ch})
    m = months[int(rng.integers(len(months)))]
    sub = [c for c in ch if c[0] == m]
    return sub[int(rng.integers(len(sub)))]


def in_train_period(day, hour, days, year=2023):
    """True if [start, start + days) lies inside days 1..21 of one month (first site's clock)."""
    s = day * 24 + hour
    for lo, hi in (r['train'] for r in train_week_ranges(year).values()):
        if lo * 24 <= s and s + 24 * days <= (hi + 1) * 24:
            return True
    return False

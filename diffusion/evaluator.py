"""Fast cost of a routing at one decision epoch, offline from an instance (graph.py): the CADO reward and the label
cost (the cost of B1's routing under the same evaluator).

    cost = CO2 over the window + late_kg x late load-steps          (kg; late_kg as geo_ppo_planner.late_kg_of)
    priced: + beta x capacity used x its opportunity price (capacity_prices; opt-in CADO look-ahead reward)

Stage 2 approximation (stated; validated against the simulator in Phase 3): at every site, earliest-deadline-first
whenever a job fits (GeoJobsDC's default start rule, start_local(None)): at each step the queued jobs (already queued
plus those routed now), in latest-start order, start if the site's committed load this step + size <= cap; the
battery idles and the setpoint follows the best-setpoint envelope (the energy lines). Utilization counts partial last
steps as GeoJobsDC does; energy per step = max_k(slope_k u + intercept_k) (yesterday's weather), CO2 = forecast CI x
energy. A job waiting past its latest start adds late load each step it waits (as the PPO env's reward). The window
covers every queued and arriving job's latest start + duration, so all routings of an instance are costed over the
same steps.

    cost, co2, late = evaluate(inst, route)
"""
import numpy as np

from diffusion.graph import _step_slope, admission_profile, jobs_of, snap_of


def site_cost(snap, i, size, dur, ls, rel=None, return_occ=False):
    """(CO2 kg, late load-steps) of site i running its running jobs plus the queued jobs (size, dur, ls) EDF; rel:
    per job, the first step it may start (forecast jobs: their release), default 0. return_occ: also the site's
    occupancy (W,) under that schedule."""
    W, cap = int(snap['W']), float(snap['cap'])
    occ = snap['run_occ'][i].copy()
    util = snap['run_util'][i].copy()
    rel = np.zeros(len(size)) if rel is None else np.asarray(rel, float)
    order = np.argsort(ls, kind='stable')
    size, dur, ls, rel = size[order], dur[order], ls[order], rel[order]
    waiting = np.ones(len(size), dtype=bool)
    late = 0.0
    span = np.ceil(dur - 1e-9).astype(int)
    for tau in range(W):
        if not waiting.any():
            break
        for k in np.flatnonzero(waiting & (rel <= tau)):
            if occ[tau] + size[k] <= cap + 1e-12:
                waiting[k] = False
                occ[tau:tau + span[k]] += size[k]
                steps = np.arange(tau, min(tau + span[k], W))
                util[steps] += size[k] * np.clip(tau + dur[k] - steps, 0.0, 1.0)
        late += float(size[waiting & (ls < tau)].sum())
    e = np.max(snap['sl'][i] * util[:, None] + snap['ic'][i], axis=1)           # kWh per step
    if return_occ:
        return float(np.sum(snap['ci'][i] * e)) / 1e3, late, occ
    return float(np.sum(snap['ci'][i] * e)) / 1e3, late


def site_cost_greedy(snap, i, size, dur, ls):
    """(CO2 kg, late load-steps) with time shifting: jobs in latest-start order each take the start in [0, latest
    start] (capped to the window) with the lowest marginal CO2 (forecast CI x the active energy line's slope at the
    current planned load) among the starts where the job fits under cap over its whole run; if none fits, the
    earliest step from its latest start on where it does (late for the steps waited). Battery idle."""
    W, cap = int(snap['W']), float(snap['cap'])
    occ = snap['run_occ'][i].copy()
    util = snap['run_util'][i].copy()
    sl, ic, ci = snap['sl'][i], snap['ic'][i], snap['ci'][i]
    order = np.argsort(ls, kind='stable')
    late = 0.0
    for k in order:
        span = max(int(np.ceil(dur[k] - 1e-9)), 1)
        last = int(min(max(np.floor(ls[k] + 1e-9), 0), max(W - span, 0)))
        frac = np.clip(dur[k] - np.arange(span), 0.0, 1.0)
        best, s_best = np.inf, None
        for s0 in range(last + 1):
            st = np.arange(s0, min(s0 + span, W))
            if occ[st].max(initial=0.0) + size[k] > cap + 1e-12:
                continue
            u = util[st]
            j = np.argmax(sl[st] * np.minimum(u, 1.0)[:, None] + ic[st], axis=1)
            c = float(np.sum(ci[st] * sl[st, j] * size[k] * frac[:len(st)]))
            if c < best - 1e-12:
                best, s_best = c, s0
        if s_best is None:                                     # no start in its slack fits: first fit after
            s_best = next((s0 for s0 in range(last + 1, W) if occ[s0:s0 + span].max(initial=0.0) + size[k] <= cap
                           + 1e-12), None)
            if s_best is None:
                late += size[k] * max(W - ls[k], 0.0)
                continue
            late += size[k] * max(s_best - ls[k], 0.0)
        st = np.arange(s_best, min(s_best + span, W))
        occ[st] += size[k]
        util[st] += size[k] * frac[:len(st)]
    e = np.max(sl * util[:, None] + ic, axis=1)
    return float(np.sum(ci * e)) / 1e3, late


STAGE2 = {'edf': site_cost, 'greedy': site_cost_greedy}


def evaluator_name(s):
    """argparse type for --evaluator: edf, greedy, priced or priced_b<beta>."""
    import argparse
    import re
    if s in STAGE2 or re.fullmatch(r'priced(_b\d+(\.\d+)?)?', s):
        return s
    raise argparse.ArgumentTypeError(f'unknown evaluator {s!r} (edf, greedy, priced, priced_b<beta>)')


def evaluate(inst, route, stage2='edf'):
    """stage2: 'edf' (start as soon as a job fits; the default above) or 'greedy' (each job at its cheapest feasible
    start within its slack, site_cost_greedy); 'priced' / 'priced_b<beta>': edf plus the capacity rent
    (evaluate_priced, beta default 1), the cost then includes beta x rent."""
    if stage2.startswith('priced'):
        beta = float(stage2[len('priced_b'):]) if stage2.startswith('priced_b') else 1.0
        return evaluate_priced(inst, route, beta)[:3]
    site_fn = STAGE2[stage2]
    snap, jobs = snap_of(inst), jobs_of(inst)
    route = np.asarray(route, dtype=np.int64)
    N = int(inst['n_sites'])
    co2 = late = 0.0
    for i in range(N):
        q = snap['q_site'] == i
        r = route == i
        c, l_ = site_fn(snap, i, np.r_[snap['q_size'][q], jobs['size'][r, i]], np.r_[snap['q_dur'][q], jobs['dur'][r]],
                          np.r_[snap['q_ls'][q], jobs['ls'][r]])
        co2 += c
        late += l_
    return co2 + float(snap['late_kg']) * late, co2, late


def site_cap_mw(inst):
    """Site IT capacities (MW): the snapshot's cap_w, else site feature 0 (capacity / CAP_MW_SCALE; older label files)."""
    from diffusion.graph import CAP_MW_SCALE
    if 'snap_cap_w' in inst:
        return np.asarray(inst['snap_cap_w'], float) / 1e6
    return np.asarray(inst['site_feat'][:, 0], float) * CAP_MW_SCALE


def capacity_prices(inst, util=0.5):
    """(N, W) opportunity cost of site capacity, kg per step per unit of site i's capacity (the CADO look-ahead price,
    option 'priced'). From the instance alone (no forecast jobs): at each step tau the fleet's expected load is
    L(tau) = max(committed load, util x total capacity) (committed = running + queued jobs at their latest start, the
    admission profile; util = the episodes' target utilization). Filling the sites in merit order (marginal CO2 per MW
    at half load, forecast CI and energy lines) up to L gives the clearing site m(tau) and its rate lambda(tau); a MW
    used at a cheaper site displaces future work to the clearing site: price_i(tau) = max(0, lambda - c_i) per MW,
    0 at sites above the clearing rate."""
    snap = snap_of(inst)
    W = int(snap['W'])
    cap_mw = site_cap_mw(inst)
    N = len(cap_mw)
    slope = _step_slope(snap['sl'], snap['ic'], np.full((N, W), 0.5))
    c = snap['ci'] * slope / 1e3 / cap_mw[:, None]                          # kg per MW per step
    committed = (admission_profile(snap, W) * cap_mw[:, None]).sum(axis=0)
    L = np.maximum(committed, util * cap_mw.sum())
    order = np.argsort(c, axis=0, kind='stable')                             # (N, W) site order per step
    cum = np.cumsum(cap_mw[order], axis=0)
    m = np.minimum((cum < L[None, :] - 1e-9).sum(axis=0), N - 1)            # clearing position per step
    lam = c[order[m, np.arange(W)], np.arange(W)]
    return np.maximum(lam[None, :] - c, 0.0) * cap_mw[:, None]


def evaluate_priced(inst, route, beta=1.0, util=0.5, prices=None):
    """evaluate() (EDF stage 2) plus beta x the capacity the routing's schedule uses, priced by capacity_prices: a
    one-epoch cost with a look-ahead term for using up cheap capacity that future jobs would want. Returns (cost,
    co2, late, rent); the rent includes the running and queued jobs' occupancy, the same for every routing up to
    EDF reordering, so only differences between routings matter."""
    snap, jobs = snap_of(inst), jobs_of(inst)
    route = np.asarray(route, dtype=np.int64)
    pr = capacity_prices(inst, util) if prices is None else prices
    co2 = late = rent = 0.0
    for i in range(int(inst['n_sites'])):
        q, r = snap['q_site'] == i, route == i
        c, l_, occ = site_cost(snap, i, np.r_[snap['q_size'][q], jobs['size'][r, i]],
                               np.r_[snap['q_dur'][q], jobs['dur'][r]], np.r_[snap['q_ls'][q], jobs['ls'][r]],
                               return_occ=True)
        co2, late, rent = co2 + c, late + l_, rent + float(np.dot(pr[i], occ))
    return co2 + float(snap['late_kg']) * late + beta * rent, co2, late, rent


def forecast_jobs(bundles):
    """ForecastBundles.bundles(...) (step_median_jobs: one forecast job per bundle) -> arrays power_w, dur, slack,
    release (steps from now)."""
    b = list(bundles.values())
    if not b:
        return {k: np.zeros(0) for k in ('power_w', 'dur', 'slack', 'release')}
    return {k: np.concatenate([x[k] for x in b]).astype(float) for k in ('power_w', 'dur', 'slack', 'release')}


def evaluate_fc(inst, route, fc, A_now):
    """evaluate() with the forecast jobs of the coming hours added (stage 2 EDF, each not before its release). The
    forecast jobs are routed by a fixed rule, the same for every routing of the instance: merit (lowest marginal CO2
    now, A_now) among the sites where the job fits at its latest start on the admission profile left by the real
    jobs (decode.py's test), in release order. So a routing that leaves room where future work is cheap gains."""
    snap, jobs = snap_of(inst), jobs_of(inst)
    route = np.asarray(route, dtype=np.int64)
    N, W, cap = int(inst['n_sites']), int(snap['W']), float(snap['cap'])
    n = W + int(np.ceil(fc['release'].max(initial=0) + fc['slack'].max(initial=0) + fc['dur'].max(initial=0))) + 2
    lat = admission_profile(snap, n)
    for k in range(len(route)):                                   # the real jobs, at their latest start
        last = int(max(np.floor(jobs['ls'][k] + 1e-9), 0))
        span = int(np.ceil(jobs['dur'][k] - 1e-9))
        lat[route[k], last:last + span] += jobs['size'][k, route[k]]
    fsize = fc['power_w'][:, None] / snap['cap_w'][None, :]          # (F, N)
    fls = fc['release'] + fc['slack']
    froute = np.zeros(len(fls), dtype=np.int64)
    pref = np.argsort(np.asarray(A_now, float), kind='stable')
    for k in np.argsort(fc['release'], kind='stable'):
        last, span = int(np.floor(fls[k] + 1e-9)), int(np.ceil(fc['dur'][k] - 1e-9))
        fits = lat[:, last:last + span].max(axis=1, initial=0.0) + fsize[k] <= cap + 1e-12
        i = int(next((s for s in pref if fits[s]), pref[0]))
        froute[k] = i
        lat[i, last:last + span] += fsize[k, i]
    co2 = late = 0.0
    for i in range(N):
        q, r, f = snap['q_site'] == i, route == i, froute == i
        c, l_ = site_cost(snap, i, np.r_[snap['q_size'][q], jobs['size'][r, i], fsize[f, i]],
                          np.r_[snap['q_dur'][q], jobs['dur'][r], fc['dur'][f]],
                          np.r_[snap['q_ls'][q], jobs['ls'][r], fls[f]],
                          np.r_[np.zeros(q.sum() + r.sum()), fc['release'][f]])
        co2 += c
        late += l_
    return co2 + float(snap['late_kg']) * late, co2, late

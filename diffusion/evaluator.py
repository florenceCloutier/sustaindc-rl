"""Fast cost of a routing at one decision epoch, offline from an instance (graph.py): the CADO reward and the label
cost (the cost of B1's routing under the same evaluator).

    cost = CO2 over the window + late_kg x late load-steps          (kg; late_kg as geo_ppo_planner.late_kg_of)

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

from diffusion.graph import jobs_of, snap_of


def site_cost(snap, i, size, dur, ls):
    """(CO2 kg, late load-steps) of site i running its running jobs plus the queued jobs (size, dur, ls) EDF."""
    W, cap = int(snap['W']), float(snap['cap'])
    occ = snap['run_occ'][i].copy()
    util = snap['run_util'][i].copy()
    order = np.argsort(ls, kind='stable')
    size, dur, ls = size[order], dur[order], ls[order]
    waiting = np.ones(len(size), dtype=bool)
    late = 0.0
    span = np.ceil(dur - 1e-9).astype(int)
    for tau in range(W):
        if not waiting.any():
            break
        for k in np.flatnonzero(waiting):
            if occ[tau] + size[k] <= cap + 1e-12:
                waiting[k] = False
                occ[tau:tau + span[k]] += size[k]
                steps = np.arange(tau, min(tau + span[k], W))
                util[steps] += size[k] * np.clip(tau + dur[k] - steps, 0.0, 1.0)
        late += float(size[waiting & (ls < tau)].sum())
    e = np.max(snap['sl'][i] * util[:, None] + snap['ic'][i], axis=1)           # kWh per step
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


def evaluate(inst, route, stage2='edf'):
    """stage2: 'edf' (start as soon as a job fits; the default above) or 'greedy' (each job at its cheapest feasible
    start within its slack, site_cost_greedy)."""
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

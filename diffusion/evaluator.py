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


def site_cost(snap, i, size, dur, ls, rel=None):
    """(CO2 kg, late load-steps) of site i running its running jobs plus the queued jobs (size, dur, ls) EDF; rel:
    per job, the first step it may start (forecast jobs: their release), default 0."""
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
    from diffusion.graph import admission_profile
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

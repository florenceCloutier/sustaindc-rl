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


def evaluate(inst, route):
    snap, jobs = snap_of(inst), jobs_of(inst)
    route = np.asarray(route, dtype=np.int64)
    N = int(inst['n_sites'])
    co2 = late = 0.0
    for i in range(N):
        q = snap['q_site'] == i
        r = route == i
        c, l_ = site_cost(snap, i, np.r_[snap['q_size'][q], jobs['size'][r, i]], np.r_[snap['q_dur'][q], jobs['dur'][r]],
                          np.r_[snap['q_ls'][q], jobs['ls'][r]])
        co2 += c
        late += l_
    return co2 + float(snap['late_kg']) * late, co2, late

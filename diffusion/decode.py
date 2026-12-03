"""Scores / heatmap -> routing, offline from an instance (graph.py), with the forecast-only planners' admission test.

The same rule as geo_ppo_planner.PPOPlannerPolicy.route (and so ForecastMeritPolicy, and B1's per-job route with
admission='latest'): jobs in order of latest start (stable in arrival order); rigid jobs go to their origin; every
other job goes to its highest-scoring site among those where it fits at its latest start with every job already
queued or routed this epoch also at its latest start; a job admitted nowhere goes to the site whose latest-start
schedule overflows least. On a top-k pruned instance, a job that fits at none of its candidate sites first goes to
the site with the lowest estimated kg ('fallback_kg') where it fits. The routed job is added to that site's profile before the next job is placed.
Deterministic given the scores (ties: lowest site index, as np.argmax).

    route = decode(inst, scores)        # scores (J, N): higher = better; -inf = not a candidate edge
    scores_from_heatmap(inst, p)        # p (E,) edge probabilities -> (J, N), non-edges -inf
    merit_scores(inst)                  # the merit rule's scores (lowest marginal CO2 now)
"""
import numpy as np

from diffusion.graph import admission_profile, jobs_of, snap_of


def scores_from_heatmap(inst, p):
    J, N = inst['job_size'].shape
    s = np.full((J, N), -np.inf)
    jj, ii = inst['edge_index']
    s[jj, ii] = np.asarray(p, dtype=float)
    return s


def decode(inst, scores, return_fallbacks=False, headroom=1.0, return_flags=False):
    """headroom < 1 (opt-in): a site admits a job only if its latest-start peak stays within headroom x capacity; the
    full capacity is used only when no site meets that. return_flags: per job, 0 = best candidate within the limit,
    1 = best candidate only within full capacity (headroom < 1), 2 = cheapest fitting non-candidate (pruned
    instance), 3 = no site fits: least overflow. Rigid jobs: 0."""
    jobs, snap = jobs_of(inst), snap_of(inst)
    J, N = jobs['size'].shape
    out = np.full(J, -1, dtype=np.int64)
    flags = np.zeros(J, dtype=np.int8)
    if J == 0:
        res = (out,) + ((0,) if return_fallbacks else ()) + ((flags,) if return_flags else ())
        return res if len(res) > 1 else out
    n = int(np.ceil(jobs['ls'].max() + jobs['dur'].max())) + 2
    lat = admission_profile(snap, n)
    cap = float(snap['cap'])
    sites = np.arange(N)
    fb_kg = inst.get('fallback_kg')
    limits = ((cap * headroom, 0), (cap, 1)) if headroom < 1.0 else ((cap, 0),)
    for k in np.argsort(jobs['ls'], kind='stable'):
        last = int(max(np.floor(jobs['ls'][k] + 1e-9), 0))
        span = int(np.ceil(jobs['dur'][k] - 1e-9))
        if jobs['rigid'][k]:
            i = int(jobs['origin'][k])
        else:
            peak = lat[:, last:last + span].max(axis=1, initial=0.0) + jobs['size'][k, sites]
            i = None
            for lim, code in limits:
                fits = peak <= lim + 1e-12
                s = np.where(fits, scores[k], -np.inf)
                if np.isfinite(s).any():
                    i, flags[k] = int(np.argmax(s)), code
                    break
                if fb_kg is not None and fits.any():     # pruned instance: cheapest site where it fits
                    i, flags[k] = int(np.argmin(np.where(fits, fb_kg[k], np.inf))), 2
                    break
            if i is None:                                # admitted nowhere: least overflow
                i, flags[k] = int(np.argmin(peak)), 3
        lat[i, last:last + span] += jobs['size'][k, i]
        out[k] = i
    res = (out,) + ((int((flags >= 2).sum()),) if return_fallbacks else ()) + ((flags,) if return_flags else ())
    return res if len(res) > 1 else out


def merit_scores(inst, A_now):
    """Merit: every job prefers the site with the lowest marginal CO2 now (A_now = IndexPolicy.A[:, t], g per unit
    load per step at the current measured CI and weather)."""
    J = inst['job_size'].shape[0]
    return np.repeat(-np.asarray(A_now, float)[None, :], J, axis=0)

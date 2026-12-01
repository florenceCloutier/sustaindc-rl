"""Dual decomposition with subgradient price updates: a master-free alternative to the Dantzig-Wolfe dual.

Same problem as ForecastDualPolicy / ForecastMPCPolicy (option 1 by default): every 15 min, route this step's real
arrivals plus the forecast future-arrival bundles, with routing shares phi[i, b] and the coupling sum_i phi[i, b] = 1.
Dualize the coupling with a price lambda_b per bundle; the Lagrangian splits by site:

    L(lambda) = sum_i min_{x_i, phi_i} [ cost_i(x_i) - lambda . phi_i ]  +  sum_b lambda_b
              = sum_i (site i's pricing LP at lambda: geo_dual.SitePricing.solve, the SAME site solve as the DW dual)

L is concave and piecewise linear; g = 1 - sum_i phi_i(lambda) is a supergradient. Each round:
    1. every site solves its pricing LP at lambda (in parallel; no master LP)
    2. the coordinator only sums the shares: g_b = 1 - sum_i phi_ib   (an all-reduce of B numbers; could be gossip)
    3. lambda_b += step_b(k) * g_b
Prices are kept per unit of work (nu_b = lambda_b / work_b, g CO2 per W x step of job power), so one step size suits
bundles of any size. Steps (`step`):
    'adaptive'     (default) per bundle, sign-based (Rprop-like) on the log price: nu_b *= exp(d_b clip(g_b, -1, 1)),
                   d_b in [1e-4, 1] halved when g_b changes sign (the price crossed the bundle's clearing price) and
                   x1.2 otherwise (prices are positive: work is a cost to every site; scale-free across bundles). On an LP the sites' answers are bang-bang (a site takes none or all it can of a bundle
                   within ~1% of its clearing price), so the price must be located finely; the per-bundle step does
                   that like a bisection, and the oscillation around the clearing price averages to the fractional
                   shares (primal recovery below).
    'polyak'       target-level Polyak (Brannlund; Goffin & Kiwiel): alpha_k = theta (L_target - L_k) / ||g||^2,
                   L_target = best L x (1 + delta) (delta halved when L has not improved for 10 rounds), theta = 1
    'diminishing'  textbook: nu_b += alpha0 * scale / sqrt(k + 1) * g_b / ||g||_inf

Primal recovery. On an LP the sites answer with vertices (take nothing, or fill up), so the last iterate's shares are
not a routing. The ergodic average of the iterates converges to an optimal primal (Larsson, Patriksson & Stromberg
1999); here the tail average over the last half of the rounds (the early, far-off iterates are dropped): phi_avg,
with cost_avg (the average of the sites' costs; each site's set is convex, so the average is feasible for the
site). Stop when
    max_b |1 - sum_i phi_avg[i, b]| <= feas_tol   and   (cost_avg - best L) / |cost_avg| <= gap,
or after max_rounds. The routing is phi_avg normalized per bundle (sum 1); 'unrouted' reports the shortfall before
normalizing.

Warm start ('last'): the previous step's prices per bundle id (missing ids get the highest), as the DW dual.
Cold start: every bundle at the cheapest site's current marginal CO2 (CI now x energy slope at half load / capacity).

stats (shared keys with the DW dual, so geo_scaling and the plots read them): dw_rounds, dw_gap (relative duality
gap of the averaged primal), dw_site_s (sum over rounds of the slowest site), dw_master_s (the coordinator's update:
sums and a vector step), dw_unrouted, dw_site_lps, dw_converged, dw_wall_s; plus sg_feas (final max |1 - sum phi|).
"""
import time

import numpy as np

from geo_dual import SitePricing
from geo_mpc_forecast import _DUAL, CI_MODEL_DIR, ForecastDualPolicy, _dual_build, _dual_plan, _dual_solve

STEPS = ('adaptive', 'polyak', 'diminishing')


class _SerialSites:
    """Site solves in this process (workers <= 1); same interface as the forked workers below."""

    def __init__(self, policy, geo, groups, bids):
        self.p, self.geo = policy, geo
        self.lps = [policy._site_lp(geo, i, bundle=[groups[b] for b in bids]) for i in range(geo.n_sites)]
        self.sp = [SitePricing(lp, policy._ci_for(geo, i, lp), bids) for i, lp in enumerate(self.lps)]
        self.xs = [[] for _ in self.lps]
        self.wall = 0.0

    def solve_all(self, lam):
        """{site: (cost, phi, proposal id) or None}, slowest site's time."""
        out, worst = {}, 0.0
        t1 = time.time()
        for i, s in enumerate(self.sp):
            t0 = time.time()
            r = s.solve(lam)
            worst = max(worst, time.time() - t0)
            if r is None:
                out[i] = None
                continue
            self.xs[i].append(r[2])
            out[i] = (r[0], r[1], len(self.xs[i]) - 1)
        self.wall += time.time() - t1
        return out, worst

    def plans(self, pid):
        return {i: (None if pid.get(i) is None else
                    self.p._make_plan(self.lps[i], self.xs[i][pid[i]][:self.lps[i].c_obj.size], self.geo.t))
                for i in range(len(self.lps))}

    def close(self):
        pass


class _ForkedSites:
    """The DW dual's persistent forked workers (geo_parallel.SiteWorkers + geo_mpc_forecast's site functions)."""

    def __init__(self, policy, geo, groups, bids):
        from geo_parallel import SiteWorkers
        _DUAL.update(p=policy, geo=geo, groups=groups, bids=bids)
        self.N = geo.n_sites
        self.W = SiteWorkers(policy.workers, range(self.N), _dual_build)
        self.wall = 0.0

    def solve_all(self, lam):
        from geo_parallel import max_time
        t0 = time.time()
        r = self.W.call(_dual_solve, {i: lam for i in range(self.N)})
        self.wall += time.time() - t0
        return {i: out for i, (out, _) in r.items()}, max_time(r)

    def plans(self, pid):
        return {i: p for i, (p, _) in self.W.call(_dual_plan, pid).items()}

    def close(self):
        self.W.close()


class SubgradientDualPolicy(ForecastDualPolicy):
    """ForecastDualPolicy with the Dantzig-Wolfe master replaced by subgradient price updates (module docstring)."""

    def __init__(self, ci_model_dir=CI_MODEL_DIR, future_arrivals='step_median_class', warm='last', workers=1,
                 max_rounds=200, step='adaptive', theta=1.0, alpha0=0.5, gap=1e-3, feas_tol=1e-2, delta0=0.01, **kw):
        if step not in STEPS:
            raise ValueError(f'step must be one of {STEPS}, got {step!r}')
        if warm not in ('none', 'last'):
            raise ValueError("the subgradient dual supports warm='none' or 'last'")
        ForecastDualPolicy.__init__(self, ci_model_dir=ci_model_dir, future_arrivals=future_arrivals, warm=warm,
                                    workers=workers, max_rounds=max_rounds, gap=gap, **kw)
        self.step, self.theta, self.alpha0 = step, float(theta), float(alpha0)
        self.feas_tol, self.delta0 = float(feas_tol), float(delta0)

    def _price_scale(self, geo):
        """Cold-start price per unit work (g per W x step): the cheapest site's marginal CO2 now."""
        t = geo.t
        K = self.lines[0].shape[2]
        nu = [self._ci_window(i, t, 1)[0] * self.lines[0][i, t, K // 2] / geo.cap_w[i] for i in range(geo.n_sites)]
        return float(max(min(nu), 1e-9))

    def coordinate(self, geo, groups):
        N, bids = geo.n_sites, list(groups)
        B = len(bids)
        work = np.array([groups[b]['work'] for b in bids], dtype=float)
        scale = self._price_scale(geo)
        nu = np.full(B, scale)
        if self.warm == 'last':
            lam0 = self._fill({b: self.last_lam[b] for b in bids if b in self.last_lam}, bids)
            if lam0 is not None:
                nu = lam0 / work
        sites = (_ForkedSites if self.workers > 1 else _SerialSites)(self, geo, groups, bids)
        info = {'rounds': 0, 'gap': np.inf, 'site_s': 0.0, 'warm_s': 0.0, 'master_s': 0.0, 'converged': False}
        hist_phi, hist_cost, best_L = [], [], -np.inf
        d = np.full(B, 0.2)                                  # adaptive: per-bundle step on log(nu)
        prev_sign = np.zeros(B)
        delta, since_best = self.delta0, 0                   # polyak: target level
        pid = {i: None for i in range(N)}
        n_lps, feas = 0, np.inf
        try:
            for k in range(self.max_rounds):
                lam = nu * work
                outs, worst = sites.solve_all(lam)
                info['site_s'] += worst
                n_lps += N
                t0 = time.time()
                phi_k = np.zeros((N, B))
                cost_k = 0.0
                for i in range(N):
                    o = outs[i]
                    if o is None:                    # a failed site solve: it takes nothing this round
                        continue
                    cost_k += o[0]
                    phi_k[i] = o[1]
                    pid[i] = o[2]
                g = 1.0 - phi_k.sum(axis=0)
                L = cost_k - float(lam @ phi_k.sum(axis=0)) + float(lam.sum())
                if not np.isfinite(best_L) or L > best_L + 1e-9 * max(abs(best_L), 1.0):
                    best_L, since_best = L, 0
                else:
                    since_best += 1
                # tail average over the last half of the rounds (equal weights)
                hist_phi.append(phi_k)
                hist_cost.append(cost_k)
                h = len(hist_phi) // 2
                phi_avg, cost_avg = np.mean(hist_phi[h:], axis=0), float(np.mean(hist_cost[h:]))
                feas = float(np.abs(1.0 - phi_avg.sum(axis=0)).max())
                gap = (cost_avg - best_L) / max(abs(cost_avg), 1e-9)
                info.update(rounds=k + 1, gap=float(gap))
                info.setdefault('trace', []).append((feas, float(gap)))
                if feas <= self.feas_tol and gap <= self.gap_tol:
                    info['converged'] = True
                    info['master_s'] += time.time() - t0
                    break
                if not np.any(g):
                    info['master_s'] += time.time() - t0
                    continue
                if self.step == 'adaptive':
                    sg = np.sign(g)
                    flip = sg * prev_sign < 0
                    d = np.clip(np.where(flip, 0.5 * d, np.where(sg != 0, 1.2 * d, 0.5 * d)), 1e-4, 1.0)
                    prev_sign = np.where(sg != 0, sg, prev_sign)
                    nu = np.maximum(nu, 1e-12) * np.exp(d * np.clip(g, -1.0, 1.0))   # prices stay positive
                elif self.step == 'polyak':
                    if since_best >= 10:
                        delta, since_best = 0.5 * delta, 0
                    target = best_L + delta * max(abs(best_L), 1.0)
                    gl = g * work                     # supergradient w.r.t. nu (lambda = nu * work)
                    nu = nu + self.theta * max(target - L, 0.0) / float(gl @ gl) * gl
                else:
                    nu = nu + self.alpha0 * scale / np.sqrt(k + 1.0) * g / float(np.abs(g).max())
                info['master_s'] += time.time() - t0
            plans = sites.plans(pid)
            info['wall_s'] = sites.wall
        finally:
            sites.close()
        tot = phi_avg.sum(axis=0)
        info['unrouted'] = float(np.maximum(1.0 - tot, 0.0).sum())
        phi = np.where(tot > 1e-12, phi_avg / np.maximum(tot, 1e-12), 1.0 / N)   # untaken bundle: spread
        info['site_lps'] = n_lps
        info['plans'] = plans
        self.stats.setdefault('sg_feas', []).append(feas)
        self.last_lam.update({b: float(nu[k] * work[k]) for k, b in enumerate(bids)})
        return bids, phi, None, None, info

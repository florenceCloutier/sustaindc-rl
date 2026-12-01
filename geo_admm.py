"""ADMM coordination (sharing form): a master-free, regularized alternative to the Dantzig-Wolfe dual.

Same problem as ForecastDualPolicy / ForecastMPCPolicy (option 1 by default): every 15 min, route this step's real
arrivals plus the forecast future-arrival bundles with routing shares phi[i, b], coupled by sum_i phi[i, b] = 1, each
site i with its own LP f_i(x_i, phi_i) (geo_dual.SitePricing: the same site block as the joint LP and the DW dual).

Sharing ADMM (Boyd et al. 2011, sec. 7.3) with g = indicator{sum_i phi_i = 1}, so z-bar = 1/N in closed form. Round k:
    1. every site, in parallel, solves its LP plus a proximal term on its B shares only (a convex QP):
           (x_i, phi_i)^{k+1} = argmin f_i(x_i, phi_i) + sum_b rho_b / 2 (phi_ib - v_ib)^2,
           v_ib = phi_ib^k - (sum_j phi_jb^k - 1) / N - u_b^k
       i.e. each site moves toward its last answer, corrected by its 1/N part of the bundle's imbalance
    2. the coordinator only averages: u_b += (sum_i phi_ib^{k+1} - 1) / N       (an all-reduce of B numbers)
The price of bundle b (per unit share, as the DW dual's) is lambda_b = -rho_b u_b. The proximal term makes each site's
answer a continuous function of the prices (a site takes a fraction of a bundle, not all or nothing as in the plain
dual / subgradient), which is what lets ADMM converge where the subgradient method oscillates on an LP.

Scaling. rho_b = rho0 x work_b x nu0 (nu0: price per unit work, g CO2 per W x step: the warm-start prices, or the
cheapest site's marginal CO2 now), so rho0 is unit-free: a share deviation of 1 costs about rho0 / 2 times the
bundle's value at the marginal price. Residual balancing per bundle (Boyd sec. 3.4.1): rho_b x2 (u_b / 2) when the
primal residual |sum_i phi_ib - 1| is over mu times the (unit-free) dual residual, /2 in the opposite case.
Stop when max_b |sum_i phi_ib - 1| <= feas_tol and the dual residual <= dual_tol, or after max_rounds.
Routing: the last iterate, normalized per bundle; 'unrouted' is the shortfall before normalizing.

Warm start ('last'): the previous step's prices (u_b = -lambda_b / rho_b) and shares per bundle id.

The site QP is solved with Clarabel (interior point; no warm start): the LP's constraints are built once per site and
coordination, only the B share costs and the diagonal Hessian change between rounds.

stats (the DW dual's keys, so geo_scaling and the plots read them): dw_rounds, dw_gap (here: the final dual residual,
unit-free), dw_site_s, dw_master_s, dw_unrouted, dw_site_lps (site QPs), dw_converged, dw_wall_s; plus admm_feas.
"""
import time

import numpy as np
import scipy.sparse as sp

from geo_dual import SitePricing
from geo_mpc_forecast import CI_MODEL_DIR, ForecastDualPolicy


class SiteQP:
    """One site's pricing LP (SitePricing) + a diagonal proximal term on its shares: a convex QP solved with Clarabel
    (interior point). HiGHS's active-set QP (highspy) was tried first: fast on most solves, but it stalled or failed
    on some (12 s, no solution) after a rho change; Clarabel takes ~0.1 s on every one at n5."""

    def __init__(self, sp_lp):
        import clarabel
        self.cl, self.sp = clarabel, sp_lp
        n = sp_lp.c.size
        self.n, self.iphi = n, sp_lp.iphi
        lo, hi = sp_lp.bounds[:, 0], sp_lp.bounds[:, 1]
        flo, fhi = np.isfinite(lo), np.isfinite(hi)
        I = sp.identity(n, format='csr')
        self.A = sp.vstack([sp_lp.A_eq, sp_lp.A_ub, -I[flo], I[fhi]]).tocsc()
        self.b = np.r_[sp_lp.b_eq, sp_lp.lp.b_ub, -lo[flo], hi[fhi]]
        self.cones = [clarabel.ZeroConeT(sp_lp.A_eq.shape[0]),
                      clarabel.NonnegativeConeT(self.A.shape[0] - sp_lp.A_eq.shape[0])]
        self.settings = clarabel.DefaultSettings()
        self.settings.verbose = False

    def solve(self, rho, v):
        """argmin f(x, phi) + sum rho/2 (phi - v)^2: (site cost f, phi, x) or None."""
        P = sp.csc_matrix((np.asarray(rho, float), (self.iphi, self.iphi)), shape=(self.n, self.n))
        q = self.sp.c.copy()
        q[self.iphi] -= np.asarray(rho) * np.asarray(v)
        sol = self.cl.DefaultSolver(P, q, self.A, self.b, self.cones, self.settings).solve()
        if str(sol.status) not in ('Solved', 'AlmostSolved'):
            return None
        x = np.asarray(sol.x)
        return float(self.sp.c @ x), np.clip(x[self.iphi], 0.0, 1.0), x


# per-coordination state the forked workers inherit (module level: sent by reference)
_ADMM = {}


def _admm_build(i):
    p, geo, groups, bids = _ADMM['p'], _ADMM['geo'], _ADMM['groups'], _ADMM['bids']
    lp = p._site_lp(geo, i, bundle=[groups[b] for b in bids])
    return {'qp': SiteQP(SitePricing(lp, p._ci_for(geo, i, lp), bids)), 'lp': lp, 'x': None}


def _admm_solve(i, obj, arg):
    rho, v = arg
    out = obj['qp'].solve(rho, v)
    if out is None:
        return None
    obj['x'] = out[2]
    return out[0], out[1]


def _admm_plan(i, obj, _):
    if obj['x'] is None:
        return None
    lp = obj['lp']
    return _ADMM['p']._make_plan(lp, obj['x'][:lp.c_obj.size], _ADMM['geo'].t)


class ADMMPolicy(ForecastDualPolicy):
    """ForecastDualPolicy with the Dantzig-Wolfe coordination replaced by sharing ADMM (module docstring)."""

    def __init__(self, ci_model_dir=CI_MODEL_DIR, future_arrivals='step_median_class', warm='last', workers=1,
                 max_rounds=200, rho0=1.0, adapt_rho=True, mu=10.0, feas_tol=1e-3, dual_tol=1e-3, **kw):
        if warm not in ('none', 'last'):
            raise ValueError("ADMM supports warm='none' or 'last'")
        ForecastDualPolicy.__init__(self, ci_model_dir=ci_model_dir, future_arrivals=future_arrivals, warm=warm,
                                    workers=workers, max_rounds=max_rounds, **kw)
        self.rho0, self.adapt_rho, self.mu = float(rho0), bool(adapt_rho), float(mu)
        self.feas_tol, self.dual_tol = float(feas_tol), float(dual_tol)
        self.last_phi_by_bid = {}

    def _price_scale(self, geo):
        t = geo.t
        K = self.lines[0].shape[2]
        nu = [self._ci_window(i, t, 1)[0] * self.lines[0][i, t, K // 2] / geo.cap_w[i] for i in range(geo.n_sites)]
        return float(max(min(nu), 1e-9))

    def coordinate(self, geo, groups):
        from geo_parallel import SiteWorkers, max_time
        N, bids = geo.n_sites, list(groups)
        B = len(bids)
        work = np.array([groups[b]['work'] for b in bids], dtype=float)
        nu0 = np.full(B, self._price_scale(geo))
        lam0 = self._fill({b: self.last_lam[b] for b in bids if b in self.last_lam}, bids) \
            if self.warm == 'last' else None
        if lam0 is not None:
            nu0 = np.maximum(lam0 / work, 1e-9)
        unit = work * nu0                       # value of a whole bundle at the marginal price
        rho = self.rho0 * unit
        u = -lam0 / rho if lam0 is not None else np.zeros(B)
        phi = np.full((N, B), 1.0 / N)
        if self.warm == 'last':
            for k, b in enumerate(bids):
                if b in self.last_phi_by_bid and len(self.last_phi_by_bid[b]) == N:
                    phi[:, k] = self.last_phi_by_bid[b]
        _ADMM.update(p=self, geo=geo, groups=groups, bids=bids)
        info = {'rounds': 0, 'gap': np.inf, 'site_s': 0.0, 'warm_s': 0.0, 'master_s': 0.0, 'converged': False,
                'wall_s': 0.0, 'trace': []}
        n_qps, feas, dres = 0, np.inf, np.inf
        with SiteWorkers(self.workers, range(N), _admm_build) as W:
            for k in range(self.max_rounds):
                tot = phi.sum(axis=0)
                v = phi - (tot - 1.0) / N - u                              # (N, B)
                t0 = time.time()
                r = W.call(_admm_solve, {i: (rho, v[i]) for i in range(N)})
                info['wall_s'] += time.time() - t0
                info['site_s'] += max_time(r)
                n_qps += N
                t0 = time.time()
                new = phi.copy()
                for i, (out, _) in r.items():
                    if out is not None:                                    # a failed QP: keep its last answer
                        new[i] = out[1]
                tot_new = new.sum(axis=0)
                u = u + (tot_new - 1.0) / N
                # residuals (unit-free): primal = bundle imbalance; dual = rho x the change of the centred shares,
                # over the bundle's value (Boyd's s for sharing, per bundle)
                d = (new - phi) - (tot_new - tot) / N
                s = rho * np.sqrt((d ** 2).sum(axis=0)) / unit
                prim = np.abs(tot_new - 1.0)
                phi = new
                feas, dres = float(prim.max()), float(s.max())
                info['rounds'] = k + 1
                info['trace'].append((feas, dres))
                if feas <= self.feas_tol and dres <= self.dual_tol:
                    info['converged'] = True
                    info['master_s'] += time.time() - t0
                    break
                if self.adapt_rho:
                    up, down = prim > self.mu * s, s > self.mu * prim
                    rho = np.where(up, 2 * rho, np.where(down, rho / 2, rho))
                    u = np.where(up, u / 2, np.where(down, 2 * u, u))
                info['master_s'] += time.time() - t0
            info['plans'] = {i: p for i, (p, _) in W.call(_admm_plan).items()}
        info['gap'] = dres
        tot = phi.sum(axis=0)
        info['unrouted'] = float(np.maximum(1.0 - tot, 0.0).sum())
        phi = np.where(tot > 1e-12, phi / np.maximum(tot, 1e-12), 1.0 / N)
        info['site_lps'] = n_qps
        self.stats.setdefault('admm_feas', []).append(feas)
        lam = -rho * u
        self.last_lam.update({b: float(lam[k]) for k, b in enumerate(bids)})
        self.last_phi_by_bid = {b: phi[:, k].copy() for k, b in enumerate(bids)}
        return bids, phi, None, None, info

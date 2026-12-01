/* Dantzig-Wolfe price coordination on a toy instance, mirroring geo_dual.py (DualPolicy.coordinate).
 *
 * Sites own their LP (here: a capacity with a congestion knee and a per-bundle unit cost); the coordinator only
 * sees the plans sites propose. Each round: master LP over the proposals -> prices (lambda_b per bundle, sigma_i
 * per site) -> every site solves its pricing problem -> proposals with negative reduced cost join the master.
 * Units: work in MWh, cost in kg CO2. lambda_b is per whole bundle (a share phi_b in [0,1]), as in geo_dual.py.
 */
(function (root) {
  'use strict';

  /* Dense primal simplex, min c.x s.t. A x = b (b >= 0), x >= 0, starting from basis `basis` (columns forming an
   * identity). Bland's rule. Returns {x, obj, y} with y = c_B B^-1 (the duals, as scipy's eqlin.marginals). */
  function simplex(c, A, b, basis) {
    const m = A.length, n = c.length;
    basis = basis.slice();
    for (let it = 0; it < 500; it++) {
      const Bm = basis.map(j => A.map(row => row[j]));            // Bm[k] = column basis[k]
      const Binv = invert(transpose(Bm));
      const cB = basis.map(j => c[j]);
      const y = new Array(m).fill(0);
      for (let i = 0; i < m; i++) for (let k = 0; k < m; k++) y[i] += cB[k] * Binv[k][i];
      let enter = -1;
      for (let j = 0; j < n; j++) {
        if (basis.includes(j)) continue;
        let rc = c[j];
        for (let i = 0; i < m; i++) rc -= y[i] * A[i][j];
        if (rc < -1e-9 * Math.max(1, Math.abs(c[j]))) { enter = j; break; }
      }
      const xB = matvec(Binv, b);
      if (enter < 0) {
        const x = new Array(n).fill(0);
        basis.forEach((j, k) => { x[j] = Math.max(0, xB[k]); });
        return { x, obj: c.reduce((s, cj, j) => s + cj * x[j], 0), y };
      }
      const d = matvec(Binv, A.map(row => row[enter]));
      let leave = -1, best = Infinity;
      for (let k = 0; k < m; k++) {
        if (d[k] > 1e-12) {
          const r = xB[k] / d[k];
          if (r < best - 1e-12 || (Math.abs(r - best) <= 1e-12 && basis[k] < basis[leave])) { best = r; leave = k; }
        }
      }
      if (leave < 0) throw new Error('unbounded');
      basis[leave] = enter;
    }
    throw new Error('simplex did not converge');
  }

  function transpose(M) { return M[0].map((_, j) => M.map(r => r[j])); }
  function matvec(M, v) { return M.map(r => r.reduce((s, a, j) => s + a * v[j], 0)); }
  function invert(M) {
    const n = M.length, A = M.map((r, i) => r.concat(Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))));
    for (let col = 0; col < n; col++) {
      let p = col;
      for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[p][col])) p = r;
      [A[col], A[p]] = [A[p], A[col]];
      const pv = A[col][col];
      for (let j = 0; j < 2 * n; j++) A[col][j] /= pv;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = A[r][col];
        if (f) for (let j = 0; j < 2 * n; j++) A[r][j] -= f * A[col][j];
      }
    }
    return A.map(r => r.slice(n));
  }

  /* Site pricing problem at prices lam (per bundle): max sum_b lam_b phi_b - cost_i(phi), i.e.
   * min cost_i(phi) - lam.phi. cost_i: work of bundle b costs r_ib per MWh; above `knee` MWh of total work, every
   * MWh costs `extra` more; total work <= cap. Exact by greed: a MWh of bundle b earns lam_b/w_b - r_ib, the
   * site's MWh come in two tiers (cheap up to the knee, dear after), so fill the best-earning bundle first. */
  function sitePricing(site, bundles, lam) {
    const B = bundles.length;
    const margin = bundles.map((bd, b) => lam[b] / bd.work - site.rate[b]);
    const order = [...Array(B).keys()].sort((p, q) => margin[q] - margin[p] || p - q);
    const tiers = [{ size: site.knee, add: 0 }, { size: site.cap - site.knee, add: site.extra }];
    const mwh = new Array(B).fill(0);
    const byTier = bundles.map(() => [0, 0]);
    let t = 0, left = tiers[0].size;
    for (const b of order) {
      let need = bundles[b].work;
      while (need > 1e-12 && t < tiers.length) {
        if (margin[b] - tiers[t].add <= 1e-12) break;          // not worth it at this tier (nor any later one)
        const take = Math.min(need, left);
        mwh[b] += take; byTier[b][t] += take; need -= take; left -= take;
        if (left <= 1e-12) { t++; left = t < tiers.length ? tiers[t].size : 0; }
      }
    }
    const phi = mwh.map((v, b) => v / bundles[b].work);
    const cost = siteCost(site, mwh);
    return { cost, phi, mwh, byTier };
  }

  function siteCost(site, mwh) {
    const total = mwh.reduce((s, v) => s + v, 0);
    return mwh.reduce((s, v, b) => s + v * site.rate[b], 0) + site.extra * Math.max(0, total - site.knee);
  }

  /* Master LP over the proposals. cols[i] = [{cost, phi}], unrouted work of bundle b costs M. */
  function master(cols, B, M) {
    const N = cols.length;
    const c = [], A = Array.from({ length: N + B }, () => []);
    const owner = [];
    cols.forEach((cs, i) => cs.forEach((p, k) => {
      c.push(p.cost);
      for (let r = 0; r < N; r++) A[r].push(r === i ? 1 : 0);
      for (let b = 0; b < B; b++) A[N + b].push(p.phi[b]);
      owner.push([i, k]);
    }));
    for (let b = 0; b < B; b++) {
      c.push(M);
      for (let r = 0; r < N + B; r++) A[r].push(r === N + b ? 1 : 0);
    }
    // starting basis: each site's first proposal ("take nothing", phi = 0) and the unrouted slacks
    const start = [];
    let k = 0;
    cols.forEach(cs => { start.push(k); k += cs.length; });
    for (let b = 0; b < B; b++) start.push(k + b);
    const res = simplex(c, A, new Array(N + B).fill(1), start);
    const mu = cols.map(cs => cs.map(() => 0));
    owner.forEach(([i, kk], j) => { mu[i][kk] = res.x[j]; });
    const unrouted = res.x.slice(res.x.length - B);
    return { value: res.obj, sigma: res.y.slice(0, N), lam: res.y.slice(N), mu, unrouted };
  }

  /* Run dual (Dantzig-Wolfe) and record every round. warmLam: optional seed prices (the previous hour's). */
  function runDual(inst, { warmLam = null, maxRounds = 40, gapTol = 1e-4 } = {}) {
    const { sites, bundles } = inst;
    const N = sites.length, B = bundles.length;
    const nothing = { cost: 0, phi: new Array(B).fill(0), mwh: new Array(B).fill(0), byTier: bundles.map(() => [0, 0]), seed: 'nothing' };
    const cols = sites.map(() => [nothing]);
    if (warmLam) sites.forEach((s, i) => {
      const p = sitePricing(s, bundles, warmLam);
      if (p.phi.some(v => v > 1e-9)) cols[i].push(Object.assign(p, { seed: 'warm' }));
    });
    // unrouted work must cost more than any site's dearest way of taking it
    const M = 10 * Math.max(...sites.map(s => bundles.reduce((t, bd, b) => t + bd.work * (s.rate[b] + s.extra), 0)));
    const rounds = [];
    let converged = false, m = null;
    for (let r = 0; r < maxRounds; r++) {
      m = master(cols, B, M);
      const answers = sites.map((s, i) => {
        const p = sitePricing(s, bundles, m.lam);
        const value = p.phi.reduce((t, v, b) => t + v * m.lam[b], 0);
        const red = p.cost - value - m.sigma[i];
        const accepted = red < -1e-7 * Math.max(1, Math.abs(p.cost));
        return Object.assign(p, { red, accepted, value });
      });
      const redSum = answers.reduce((t, a) => t + Math.min(0, a.red), 0);
      const lower = m.value + redSum;
      const gap = -redSum / Math.max(Math.abs(m.value), 1e-9);
      const nProp = cols.map(cs => cs.length);
      answers.forEach((a, i) => { if (a.accepted) cols[i].push(Object.assign({}, a, { round: r + 1 })); });
      const added = answers.filter(a => a.accepted).length;
      rounds.push({ master: m, answers, lower, gap, nProp, added });
      if (added === 0 || gap <= gapTol) { converged = true; break; }
    }
    if (!converged) m = master(cols, B, M);
    const final = master(cols, B, M);
    const share = cols.map((cs, i) => bundles.map((_, b) => cs.reduce((t, p, k) => t + final.mu[i][k] * p.phi[b], 0)));
    return { rounds, cols, final, share, M, converged };
  }

  /* The joint LP a central solver would solve (B1 in geo_mpc.py), for reference: same costs, every site and
   * bundle at once. Variables: MWh of bundle b at site i in tier t; slacks for the tier capacities. */
  function jointOptimum(inst) {
    const { sites, bundles } = inst;
    const N = sites.length, B = bundles.length;
    const vars = [];
    sites.forEach((s, i) => [[s.knee, 0], [s.cap - s.knee, s.extra]].forEach(([size, add], t) =>
      bundles.forEach((_, b) => vars.push({ i, t, b, cost: s.rate[b] + add }))));
    const nv = vars.length, nTier = N * 2, rows = B + nTier;
    const Mbig = 1e7;
    const c = vars.map(v => v.cost).concat(new Array(nTier).fill(0), new Array(B).fill(Mbig));
    const A = Array.from({ length: rows }, () => new Array(c.length).fill(0));
    const rhs = [];
    bundles.forEach((bd, b) => { rhs.push(bd.work); A[b][nv + nTier + b] = 1; });
    sites.forEach((s, i) => [s.knee, s.cap - s.knee].forEach((size, t) => {
      const r = B + 2 * i + t;
      rhs.push(size); A[r][nv + 2 * i + t] = 1;
    }));
    vars.forEach((v, j) => { A[v.b][j] = 1; A[B + 2 * v.i + v.t][j] = 1; });
    const basis = [...Array(B).keys()].map(b => nv + nTier + b).concat([...Array(nTier).keys()].map(k => nv + k));
    // row order of the identity: bundle rows first (artificials), then tier rows (slacks)
    const res = simplex(c, A, rhs, basis);
    const mwh = sites.map(() => new Array(B).fill(0));
    vars.forEach((v, j) => { mwh[v.i][v.b] += res.x[j]; });
    return { value: res.obj, mwh };
  }

  const api = { simplex, sitePricing, siteCost, master, runDual, jointOptimum };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DualEngine = api;
})(this);

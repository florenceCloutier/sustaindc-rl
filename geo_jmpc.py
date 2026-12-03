"""jmpc: job-level MPC site controller for GeoJobsDC(routing='site_queue') (geo_jobs.py), built from the machinery of
the single-data-center MPCPolicy (mpc_value.py), which is imported and not modified.

Each site runs its own controller every 15-minute step, after the router has placed this step's arrivals:

  1. Decision per queued job: start now or wait. Over the horizon of H steps this is the job's start offset in
     [0, min(latest start, H - 1)], or H ("after the horizon") when its latest start is at or past the horizon end.
  2. Search: cross-entropy method (CEM) with one categorical distribution per queued job over its allowed offsets,
     exactly as MPCPolicy.plan_ls does for its action sequences: `samples` candidates per iteration, `iters`
     iterations, the elite fraction refits each distribution (smoothed). The first iteration includes the seeded
     schedules start-all-now, all-at-latest-start and the previous plan shifted by one step; when a previous plan
     exists, each job's initial distribution puts 0.8 on its previous choice (as plan_ls). Jobs are not grouped.
     Optional (off by default, for an ablation): a fourth seed with every job at its lowest-forecast-CI offset.
  3. Feasibility repair of each sample, step by step, with GeoJobsDC's own start rule: the jobs a schedule starts at
     step k are tried in earliest latest-start order and each starts if it fits under the site's capacity cap
     (committed load counted on whole steps, as GeoJobsDC checks it); a job that does not fit moves to step k + 1 (or
     after the horizon), later smaller jobs may still start. Jobs never start after their latest start by choice (the
     allowed offsets end there), matching GeoJobsDC's force-start of due jobs.
  4. Scoring: utilization over the horizon = running jobs' remaining load + the started jobs (full duration,
     non-preemptive, partial last step as GeoJobsDC computes it) + expected load of work not routed yet (below).
     Site energy = MPCPolicy's quadratic energy model (energy_coefficients at the cooling setpoint); the battery is
     planned against that load by an exact batched version of MPCPolicy.plan_bat (same grid, transitions and
     terminal value, vectorized over the candidates; tests/verify_jmpc.py checks it against plan_bat). Cost (kg) =
     horizon CO2 + battery DP cost + terminal cost.
  5. Terminal cost (pluggable, `value`): `naive` charges the work left at the horizon end, i.e. the load-steps of
     started jobs past the horizon plus the full load-steps of jobs not started, at their marginal energy at the
     plan's last-step utilization x the past day's mean CI; stored battery energy is valued at that CI (MPCPolicy's
     naive battery value). `none`: zero. When the horizon reaches the end of the episode, the job term is the same and
     the battery's energy left has no value (as MPCPolicy). A learned value can subclass JobValue later.
  6. Execution: start the jobs the best schedule starts now (through the scheduler interface, in earliest latest-
     start order), apply the battery action of the exact MPCPolicy.plan_bat on the best schedule's load, move the CRAC
     setpoint to `dc_setpoint` (15 C default, +-1 C per step, then hold, as MPCPolicy) and send the load-shifting no-op
     (sdc_eval.constants.NOOP['agent_ls']).

Forecasts:
  * CI: as MPCPolicy (`realistic`: the current value + the env's 8-step forecast, then yesterday's profile anchored on
    the last known value; `perfect`: the truth), or `model`: the measured current value, then the median of the
    region's trained direct CI forecaster fed with the CI observed so far (forecast/quantile.py, the same forecaster
    and call as geo_mpc_forecast.ForecastInputs._ci_window, so jmpc sees what the forecast-only planners see). The
    past day's CI window for the terminal as MPCPolicy (observed data in every mode).
  * Expected arrivals (`arrivals`):
      yesterday (default)  load at step t+k-96 of the jobs routed to this site that arrived after step t-96 (i.e.
                           yesterday's load from work that was not known at the corresponding time yesterday), from
                           the episode's job records;
                           day 1 (t < 96): max(0, m - known load at k), with m the site's mean realized utilization so
                           far in the episode (target_util for the first FALLBACK_STEPS steps) and known load = running
                           jobs + queued jobs started now.
      fc:<mode>            the fleet workload forecaster of the forecast-only planners (forecast/arrival_bundles.py
                           ForecastBundles, <mode> = step_median, median, q90, q<NN>, ...): its bundles for the next
                           hours (job powers, durations, release steps) give the fleet's expected load from future
                           arrivals at each step of the horizon; site i expects the share of it that the router has
                           sent to i so far in the episode (by work; capacity share before any routing), over its
                           capacity. The forecaster refuses targets on its training days (ValueError).
      none                 no expected arrivals.
    Expected arrivals add to the energy / battery load only; they do not take capacity in the repair (they are not
    scheduled by this controller).

Logged per site and step (self.log, LOG_COLUMNS): number of queued jobs, best seeded cost, best cost (CEM
improvement = seeded - best, >= 0), planning time, the best seeded plan (prev | now | latest | min_ci; 'empty' with no
queue) and the winner (the best seed, or 'cem' when the search beat every seed by more than 1e-9 kg).

Spec (geo_scaling.py: <router>+jmpc, --jmpc 'H=16,samples=256,...'): keys H (16), value (naive|none), forecast
(realistic|perfect|model), dc_setpoint (15), samples (256), iters (3), arrivals (yesterday|none|fc:<mode>),
ci_seed (0|1).
"""
import time

import numpy as np

from baseline_policies import DAY, setpoint_action
from mpc_value import (KNOWN_CI_STEPS, MPCPolicy, NaiveValue, blend_forecast, energy_coefficients, energy_kwh,
                       pv_setup)
from sdc_eval.constants import NOOP

LOG_COLUMNS = ('t', 'site', 'n_queued', 'seeded_cost_kg', 'best_cost_kg', 'plan_s', 'best_seed', 'winner')
FALLBACK_STEPS = 4      # day-1 expected arrivals: target_util for the first hour, then the mean realized load


# ---------------------------------------------------------------------------------------------------------------------
# Terminal values
# ---------------------------------------------------------------------------------------------------------------------
class JobValue:
    """Terminal value interface: jobs(load_steps, u_end, coef, ci_win) -> kg per candidate, for the work left at the
    horizon end (load-steps, fraction of site capacity x steps); bat(usable, ci_win, eff_discharge) -> kg (<= 0) for
    the usable stored energy (MWh) on the battery DP grid."""
    name = 'none'

    def jobs(self, load_steps, u_end, coef, ci_win):
        return np.zeros(len(load_steps))

    def bat(self, usable, ci_win, eff_discharge):
        return np.zeros(len(usable))


class NaiveJobValue(JobValue):
    """Work left runs later at its marginal energy (at the plan's last-step utilization) x the past day's mean CI;
    stored energy displaces grid energy at that CI (MPCPolicy's naive battery value, mpc_value.NaiveValue)."""
    name = 'naive'
    _bat = NaiveValue()

    def jobs(self, load_steps, u_end, coef, ci_win):
        return load_steps * (coef[1] + 2 * coef[2] * u_end) * ci_win.mean() / 1e3

    def bat(self, usable, ci_win, eff_discharge):
        return self._bat.bat(usable, None, ci_win, eff_discharge)


def make_job_value(spec):
    if spec in (None, '', 'none'):
        return JobValue()
    if spec == 'naive':
        return NaiveJobValue()
    raise ValueError(f'Unknown jmpc value {spec!r}: naive or none (learned values are not implemented)')


# ---------------------------------------------------------------------------------------------------------------------
# Batched battery DP (exact replica of MPCPolicy.plan_bat without PV, vectorized over candidate loads)
# ---------------------------------------------------------------------------------------------------------------------
def _interp_rows(x, g0, dg, v):
    """np.interp(x[s], grid, v[s]) for every row s, on the uniform grid g0 + dg * arange(G) (ends clamped)."""
    G = v.shape[1]
    pos = (x - g0) / dg
    j = np.clip(np.floor(pos), 0, G - 2).astype(np.intp)
    w = np.clip(pos - j, 0.0, 1.0)
    lo = np.take_along_axis(v, j, axis=1)
    hi = np.take_along_axis(v, j + 1, axis=1)
    return lo + w * (hi - lo)


def batched_bat_cost(stored, battery, ci, load_mwh, terminal, n_grid=101, return_action=False):
    """For each candidate s, the optimal cost of MPCPolicy.plan_bat's DP (PV off) from the current stored energy:
    min over battery plans of sum_k CI_k x (battery's grid energy change, MWh) + terminal(stored energy at the horizon
    end). Same grid, transitions (baseline_policies.battery_transition) and interpolation; vectorized over the
    candidates' loads. load_mwh: (S, H) DC energy per step. Returns (S,) kg (CI g/kWh x MWh = kg), and with
    return_action also each candidate's first battery action (0 charge, 1 discharge, 2 idle; ties to the first, as
    plan_bat)."""
    S, H = load_mwh.shape
    cap = battery.capacity
    grid = np.linspace(battery.soc_min * cap, battery.soc_max * cap, n_grid)
    g0, dg = grid[0], grid[1] - grid[0]
    floor = battery.soc_min * cap
    draw = battery.charge_limit(grid, 0.25)           # charge: grid draw, independent of the load
    nxt_ch = np.broadcast_to(grid + draw * battery.eff_charge, (S, n_grid))
    dlim = battery.discharge_limit(grid, 0.25)
    nxt_idle = np.broadcast_to(grid, (S, n_grid))
    v = np.repeat(np.asarray(terminal(grid), float)[None], S, axis=0)
    for k in range(H - 1, 0, -1):
        out = np.minimum(dlim[None, :], load_mwh[:, k:k + 1])
        nxt_dis = np.maximum(grid[None, :] - out / battery.eff_discharge, floor)
        v_ch = ci[k] * draw[None, :] + _interp_rows(nxt_ch, g0, dg, v)
        v_dis = -ci[k] * out + _interp_rows(nxt_dis, g0, dg, v)
        v_idle = _interp_rows(nxt_idle, g0, dg, v)
        v = np.minimum(np.minimum(v_ch, v_dis), v_idle)
    s0 = np.array([float(stored)])
    d0 = float(battery.charge_limit(s0, 0.25)[0])
    out0 = np.minimum(float(battery.discharge_limit(s0, 0.25)[0]), load_mwh[:, :1])
    x_ch = np.full((S, 1), float(stored) + d0 * battery.eff_charge)
    x_dis = np.maximum(float(stored) - out0 / battery.eff_discharge, floor)
    x_idle = np.full((S, 1), float(stored))
    c_ch = ci[0] * d0 + _interp_rows(x_ch, g0, dg, v)[:, 0]
    c_dis = (-ci[0] * out0 + _interp_rows(x_dis, g0, dg, v))[:, 0]
    c_idle = _interp_rows(x_idle, g0, dg, v)[:, 0]
    c = np.stack([c_ch, c_dis, c_idle], axis=1)
    return (c.min(axis=1), c.argmin(axis=1)) if return_action else c.min(axis=1)


def fit_in_order(cand, size, room):
    """GeoJobsDC's start rule, vectorized over rows: go through the candidate jobs in order (earliest latest start
    first) and start each one whose size still fits in the room left (a job that does not fit is skipped, later
    smaller ones may still start). cand (S, n) bool, size (n,), room (S,). Returns the accepted mask (S, n).
    Each pass drops the jobs larger than the room left (room only shrinks, so the sequential rule rejects them too)
    and accepts the longest prefix of the rest that fits; the first job of the remainder is then too large, so the
    next pass continues after it, exactly as the sequential rule."""
    cand = cand.copy()
    acc = np.zeros_like(cand)
    room = np.asarray(room, float).copy()
    while True:
        cand &= size[None, :] <= room[:, None] + 1e-12
        if not cand.any():
            return acc
        cum = np.cumsum(np.where(cand, size[None, :], 0.0), axis=1)
        new = cand & (cum <= room[:, None] + 1e-12)
        acc |= new
        cand &= ~new
        room -= np.where(new, size[None, :], 0.0).sum(axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------------------------------------------------
class JobSiteMPC:
    """Per-site job-level MPC for every site of a GeoJobsDC (site_queue). reset(geo, seed); starts(geo) -> per-site
    lists of queued jobs to start now (plans every site, call once per step after routing); site_actions(geo) -> the
    planned site actions of this step."""

    def __init__(self, H=16, value='naive', forecast='realistic', dc_setpoint=15.0, samples=None, iters=None,
                 elite_frac=None, smoothing=None, bat_grid=None, arrivals='yesterday', ci_seed=False):
        # CEM / battery settings left at None take the single-site MPCPolicy's defaults (256 samples, 3 iterations,
        # elite fraction 0.1, smoothing 0.7, battery grid 101)
        d = MPCPolicy()
        self.H, self.forecast, self.dc_setpoint = int(H), forecast, float(dc_setpoint)
        self.value = make_job_value(value) if isinstance(value, (str, type(None))) else value
        self.samples = int(d.samples if samples is None else samples)
        self.iters = int(d.iters if iters is None else iters)
        self.n_elite = max(2, int((d.n_elite / d.samples if elite_frac is None else elite_frac) * self.samples))
        self.smoothing = float(d.smoothing if smoothing is None else smoothing)
        self.bat_grid = int(d.bat_grid if bat_grid is None else bat_grid)
        if arrivals not in ('yesterday', 'none') and not arrivals.startswith('fc:'):
            raise ValueError(f'arrivals must be yesterday, none or fc:<mode>, got {arrivals!r}')
        if forecast not in ('realistic', 'perfect', 'model'):
            raise ValueError(f'forecast must be realistic, perfect or model, got {forecast!r}')
        self.arrivals, self.ci_seed = arrivals, bool(int(ci_seed)) if not isinstance(ci_seed, bool) else ci_seed
        # plan_bat reads only the CI it is given (this controller's forecast), not the planner's forecast mode
        self._bat_planner = MPCPolicy(H=self.H, value='naive', forecast='realistic' if forecast == 'model' else forecast,
                                      dc_setpoint=dc_setpoint, bat_grid=self.bat_grid)
        self.future = None
        if self.arrivals.startswith('fc:'):
            from forecast.arrival_bundles import ForecastBundles
            self.future = ForecastBundles(self.arrivals[3:])

    def describe(self):
        return (f'jmpc(H={self.H}, value={self.value.name}, forecast={self.forecast}, setpoint={self.dc_setpoint}, '
                f'samples={self.samples}, iters={self.iters}, arrivals={self.arrivals}, ci_seed={int(self.ci_seed)})')

    def reset(self, geo, seed=0):
        self.rng = np.random.default_rng(seed)
        self.prev = [dict() for _ in range(geo.n_sites)]    # per site: job -> planned absolute start step
        self.bat_action = [NOOP['agent_bat']] * geo.n_sites
        self.last_plan = [None] * geo.n_sites               # per site: the chosen plan of the latest step (tests)
        self.log = []        # (t, site, n_queued, seeded_cost, best_cost, plan_s, best_seed, winner): LOG_COLUMNS
        self.target_util = float(geo.job_cfg['target_util'])
        for s in geo.sites:
            if pv_setup(s)[0] != 'off':
                raise NotImplementedError('jmpc plans the battery without on-site PV (DCcluster-Opt sites have none)')
        if self.forecast == 'model':
            import os
            from forecast.quantile import SeriesQuantileModel
            from geo_mpc_forecast import CI_MODEL_DIR
            models = {}
            self.ci_models = []
            for cfg in geo.site_configs:
                region = cfg['location'].split(':')[1]
                if region not in models:
                    models[region] = SeriesQuantileModel.load(os.path.join(CI_MODEL_DIR, f'{region}_direct.npz'))
                self.ci_models.append(models[region])
        if self.future is not None:
            self.future.reset(geo)
        self._fleet = (None, None)                          # (t, fleet expected load from future arrivals, W)

    # -- forecasts -------------------------------------------------------------------------------------------------
    def _ci(self, sdc, horizon, i=None):
        t, series = sdc.ci_m.time_step, sdc.ci_m.carbon_smooth
        if self.forecast == 'perfect':
            ci = np.array(series[t:t + horizon], dtype=float)
        elif self.forecast == 'model':
            y = np.asarray(series, dtype=float)
            m = self.ci_models[i]
            norm = float(m.extra['norm'])
            ci = np.empty(horizon)
            ci[0] = y[t]                                     # measured now
            if horizon > 1:
                ci[1:] = m.forecast(y[:t + 1] / norm, t, horizon - 1, q=0.5) * norm   # past only
        else:
            ci = blend_forecast(series, t, horizon, min(horizon, 1 + KNOWN_CI_STEPS))
        past = np.asarray(series[t - DAY:t], float)
        return ci, np.concatenate([past, ci])[-DAY:]

    def expected_arrivals(self, geo, i, horizon, known):
        """Expected utilization at site i over the next `horizon` steps from work not routed yet (module docstring).
        known: (horizon,) load of running jobs + queued jobs started now (day-1 fallback only)."""
        if self.arrivals == 'none':
            return np.zeros(horizon)
        t = geo.t
        if self.future is not None:
            return self._forecast_arrivals(geo, i, horizon)
        if t < DAY:
            hist = np.asarray(geo.util_history)
            m = self.target_util if t < FALLBACK_STEPS or not len(hist) else float(hist[:, i].mean())
            return np.maximum(m - known, 0.0)
        tau = t - DAY + np.arange(horizon)               # yesterday's steps
        a0 = int(np.searchsorted(geo.arrival, t - DAY, side='right'))
        a1 = int(np.searchsorted(geo.arrival, tau[-1], side='right'))
        j = np.arange(a0, a1)
        j = j[(geo.site[j] == i) & (geo.start_step[j] >= 0)]
        if not len(j):
            return np.zeros(horizon)
        st, en = geo.start_step[j][:, None], geo.end_step[j][:, None]
        run = (st <= tau[None, :]) & (geo.arrival[j][:, None] <= tau[None, :])
        frac = np.where(run, np.clip(en - tau[None, :], 0.0, 1.0), 0.0)
        return (geo.size[j, i][:, None] * frac).sum(0)

    def _fleet_future_load(self, geo, horizon):
        """(horizon,) fleet load (W) at steps t .. t + horizon - 1 from the work the forecaster expects to arrive after
        this step (one computation per step, shared by the sites)."""
        t = geo.t
        if self._fleet[0] == t and len(self._fleet[1]) >= horizon:
            return self._fleet[1][:horizon]
        self.future.observe(geo, t)
        k = np.arange(horizon)[None, :]
        load = np.zeros(horizon)
        for b in self.future.bundles(geo, t, 0).values():
            rel, p, d = b['release'][:, None], b['power_w'][:, None], b['dur'][:, None]
            load += (p * np.where(k >= rel, np.clip(d - (k - rel), 0.0, 1.0), 0.0)).sum(0)
        self._fleet = (t, load)
        return load

    def _forecast_arrivals(self, geo, i, horizon):
        """Site i's expected utilization from future arrivals (arrivals='fc:<mode>', module docstring)."""
        n = int(np.searchsorted(geo.arrival, geo.t, side='right'))
        j = np.arange(n)
        j = j[geo.site[j] >= 0]
        work = geo.power_w[j] * geo.dur[j]
        if len(j) and work.sum() > 0:
            share = float(work[geo.site[j] == i].sum() / work.sum())
        else:
            share = float(geo.cap_w[i] / geo.cap_w.sum())
        return share * self._fleet_future_load(geo, horizon) / float(geo.cap_w[i])

    # -- planning one site -------------------------------------------------------------------------------------------
    def plan_site(self, geo, i):
        t0 = time.time()
        t, sdc = geo.t, geo.sites[i]
        remaining = int(geo.horizon - t)
        Hh = max(1, min(self.H, remaining))
        at_end = remaining <= self.H
        ci, ci_win = self._ci(sdc, Hh, i)
        coef = energy_coefficients(sdc, self.dc_setpoint)
        battery = sdc.bat_env.battery
        floor = battery.soc_min * battery.capacity
        k_idx = np.arange(Hh)
        tau = t + k_idx

        run = geo.running(i)
        size_r = geo.size[run, i]
        end_r = geo.end_step[run]
        R_util = (size_r[:, None] * np.clip(end_r[:, None] - tau[None, :], 0.0, 1.0)).sum(0)
        R_occ = (size_r[:, None] * (end_r[:, None] > tau[None, :])).sum(0)
        R_tail = float((size_r * np.maximum(end_r - (t + Hh), 0.0)).sum())

        q = geo.queue(i)                                      # earliest latest-start first
        nq = len(q)
        size_q = geo.size[q, i] if nq else np.zeros(0)
        dur_q = geo.dur[q]
        last = np.clip(np.floor(geo.latest_start[q] - t + 1e-9).astype(np.int64), 0, None)
        n_choice = np.where(last >= Hh, Hh + 1, np.minimum(last, Hh - 1) + 1)   # offsets 0..n_choice-1 (Hh = after)
        known = R_util + ((size_q[:, None] * np.clip(dur_q[:, None] - k_idx[None, :], 0.0, 1.0)).sum(0) if nq else 0.0)
        A = self.expected_arrivals(geo, i, Hh, known)

        if at_end:
            def bat_terminal(grid):
                return np.zeros(len(grid))
        else:
            def bat_terminal(grid):
                return self.value.bat(grid - floor, ci_win, battery.eff_discharge)

        # per-job profiles for a start at offset c (c = 0..Hh-1): utilization and occupancy over the horizon, tail
        off = k_idx[None, None, :] - k_idx[None, :, None]                         # (1, c, k): k - c
        if nq:
            rel = dur_q[:, None, None] - off                                       # (nq, c, k)
            U_prof = size_q[:, None, None] * np.where(off >= 0, np.clip(rel, 0.0, 1.0), 0.0)
            O_prof = size_q[:, None, None] * ((off >= 0) & (rel > 0))
            tail = size_q[:, None] * np.maximum(dur_q[:, None] - (Hh - k_idx[None, :]), 0.0)   # (nq, c)
            full = size_q * dur_q
        else:
            U_prof = O_prof = np.zeros((0, Hh, Hh))
            tail, full = np.zeros((0, Hh)), np.zeros(0)

        def evaluate(choice):
            """choice (S, nq) -> repaired choice, cost (S,), utilization (S, Hh), occupancy (S, Hh)."""
            S = len(choice)
            ch = choice.copy()
            occ = np.repeat(R_occ[None], S, axis=0)
            util = np.repeat((R_util + A)[None], S, axis=0)
            left = np.full(S, R_tail)
            for c in range(Hh):
                m = ch == c
                if not m.any():
                    continue
                acc = fit_in_order(m, size_q, geo.cap - occ[:, c])
                ch[m & ~acc] = c + 1                                               # jobs that do not fit move on
                if acc.any():
                    af = acc.astype(float)
                    occ += af @ O_prof[:, c, :]
                    util += af @ U_prof[:, c, :]
                    left += af @ tail[:, c]
            left += np.where(ch >= Hh, full[None, :], 0.0).sum(1)                  # not started within the horizon
            e = energy_kwh(coef, util)                                              # kWh per step
            cost = (e * ci[None, :]).sum(1) / 1e3
            cost += self.value.jobs(left, util[:, -1], coef, ci_win)
            cost += batched_bat_cost(float(battery.current_load), battery, ci, e / 1e3, bat_terminal, self.bat_grid)
            return ch, cost, util, occ

        seeded_cost = best_cost = None
        if nq:
            C = Hh + 1
            mask = np.arange(C)[None, :] < n_choice[:, None]
            prev = self.prev[i]
            fixed = [np.zeros(nq, np.int64), n_choice - 1]                         # all now, all at latest start
            seed_names = ['now', 'latest']
            pc = np.array([prev.get(int(j), -1) for j in q])
            has = pc >= 0
            probs = mask / n_choice[:, None]
            if has.any():
                p_off = np.where(has, np.clip(pc - t, 0, n_choice - 1), 0)          # new jobs: start now
                fixed.insert(0, p_off)
                seed_names.insert(0, 'prev')
                others = np.maximum(n_choice - 1, 1)
                bias = np.where(mask, 0.2 / others[:, None], 0.0)
                bias[np.arange(nq), p_off] = 0.8
                bias[n_choice == 1] = mask[n_choice == 1]
                probs = np.where(has[:, None], bias, probs)
            if self.ci_seed:
                cmin = np.array([int(np.argmin(ci[:min(n, Hh)])) for n in n_choice])
                fixed.append(cmin)
                seed_names.append('min_ci')
            fixed = np.array(fixed)
            best_choice = best_util = best_occ = None
            for it in range(self.iters):
                cum = probs.cumsum(axis=1)
                sample = (self.rng.random((self.samples, nq, 1)) > cum[None]).sum(axis=2)
                sample = np.minimum(sample, n_choice[None, :] - 1)
                if it == 0:
                    sample[:len(fixed)] = fixed
                rep, c, util, occ = evaluate(sample)
                if it == 0:
                    seeded_cost = float(c[:len(fixed)].min())
                    best_seed = seed_names[int(np.argmin(c[:len(fixed)]))]
                order = np.argsort(c)
                if best_cost is None or c[order[0]] < best_cost:
                    best_cost, best_choice = float(c[order[0]]), rep[order[0]].copy()
                    best_util, best_occ = util[order[0]].copy(), occ[order[0]].copy()
                elite = sample[order[:self.n_elite]]
                freq = np.stack([(elite == a).mean(axis=0) for a in range(C)], axis=1)
                probs = self.smoothing * freq + (1 - self.smoothing) * probs
            starts = q[best_choice == 0]
            self.prev[i] = {int(j): int(t + c) for j, c in zip(q, best_choice) if c > 0}
        else:
            starts = q
            self.prev[i] = {}
            best_choice, c, best_util, best_occ = evaluate(np.zeros((1, 0), np.int64))
            seeded_cost = best_cost = float(c[0])
            best_choice, best_util, best_occ = best_choice[0], best_util[0], best_occ[0]
            best_seed = 'empty'
        # battery action: MPCPolicy.plan_bat itself, on the chosen schedule's load
        a_bat, _ = self._bat_planner.plan_bat(float(battery.current_load), battery, ci,
                                              energy_kwh(coef, best_util) / 1e3, bat_terminal)
        self.bat_action[i] = a_bat
        self.last_plan[i] = {'t': t, 'jobs': q, 'choice': best_choice, 'n_choice': n_choice, 'util': best_util,
                             'occ': best_occ, 'arrivals': A, 'running_util': R_util, 'cost': best_cost,
                             'seeded_cost': seeded_cost}
        winner = 'cem' if best_cost < seeded_cost - 1e-9 else best_seed     # did the search beat every seed?
        self.log.append((t, i, nq, seeded_cost, best_cost, time.time() - t0, best_seed, winner))
        return starts

    # -- scheduler / site-controller interface ------------------------------------------------------------------------
    def starts(self, geo):
        return [self.plan_site(geo, i) for i in range(geo.n_sites)]

    def site_actions(self, geo):
        return [{'agent_ls': NOOP['agent_ls'], 'agent_dc': setpoint_action(float(s.dc_env.raw_curr_stpt), self.dc_setpoint),
                 'agent_bat': self.bat_action[i]} for i, s in enumerate(geo.sites)]

    def summary(self):
        if not self.log:
            return {}
        L = np.array([row[:6] for row in self.log], dtype=float)
        nq, seeded, best, sec = L[:, 2], L[:, 3], L[:, 4], L[:, 5]
        imp = seeded - best
        win = [row[7] for row in self.log if row[2] > 0]     # site-steps with a queue
        wins = {f'jmpc_winner_{w}': float(np.mean([x == w for x in win])) if win else 0.0
                for w in ('cem', 'prev', 'now', 'latest', 'min_ci')}
        return {**wins, 'jmpc_plan_s_mean': float(sec.mean()), 'jmpc_plan_s_max': float(sec.max()),
                'jmpc_queue_mean': float(nq.mean()), 'jmpc_queue_max': int(nq.max()),
                'jmpc_improve_kg_mean': float(imp.mean()), 'jmpc_improve_frac': float(np.mean(imp > 1e-9)),
                'jmpc_improve_rel_mean': float(np.mean(imp / np.maximum(np.abs(seeded), 1e-9)))}


def planned_occupancy(geo, jmpc, W):
    """(n_sites, W) occupancy (fraction of capacity) each site expects over steps t .. t + W - 1: jmpc's plan of the
    previous step (running jobs + queued jobs at their planned starts), shifted by one step and held at its last value
    past its end; before the first plan (or when a site's plan is stale), running + queued load now, held flat (what
    the routers use)."""
    t = geo.t
    flat = geo.committed_load()
    queues = geo.site_groups()['queue']
    out = np.empty((geo.n_sites, W))
    for i in range(geo.n_sites):
        p = jmpc.last_plan[i] if getattr(jmpc, 'last_plan', None) else None
        if p is None or p['t'] != t - 1:
            out[i] = flat[i] + geo.size[queues[i], i].sum()
            continue
        occ = np.asarray(p['occ'], float)[1:]
        if not len(occ):
            occ = np.asarray(p['occ'], float)[-1:]
        out[i, :min(W, len(occ))] = occ[:W]
        out[i, len(occ):] = occ[-1]
    return out


def route_with_plan(router, geo, occ):
    """The JobRouter's own routing (same site order, same earliest-latest-start order of the arrivals, same fallback)
    with the room test made against the planned occupancy occ (n_sites, W) instead of the load of running + queued jobs
    now: a job fits at a site if some start before its latest start (within the plan window) keeps the site's planned
    occupancy within capacity over the job's run; it is then added to that site's profile at its earliest such start.
    Returns the route array (as JobRouter.route)."""
    arr = geo.arrivals()
    out = np.full(len(arr), -1, dtype=np.int64)
    if router.kind == 'origin' or len(arr) == 0:
        return out
    occ = occ.copy()
    W = occ.shape[1]
    score = (router.ci if router.kind == 'greedy_ci' else router.A)[:, geo.t]
    order = np.argsort(score)
    for k in np.argsort(geo.latest_start[arr], kind='stable'):
        j = arr[k]
        if geo.rigid[j]:
            out[k] = geo.origin[j]
            continue
        last = int(min(max(np.floor(geo.latest_start[j] - geo.t + 1e-9), 0), W - 1))
        d = int(np.ceil(geo.dur[j] - 1e-9))
        placed = False
        for i in order:
            size = geo.size[j, i]
            for c in range(last + 1):
                if np.all(occ[i, c:c + d] + size <= geo.cap + 1e-12):
                    occ[i, c:c + d] += size
                    out[k], placed = i, True
                    break
            if placed:
                break
        if not placed:                                         # nowhere: the least occupied site now (as JobRouter)
            i = int(np.argmin(occ[:, 0]))
            occ[i, :d] += geo.size[j, i]
            out[k] = i
    return out


class RouterWithJMPC:
    """An unmodified router (JobRouter, PPORouter) for the arrivals + jmpc as every site's scheduler and controller.
    act(geo) -> GeoJobsDC site_queue action. plan_room=True (methods <router>+jmpc_plan): the router (a JobRouter)
    tests room against jmpc's planned occupancy (route_with_plan) instead of running + queued load now, so jobs jmpc
    holds for a cleaner hour do not count as capacity in use."""

    def __init__(self, router, jmpc, plan_room=False):
        self.router, self.jmpc, self.plan_room = router, jmpc, bool(plan_room)
        if self.plan_room and not hasattr(router, 'kind'):
            raise ValueError('plan_room needs a JobRouter (origin, greedy_ci, merit)')

    def reset(self, geo, seed=0):
        self.router.reset(geo)
        self.jmpc.reset(geo, seed)
        self.decision_seconds = []

    def act(self, geo):
        t0 = time.time()
        if self.plan_room:
            r0 = time.time()
            geo.route(route_with_plan(self.router, geo, planned_occupancy(geo, self.jmpc, self.jmpc.H)))
            self.router.decision_seconds.append(time.time() - r0)
        else:
            geo.route(self.router.route(geo))
        starts = self.jmpc.starts(geo)
        acts = self.jmpc.site_actions(geo)
        self.decision_seconds.append(time.time() - t0)
        return {'route': None, 'starts': starts, 'sites': acts}


def run_jmpc_episode(geo, policy, seed, start=None):
    """One seeded episode (as run_queue_episode: random / np.random seeded, then geo.reset(start)) with a
    RouterWithJMPC. Returns geo.episode_metrics() + timing and jmpc search statistics."""
    import random
    assert geo.routing == 'site_queue', 'jmpc needs GeoJobsDC(routing="site_queue")'
    random.seed(seed)
    np.random.seed(seed)
    geo.reset(*(start or (None, None)))
    policy.reset(geo, seed)
    steps = 0
    while True:
        _, _, _, truncated, _ = geo.step(policy.act(geo))
        steps += 1
        if truncated:
            break
    m = geo.episode_metrics()
    d = np.array(policy.decision_seconds)
    r = np.array(getattr(policy.router, 'decision_seconds', []) or [0.0])
    m.update({'steps': steps, 'decision_s_mean': float(d.mean()), 'decision_s_max': float(d.max()),
              'route_s_mean': float(r.mean()), **policy.jmpc.summary()})
    return m


def make_jmpc(spec):
    """'H=16,samples=256,...' -> JobSiteMPC."""
    kwargs = {}
    for kv in filter(None, (spec or '').split(',')):
        k, _, v = kv.partition('=')
        kwargs[k] = v
    known = {'H', 'value', 'forecast', 'dc_setpoint', 'samples', 'iters', 'arrivals', 'ci_seed'}
    unknown = set(kwargs) - known
    if unknown:
        raise ValueError(f'Unknown jmpc parameter(s) {unknown}; use {sorted(known)}')
    for k in ('H', 'samples', 'iters', 'ci_seed'):
        if k in kwargs:
            kwargs[k] = int(kwargs[k])
    if 'dc_setpoint' in kwargs:
        kwargs['dc_setpoint'] = float(kwargs['dc_setpoint'])
    return JobSiteMPC(**kwargs)

"""PPO as a router inside the forecast-only planners' loop: the same information, admission and execution as MPC / the
dual (docs/ppo_comparison_plan.md, steps 1-2).

    PPOPlannerPolicy(router=...)   an IndexPolicy whose stage 1 (routing) is a policy network instead of a joint LP:
        observation   ForecastFeatures: only what the planners see (geo_mpc_forecast.ForecastInputs)
                        per site   CI now, ambient now, committed load, queued load, battery SoC, capacity, local hour
                                   (sin, cos); CI forecast q0.1 / q0.5 / q0.9 (the CI forecaster, past data only),
                                   hourly means over the next 12 h; energy-line slope at half load over the next 12 h
                                   (yesterday's weather: the cooling cost)
                        fleet      forecast arriving work per slack class and hour over the next 12 h (the arrival
                                   forecaster, ForecastBundles('step_median_class'), as option 1)
                        per job    log power, duration, slack, rigid, its size at every site, origin one-hot
        routing       jobs in order of latest start (as IndexPolicy.route); each picks a site among those that pass
                      the planners' admission test ('latest': the job fits at its latest start with every queued job
                      also at its latest start); rigid jobs go to their origin; a job admitted nowhere goes to the
                      site that overflows least (IndexPolicy's fallback)
        execution     unchanged: every site's own LP (starts, battery, setpoint) each step, in parallel with workers
    router: a RouterNet (geo_rl_jobs.py) with greedy (argmax) or sampled choices, or 'merit' (the site with the lowest
    marginal CO2 now among the admitted ones). With 'merit' it must reproduce ForecastMeritPolicy exactly
    (tests/verify_ppo_planner.py): the check that routing is the only thing that differs.

    ForecastMeritPolicy   the planners' loop with IndexPolicy.route and no stage 1: merit routing + LP execution, a
                          routing-only reference.

Training helpers (train_geo_ppo_planner.py): collect() runs one episode with the sampled policy and returns what
geo_rl_jobs.ppo_update needs; the reward is geo_rl_jobs.JobRoutingEnv's (CO2 kg + late_kg x late work per step).

cache_lines=True (training): the sites' energy lines are memoized across episodes (same computation as
envelope_lines with LOADS_FAST and weather_step 0.5, keyed by site configuration, setpoint and rounded weather), so
a reset costs seconds once the weather seen so far is cached.
"""
import os
import time

import numpy as np

from geo_index import LOADS_FAST, IndexPolicy
from geo_lp_oracle import (SETPOINT_GRID, STEP_HOURS, TANGENT_LOADS, _weather_key, dc_power, exo_traces,
                           sampled_lines)
from geo_mpc_forecast import CI_MODEL_DIR, HIST, ForecastInputs

OBS_HOURS = 12
SITE_FEATS = 8
CI_QUANTILES = (0.1, 0.5, 0.9)
JOB_FEATS = 4
N_CLASSES = 3
PLANNER_KW = {'window_h': 24, 'levels': 4, 'admission': 'latest'}     # as geo_scaling.py's planners

_LINES_CACHE = {}


def site_dim(H=OBS_HOURS):
    return SITE_FEATS + len(CI_QUANTILES) * H + H


def obs_dim(n_sites, H=OBS_HOURS):
    return n_sites * site_dim(H) + N_CLASSES * H


def job_dim(n_sites):
    return JOB_FEATS + 2 * n_sites


def _site_key(geo, i, stpt):
    cfg = geo.site_configs[i]
    return (cfg.get('dc_config_file'), float(cfg.get('datacenter_capacity_mw', 1.0)), float(stpt))


def _line_entry(s, key, grid, loads=LOADS_FAST):
    """envelope_lines' value for one site and one rounded weather: (slopes, intercepts, best setpoints)."""
    kx = np.abs(loads[:, None] - TANGENT_LOADS[None, :]).argmin(axis=0)
    e = np.array([[sum(dc_power(s, u, sp, *key)) for u in loads] for sp in grid]) / 1e3 * STEP_HOURS
    return (*sampled_lines(e.min(axis=0), loads), grid[np.argmin(e[:, kx], axis=0)])


def _cached_envelope_lines(geo, traces, weather_step=0.5, loads=LOADS_FAST):
    """envelope_lines(geo, traces, loads=LOADS_FAST, weather_step=0.5) with a cache that outlives the call
    (filled once for the whole year by precompute_lines)."""
    N, T, K = geo.n_sites, len(traces[0]['ci']), len(TANGENT_LOADS)
    sl, ic, best = np.zeros((N, T, K)), np.zeros((N, T, K)), np.zeros((N, T, K))
    for i, (s, tr) in enumerate(zip(geo.sites, traces)):
        grid = np.unique(np.r_[np.asarray(SETPOINT_GRID, dtype=float), tr['stpt']])
        cache = _LINES_CACHE.setdefault(_site_key(geo, i, tr['stpt']), {})
        for t in range(T):
            key = _weather_key(tr['amb'][t], tr['wb'][t], weather_step)
            if key not in cache:
                cache[key] = _line_entry(s, key, grid, loads)
            sl[i, t], ic[i, t], best[i, t] = cache[key]
    return sl, ic, best


def precompute_lines(geo, workers=1, path=None, weather_step=0.5):
    """Fill the energy-line cache for every rounded weather of the year at every site type of geo (in parallel over
    chunks), loading and then saving it at `path` (a pickle) when given. Returns the number of entries computed."""
    import pickle
    from geo_parallel import fork_map
    if path and os.path.exists(path):
        for k, v in pickle.load(open(path, 'rb')).items():
            _LINES_CACHE.setdefault(k, {}).update(v)
    todo = []                                   # (site index, site key, weather key)
    seen = set()
    for i, s in enumerate(geo.sites):
        stpt = float(s.dc_env.raw_curr_stpt)
        sk = _site_key(geo, i, stpt)
        have = _LINES_CACHE.get(sk, {})
        amb, wb = np.asarray(s.weather_m.temperature_data, float), np.asarray(s.weather_m.wet_bulb_data, float)
        for key in {_weather_key(a, w, weather_step) for a, w in zip(amb, wb)}:
            if key not in have and (sk, key) not in seen:
                seen.add((sk, key))
                todo.append((i, sk, key))
    if todo:
        chunks = [todo[k::max(workers, 1) * 4] for k in range(max(workers, 1) * 4)]

        def run(chunk):
            out = []
            for i, sk, key in chunk:
                s = geo.sites[i]
                grid = np.unique(np.r_[np.asarray(SETPOINT_GRID, dtype=float), sk[2]])
                out.append((sk, key, _line_entry(s, key, grid)))
            return out
        for part in fork_map(run, [c for c in chunks if c], workers):
            for sk, key, val in part:
                _LINES_CACHE.setdefault(sk, {})[key] = val
        if path:
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
            tmp = f'{path}.{os.getpid()}.tmp'
            pickle.dump(_LINES_CACHE, open(tmp, 'wb'))
            os.replace(tmp, path)                  # atomic: concurrent runs never read a partial file
    return len(todo)


class _ForecastLoop(ForecastInputs, IndexPolicy):
    """The forecast-only planners' loop (forecast site LPs, admission, per-site execution) without stage 1."""

    def __init__(self, ci_model_dir=CI_MODEL_DIR, workers=1, cache_lines=False, **kw):
        IndexPolicy.__init__(self, **{**PLANNER_KW, **kw})
        self.coord_every = 1
        self._init_forecast(ci_model_dir, per_job=False, workers=workers)
        self.cache_lines = bool(cache_lines)

    def reset(self, geo):
        IndexPolicy.reset(self, geo)
        self._forecast_reset(geo)
        self.stats.update({'stage1_s': [], 'admission_fallbacks': 0})

    def _energy_lines(self, geo, traces):
        if not self.cache_lines:
            return ForecastInputs._energy_lines(self, geo, traces)
        t0 = time.time()
        ext = self._ext_traces(geo)
        sl, ic, best = _cached_envelope_lines(geo, ext)
        self.lines_ext = (sl, ic)
        self.setup_lines_s = time.time() - t0
        return sl[:, HIST:], ic[:, HIST:], best[:, HIST:]

    def _replan(self, geo):
        self.stats['replans'] += 1        # no stage-1 coordination: routing decides alone


class ForecastMeritPolicy(_ForecastLoop):
    """Merit routing (IndexPolicy.route with no cost curves: lowest marginal CO2 now among admitted sites) + the
    planners' LP execution."""


class ForecastFeatures:
    """The observation of PPOPlannerPolicy, built only from the planners' forecast inputs (see the module docstring)."""

    def __init__(self, policy, H=OBS_HOURS):
        self.p, self.H = policy, int(H)

    def reset(self, geo):
        from forecast.arrival_bundles import ForecastBundles
        p = self.p
        self.future = ForecastBundles('step_median_class', edges=tuple(p.edges))
        self.future.reset(geo)
        self.region = [c['location'].split(':')[1] for c in geo.site_configs]
        self.k_half = int(np.abs(TANGENT_LOADS - 0.5).argmin())
        self.cap_kwh = geo.capacity_mw * 1e3 * STEP_HOURS          # per site, kWh per step at full load
        self.fleet_work = float(geo.cap_w.sum()) * 4.0              # W x steps in one hour at full fleet load
        self.amb = np.stack([tr['amb'] for tr in exo_traces(geo, geo.horizon)])   # read at the current step only

    def episode_ok(self, geo):
        """False if a forecast of this episode would target the arrival forecaster's training days (it raises)."""
        f = self.future
        for t in range(0, geo.horizon - geo.drain_steps, 4):
            if f._on_training_days(f.trace_hour(geo, t) - 1):
                return False
        return True

    def observe(self, geo):
        p, H, N, t = self.p, self.H, geo.n_sites, geo.t
        g = geo.site_groups()
        queued = np.array([geo.size[g['queue'][i], i].sum() for i in range(N)])
        hour = ((geo.utc0 + t) // 4 + geo.utc_offsets) % 24
        now = np.stack([p.ci[:, t] / 1000, self.amb[:, t] / 40, geo.committed_load(), queued,
                        [s.bat_env.get_battery_soc() for s in geo.sites], geo.capacity_mw / geo.capacity_mw.max(),
                        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)], axis=1)
        W = 1 + 4 * H
        ci, memo = [], {}
        for i in range(N):
            key = self.region[i]
            if key not in memo:          # sites of a region share CI and its forecaster
                memo[key] = np.concatenate([p._ci_window(i, t, W, q)[1:].reshape(H, 4).mean(1) / 1000
                                            for q in CI_QUANTILES])
            ci.append(memo[key])
        slopes = np.stack([p._lines_window(i, t, W)[0][1:, self.k_half].reshape(H, 4).mean(1) / self.cap_kwh[i]
                           for i in range(N)])
        arr_fc = np.zeros((N_CLASSES, H))
        nb = len(p.edges) + 1
        for bid, b in self.future.bundles(geo, t, nb).items():       # {nb + slack class: bundle} (option 1)
            a = np.clip((b['release'] - 1) // 4, 0, H - 1).astype(int)
            np.add.at(arr_fc[bid - nb], a, b['power_w'] * b['dur'])
        glob = np.concatenate([np.concatenate([now, np.stack(ci), slopes], axis=1).reshape(-1),
                               (arr_fc / self.fleet_work).reshape(-1)]).astype(np.float32)
        arr = geo.arrivals()
        slack = geo.latest_start[arr] - t
        jobs = np.concatenate([np.stack([np.log(geo.power_w[arr] / 1e3 + 1e-3), geo.dur[arr] / 26, slack / 13,
                                         geo.rigid[arr].astype(float)], axis=1),
                               geo.size[arr] * 20, np.eye(N)[geo.origin[arr]]], axis=1).astype(np.float32)
        return glob, jobs


class PPOPlannerPolicy(_ForecastLoop):
    """See the module docstring. router: a RouterNet or 'merit'; greedy: argmax (evaluation) or sample (training);
    record=True keeps what PPO needs (per step: observation; per routed job: features, admission mask, action,
    log-probability)."""

    def __init__(self, router='merit', greedy=True, record=False, obs_hours=OBS_HOURS, **kw):
        super().__init__(**kw)
        self.router, self.greedy, self.record = router, bool(greedy), bool(record)
        self.features = ForecastFeatures(self, obs_hours)
        self.name = 'merit' if isinstance(router, str) else 'ppo'

    @classmethod
    def load(cls, run_dir, name='best', **kw):
        import json
        import torch
        from geo_rl_jobs import RouterNet
        cfg = json.load(open(os.path.join(run_dir, 'config.json')))
        net = RouterNet(cfg['obs_dim'], cfg['job_dim'], cfg['n_sites'], cfg['hidden'])
        net.load_state_dict(torch.load(os.path.join(run_dir, f'{name}.pt')))
        net.eval()
        pol = cls(router=net, greedy=True, obs_hours=cfg['obs_hours'], **kw)
        pol.cfg = cfg
        return pol

    def reset(self, geo):
        super().reset(geo)
        if not isinstance(self.router, str) and hasattr(self, 'cfg') and geo.n_sites != self.cfg['n_sites']:
            raise ValueError(f"router trained for {self.cfg['n_sites']} sites, env has {geo.n_sites}")
        self.features.reset(geo)
        self.buf = {'glob': [], 'jobs': [], 'mask': [], 'act': [], 'logp': [], 'step': []}
        self._step = 0

    def _scores(self, glob, jobs, geo):
        """(J, N) preferences (higher = better) and, for a network, its logits as a tensor."""
        if self.router == 'merit':
            return np.repeat(-self.A[:, geo.t][None, :], len(jobs), axis=0), None
        import torch
        with torch.no_grad():
            c = self.router.ctx(torch.from_numpy(glob)[None]).expand(len(jobs), -1)
            lg = self.router.head(torch.cat([c, self.router.job(torch.from_numpy(jobs))], dim=1))
        return lg.numpy(), lg

    def route(self, geo):
        t0 = time.time()
        arr = geo.arrivals()
        out = np.full(len(arr), -1, dtype=np.int64)
        need_obs = self.router != 'merit' or self.record
        glob, jobs = self.features.observe(geo) if need_obs else (None, np.zeros((len(arr), 0), np.float32))
        if self.record:
            self.buf['glob'].append(glob)
        if len(arr):
            scores, _ = self._scores(glob, jobs, geo)
            slack = geo.latest_start[arr] - geo.arrival[arr]
            n = int(np.ceil(slack.max() + geo.dur[arr].max())) + 2
            lat = np.stack([self._latest_profile(geo, i, n) for i in range(geo.n_sites)])
            sites = np.arange(geo.n_sites)
            rng = np.random
            for k in np.argsort(geo.latest_start[arr], kind='stable'):
                j = arr[k]
                last = int(max(np.floor(geo.latest_start[j] - geo.t + 1e-9), 0))
                span = int(np.ceil(geo.dur[j] - 1e-9))
                if geo.rigid[j]:
                    i = int(geo.origin[j])
                else:
                    fits = lat[:, last:last + span].max(axis=1, initial=0.0) + geo.size[j, sites] <= geo.cap + 1e-12
                    if fits.any():
                        s = np.where(fits, scores[k], -np.inf)
                        if self.greedy or self.router == 'merit':
                            i = int(np.argmax(s))
                            logp = 0.0
                        else:
                            z = s - s.max()
                            pr = np.exp(z)
                            pr /= pr.sum()
                            i = int(rng.choice(geo.n_sites, p=pr))
                            logp = float(np.log(pr[i]))
                        if self.record:
                            self.buf['jobs'].append(jobs[k])
                            self.buf['mask'].append(fits)
                            self.buf['act'].append(i)
                            self.buf['logp'].append(logp)
                            self.buf['step'].append(self._step)
                    else:              # admitted nowhere: the site whose latest-start schedule overflows least
                        self.stats['admission_fallbacks'] += 1
                        i = int(np.argmin(lat[:, last:last + span].max(axis=1, initial=0.0) + geo.size[j, sites]))
                lat[i, last:last + span] += geo.size[j, i]
                out[k] = i
        self._step += 1
        self.stats['stage1_s'].append(time.time() - t0)
        return out


# ---------------------------------------------------------------------------------------------------------------------
def ppo_update(net, opt, batch, clip=0.2, epochs=4, minibatch=8192, vf_coef=0.5, ent_coef=0.01, gamma=0.99,
               lam=0.95, rew_scale=1e-2, max_jobs=None):
    """geo_rl_jobs.ppo_update (per-job clipped surrogate with the step's GAE advantage) computing, per minibatch,
    the context and the value only for the steps its jobs come from (geo_rl_jobs' version evaluates them on every
    step of the batch at every minibatch). max_jobs: train on a uniform subset of that many routed jobs, which bounds
    the update's cost when one update gathers dozens of 50-500-site episodes (hundreds of thousands of jobs each)."""
    import torch
    import torch.nn as nn
    globs, rets, advs, jobs, masks, acts, logps, steps = [], [], [], [], [], [], [], []
    off = 0
    for ep in batch:
        r, v = np.asarray(ep['rew']) * rew_scale, np.asarray(ep['val'])
        adv = np.zeros_like(r)
        last = 0.0
        for k in reversed(range(len(r))):
            nv = v[k + 1] if k + 1 < len(r) else 0.0
            last = r[k] + gamma * nv - v[k] + gamma * lam * last
            adv[k] = last
        globs.append(ep['glob'])
        rets.append(torch.from_numpy(adv + v).float())
        advs.append(torch.from_numpy(adv).float())
        jobs.append(ep['jobs'])
        masks.append(ep['mask'])
        acts.append(ep['act'])
        logps.append(ep['logp'])
        steps.append(ep['step'] + off)
        off += len(r)
    glob, ret, adv = torch.cat(globs), torch.cat(rets), torch.cat(advs)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    jobs, mask, act, logp_old, step = torch.cat(jobs), torch.cat(masks), torch.cat(acts), torch.cat(logps), torch.cat(steps)
    if max_jobs and len(act) > max_jobs:     # a uniform subset of the routed jobs (every step's advantage is kept)
        keep = torch.randperm(len(act))[:int(max_jobs)]
        jobs, mask, act, logp_old, step = jobs[keep], mask[keep], act[keep], logp_old[keep], step[keep]
    n = len(act)
    info = {'jobs_in_update': int(n)}
    for _ in range(epochs):
        perm = torch.randperm(n)
        for k in range(0, max(n, 1), minibatch):
            idx = perm[k:k + minibatch]
            uniq, inv = torch.unique(step[idx], return_inverse=True)
            c = net.ctx(glob[uniq])[inv]
            lg = net.head(torch.cat([c, net.job(jobs[idx])], dim=1)).masked_fill(~mask[idx], -1e9)
            dist = torch.distributions.Categorical(logits=lg)
            ratio = torch.exp(dist.log_prob(act[idx]) - logp_old[idx])
            a = adv[step[idx]]
            pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a).mean()
            vl = ((net.value(glob[uniq]).squeeze(1) - ret[uniq]) ** 2).mean()
            ent = dist.entropy().mean()
            loss = pg + vf_coef * vl - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            info.update({'pg': float(pg), 'vf': float(vl), 'entropy': float(ent)})
    return info


def late_kg_of(geo):
    """geo_rl_jobs.JobRoutingEnv's lateness weight: lateness never pays."""
    return 2 * 1.0 * 1e3 * 0.25 * float(geo.capacity_mw.max())


def step_reward(geo, info, late_kg):
    """(reward, co2 kg, late work) of the step just taken, as JobRoutingEnv.step."""
    co2 = sum(c['bat_CO2_footprint'] for c in info['sites']) / 1e3
    a = geo.active
    wait = a[(geo.status[a] == 1) & (geo.latest_start[a] < geo.t)]
    late = float(geo.size[wait, geo.site[wait]].sum()) if len(wait) else 0.0
    return -(co2 + late_kg * late), co2, late


def run_episode(geo, policy, seed, init_day=None, init_hour=None, value_fn=None):
    """One seeded episode starting on (init_day, init_hour) (None: drawn in the env's month). Returns (episode
    metrics, per-step rewards, per-step values or None)."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    geo.reset(init_day, init_hour)
    policy.reset(geo)
    late_kg = late_kg_of(geo)
    rew, co2, late = [], 0.0, 0.0
    while True:
        act = policy.act(geo)
        _, _, _, trunc, info = geo.step(act)
        r, c, l = step_reward(geo, info, late_kg)
        rew.append(r)
        co2 += c
        late += l
        if trunc:
            break
    m = geo.episode_metrics()
    m.update({'reward_co2_kg': co2, 'reward_late': late, 'steps': len(rew)})
    return m, np.array(rew)


def collect(geo, policy, net, seed, init_day, init_hour):
    """One training episode with the sampled policy: the batch dict of geo_rl_jobs.ppo_update."""
    import torch
    policy.router, policy.greedy, policy.record = net, False, True
    m, rew = run_episode(geo, policy, seed, init_day, init_hour)
    b = policy.buf
    glob = torch.from_numpy(np.stack(b['glob']))
    with torch.no_grad():
        val = net.value(glob).squeeze(1).numpy()
    J = len(b['act'])
    return {'glob': glob, 'rew': rew, 'val': val,
            'jobs': torch.from_numpy(np.stack(b['jobs'])) if J else torch.zeros((0, glob.shape[1])),
            'mask': torch.from_numpy(np.stack(b['mask'])) if J else torch.zeros((0, geo.n_sites), dtype=torch.bool),
            'act': torch.tensor(b['act'], dtype=torch.long), 'logp': torch.tensor(b['logp'], dtype=torch.float32),
            'step': torch.tensor(b['step'], dtype=torch.long), 'co2_kg': m['co2_kg'], 'late': m['reward_late'],
            'metrics': m}

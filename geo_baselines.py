"""Heuristic dispatchers for GeoSustainDC (geo_sustaindc_env.py) and the GeoPolicy that pairs one with per-site
controllers.

A dispatcher returns the weights that split this step's migratable pool over the sites. All of them use only the
current state (no forecast):
    local       no migration: every site keeps its own migratable work (the reference)
    capacity    split in proportion to site capacity
    random      Dirichlet(1) weights (seeded per episode), a sanity check
    greedy_ci   fill sites in order of lowest current carbon intensity, each up to the load-shifting cap (90%)
    merit       merit order on the marginal CO2 of one more unit of work at each site: carbon intensity x marginal
                IT + cooling energy at the site's current load, weather and setpoint (so a hot site with a high PUE
                ranks lower). Filled in chunks of 10% of a site's capacity, re-pricing each chunk (the marginal
                energy rises with load). This is the index policy of the restless-bandit view (arms = sites,
                index = marginal CO2 per unit of work), filled greedily under the "all work is served" budget.
When the pool exceeds the free capacity of all sites, the rest is spread in proportion to capacity (it then goes
to the sites' queues).

Conservative headroom (`greedy_ci:wl`, `merit:wl`; workload_forecast.py): the weights are held for `dispatch_every`
steps, during which each site's own load keeps moving. Myopic headroom (cap minus the current local tasks) then
over-fills a site whose local load rises within the hold, and the excess is forced into its queue or dropped
(envs/carbon_ls.py overflow). With `:wl`, a site's headroom is the cap minus its *largest* local (non-migrated) tasks
over the hold, using the conformal upper-quantile forecast of its own load for the future steps (one online forecaster
per site, `wl = {'model': <npz>, 'q': 0.9, 'gamma': 0.05}`). Per-site quantiles are used only for per-site limits, as
they should be: they are never summed over sites. The pool itself is not forecast (the weights are fractions of each
step's pool).

Per-site controllers are any eval_compare.py policy spec (noop, rule:ls,dc,bat, oracle:..., mpc:..., harl:...);
one independent instance per site. Note: controllers that look at the site's workload (LS rule/oracle) see the
site's own trace, not the work routed to it.
"""
import numpy as np

from baseline_policies import dc_power

DISPATCHERS = ('local', 'capacity', 'random', 'greedy_ci', 'merit')
HEADROOM_DISPATCHERS = ('greedy_ci', 'merit')  # the ones that fill sites up to their headroom (support ':wl')


class Dispatcher:
    def __init__(self, kind, wl=None):
        """wl: None (myopic headroom) or {'model': <npz path or WorkloadQuantileModel>, 'q', 'gamma'} for the
        conservative headroom (see the module doc)."""
        if kind not in DISPATCHERS:
            raise ValueError(f"Unknown dispatcher {kind!r}; choose from {DISPATCHERS}")
        if wl is not None and kind not in HEADROOM_DISPATCHERS:
            raise ValueError(f"Conservative headroom (':wl') only applies to {HEADROOM_DISPATCHERS}, not {kind!r}")
        self.kind = kind
        self.wl = dict(wl) if wl else None
        self.hold = 4               # steps the weights are held (set by GeoPolicy from dispatch_every)
        self.forecasters = None     # one online workload forecaster per site, built at the first decision

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        for f in self.forecasters or []:
            f.reset()

    def room(self, geo, cap=90):
        """Pool units each site can take over the hold: myopic, or conservative with the workload forecast."""
        if self.wl is None:
            return geo.headroom_units(cap)
        if self.forecasters is None or len(self.forecasters) != geo.n_sites:
            from workload_forecast import WorkloadForecaster, WorkloadQuantileModel
            model = self.wl['model']
            model = WorkloadQuantileModel.load(model) if isinstance(model, str) else model
            self.forecasters = [WorkloadForecaster(model, q=float(self.wl.get('q', 0.9)), plan='upper',
                                                   gamma=float(self.wl.get('gamma', 0.05)))
                                for _ in range(geo.n_sites)]
        return conservative_headroom_units(geo, self.forecasters, self.hold, cap)

    def weights(self, geo):
        if self.kind == 'local' or geo.pool_units <= 0:
            return geo.local_weights()
        if self.kind == 'capacity':
            return geo.capacity_mw / geo.capacity_mw.sum()
        if self.kind == 'random':
            return self.rng.dirichlet(np.ones(geo.n_sites))
        if self.kind == 'greedy_ci':
            ci = [geo.site_state(i)['ci_now'] for i in range(geo.n_sites)]
            return merit_fill(geo, lambda i, units: ci[i], room=self.room(geo))
        return merit_fill(geo, marginal_co2_index(geo), room=self.room(geo))


def local_tasks(geo, i, workload):
    """Tasks site i keeps for itself at a given own workload: non-shiftable + the flexible tasks not migrated."""
    non_shiftable, shiftable = geo.sites[i].ls_env.task_split(workload)
    return non_shiftable + shiftable - int(np.floor(shiftable * geo.migratable_fraction + 1e-9))


def conservative_headroom_units(geo, forecasters, hold, cap=90):
    """Pool units each site can take at every step of the next `hold` steps: cap minus the largest local tasks over
    them (now: the known split; later: from the forecaster's upper bound of the site's own workload, which only
    reads the series up to now)."""
    room = np.zeros(geo.n_sites)
    for i, (s, fc) in enumerate(zip(geo.sites, forecasters)):
        committed = geo.non_shiftable[i] + geo.local_flexible[i]
        if hold > 1:
            wm = s.workload_m
            t = wm.time_step
            for w in fc.forecast(wm.cpu_smooth[:t + 1], t, hold - 1):
                committed = max(committed, local_tasks(geo, i, float(w)))
        room[i] = max(cap - committed, 0) * geo.units_per_task[i]
    return room


def marginal_co2_index(geo):
    """index(i, units) -> gCO2 per pool unit of the next unit of work at site i, after `units` already routed there."""
    cache = {}

    def index(i, units):
        key = (i, round(units, 6))
        if key not in cache:
            s = geo.sites[i]
            u = (geo.non_shiftable[i] + geo.local_flexible[i]) / 100 + units / (100 * geo.units_per_task[i])
            lo, hi = max(min(u, 1.0) - 0.025, 0.0), min(max(u, 0.0) + 0.025, 1.0)
            dc = s.dc_env
            p_lo = sum(dc_power(s, lo, dc.raw_curr_stpt, dc.ambient_temp, dc.wet_bulb))
            p_hi = sum(dc_power(s, hi, dc.raw_curr_stpt, dc.ambient_temp, dc.wet_bulb))
            kwh_per_unit = (p_hi - p_lo) / (hi - lo) / 1e3 * 0.25 / (100 * geo.units_per_task[i])
            cache[key] = kwh_per_unit * float(s.ci_m.carbon_smooth[s.ci_m.time_step])
        return cache[key]
    return index


def merit_fill(geo, index, chunk_frac=0.1, cap=90, room=None):
    """Greedy fill: give the next chunk of the pool to the site with the lowest index at its current fill level.
    room: pool units each site may take (default: the myopic headroom up to `cap`)."""
    pool = geo.pool_units
    room = geo.headroom_units(cap) if room is None else room
    chunk = chunk_frac * 100 * geo.units_per_task
    alloc = np.zeros(geo.n_sites)
    remaining = pool
    while remaining > 1e-9:
        open_sites = [i for i in range(geo.n_sites) if room[i] - alloc[i] > 1e-9]
        if not open_sites:
            break
        i = min(open_sites, key=lambda j: index(j, alloc[j]))
        amount = min(remaining, room[i] - alloc[i], chunk[i])
        alloc[i] += amount
        remaining -= amount
    if remaining > 1e-9:
        alloc += remaining * geo.capacity_mw / geo.capacity_mw.sum()
    return alloc / pool


class GeoPolicy:
    """A dispatcher + one controller per site. reset(seed, geo) at the start of each episode, act(geo) -> action.

    The dispatcher decides every `dispatch_every` steps (default 4 = hourly) and its weights are held in between
    (applied to each step's pool). `local` (no migration) is not a decision and is recomputed every step. The pool is
    routed before the site controllers act, so they see the work routed to their site."""

    def __init__(self, dispatcher='local', local_spec='noop', dispatch_every=4, wl=None):
        """wl: workload forecast settings for ':wl' dispatchers ({'model', 'q', 'gamma'}; see make_dispatcher)."""
        self.dispatcher = dispatcher if hasattr(dispatcher, 'weights') else make_dispatcher(dispatcher, wl)
        if hasattr(self.dispatcher, 'hold'):
            self.dispatcher.hold = int(dispatch_every)
        self.local_spec = local_spec
        self.dispatch_every = int(dispatch_every)
        self.local = None

    def reset(self, seed, geo):
        from eval_compare import make_policy
        if self.local is None or len(self.local) != geo.n_sites:
            self.local = [make_policy(self.local_spec)[1] for _ in range(geo.n_sites)]
        self.dispatcher.reset(seed)
        for k, p in enumerate(self.local):
            p.reset(seed + 1000 * k)
        self.n_steps = 0
        self.held = None

    def act(self, geo):
        if self.held is None or self.n_steps % self.dispatch_every == 0 or getattr(self.dispatcher, 'kind', '') == 'local':
            self.held = self.dispatcher.weights(geo)
        self.n_steps += 1
        geo.route(self.held)
        return {'dispatch': None, 'sites': [p.act(s) for p, s in zip(self.local, geo.sites)]}


class SB3Dispatcher:
    """A dispatcher trained with train_geo_dispatcher.py: <run_dir> holds model.zip, vecnormalize.pkl, config.json."""
    kind = 'sb3'

    def __init__(self, run_dir, model_name='model'):
        import json, os, pickle
        from stable_baselines3 import PPO
        with open(os.path.join(run_dir, 'config.json')) as f:
            self.config = json.load(f)
        self.model = PPO.load(os.path.join(run_dir, f'{model_name}.zip'), device='cpu')
        norm_path = os.path.join(run_dir, f'{model_name}_vecnormalize.pkl')
        self.obs_rms, self.clip_obs = None, 10.0
        if os.path.exists(norm_path):
            with open(norm_path, 'rb') as f:
                vn = pickle.load(f)
            if vn.norm_obs:
                self.obs_rms, self.clip_obs, self.eps = vn.obs_rms, vn.clip_obs, vn.epsilon

    def reset(self, seed):
        pass

    def weights(self, geo):
        from geo_dispatch_env import action_to_weights
        obs = geo.dispatcher_obs()
        if self.obs_rms is not None:
            obs = np.clip((obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.eps), -self.clip_obs, self.clip_obs)
        action, _ = self.model.predict(obs.astype(np.float32), deterministic=True)
        return action_to_weights(action, self.config['action_temperature'])


def make_dispatcher(spec, wl=None):
    """'local', 'capacity', 'random', 'greedy_ci', 'merit', 'greedy_ci:wl', 'merit:wl' or 'sb3:<run_dir>[:<model>]'.
    ':wl' (conservative headroom) needs `wl` = {'model': <npz>, 'q': 0.9, 'gamma': 0.05} (eval_geo.py --wl_model)."""
    kind, _, rest = spec.partition(':')
    if kind == 'sb3':
        run_dir, _, model = rest.partition(':')
        return SB3Dispatcher(run_dir, model or 'model')
    if rest == 'wl':
        if not wl or not wl.get('model'):
            raise ValueError(f"{spec!r} needs a workload forecast model (eval_geo.py --wl_model <npz>)")
        return Dispatcher(kind, wl)
    if rest:
        raise ValueError(f"Unknown dispatcher option {rest!r} in {spec!r} (only ':wl')")
    return Dispatcher(spec)

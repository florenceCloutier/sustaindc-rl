"""Checks for the job-level MPC site controller (geo_jmpc.py).
Run from the repo root: python tests/verify_jmpc.py  (needs the DCcluster-Opt data, a few minutes)"""
import os
import random
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from baseline_policies import battery_transition
from geo_jmpc import JobSiteMPC, RouterWithJMPC, batched_bat_cost, make_jmpc
from geo_job_baselines import JobRouter
from geo_jobs import GeoJobsDC, JobSizes
from geo_scenarios import site_configs
from mpc_value import BAT_ACTION_IDS, MPCPolicy

results = []


def check(name, cond, detail=''):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''))


def make_geo(n_sites=2, days=1):
    return GeoJobsDC({'sites': site_configs('dccluster5', 2023)[:n_sites], 'days_per_episode': days,
                      'target_util': 0.5, 'routing': 'site_queue'})


def plan_bat_cost(stored, battery, ci, load_mwh, terminal, n_grid=101):
    """Reference: MPCPolicy.plan_bat's DP verbatim (PV off), returning the optimal cost and action."""
    pairs = list(BAT_ACTION_IDS)

    def step(s, k, b):
        nxt, de, _ = battery_transition(s, battery, b, load_mwh[k], 0.0)
        return nxt, ci[k] * de
    cap = battery.capacity
    grid = np.linspace(battery.soc_min * cap, battery.soc_max * cap, n_grid)
    v = terminal(grid)
    for k in range(len(ci) - 1, 0, -1):
        v = np.min([c + np.interp(nxt, grid, v) for nxt, c in (step(grid, k, b) for b in pairs)], axis=0)
    costs = {}
    for b in pairs:
        nxt, c = step(np.array([stored]), 0, b)
        costs[b] = float(c[0] + np.interp(nxt[0], grid, v))
    b = min(costs, key=costs.get)
    return costs[b], BAT_ACTION_IDS[b]


geo = make_geo(2, 1)
random.seed(3); np.random.seed(3)
geo.reset(174, 0)

print('1. Batched battery DP = MPCPolicy.plan_bat (same optimal cost and first action)')
rng = np.random.default_rng(0)
mpc = MPCPolicy()
max_err, act_diff, n_cases = 0.0, 0, 0
for i in range(geo.n_sites):
    bat = geo.sites[i].bat_env.battery
    lo, hi = bat.soc_min * bat.capacity, bat.soc_max * bat.capacity
    for case in range(40):
        H = int(rng.integers(1, 17))
        ci = rng.uniform(50, 800, H)
        stored = float(rng.choice([lo, hi, rng.uniform(lo, hi)]))
        load = rng.uniform(0.0, 0.25, (8, H)) * bat.capacity  # MWh per step, from tiny to above the power limit
        term = (lambda g, m=float(rng.uniform(100, 600)): -(g - lo) * bat.eff_discharge * m) if case % 3 else \
            (lambda g: np.zeros(len(g)))
        c_b, a_b = batched_bat_cost(stored, bat, ci, load, term, return_action=True)
        for s in range(len(load)):
            c_r, a_r = plan_bat_cost(stored, bat, ci, load[s], term)
            a_p, _ = mpc.plan_bat(stored, bat, ci, load[s], term)
            max_err = max(max_err, abs(c_b[s] - c_r))
            act_diff += int(a_b[s] != a_r) + int(a_p != a_r)
            n_cases += 1
check('optimal costs agree', max_err < 1e-9, f'max |diff| {max_err:.2e} kg over {n_cases} candidates')
check('first actions agree (batched, reference, plan_bat)', act_diff == 0, f'{act_diff} differences')

print('2. Plans on a real episode respect capacity and deadlines; realized load = predicted near-term load')
jm = JobSiteMPC(samples=64, iters=2, arrivals='none')
pol = RouterWithJMPC(JobRouter('merit'), jm)
random.seed(4); np.random.seed(4)
geo.reset(174, 0)
pol.reset(geo, 4)
cap_ok = dl_ok = due_ok = pred_ok = True
max_pred_err, n_due, seen_q = 0.0, 0, 0
for step in range(60):
    act = pol.act(geo)
    pred = [jm.last_plan[i]['util'][0] for i in range(geo.n_sites)]
    for i in range(geo.n_sites):
        P = jm.last_plan[i]
        cap_ok &= bool(P['occ'].max() <= geo.cap + 1e-9)
        if len(P['jobs']):
            seen_q += len(P['jobs'])
            # never later than the latest start by choice (only capacity can push a job later)
            pushed = P['choice'] > P['n_choice'] - 1
            dl_ok &= bool(not pushed.any() or P['occ'].max() > geo.cap - geo.size[P['jobs'], i].max() - 1e-9)
            due = P['n_choice'] == 1
            n_due += int(due.sum())
            due_ok &= bool(np.all(P['choice'][due] == 0) or P['occ'][0] > geo.cap - geo.size[P['jobs'][due], i].min())
            due_ok &= set(P['jobs'][due][P['choice'][due] == 0].tolist()) <= set(act['starts'][i].tolist())
    _, _, _, _, info = geo.step(act)
    err = np.abs(np.asarray(pred) - info['utilization']).max()
    max_pred_err = max(max_pred_err, err)
check('committed load of every chosen plan <= cap', cap_ok)
check('no job planned after its latest start unless capacity is full', dl_ok)
check('jobs at their latest start are started', due_ok, f'{n_due} due job-steps, {seen_q} queued job-steps')
check('realized utilization = predicted utilization of the current step', max_pred_err < 1e-9,
      f'max |diff| {max_pred_err:.2e}')

print('3. Capacity repair with a tight cap (cap = 0.25 from the start of the episode)')
geo.cap = 0.25
random.seed(7); np.random.seed(7)
geo.reset(174, 0)
pol.reset(geo, 7)
cap_ok = True
for step in range(30):
    act = pol.act(geo)
    cap_ok &= all(jm.last_plan[i]['occ'].max() <= geo.cap + 1e-9 for i in range(geo.n_sites))
    geo.step(act)
check('plans respect cap = 0.25', cap_ok)
geo.cap = 1.0

print('4. Predicted load (arrivals=none) = known running-job load + the plan\'s queued jobs')
random.seed(5); np.random.seed(5)
geo.reset(174, 0)
jm0 = JobSiteMPC(samples=32, iters=1, arrivals='none')
p0 = RouterWithJMPC(JobRouter('origin'), jm0)
p0.reset(geo, 5)
for _ in range(20):
    geo.step(p0.act(geo))
geo.route(None)
ok = True
for i in range(geo.n_sites):
    run = geo.running(i)
    tau = geo.t + np.arange(jm0.H)
    known = (geo.size[run, i][:, None] * np.clip(geo.end_step[run][:, None] - tau[None, :], 0, 1)).sum(0)
    jm0.plan_site(geo, i)
    P = jm0.last_plan[i]
    ok &= bool(np.allclose(P['running_util'], known, atol=1e-12))
    later = np.zeros(jm0.H)
    for j, c in zip(P['jobs'], P['choice']):  # load the plan adds from queued jobs
        if c < jm0.H:
            k = np.arange(jm0.H)
            later += geo.size[j, i] * np.where(k >= c, np.clip(geo.dur[j] - (k - c), 0, 1), 0)
    ok &= bool(np.allclose(P['util'], known + later, atol=1e-9))
check('predicted load = running jobs\' remaining load + the scheduled queued jobs', ok)

print('5. Hand-built two-job case: urgent job starts now, the job with slack waits for the clean hours')


def two_jobs(g):
    g.n_jobs = 2
    g.arrival = np.zeros(2, np.int64)
    g.dur = np.array([4.0, 4.0])
    g.power_w = np.array([0.1, 0.1]) * g.cap_w[0]
    g.deadline = np.array([4.0, 12.0])
    g.latest_start = g.deadline - g.dur          # urgent: 0 (start now), slack: 8
    g.rigid = np.zeros(2, bool)
    g.origin = np.zeros(2, np.int64)
    g.size = JobSizes(g.power_w, g.cap_w)
    g._arr_ptr = 0


g1 = GeoJobsDC({'sites': site_configs('dccluster5', 2023)[:1], 'days_per_episode': 1, 'target_util': 0.5,
                'routing': 'site_queue'})
g1._make_jobs = lambda: two_jobs(g1)
random.seed(6); np.random.seed(6)
g1.reset(174, 0)
sdc = g1.sites[0]
t0 = sdc.ci_m.time_step
series = np.array(sdc.ci_m.carbon_smooth, dtype=float)
series[t0:t0 + 4] = 900.0                         # dirty now
series[t0 + 4:t0 + 40] = 100.0                    # clean later
sdc.ci_m.carbon_smooth = series
jm1 = JobSiteMPC(forecast='perfect', arrivals='none')
jm1.reset(g1, 0)
g1.route(None)
starts = jm1.starts(g1)[0]
P = jm1.last_plan[0]
choice = dict(zip(P['jobs'].tolist(), P['choice'].tolist()))
check('urgent job (latest start now) starts now', 0 in starts.tolist() and choice[0] == 0, f'choice {choice}')
check('job with slack is held for the clean hours', 1 not in starts.tolist() and choice[1] >= 4, f'choice {choice}')

print('7. Expected arrivals: day-1 fallback and yesterday\'s load from work not known yet (independent loop)')
g2 = make_geo(2, 2)
random.seed(8); np.random.seed(8)
g2.reset(174, 0)
jy = JobSiteMPC(samples=8, iters=1)
jy.reset(g2, 8)
known = np.full(16, 0.1)
fb0 = jy.expected_arrivals(g2, 0, 16, known)
ok_fb = np.allclose(fb0, 0.5 - 0.1)                           # first steps: target_util - known
for _ in range(110):                                         # origin routing, EDF, NOOP (cheap)
    g2.route(None)
    g2.step({'route': None, 'starts': None, 'sites': None})
    if g2.t == 10:
        m = np.asarray(g2.util_history)[:, 0].mean()
        ok_fb &= np.allclose(jy.expected_arrivals(g2, 0, 16, known), np.maximum(m - known, 0))
t = g2.t
ok_y = True
for i in range(g2.n_sites):
    A = jy.expected_arrivals(g2, i, 16, known)
    ref = np.zeros(16)
    for k in range(16):
        tau = t - 96 + k
        for j in range(g2.n_jobs):
            if g2.site[j] == i and t - 96 < g2.arrival[j] <= tau and 0 <= g2.start_step[j] <= tau < g2.end_step[j]:
                ref[k] += g2.size[j, i] * min(max(g2.end_step[j] - tau, 0.0), 1.0)
    ok_y &= np.allclose(A, ref, atol=1e-12)
check('day 1: target_util for the first steps, then the mean realized load, net of known load', ok_fb)
check(f'day 2 (t={t}): yesterday\'s load of jobs that arrived after t-96 = independent loop', ok_y)

print('8. Seed logging')
row_ok = all(len(r) == 8 and r[6] in ('prev', 'now', 'latest', 'empty') and r[7] in ('cem', r[6]) for r in jm.log)
cem_ok = all((r[7] == 'cem') == (r[4] < r[3] - 1e-9) for r in jm.log)
sm = jm.summary()
check('every log row names its best seed and winner', row_ok, f'{len(jm.log)} rows')
check("winner is 'cem' exactly when the search beat every seed", cem_ok)
check('winner shares sum to 1 over site-steps with a queue',
      abs(sum(v for k, v in sm.items() if k.startswith('jmpc_winner_')) - 1) < 1e-9,
      ', '.join(f"{k[12:]} {v:.2f}" for k, v in sm.items() if k.startswith('jmpc_winner_')))

print('6. Spec parsing and defaults')
d = make_jmpc('')
check('defaults: H 16, samples/iters from MPCPolicy (256 / 3), naive value, realistic CI, 15 C, arrivals yesterday',
      (d.H, d.samples, d.iters, d.value.name, d.forecast, d.dc_setpoint, d.arrivals, d.ci_seed)
      == (16, MPCPolicy().samples, MPCPolicy().iters, 'naive', 'realistic', 15.0, 'yesterday', False))
print(f'{sum(results)}/{len(results)} checks passed')
sys.exit(0 if all(results) else 1)

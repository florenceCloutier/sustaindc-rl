"""Checks for mpc_policy.py: simulator clones are exact and isolated, the persistence forecast uses past data only,
parallel rollouts give the same results as serial ones, and the MPC beats doing nothing.
Run from the repo root: python tests/verify_mpc.py"""
import copy, os, random, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import yaml

import utils.reward_creator as rc
from eval_compare import NoOpPolicy, run_episode, split_label
from mpc_policy import (DAY, EXOGENOUS_SERIES, NOOP_JOINT, MPCPolicy, SimCloner, joint_space, make_mpc_policy,
                        persistence_forecast, planning_model)
from sustaindc_env import SustainDC
from sustaindc_single_env import AGENTS, decode_joint_action

with open('harl/configs/envs_cfgs/sustaindc.yaml') as f:
    SCENARIO = {**yaml.safe_load(f), 'days_per_episode': 1, 'agents': list(AGENTS)}
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def trajectory(sdc, actions, include_pv=False):
    out = []
    for a in actions:
        _, _, _, _, info = sdc.step(decode_joint_action(a, 'discrete', include_pv))
        i = info['agent_ls']
        out.append((i['bat_CO2_footprint'], i['ls_tasks_in_queue'], i['bat_SOC'], i['dc_crac_setpoint']))
    return np.array(out)


def started_env(seed=3, steps=5):
    random.seed(seed); np.random.seed(seed)
    sdc = SustainDC(dict(SCENARIO)); sdc.reset()
    for _ in range(steps):
        sdc.step({'agent_ls': 0, 'agent_dc': 1, 'agent_bat': 0})
    return sdc


def metric_drop_checks():
    """Full queue + 'defer' plan: every step drops the flexible tasks. With drop_w=0, a metric rollout must still
    charge them (at the metric's rate at the episode's end, at the terminal rate before), a proxy rollout must not."""
    from mpc_policy import episode_end_task_g, rollout_cost
    from sustaindc_single_env import N_SUB_ACTIONS
    defer = int(np.ravel_multi_index((0, 1, 2), N_SUB_ACTIONS))
    params = {'block': 4, 'drop_w': 0.0, 'overdue_w': 0.0, 'task_kwh': 0.02, 'task_g': 5.0, 'include_pv': False}

    def full_queue_env(steps):
        sdc = started_env(steps=steps)
        ls = sdc.ls_env
        ls.tasks_queue.extend([{'day': ls.current_day, 'hour': ls.current_hour, 'utilization': 1}]
                              * (ls.tasks_queue.maxlen - len(ls.tasks_queue)))
        model = planning_model(sdc, 'oracle')
        return model, SimCloner.shared_objects(model)

    def replay(model, shared, n):
        sim, co2, dropped = SimCloner.clone(model, shared), 0.0, 0
        for _ in range(n):
            _, _, _, truncs, info = sim.step(decode_joint_action(defer, 'discrete'))
            co2 += info['agent_ls']['bat_CO2_footprint']
            dropped += info['agent_ls']['ls_tasks_dropped']
            if truncs['__all__']:
                break
        return sim, co2, dropped

    plan = np.full(2, defer)  # 8 steps
    model, shared = full_queue_env(5)
    proxy = rollout_cost(model, shared, plan, {**params, 'end_cost': 'proxy'})
    metric = rollout_cost(model, shared, plan, {**params, 'end_cost': 'metric'})
    sim, _, dropped = replay(model, shared, 8)
    ci = sim.ci_m.carbon_smooth[sim.ci_m.time_step:sim.ci_m.time_step + DAY]
    check("mid-episode: the deferred tasks are dropped", dropped > 0, f"{dropped} tasks")
    check("mid-episode: metric = proxy + dropped tasks at the terminal rate",
          np.isclose(metric - proxy, params['task_kwh'] * float(np.mean(ci)) * dropped),
          f"{(metric - proxy) / 1e3:.2f} kg for {dropped} tasks")

    model, shared = full_queue_env(DAY - 6)  # the 8-step plan reaches the end of the 1-day episode
    metric = rollout_cost(model, shared, plan, {**params, 'end_cost': 'metric'})
    sim, co2, dropped = replay(model, shared, 8)
    want = co2 + episode_end_task_g(sim) * (len(sim.ls_env.tasks_queue) + dropped)
    check("episode end: metric = CO2 + (queued + dropped) at the metric's per-task rate",
          dropped > 0 and np.isclose(metric, want), f"{dropped} dropped, {metric / 1e3:.2f} vs {want / 1e3:.2f} kg")


def main():
    print("1. Clones are exact models and leave the live simulator untouched")
    sdc = started_env()
    actions = np.random.default_rng(0).integers(27, size=40)
    history_before = list(rc.energy_history)
    clone = SimCloner.clone(sdc)
    traj_clone = trajectory(clone, actions)
    check("rollout on a clone does not touch the global reward history", list(rc.energy_history) == history_before)
    check("clone shares the static time series", clone.ci_m.carbon_smooth is sdc.ci_m.carbon_smooth)
    check("clone has its own task queue", clone.ls_env.tasks_queue is not sdc.ls_env.tasks_queue)
    traj_live = trajectory(sdc, actions)
    check("live env after the rollout follows the same trajectory as the clone", np.allclose(traj_clone, traj_live),
          f"max diff {np.abs(traj_clone - traj_live).max():.3g}")

    print("2. Persistence forecast uses past data only")
    x = np.arange(10 * DAY, dtype=float)
    t = 3 * DAY + 10
    fc = persistence_forecast(x, t, days=1)
    check("values up to the current step unchanged", np.array_equal(fc[:t + 1], x[:t + 1]))
    check("next day = same time yesterday", np.array_equal(fc[t + 1:t + 1 + DAY], x[t + 1 - DAY:t + 1]))
    check("later days repeat the profile", np.array_equal(fc[t + 1 + DAY:t + 1 + 2 * DAY], fc[t + 1:t + 1 + DAY]))
    fc2 = persistence_forecast(x, t, days=2)
    check("2-day average", np.allclose(fc2[t + 1:t + 1 + DAY],
                                       (x[t + 1 - DAY:t + 1] + x[t + 1 - 2 * DAY:t + 1 - DAY]) / 2))
    check("early steps fall back to the oldest available value", np.all(persistence_forecast(x, 5)[6:DAY] <= 5))

    sdc = started_env()
    ci_live = sdc.ci_m.carbon_smooth.copy()
    model = planning_model(sdc, 'persistence')
    tc = sdc.ci_m.time_step
    check("live CI series untouched", np.array_equal(sdc.ci_m.carbon_smooth, ci_live))
    check("planning model CI is the forecast after now",
          np.array_equal(model.ci_m.carbon_smooth[tc + 1:tc + 1 + DAY], ci_live[tc + 1 - DAY:tc + 1]))
    check("planning model CI is the truth up to now", np.array_equal(model.ci_m.carbon_smooth[:tc + 1], ci_live[:tc + 1]))
    check("all exogenous series replaced (incl. PV)", all(
        getattr(getattr(model, m), a) is not getattr(getattr(sdc, m), a)
        for m, attrs in EXOGENOUS_SERIES.items() for a in attrs) and 'pv_m' in EXOGENOUS_SERIES)

    # Two simulators identical up to now but with a different future: persistence must plan the same, oracle not.
    twin = copy.deepcopy(sdc)
    for m, attrs in EXOGENOUS_SERIES.items():
        mgr = getattr(twin, m)
        for a in attrs:
            arr = getattr(mgr, a).copy()
            arr[mgr.time_step + 1:] = arr[mgr.time_step + 1:][::-1]  # scramble the future
            setattr(mgr, a, arr)
    plans = {}
    for fc_kind in ('persistence', 'oracle'):
        for name, env in (('real', sdc), ('twin', twin)):
            p = MPCPolicy(horizon=32, block=4, samples=16, iters=2, forecast=fc_kind)
            p.reset(7)
            p.act_joint(env)
            plans[fc_kind, name] = p.plan
    check("persistence: same plan whatever the true future",
          np.array_equal(plans['persistence', 'real'], plans['persistence', 'twin']))
    check("oracle: plan depends on the true future", not np.array_equal(plans['oracle', 'real'], plans['oracle', 'twin']))

    pv_scn = {**SCENARIO, 'pv_config': {'capacity_kWp': 500}}
    random.seed(3); np.random.seed(3)
    pv_env = SustainDC(dict(pv_scn)); pv_env.reset()
    tp = pv_env.pv_m.time_step
    pv_model = planning_model(pv_env, 'persistence')
    check("PV forecast is yesterday's profile",
          pv_env.pv_m.enabled and np.array_equal(pv_model.pv_m.pv_kw[tp + 1:tp + 1 + DAY], pv_env.pv_m.pv_kw[tp + 1 - DAY:tp + 1]))

    print("3. Parameter and spec parsing")
    p = make_mpc_policy('horizon=50,block=8,samples=4,iters=2')
    check("horizon rounds up to whole blocks", (p.horizon, p.n_blocks, p.replan) == (56, 7, 8))
    for bad in ('horizn=10', 'forecast=crystal_ball'):
        try:
            make_mpc_policy(bad); check(f"bad parameter rejected: {bad}", False)
        except ValueError:
            check(f"bad parameter rejected: {bad}", True)
    cases = {
        'mpc_joint': ('mpc_joint', ''), 'mpc_joint=lbl': ('mpc_joint', 'lbl'),
        'mpc_joint:forecast=persistence': ('mpc_joint:forecast=persistence', ''),
        'mpc_joint:horizon=96,forecast=persistence=lbl': ('mpc_joint:horizon=96,forecast=persistence', 'lbl'),
        'mpc:H=16,forecast=realistic': ('mpc:H=16,forecast=realistic', ''),  # mpc_value.py specs
        'mpc:H=8,value=naive=mpc8': ('mpc:H=8,value=naive', 'mpc8'),
        'mpc:value=runs/v.npz': ('mpc:value=runs/v.npz', ''),
        'rule:ls,dc,bat=lbl': ('rule:ls,dc,bat', 'lbl'),
        'rule:bat:bat_lo=0.2': ('rule:bat:bat_lo=0.2', ''),
        'rule:bat:bat_lo=0.2=lbl': ('rule:bat:bat_lo=0.2', 'lbl'),
        'sb3:results/run:best_model=ppo': ('sb3:results/run:best_model', 'ppo'),
    }
    wrong = {s: split_label(s) for s, want in cases.items() if split_label(s) != want}
    check("eval_compare spec labels", not wrong, f"wrong: {wrong}" if wrong else "")

    print("3b. end_cost=metric charges dropped tasks as unexecuted work (they never run)")
    metric_drop_checks()

    print("4. One-day episodes vs do-nothing (same seed)")
    env = SustainDC(dict(SCENARIO))
    noop, fp_noop = run_episode(env, NoOpPolicy(), 1000)
    for fc_kind in ('oracle', 'persistence'):
        mpc = MPCPolicy(horizon=32, block=4, samples=16, iters=2, forecast=fc_kind)
        m, fp = run_episode(env, mpc, 1000)
        check(f"{fc_kind}: same exogenous inputs as noop", fp == fp_noop)
        check(f"{fc_kind}: work-adjusted CO2 lower than noop", m['co2_work_adjusted'] < noop['co2_work_adjusted'],
              f"{m['co2_work_adjusted']:.1f} vs {noop['co2_work_adjusted']:.1f} kg (raw {m['co2']:.1f} vs {noop['co2']:.1f})")
        check(f"{fc_kind}: no dropped tasks", m['tasks_dropped'] == 0, f"{m['tasks_dropped']:.0f}")
        print(f"     planning: {mpc.stats['replans']} replans, {mpc.stats['rollouts']} rollouts, "
              f"{mpc.stats['plan_seconds']:.1f}s")

    print("5. Parallel rollouts match serial ones")
    serial = MPCPolicy(horizon=32, block=4, samples=16, iters=2, forecast='persistence')
    m_serial, _ = run_episode(env, serial, 1001)
    parallel = MPCPolicy(horizon=32, block=4, samples=16, iters=2, forecast='persistence', workers=4)
    try:
        m_par, _ = run_episode(env, parallel, 1001)
    finally:
        parallel.close()
    check("identical episode metrics with workers=4", m_par == m_serial)
    print(f"     planning time: serial {serial.stats['plan_seconds']:.1f}s, 4 workers {parallel.stats['plan_seconds']:.1f}s")

    print("6. Agent-dispatched PV (include_pv): 81 joint actions, the PV action reaches the env")
    pv_act = {**SCENARIO, 'location': 'az', 'pv_config': {'capacity_kWp': 1000}, 'include_pv': True}
    check("joint space: 27 without PV, 81 with PV actions; do-nothing uses PV",
          joint_space(False) == (27, NOOP_JOINT) and joint_space(True)[0] == 81
          and decode_joint_action(joint_space(True)[1], 'discrete', True) == {'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2})
    random.seed(3); np.random.seed(3)
    sdc = SustainDC(dict(pv_act)); sdc.reset()
    for _ in range(40):  # into daylight
        sdc.step({'agent_ls': 1, 'agent_dc': 1, 'agent_bat': 2})
    actions = np.random.default_rng(1).integers(81, size=40)
    clone = SimCloner.clone(sdc)
    t_clone = trajectory(clone, actions, include_pv=True)
    t_live = trajectory(sdc, actions, include_pv=True)
    check("clone is exact with PV actions (incl. resale credit)", np.allclose(t_clone, t_live),
          f"max diff {np.abs(t_clone - t_live).max():.3g}")
    env = SustainDC(dict(pv_act))
    noop, _ = run_episode(env, NoOpPolicy(), 1000)
    pv_seen, bat_seen = [], []

    class Traced(MPCPolicy):
        def act(self, sdc):
            a = super().act(sdc)
            bat_seen.append(a['agent_bat'])
            return a
    mpc = Traced(horizon=32, block=4, samples=16, iters=2, forecast='persistence')
    m, _ = run_episode(env, mpc, 1000)
    pv_ids = np.array(bat_seen) // 3
    check("MPC plans over 81 actions and sends Discrete(9) battery actions",
          mpc.n_joint == 81 and mpc.include_pv and max(bat_seen) <= 8, f"battery actions used {sorted(set(bat_seen))}")
    check("PV actions beyond 'use' are chosen", (pv_ids > 0).any(),
          f"use/battery/resell = {np.bincount(pv_ids, minlength=3).tolist()}")
    check("work-adjusted CO2 lower than noop with PV actions", m['co2_work_adjusted'] < noop['co2_work_adjusted'],
          f"{m['co2_work_adjusted']:.1f} vs {noop['co2_work_adjusted']:.1f} kg")
    plain = MPCPolicy(horizon=32, block=4, samples=16, iters=2, forecast='persistence')
    run_episode(SustainDC(dict(SCENARIO)), plain, 1000)
    check("without PV the space stays 27 actions", plain.n_joint == 27 and not plain.include_pv)

    print(f"\n{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == '__main__':  # required: rollout workers are started with 'spawn', which re-imports this module
    sys.exit(0 if main() else 1)

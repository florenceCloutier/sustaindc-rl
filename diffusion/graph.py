"""Problem instance at one decision epoch (a 15-min step with arrivals): a bipartite graph of this step's arriving jobs
and the sites, plus the site state needed to decode and evaluate any routing offline (no simulator).

Everything comes from what the forecast-only planners see (geo_mpc_forecast.ForecastInputs): the CI forecaster
(median and 0.1 / 0.9 quantiles; the current step measured), yesterday's weather through the energy lines, the
committed and queued load. Never the true future.

    nodes   jobs: this step's arrivals in geo.arrivals() order (optionally forecast job nodes, marked; off by default)
            sites
    edges   job-site pairs where the job can be placed: rigid jobs only at their origin; otherwise the sites that pass
            the planners' admission test at the start of the epoch (the job fits at its latest start with every job
            already queued there at its latest start, geo_index.IndexPolicy._latest_profile); a job admitted nowhere
            keeps every site (the decoder's overflow fallback can send it anywhere). Optional top-k pruning by
            the job's estimated kg at each site (k=None: no pruning); a pruned instance carries 'fallback_kg' (J, N)
            for the decoder.
    variable one binary per edge, exactly one selected per (non-forecast) job (enforced by decode.py)

Features (all finite, roughly unit scale):
    job   log power (kW), duration / 26 steps, slack / 13 steps, rigid, forecast-node flag, share of sites admitted
    site  capacity (MW / 2), cooling plant one-hot (3), battery hours / 2, battery SoC, setpoint, local hour (sin,
          cos), queued jobs / 100, queued load, then over the next 12 h (hourly means): free capacity under the
          admission profile, CI forecast q0.1 / q0.5 / q0.9 (/1000), energy-line slope at half load / full-load kWh
    edge  size at the site (x20), is origin, admitted at epoch start, estimated marginal CO2 of the job there if
          started now and at its best start within its slack (kg per unit of job work, on the admission profile's
          load with the forecast CI and energy lines), their difference

Instance arrays are plain numpy (np.savez-able); see INSTANCE_KEYS.
"""
import numpy as np

H_FEAT = 12                    # hours of site look-ahead features
STEPS_H = 4
CAP_MW_SCALE, BAT_H_SCALE = 2.0, 2.0
DC_CONFIGS = ('dc_config.json', 'dc_config_efficient.json', 'dc_config_legacy.json')
JOB_FEATS = 6
SITE_FEATS = 11 + 5 * H_FEAT   # 9 static + queue (2) + free, CI q0.1/0.5/0.9, slope (12 h each)
EDGE_FEATS = 6


def _step_slope(sl, ic, u):
    """Slope (kWh per unit load per step) of the active energy line at load u: sl[..., argmax_k(sl u + ic)]."""
    k = np.argmax(sl * u[..., None] + ic, axis=-1)
    return np.take_along_axis(sl, k[..., None], axis=-1)[..., 0]


def window_len(geo):
    """Look-ahead window (steps) covering every queued and arriving job's latest start + duration, + 1."""
    a = geo.active
    w = a[geo.status[a] == 1]
    if not len(w):
        return 1
    return int(np.ceil(max(geo.latest_start[w] + geo.dur[w]) - geo.t)) + 2


def snapshot(pol, geo, W=None):
    """Site state at the current step for the decoder and the evaluator (arrays over a W-step window)."""
    N, t = geo.n_sites, geo.t
    W = int(min(max(W or 0, window_len(geo)), pol.T - t))
    tau = t + np.arange(W)
    run = geo.running()
    rs, rsite = geo.size[run, geo.site[run]], geo.site[run]
    run_util, run_occ = np.zeros((N, W)), np.zeros((N, W))
    np.add.at(run_util, rsite, rs[:, None] * np.clip(geo.end_step[run, None] - tau[None, :], 0.0, 1.0))
    np.add.at(run_occ, rsite, rs[:, None] * (tau[None, :] < np.ceil(geo.end_step[run, None] - 1e-9)))
    a = geo.active
    q = a[(geo.status[a] == 1) & (geo.site[a] >= 0)]
    q = q[np.argsort(geo.latest_start[q], kind='stable')]
    ci = np.stack([pol._ci_window(i, t, W, 0.5) for i in range(N)])
    sl, ic = map(np.stack, zip(*[pol._lines_window(i, t, W) for i in range(N)]))
    return {
        't': np.int64(t), 'W': np.int64(W), 'cap': np.float64(geo.cap),
        'ci': ci, 'sl': sl, 'ic': ic, 'run_util': run_util, 'run_occ': run_occ,
        'q_site': geo.site[q].astype(np.int64), 'q_size': geo.size[q, geo.site[q]].astype(np.float64),
        'q_dur': geo.dur[q].astype(np.float64), 'q_ls': (geo.latest_start[q] - t).astype(np.float64),
        'late_kg': np.float64(2 * 1.0 * 1e3 * 0.25 * float(geo.capacity_mw.max())),   # geo_ppo_planner.late_kg_of
        'cap_w': np.asarray(geo.cap_w, dtype=np.float64),             # site IT capacity (W): forecast-job sizes
    }


def admission_profile(snap, n):
    """(N, n) occupancy if every queued job starts at its latest start (IndexPolicy._latest_profile, offline)."""
    N = snap['run_occ'].shape[0]
    prof = np.zeros((N, n))
    m = min(n, snap['run_occ'].shape[1])
    prof[:, :m] = snap['run_occ'][:, :m]
    if len(snap['q_site']):
        s0 = np.maximum(np.floor(snap['q_ls'] + 1e-9).astype(int), 0)
        d = np.ceil(snap['q_dur'] - 1e-9).astype(int)
        o = np.arange(n)[None, :]
        np.add.at(prof, snap['q_site'], snap['q_size'][:, None] * ((o >= s0[:, None]) & (o < (s0 + d)[:, None])))
    return prof


def jobs_block(geo):
    """Arriving jobs (geo.arrivals() order) as arrays."""
    arr = geo.arrivals()
    t = geo.t
    return {'job_id': arr.astype(np.int64), 'power_w': geo.power_w[arr].astype(np.float64),
            'dur': geo.dur[arr].astype(np.float64), 'ls': (geo.latest_start[arr] - t).astype(np.float64),
            'rigid': geo.rigid[arr].astype(bool), 'origin': geo.origin[arr].astype(np.int64),
            'size': np.asarray(geo.size[arr], dtype=np.float64).reshape(len(arr), geo.n_sites)}


def admitted(jobs, prof, cap):
    """(J, N) bool: job fits at its latest start on the admission profile (before any of this epoch's routing)."""
    J, N = jobs['size'].shape
    out = np.zeros((J, N), dtype=bool)
    for k in range(J):
        last = int(max(np.floor(jobs['ls'][k] + 1e-9), 0))
        span = int(np.ceil(jobs['dur'][k] - 1e-9))
        out[k] = prof[:, last:last + span].max(axis=1, initial=0.0) + jobs['size'][k] <= cap + 1e-12
    return out


def marginal_co2(jobs, snap, prof):
    """(J, N, 2): kg CO2 per unit of job work (size x duration) if the job starts now / at its best start within its
    slack, on the admission profile's load, forecast CI and energy lines (marginal slope of the active line)."""
    W = int(snap['W'])
    base = prof[:, :W] if prof.shape[1] >= W else np.pad(prof, ((0, 0), (0, W - prof.shape[1])))
    slope = _step_slope(snap['sl'], snap['ic'], np.minimum(base, 1.0))        # (N, W) kWh / unit / step
    rate = snap['ci'] * slope / 1e3                                            # kg per unit load per step
    c = np.concatenate([np.zeros((rate.shape[0], 1)), np.cumsum(rate, axis=1)], axis=1)
    J, N = jobs['size'].shape
    out = np.zeros((J, N, 2))
    for k in range(J):
        span = max(int(np.ceil(jobs['dur'][k] - 1e-9)), 1)
        last = int(min(max(np.floor(jobs['ls'][k] + 1e-9), 0), W - span))
        starts = np.arange(max(last, 0) + 1)
        tot = c[:, np.minimum(starts + span, W)] - c[:, starts]                # (N, starts)
        out[k, :, 0] = tot[:, 0] / span
        out[k, :, 1] = tot.min(axis=1) / span
    return out


def site_features(geo, pol, snap, prof):
    N, t = geo.n_sites, geo.t
    n = H_FEAT * STEPS_H
    free = 1.0 - (prof[:, :n] if prof.shape[1] >= n else np.pad(prof, ((0, 0), (0, n - prof.shape[1])),
                                                                 constant_values=0.0))
    free = free.reshape(N, H_FEAT, STEPS_H).mean(-1)
    W = 1 + n
    memo, ciq = {}, []
    for i in range(N):
        key = geo.site_configs[i]['location']
        if key not in memo:
            memo[key] = np.concatenate([pol._ci_window(i, t, W, q)[1:].reshape(H_FEAT, STEPS_H).mean(1) / 1000
                                        for q in (0.1, 0.5, 0.9)])
        ciq.append(memo[key])
    cap_kwh = geo.capacity_mw * 1e3 * 0.25
    k_half = 5                                                         # TANGENT_LOADS[5] = 0.5
    slope = np.stack([pol._lines_window(i, t, W)[0][1:, k_half].reshape(H_FEAT, STEPS_H).mean(1) / cap_kwh[i]
                      for i in range(N)])
    cfg = np.array([[float(c.get('dc_config_file', 'dc_config.json') == f) for f in DC_CONFIGS]
                    for c in geo.site_configs])
    bat_h = np.array([float(c.get('max_bat_cap_Mw') or 0.0) / max(float(c.get('datacenter_capacity_mw', 1.0)), 1e-9)
                      for c in geo.site_configs]) / 1.2
    hour = ((geo.utc0 + t) // 4 + geo.utc_offsets) % 24
    g = geo.site_groups()
    nq = np.array([len(g['queue'][i]) for i in range(N)], dtype=float)
    qload = np.array([geo.size[g['queue'][i], i].sum() for i in range(N)])
    soc = np.array([s.bat_env.get_battery_soc() for s in geo.sites])
    stpt = np.array([float(s.dc_env.raw_curr_stpt) for s in geo.sites])
    static = np.column_stack([geo.capacity_mw / CAP_MW_SCALE, cfg, bat_h / BAT_H_SCALE, soc, (stpt - 20.0) / 5.0,
                              np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
    return static, free, np.stack(ciq), slope, nq, qload


def build_instance(pol, geo, k=None, W=None):
    """Instance dict at the current step (call before routing this step's arrivals). pol: a ForecastInputs +
    IndexPolicy object reset on this episode (the forecast-only planners, B1, _ForecastLoop). W: snapshot window
    (default window_len(geo); longer to evaluate forecast jobs too)."""
    snap = snapshot(pol, geo, W)
    jobs = jobs_block(geo)
    J, N = jobs['size'].shape
    n_adm = int(np.ceil(max(jobs['ls'].max(initial=0) + jobs['dur'].max(initial=0), H_FEAT * STEPS_H))) + 2
    prof = admission_profile(snap, n_adm)
    adm = admitted(jobs, prof, snap['cap'])
    mco2 = marginal_co2(jobs, snap, prof)
    # candidate edges
    cand = adm.copy()
    none = ~cand.any(axis=1)
    cand[none] = True                                                  # admitted nowhere: overflow fallback anywhere
    cand[jobs['rigid']] = False
    cand[np.flatnonzero(jobs['rigid']), jobs['origin'][jobs['rigid']]] = True
    pruned = k is not None and k < N
    if pruned:
        # rank by the job's own estimated kg (marginal CO2 per unit load x its size at that site): per unit load alone
        # favours small sites on mixed-capacity fleets, and every job would get the same few candidates
        kg = mco2[:, :, 1] * jobs['size']
        score = np.where(cand, kg, np.inf)
        keep = np.zeros_like(cand)
        top = np.argsort(score, axis=1, kind='stable')[:, :k]
        np.put_along_axis(keep, top, True, axis=1)
        cand &= keep
    jj, ii = np.nonzero(cand)
    # features
    static, free, ciq, slope, nq, qload = site_features(geo, pol, snap, prof)
    site_feat = np.concatenate([static, (nq / 100.0)[:, None], qload[:, None], free, ciq, slope], axis=1)
    job_feat = np.column_stack([np.log(jobs['power_w'] / 1e3 + 1e-3), jobs['dur'] / 26.0, jobs['ls'] / 13.0,
                                jobs['rigid'].astype(float), np.zeros(J), adm.mean(axis=1)])
    m = mco2[jj, ii]
    edge_feat = np.column_stack([jobs['size'][jj, ii] * 20.0, (jobs['origin'][jj] == ii).astype(float),
                                 adm[jj, ii].astype(float), m[:, 0] * 10.0, m[:, 1] * 10.0, (m[:, 0] - m[:, 1]) * 10.0])
    inst = {**{f'snap_{key}': v for key, v in snap.items()}, **{f'job_{key}': v for key, v in jobs.items()},
            'job_feat': job_feat.astype(np.float32), 'site_feat': site_feat.astype(np.float32),
            'edge_index': np.stack([jj, ii]).astype(np.int64), 'edge_feat': edge_feat.astype(np.float32),
            'n_sites': np.int64(N), 'k': np.int64(-1 if k is None else k)}
    if pruned:      # decoder fallback when no candidate edge fits: the cheapest site (estimated kg) where the job fits
        inst['fallback_kg'] = kg.astype(np.float32)
    return inst


def snap_of(inst):
    return {key[len('snap_'):]: v for key, v in inst.items() if key.startswith('snap_')}


def jobs_of(inst):
    return {key[len('job_'):]: v for key, v in inst.items() if key.startswith('job_') and key != 'job_feat'}

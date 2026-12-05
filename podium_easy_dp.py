import json, math, sys, time, itertools, tempfile
from pathlib import Path
import numpy as np

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.fast_lambert import FastLambertSolver

def load_prob(f, min_tof, max_t):
    lines = open(f).readlines()
    with tempfile.NamedTemporaryFile('w', suffix='.kttsp', delete=False) as tf:
        p = Path(tf.name)
        for l in lines:
            tf.write(f'p kttsp 0.0 {min_tof} {max_t} 100.0\n' if l.startswith('p ') else l)
    pr = TomatoProblem(str(p), max_revs=20)
    p.unlink()
    return pr

pr = load_prob('problems/easy.kttsp', 0.001, 200.0)
opt = FastLambertSolver(pr, max_revs=20)
orbits = pr.tomato_orbital_parameters
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# Precompute cluster definitions
low = [i for i in range(49) if a_km[i] < 6000]
high = [i for i in range(49) if a_km[i] >= 6000]
l0 = [i for i in low if abs(inc_deg[i]) < 5]
l90 = [i for i in low if abs(inc_deg[i] - 90) < 5]
l180 = [i for i in low if abs(inc_deg[i] - 180) < 5]
h0 = [i for i in high if inc_deg[i] < 3.0]
lad_up1 = sorted([i for i in high if 3.0 <= inc_deg[i] < 88.0], key=lambda i: inc_deg[i])
h90 = [i for i in high if 88.0 <= inc_deg[i] < 93.0]
lad_up2 = sorted([i for i in high if 93.0 <= inc_deg[i] < 177.0], key=lambda i: inc_deg[i])
h180 = [i for i in high if inc_deg[i] >= 177.0]

def get_pareto_arrivals(u: int, v: int, t_ready: float, is_exc: bool = False,
                        n_buckets: int = 8, bucket_period: float = 1.9084, max_extra_wait: float = 2.0):
    """Find earliest feasible arrival in each orbital phase bucket [0..n_buckets-1] and global earliest."""
    dv_limit = 600.0 if is_exc else 100.0
    if opt.ideal_dv_lb[u, v] > dv_limit:
        return []
    low_u, low_v = a_km[u] < 8000.0, a_km[v] < 8000.0
    if is_exc:
        dts, waits, tofs = opt._ex_sched
    elif low_u and low_v:
        dts, waits, tofs = opt._ll_sched
    else:
        dts, waits, tofs = opt._hh_sched

    tu, tv = opt.tomatoes[u], opt.tomatoes[v]
    eph_u, eph_v = {}, {}
    buckets = {}  # b_id -> (arr, dep, tof, dv)
    earliest_arr = None

    for idx in range(len(dts)):
        dt = float(dts[idx])
        if earliest_arr is not None and (t_ready + dt) > earliest_arr + max_extra_wait:
            break
        w = float(waits[idx])
        t = float(tofs[idx])
        dep = t_ready + w
        arr = t_ready + dt
        b_id = int(((arr % bucket_period) / bucket_period) * n_buckets) % n_buckets
        if b_id in buckets:
            continue
        if w not in eph_u: eph_u[w] = tu.eph(dep)
        if dt not in eph_v: eph_v[dt] = tv.eph(arr)
        ri, vi = eph_u[w]
        rj, vj = eph_v[dt]
        dv = opt.fast_eval(ri, vi, rj, vj, t)
        if dv <= dv_limit:
            buckets[b_id] = (arr, dep, t, dv)
            if earliest_arr is None:
                earliest_arr = arr
            if len(buckets) >= n_buckets:
                break

    res = sorted(buckets.values(), key=lambda x: x[0])
    return res[:4]

# Phase-bucketed DP along a fixed sequence!
def dp_optimize_timing(seq, crossings_set, extra_exc=None, beam_k=4):
    # State: (arr, path_deps, path_tofs, path_dvs)
    states = [(0.0, [], [], [])]
    period = 1.9084
    for k in range(len(seq) - 1):
        u, v = seq[k], seq[k+1]
        is_exc = (k in crossings_set) or (k == extra_exc)
        next_buckets = {}  # phase_bucket -> best state (earliest arr in that bucket)
        global_best_arr = None
        # Expand from earliest states first
        for arr_k, p_deps, p_tofs, p_dvs in states:
            cands = get_pareto_arrivals(u, v, arr_k, is_exc=is_exc, n_buckets=4, bucket_period=period, max_extra_wait=0.8)
            for arr_n, dep_n, tof_n, dv_n in cands:
                if global_best_arr is None or arr_n < global_best_arr:
                    global_best_arr = arr_n
                b_id = int(((arr_n % period) / period) * 6) % 6
                if b_id not in next_buckets or arr_n < next_buckets[b_id][0]:
                    next_buckets[b_id] = (arr_n, p_deps + [dep_n], p_tofs + [tof_n], p_dvs + [dv_n])
        if not next_buckets:
            return None
        cand_states = sorted(next_buckets.values(), key=lambda x: x[0])
        min_a = cand_states[0][0]
        states = [s for s in cand_states if s[0] <= min_a + 1.0][:beam_k]
    return states[0]

# Test DP timing on existing easy_best.json sequence first!
data = json.load(open(project_root / "results" / "easy_best.json"))
orig_seq = data['sequence']
crossings = {k for k in range(len(orig_seq)-1) if abs(a_km[orig_seq[k]] - a_km[orig_seq[k+1]]) > 5000}
print(f"Testing Phase-Bucketed DP on current easy_best.json sequence (orig={data['finish_day']:.4f}d)...", flush=True)
t0 = time.time()
dp_res = dp_optimize_timing(orig_seq, crossings, extra_exc=12, beam_k=4)
if dp_res:
    print(f"  DP on orig_seq (exc=12): finish = {dp_res[0]:.4f}d (in {time.time()-t0:.1f}s)", flush=True)

# Try ALL intra-shell legs as 5th exception with DP!
best_dp_orig = dp_res
best_exc_leg = 12
for b_leg in [36, 29, 9, 10, 17, 18, 14, 7]:
    r = dp_optimize_timing(orig_seq, crossings, extra_exc=b_leg, beam_k=4)
    if r:
        print(f"  DP on orig_seq (5th exc leg {b_leg:2d}: {orig_seq[b_leg]:2d}->{orig_seq[b_leg+1]:2d}): {r[0]:.4f}d", flush=True)
        if best_dp_orig is None or r[0] < best_dp_orig[0]:
            best_dp_orig = r
            best_exc_leg = b_leg
print(f"Best DP on orig_seq: {best_dp_orig[0]:.4f}d (5th exc leg {best_exc_leg})")

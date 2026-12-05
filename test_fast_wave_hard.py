import json, math, sys, time, tempfile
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

pr = load_prob('problems/hard.kttsp', 6.944444444444445e-4, 3000.0)
opt = FastLambertSolver(pr, max_revs=20)
orbits = pr.tomato_orbital_parameters
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

def get_exact_u(tomato, t_days):
    r, v = tomato.eph(t_days)
    h = np.cross(r, v)
    hu = h / np.linalg.norm(h)
    nn = np.cross([0, 0, 1], hu)
    n_norm = np.linalg.norm(nn)
    nu = nn / n_norm if n_norm > 1e-6 else np.array([1.0, 0.0, 0.0])
    pu = np.cross(hu, nu)
    return math.degrees(math.atan2(np.dot(r, pu), np.dot(r, nu)) % (2 * math.pi))

# Fast wave-probe schedules (ascending dt!)
def make_sched(waits, tofs):
    w_g, t_g = np.meshgrid(waits, tofs, indexing='ij')
    dt = w_g + t_g
    o = np.argsort(dt.ravel(), kind='mergesort')
    return dt.ravel()[o], w_g.ravel()[o], t_g.ravel()[o]

# High shell fast probe: Tier 1 (< 0.75d)
T1_DTS, T1_W, T1_T = make_sched(np.array([0.0, 0.03, 0.07]), np.array([0.08, 0.12, 0.17, 0.22, 0.28, 0.35, 0.43, 0.52, 0.62]))
# Tier 2 (< 1.8d)
T2_DTS, T2_W, T2_T = make_sched(np.array([0.0, 0.05, 0.12, 0.22, 0.35]), np.array([0.65, 0.78, 0.92, 1.05, 1.20, 1.38, 1.58]))

def fast_probe_high(u, v, t_ready, tier1_only=False):
    if opt.ideal_dv_lb[u, v] > 100.0:
        return None
    tu, tv = opt.tomatoes[u], opt.tomatoes[v]
    eph_u, eph_v = {}, {}
    for idx in range(len(T1_DTS)):
        w, t, dt = float(T1_W[idx]), float(T1_T[idx]), float(T1_DTS[idx])
        dep, arr = t_ready + w, t_ready + dt
        if w not in eph_u: eph_u[w] = tu.eph(dep)
        if dt not in eph_v: eph_v[dt] = tv.eph(arr)
        dv = opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
        if dv <= 100.0:
            return (arr, dep, t, dv)
    if tier1_only:
        return None
    for idx in range(len(T2_DTS)):
        w, t, dt = float(T2_W[idx]), float(T2_T[idx]), float(T2_DTS[idx])
        dep, arr = t_ready + w, t_ready + dt
        if w not in eph_u: eph_u[w] = tu.eph(dep)
        if dt not in eph_v: eph_v[dt] = tv.eph(arr)
        dv = opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
        if dv <= 100.0:
            return (arr, dep, t, dv)
    return None

# Test on H0 (158 targets) from t=0 to measure speed and segment duration!
high = np.where(a_km >= 6000)[0]
h0 = [int(i) for i in high if abs(inc_deg[i]) < 3.0]
lad2 = [int(i) for i in high if 3.0 <= inc_deg[i] <= 87.0]

def surf_high_cluster_fast(nodes, start_node, t0, n_probe=24):
    unv = set(nodes)
    unv.discard(start_node)
    curr = start_node
    cur_t = float(t0)
    tour = [curr]
    durs = []
    while unv:
        u_c = get_exact_u(opt.tomatoes[curr], cur_t)
        # Compute candidate pool:
        # 1. Compute u_v for all unvisited in cluster
        # 2. Rank by forward phase arc! Crucial: if di > 0.6°, avoid tiny du (< 12°) which incur 1/sin(du) penalty!
        # Also add mild isolation pull near end so edge-of-band targets aren't stranded
        cands = []
        # Compute inc spread of unvisited
        rem_incs = [inc_deg[v] for v in unv]
        i_min, i_max = min(rem_incs), max(rem_incs)
        for v in unv:
            di = abs(inc_deg[v] - inc_deg[curr])
            if di > 4.5:
                continue
            u_v = get_exact_u(opt.tomatoes[v], cur_t)
            du = (u_v - u_c) % 360.0
            # Effective angular penalty: small du with large di is bad!
            # Ideal du for fast transfer: 15°..100°
            if du < 12.0 and di > 0.7:
                phase_pen = du + 120.0
            elif du < 5.0:
                phase_pen = du + 80.0
            else:
                phase_pen = du
            # Slight bonus for extreme inclination targets when cluster gets small
            edge_bonus = 0.0
            if len(unv) < 40 and (inc_deg[v] == i_min or inc_deg[v] == i_max):
                edge_bonus = -15.0
            cands.append((phase_pen + di * 8.0 + edge_bonus, v))
        cands.sort(key=lambda x: x[0])
        pool = [x[1] for x in cands[:n_probe]]
        if not pool:
            pool = sorted(unv, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:8]

        best_res = None
        best_v = None
        # First pass: tier1_only on all pool!
        for v in pool:
            r = fast_probe_high(curr, v, cur_t, tier1_only=True)
            if r is not None and (best_res is None or r[0] < best_res[0]):
                best_res = r
                best_v = v
                if r[0] - cur_t < 0.16:
                    break
        if best_res is None:
            for v in pool[:10]:
                r = fast_probe_high(curr, v, cur_t, tier1_only=False)
                if r is not None and (best_res is None or r[0] < best_res[0]):
                    best_res = r
                    best_v = v
        if best_res is None:
            for v in sorted(unv, key=lambda x: abs(inc_deg[x] - inc_deg[curr]))[:6]:
                cut = (best_res[0] - cur_t) if best_res is not None else None
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False, max_dt_cut=cut)
                if r is not None and (best_res is None or r[0] < best_res[0]):
                    best_res = r
                    best_v = v
        if best_res is None:
            for v in sorted(unv, key=lambda x: abs(inc_deg[x] - inc_deg[curr])):
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                if r is not None:
                    best_res = r
                    best_v = v
                    break
        durs.append(best_res[0] - cur_t)
        cur_t = best_res[0]
        curr = best_v
        unv.remove(curr)
        tour.append(curr)
        if len(tour) % 20 == 0 or len(unv) < 5:
            print(f"  step {len(tour)}/{len(nodes)}: cur_t={cur_t:.2f}d, last={durs[-1]:.3f}d, rem={len(unv)}", flush=True)
    return tour, durs, cur_t

t_s = time.time()
tour, durs, fin = surf_high_cluster_fast(h0, h0[0], 0.0, n_probe=24)
arr = np.array(durs)
print(f"H0 ({len(arr)} legs) in {time.time()-t_s:.2f}s: sum={fin:.2f}d (was 92.48d!), mean={arr.mean():.3f}d, med={np.median(arr):.3f}d, max={arr.max():.2f}d, >1.0d: {np.sum(arr>1.0)}")

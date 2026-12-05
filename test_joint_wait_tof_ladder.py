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

def make_dt_filtered_sched(waits, tofs, dt_min, dt_max):
    w_g, t_g = np.meshgrid(waits, tofs, indexing='ij')
    dt = w_g + t_g
    mask = (dt >= dt_min) & (dt <= dt_max)
    dt_m, w_m, t_m = dt[mask], w_g[mask], t_g[mask]
    o = np.argsort(dt_m, kind='mergesort')
    return dt_m[o], w_m[o], t_m[o]

# Full joint (wait, tof) grid covering ALL node-wait combinations sorted strictly by dt!
# Tier 1: dt <= 1.20d (242 points)
T1_DTS, T1_W, T1_T = make_dt_filtered_sched(
    np.arange(0.0, 1.00, 0.05),
    np.arange(0.04, 1.15, 0.05),
    0.04, 1.20
)
# Tier 2: 1.20 < dt <= 2.40d
T2_DTS, T2_W, T2_T = make_dt_filtered_sched(
    np.arange(0.0, 1.50, 0.10),
    np.arange(0.30, 2.30, 0.10),
    1.20, 2.40
)
# Tier 3: > 2.40d
T3_DTS, T3_W, T3_T = make_dt_filtered_sched(
    np.arange(0.0, 2.00, 0.20),
    np.arange(1.20, 6.00, 0.20),
    2.40, 8.00
)

print(f"Grid sizes: T1={len(T1_DTS)}, T2={len(T2_DTS)}, T3={len(T3_DTS)}")

def probe_pair(u, v, t_ready, tiers=(1, 2, 3), max_dt=1e9):
    if opt.ideal_dv_lb[u, v] > 100.0:
        return None
    tu, tv = opt.tomatoes[u], opt.tomatoes[v]
    eph_u, eph_v = {}, {}
    scheds = []
    if 1 in tiers: scheds.append((T1_DTS, T1_W, T1_T))
    if 2 in tiers: scheds.append((T2_DTS, T2_W, T2_T))
    if 3 in tiers: scheds.append((T3_DTS, T3_W, T3_T))
    for dts, ws, ts in scheds:
        for idx in range(len(dts)):
            dt = float(dts[idx])
            if dt >= max_dt:
                return None
            w, t = float(ws[idx]), float(ts[idx])
            dep, arr = t_ready + w, t_ready + dt
            if w not in eph_u: eph_u[w] = tu.eph(dep)
            if dt not in eph_v: eph_v[dt] = tv.eph(arr)
            dv = opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
            if dv <= 100.0:
                return (arr, dep, t, dv)
    return None

high = np.where(a_km >= 6000)[0]
lad1 = [int(i) for i in high if 93.0 <= inc_deg[i] <= 177.0]
h0 = [int(i) for i in high if abs(inc_deg[i]) < 3.0]

# Test 1: Lad1 with full joint T1/T2/T3 and band_width=6.0, beam_width=12
unv0 = frozenset(lad1)
entry1 = max(lad1, key=lambda i: inc_deg[i])
unv0 = unv0 - {entry1}
beam = [(80.0, 80.0, [entry1], unv0)]
t0 = time.time()
for step in range(len(unv0)):
    nxt = []
    seen = set()
    for _sc, cur_t, tour, unv in beam:
        curr = tour[-1]
        max_rem = max(inc_deg[v] for v in unv)
        cands = [v for v in unv if inc_deg[v] >= max_rem - 6.0 and abs(inc_deg[v] - inc_deg[curr]) <= 7.0]
        if not cands:
            cands = sorted(unv, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:4]
        # Tier 1 on all cands sorted by arrival
        hits = []
        best_dt = 1.20
        for v in cands:
            r = probe_pair(curr, v, cur_t, tiers=(1,), max_dt=best_dt)
            if r is not None:
                hits.append((r[0], v))
        if len(hits) < 2:
            for v in cands:
                if any(hv == v for _, hv in hits): continue
                r = probe_pair(curr, v, cur_t, tiers=(2, 3), max_dt=5.0)
                if r is not None:
                    hits.append((r[0], v))
        if not hits:
            for v in sorted(unv, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:5]:
                r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                if r is not None:
                    hits.append((r[0], v))
                    break
        hits.sort()
        for arr, v in hits[:3]:
            nu = unv - {v}
            pen = max(0.0, (max(inc_deg[x] for x in nu) - inc_deg[v])) * 0.15 if nu else 0.0
            sig = (v, len(nu), round(arr, 1))
            if sig not in seen:
                seen.add(sig)
                nxt.append((arr + pen, arr, tour + [v], nu))
    nxt.sort()
    beam = nxt[:12]
    if step % 15 == 0 or step == len(unv0) - 1:
        print(f"  Lad1 step {step+1}/{len(unv0)}: cur_t={beam[0][1]:.2f}d (avg={(beam[0][1]-80.0)/(step+1):.3f}d/leg)", flush=True)
print(f"Lad1 (70 nodes) total duration = {beam[0][1]-80.0:.2f}d in {time.time()-t0:.1f}s!\n")

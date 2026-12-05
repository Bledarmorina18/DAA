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

def make_sched(waits, tofs):
    w_g, t_g = np.meshgrid(waits, tofs, indexing='ij')
    dt = w_g + t_g
    o = np.argsort(dt.ravel(), kind='mergesort')
    return dt.ravel()[o], w_g.ravel()[o], t_g.ravel()[o]

# High shell fast probes:
# Tier 1 (< 0.85d)
T1_DTS, T1_W, T1_T = make_sched(
    np.array([0.0, 0.03, 0.07, 0.12]),
    np.array([0.03, 0.06, 0.10, 0.15, 0.21, 0.28, 0.36, 0.45, 0.55, 0.66, 0.78])
)
# Tier 2 (< 2.0d)
T2_DTS, T2_W, T2_T = make_sched(
    np.array([0.0, 0.08, 0.18, 0.30, 0.45]),
    np.array([0.82, 0.96, 1.12, 1.28, 1.46, 1.65, 1.85])
)
# Tier 3 (< 6.0d, coarse fast)
T3_DTS, T3_W, T3_T = make_sched(
    np.array([0.0, 0.15, 0.32, 0.55, 0.85, 1.25]),
    np.linspace(1.9, 5.8, 32)
)

def fast_probe(u, v, t_ready, is_exc=False):
    if is_exc:
        return opt.optimize_leg(u, v, t_ready, is_exception=True, refine=False)
    if opt.ideal_dv_lb[u, v] > 100.0:
        return None
    tu, tv = opt.tomatoes[u], opt.tomatoes[v]
    eph_u, eph_v = {}, {}
    for dts, ws, ts in ((T1_DTS, T1_W, T1_T), (T2_DTS, T2_W, T2_T), (T3_DTS, T3_W, T3_T)):
        for idx in range(len(dts)):
            w, t, dt = float(ws[idx]), float(ts[idx]), float(dts[idx])
            dep, arr = t_ready + w, t_ready + dt
            if w not in eph_u: eph_u[w] = tu.eph(dep)
            if dt not in eph_v: eph_v[dt] = tv.eph(arr)
            dv = opt.fast_eval(eph_u[w][0], eph_u[w][1], eph_v[dt][0], eph_v[dt][1], t)
            if dv <= 100.0:
                return (arr, dep, t, dv)
    return None

# Beam search over Ladder (direction = -1 for descending, +1 for ascending)
def beam_ladder(nodes, entry_node, t_start, direction=-1, band_width=6.0, beam_width=16, branch_k=5):
    # State: (score, cur_t, tour, unvisited_frozenset, deps, tofs, dvs)
    unv0 = frozenset(nodes) - {entry_node}
    beam = [(float(t_start), float(t_start), [entry_node], unv0, [], [], [])]
    n_steps = len(unv0)

    for step in range(n_steps):
        next_cands = []
        seen_signatures = set()
        for _sc, cur_t, tour, unv, deps, tofs, dvs in beam:
            curr = tour[-1]
            if direction == -1:
                bound_inc = max(inc_deg[v] for v in unv)
                cands = [v for v in unv if inc_deg[v] >= bound_inc - band_width and abs(inc_deg[v] - inc_deg[curr]) <= 7.0]
            else:
                bound_inc = min(inc_deg[v] for v in unv)
                cands = [v for v in unv if inc_deg[v] <= bound_inc + band_width and abs(inc_deg[v] - inc_deg[curr]) <= 7.0]

            if not cands:
                cands = sorted(unv, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:4]

            # Evaluate ALL cands in band (usually 4 to 8 nodes!) quickly!
            # First evaluate Tier 1 on all cands, keep best branch_k by arrival time
            results = []
            for v in cands:
                # Quick T1 only first
                tu, tv = opt.tomatoes[curr], opt.tomatoes[v]
                hit = None
                if opt.ideal_dv_lb[curr, v] <= 100.0:
                    for idx in range(len(T1_DTS)):
                        w, t, dt = float(T1_W[idx]), float(T1_T[idx]), float(T1_DTS[idx])
                        dep, arr = cur_t + w, cur_t + dt
                        ri, vi = tu.eph(dep)
                        rj, vj = tv.eph(arr)
                        dv = opt.fast_eval(ri, vi, rj, vj, t)
                        if dv <= 100.0:
                            hit = (arr, dep, t, dv)
                            break
                if hit is not None:
                    results.append((hit, v))
            if len(results) < 2:
                # Also probe cands sorted by phase with full fast_probe
                u_c = get_exact_u(opt.tomatoes[curr], cur_t)
                cands_sorted = sorted(cands, key=lambda v: ((get_exact_u(opt.tomatoes[v], cur_t) - u_c) % 360.0) + abs(inc_deg[v] - inc_deg[curr]) * 8.0)
                hit_vs = {v for _, v in results}
                for v in cands_sorted:
                    if v in hit_vs:
                        continue
                    r = fast_probe(curr, v, cur_t, is_exc=False)
                    if r is not None:
                        results.append((r, v))
                    if len(results) >= 3:
                        break

            results.sort(key=lambda x: x[0][0])
            for (arr, dep, tof, dv), v in results[:branch_k]:
                new_unv = unv - {v}
                # Lookahead score: cur_t + small penalty if boundary target is falling behind v
                if new_unv:
                    if direction == -1:
                        rem_max = max(inc_deg[x] for x in new_unv)
                        lag_pen = max(0.0, rem_max - inc_deg[v]) * 0.12
                    else:
                        rem_min = min(inc_deg[x] for x in new_unv)
                        lag_pen = max(0.0, inc_deg[v] - rem_min) * 0.12
                else:
                    lag_pen = 0.0
                score = arr + lag_pen
                sig = (v, len(new_unv), round(arr, 1))
                if sig not in seen_signatures:
                    seen_signatures.add(sig)
                    next_cands.append((score, arr, tour + [v], new_unv, deps + [dep], tofs + [tof], dvs + [dv]))

        if not next_cands:
            # Emergency exact fallback
            for _sc, cur_t, tour, unv, deps, tofs, dvs in beam[:3]:
                curr = tour[-1]
                for v in sorted(unv, key=lambda x: abs(inc_deg[x] - inc_deg[curr]))[:4]:
                    r = opt.optimize_leg(curr, v, cur_t, is_exception=False, refine=False)
                    if r is not None:
                        arr, dep, tof, dv = r
                        next_cands.append((arr, arr, tour + [v], unv - {v}, deps + [dep], tofs + [tof], dvs + [dv]))
        next_cands.sort(key=lambda x: x[0])
        beam = next_cands[:beam_width]
        if step % 10 == 0 or step == n_steps - 1:
            print(f"  step {step+1}/{n_steps}: best_t={beam[0][1]:.2f}d, avg={(beam[0][1]-t_start)/(step+1):.3f}d/leg, inc={inc_deg[beam[0][2][-1]]:.1f}°", flush=True)

    best = min(beam, key=lambda x: x[1])
    return best[1], best[2], best[4], best[5], best[6]

high = np.where(a_km >= 6000)[0]
lad1 = [int(i) for i in high if 93.0 <= inc_deg[i] <= 177.0]
lad2 = [int(i) for i in high if 3.0 <= inc_deg[i] <= 87.0]

print(f"Testing Beam Ladder on Lad1 ({len(lad1)} targets, was 111.25d!)...", flush=True)
t0 = time.time()
entry1 = max(lad1, key=lambda i: inc_deg[i])
fin1, tour1, _, _, _ = beam_ladder(lad1, entry1, 80.0, direction=-1, band_width=6.0, beam_width=16, branch_k=4)
print(f"Lad1 Complete in {time.time()-t0:.1f}s: {fin1 - 80.0:.2f} days ({(fin1-80.0)/(len(lad1)-1):.3f} d/leg)!\n", flush=True)

print(f"Testing Beam Ladder on Lad2 ({len(lad2)} targets, was 110.88d!)...", flush=True)
t0 = time.time()
entry2 = max(lad2, key=lambda i: inc_deg[i])
fin2, tour2, _, _, _ = beam_ladder(lad2, entry2, 200.0, direction=-1, band_width=6.0, beam_width=16, branch_k=4)
print(f"Lad2 Complete in {time.time()-t0:.1f}s: {fin2 - 200.0:.2f} days ({(fin2-200.0)/(len(lad2)-1):.3f} d/leg)!", flush=True)

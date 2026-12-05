import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import tempfile
import pykep as pk

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem
from src.timing_optimizer import TimingOptimizer

def load_problem_adapted(problem_file: Path, max_revs: int = 20) -> TomatoProblem:
    header_lines = open(problem_file).readlines()
    with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
        temp_path = Path(f.name)
        for l in header_lines:
            if l.strip().startswith("p "):
                f.write("p kttsp 0.0 0.01 500.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

medium_path = project_root / "problems" / "medium.kttsp"
prob = load_problem_adapted(medium_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

orbits = np.array([list(map(float, l.split())) for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

def get_exact_u(tomato, t_days):
    r, v = tomato.eph(t_days)
    h = np.cross(r, v)
    h_unit = h / np.linalg.norm(h)
    n_node = np.cross([0, 0, 1], h_unit)
    norm_n = np.linalg.norm(n_node)
    n_unit = n_node / norm_n if norm_n > 1e-6 else np.array([1.0, 0.0, 0.0])
    p_unit = np.cross(h_unit, n_unit)
    rn = np.dot(r, n_unit)
    rp = np.dot(r, p_unit)
    return np.degrees(np.arctan2(rp, rn) % (2 * np.pi))

# Partition clusters:
low = [i for i in range(181) if a_km[i] < 6000]
high = [i for i in range(181) if a_km[i] >= 6000]

l180 = [i for i in low if abs(inc_deg[i] - 180) < 10]
l90  = [i for i in low if abs(inc_deg[i] - 90) < 10]
l0   = [i for i in low if abs(inc_deg[i]) < 10]

h180_to_90 = [i for i in high if inc_deg[i] >= 89.0]
h90_to_0   = [i for i in high if inc_deg[i] < 89.0]

print("=" * 70)
print(f"FORWARD-WAVE SURFING ON MEDIUM (181 TARGETS)")
print(f"  L180={len(l180)}, H1={len(h180_to_90)}, L90={len(l90)}, H2={len(h90_to_0)}, L0={len(l0)}")
print("=" * 70)

def route_cluster_wave(cluster_nodes, start_node, t_ready, is_high=False):
    unvisited = set(cluster_nodes)
    curr = start_node
    unvisited.discard(curr)
    tour = [curr]
    deps, tofs, dvs = [], [], []
    cur_t = float(t_ready)
    
    while unvisited:
        u_curr = get_exact_u(prob.tomatoes[curr], cur_t)
        
        # Rank unvisited candidates by forward phase distance du:
        ranked = []
        for v in unvisited:
            # Check inclination compatibility
            di = abs(inc_deg[v] - inc_deg[curr])
            if di > 3.8:
                continue
            u_v = get_exact_u(prob.tomatoes[v], cur_t)
            du = (u_v - u_curr) % 360.0
            # Prioritize candidates sitting 5 to 120 degrees ahead
            # Score: small du is best, penalty if di is large
            score = du + di * 15.0
            ranked.append((score, v, du, di))
            
        ranked.sort(key=lambda x: x[0])
        
        # Test top 6 candidates with Lambert
        best_leg = None
        best_cand = None
        test_cands = [x[1] for x in ranked[:6]]
        if not test_cands:
            # Fallback to closest inclination
            test_cands = sorted(unvisited, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:4]
            
        for v in test_cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None:
                if best_leg is None or leg_res[0] < best_leg[0]:
                    best_leg = leg_res
                    best_cand = v
                    
        if best_leg is None:
            # Fallback to all unvisited
            for v in unvisited:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None:
                    if best_leg is None or leg_res[0] < best_leg[0]:
                        best_leg = leg_res
                        best_cand = v
                        
        arr, dep, tof, dv = best_leg
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        tour.append(best_cand)
        unvisited.remove(best_cand)
        curr = best_cand
        cur_t = arr
        
    return tour, deps, tofs, dvs, cur_t

# Run Stage 1: L180
print("\nStage 1: Routing L180 (20 targets)...", flush=True)
t0 = time.time()
tour_l180, deps1, tofs1, dvs1, t1 = route_cluster_wave(l180, l180[0], 0.0, is_high=False)
print(f"  Stage 1 Complete: 20 targets in {t1:.2f} days (avg {t1/20*24:.1f} h/target)")

# Crossing 1: L180 -> H1
exit_l180 = tour_l180[-1]
best_h1_entry = max(h180_to_90, key=lambda i: inc_deg[i])
res_c1 = opt.optimize_leg(exit_l180, best_h1_entry, t1, is_exception=True)
arr_c1, dep_c1, tof_c1, dv_c1 = res_c1
print(f"  Crossing 1: {exit_l180} -> {best_h1_entry}: arr = {arr_c1:.2f} d, tof = {tof_c1*24:.1f} h, dv = {dv_c1:.1f} m/s")

# Stage 2: H1 (72 targets: from 180 down to 90)
print(f"\nStage 2: Routing High Bridge 1 ({len(h180_to_90)} targets)...", flush=True)
h1_remaining = [x for x in h180_to_90 if x != best_h1_entry]
tour_h1, deps2, tofs2, dvs2, t2 = route_cluster_wave(h1_remaining, best_h1_entry, arr_c1, is_high=True)
print(f"  Stage 2 Complete: {len(tour_h1)} targets at t = {t2:.2f} days (segment took {t2-arr_c1:.2f} d, avg {(t2-arr_c1)/len(tour_h1)*24:.1f} h/target)")

# Crossing 2: H1 -> L90
exit_h1 = tour_h1[-1]
best_l90_entry = l90[0]
best_c2 = None
for cand in l90:
    res = opt.optimize_leg(exit_h1, cand, t2, is_exception=True)
    if res is not None:
        if best_c2 is None or res[0] < best_c2[0]:
            best_c2 = res
            best_l90_entry = cand
arr_c2, dep_c2, tof_c2, dv_c2 = best_c2
print(f"  Crossing 2: {exit_h1} -> {best_l90_entry}: arr = {arr_c2:.2f} d, tof = {tof_c2*24:.1f} h, dv = {dv_c2:.1f} m/s")

# Stage 3: L90 (20 targets)
print("\nStage 3: Routing L90 (20 targets)...", flush=True)
tour_l90, deps3, tofs3, dvs3, t3 = route_cluster_wave(l90, best_l90_entry, arr_c2, is_high=False)
print(f"  Stage 3 Complete: 20 targets at t = {t3:.2f} days (segment took {t3-arr_c2:.2f} d)")

# Crossing 3: L90 -> H2
exit_l90 = tour_l90[-1]
best_h2_entry = max(h90_to_0, key=lambda i: inc_deg[i])
res_c3 = opt.optimize_leg(exit_l90, best_h2_entry, t3, is_exception=True)
arr_c3, dep_c3, tof_c3, dv_c3 = res_c3
print(f"  Crossing 3: {exit_l90} -> {best_h2_entry}: arr = {arr_c3:.2f} d, tof = {tof_c3*24:.1f} h, dv = {dv_c3:.1f} m/s")

# Stage 4: H2 (49 targets: from 90 down to 0)
print(f"\nStage 4: Routing High Bridge 2 ({len(h90_to_0)} targets)...", flush=True)
h2_remaining = [x for x in h90_to_0 if x != best_h2_entry]
tour_h2, deps4, tofs4, dvs4, t4 = route_cluster_wave(h2_remaining, best_h2_entry, arr_c3, is_high=True)
print(f"  Stage 4 Complete: {len(tour_h2)} targets at t = {t4:.2f} days (segment took {t4-arr_c3:.2f} d, avg {(t4-arr_c3)/len(tour_h2)*24:.1f} h/target)")

# Crossing 4: H2 -> L0
exit_h2 = tour_h2[-1]
best_l0_entry = l0[0]
best_c4 = None
for cand in l0:
    res = opt.optimize_leg(exit_h2, cand, t4, is_exception=True)
    if res is not None:
        if best_c4 is None or res[0] < best_c4[0]:
            best_c4 = res
            best_l0_entry = cand
arr_c4, dep_c4, tof_c4, dv_c4 = best_c4
print(f"  Crossing 4: {exit_h2} -> {best_l0_entry}: arr = {arr_c4:.2f} d, tof = {tof_c4*24:.1f} h, dv = {dv_c4:.1f} m/s")

# Stage 5: L0 (20 targets)
print("\nStage 5: Routing L0 (20 targets)...", flush=True)
tour_l0, deps5, tofs5, dvs5, t5 = route_cluster_wave(l0, best_l0_entry, arr_c4, is_high=False)
print(f"  Stage 5 Complete: 20 targets at t = {t5:.2f} days (segment took {t5-arr_c4:.2f} d)")

# Full Tour Summary
full_seq = tour_l180 + tour_h1 + tour_l90 + tour_h2 + tour_l0
full_deps = deps1 + [dep_c1] + deps2 + [dep_c2] + deps3 + [dep_c3] + deps4 + [dep_c4] + deps5
full_tofs = tofs1 + [tof_c1] + tofs2 + [tof_c2] + tofs3 + [tof_c3] + tofs4 + [tof_c4] + tofs5
full_dvs  = dvs1 + [dv_c1] + dvs2 + [dv_c2] + dvs3 + [dv_c3] + dvs4 + [dv_c4] + dvs5

final_finish = full_deps[-1] + full_tofs[-1]
exc_count = sum(1 for d in full_dvs if d > 100.0)

print("\n" + "=" * 70)
print(f"FORWARD-WAVE SURFING RESULT ON MEDIUM:")
print(f"  Total Mission Time: {final_finish:.4f} days (vs Current Best: 264.19 d, WR: 146.40 d)")
print(f"  Exceptions Used:    {exc_count}/5")
print(f"  Total Targets:      {len(full_seq)} (unique: {len(set(full_seq))})")
print(f"  Elapsed Search Time: {time.time()-t0:.1f} s")
print("=" * 70)

if final_finish < 264.1939 and exc_count <= 5 and len(set(full_seq)) == 181:
    summary = {
        "instance": "medium",
        "targets": len(full_seq),
        "finish_day": final_finish,
        "exceptions_used": exc_count,
        "decision_vector": full_deps + full_tofs + full_seq,
        "sequence": full_seq,
        "departures": full_deps,
        "tofs": full_tofs,
        "dvs": full_dvs
    }
    out_p = project_root / "results" / "medium_forward_wave.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"Saved new solution to {out_p}!")
    (project_root / "results" / "medium_best.json").write_text(json.dumps(summary, indent=2))
    print("UPDATED CHAMPION: medium_best.json!")

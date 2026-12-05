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

# Topological 8-Stage Partition for Medium
low = np.where(a_km < 6000)[0]
high = np.where(a_km >= 6000)[0]

l180 = [i for i in low if abs(inc_deg[i] - 180) < 5]
l90  = [i for i in low if abs(inc_deg[i] - 90) < 5]
l0   = [i for i in low if abs(inc_deg[i]) < 5]

h180 = [i for i in high if inc_deg[i] >= 178.0]
ladder1 = [i for i in high if 93.0 <= inc_deg[i] < 178.0]
h90  = [i for i in high if 88.0 <= inc_deg[i] < 93.0]
ladder2 = [i for i in high if 3.0 <= inc_deg[i] < 88.0]
h0   = [i for i in high if inc_deg[i] < 3.0]

print("=" * 70)
print(f"ROBUST STRATIFIED FORWARD-WAVE ROUTER: MEDIUM (181 TARGETS)")
print(f"  Low Clusters:  L180={len(l180)}, L90={len(l90)}, L0={len(l0)}")
print(f"  High Clusters: H180={len(h180)}, Ladder1={len(ladder1)}, H90={len(h90)}, Ladder2={len(ladder2)}, H0={len(h0)}")
print("=" * 70)

def route_cluster_wave(cluster_nodes, start_node, t_ready, is_high=False, max_cands=6):
    unvisited = set(cluster_nodes)
    curr = start_node
    unvisited.discard(curr)
    tour = [curr]
    deps, tofs, dvs = [], [], []
    cur_t = float(t_ready)
    
    while unvisited:
        u_curr = get_exact_u(prob.tomatoes[curr], cur_t)
        ranked = []
        for v in unvisited:
            di = abs(inc_deg[v] - inc_deg[curr])
            if di > 4.0:
                continue
            u_v = get_exact_u(prob.tomatoes[v], cur_t)
            du = (u_v - u_curr) % 360.0
            score = du + di * 12.0
            ranked.append((score, v, du, di))
            
        ranked.sort(key=lambda x: x[0])
        test_cands = [x[1] for x in ranked[:max_cands]]
        if not test_cands:
            test_cands = sorted(unvisited, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:4]
            
        best_leg = None
        best_cand = None
        for v in test_cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                best_leg = leg_res
                best_cand = v
                
        if best_leg is None:
            fallback = sorted(unvisited, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:8]
            for v in fallback:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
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

def route_ladder_bands(ladder_nodes, entry_node, t_ready, band_width=3.5, max_cands=6):
    unvisited = set(ladder_nodes)
    tour = [entry_node]
    deps, tofs, dvs = [], [], []
    curr = entry_node
    cur_t = float(t_ready)
    
    while unvisited:
        max_rem = max(inc_deg[v] for v in unvisited)
        cands = [v for v in unvisited if inc_deg[v] >= max_rem - band_width]
        
        u_curr = get_exact_u(prob.tomatoes[curr], cur_t)
        ranked = []
        for v in cands:
            di = abs(inc_deg[v] - inc_deg[curr])
            u_v = get_exact_u(prob.tomatoes[v], cur_t)
            du = (u_v - u_curr) % 360.0
            ranked.append((du + di * 10.0, v))
        ranked.sort(key=lambda x: x[0])
        
        test_cands = [x[1] for x in ranked[:max_cands]]
        best_leg = None
        best_cand = None
        for v in test_cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                best_leg = leg_res
                best_cand = v
                
        if best_leg is None:
            for v in cands:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_cand = v
                    
        if best_leg is None:
            fallback = sorted(unvisited, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:6]
            for v in fallback:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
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

t_start_total = time.time()

# Stage 1: L180 (20 targets)
print("\nStage 1: Routing L180 Cluster (20 targets)...", flush=True)
tour_l180, deps1, tofs1, dvs1, t1 = route_cluster_wave(l180, l180[0], 0.0, is_high=False, max_cands=6)
print(f"Stage 1 Complete: 20 targets in {t1:.2f} days ({t1/20*24:.1f} h/target)")

# Crossing 1: L180 -> H180 (Exception 1)
exit_l180 = tour_l180[-1]
best_h180_entry = max(h180, key=lambda i: inc_deg[i])
res_c1 = opt.optimize_leg(exit_l180, best_h180_entry, t1, is_exception=True)
arr_c1, dep_c1, tof_c1, dv_c1 = res_c1
print(f"Crossing 1: {exit_l180} -> {best_h180_entry}: arr = {arr_c1:.2f} d, tof = {tof_c1*24:.1f} h, dv = {dv_c1:.1f} m/s (Exc 1)")

# Stage 2: H180 Cluster (21 targets)
print(f"\nStage 2: Routing H180 Cluster ({len(h180)} targets)...", flush=True)
h180_rem = [x for x in h180 if x != best_h180_entry]
tour_h180, deps2, tofs2, dvs2, t2 = route_cluster_wave(h180_rem, best_h180_entry, arr_c1, is_high=True, max_cands=6)
print(f"Stage 2 Complete: {len(tour_h180)} targets at t = {t2:.2f} days (segment took {t2-arr_c1:.2f} d)")

# Stage 3: Ladder 1 (29 targets: 177° down to 93°)
print(f"\nStage 3: Routing Ladder 1 ({len(ladder1)} targets)...", flush=True)
exit_h180 = tour_h180[-1]
entry_ladder1 = max(ladder1, key=lambda i: inc_deg[i])
leg_l1_entry = opt.optimize_leg(exit_h180, entry_ladder1, t2, is_exception=False)
arr_l1e, dep_l1e, tof_l1e, dv_l1e = leg_l1_entry
ladder1_rem = [x for x in ladder1 if x != entry_ladder1]
tour_ladder1, deps3, tofs3, dvs3, t3 = route_ladder_bands(ladder1_rem, entry_ladder1, arr_l1e, band_width=3.5, max_cands=6)
deps3 = [dep_l1e] + deps3
tofs3 = [tof_l1e] + tofs3
dvs3  = [dv_l1e]  + dvs3
print(f"Stage 3 Complete: {len(tour_ladder1)} targets at t = {t3:.2f} days (segment took {t3-t2:.2f} d)")

# Stage 4: H90 Cluster (21 targets)
print(f"\nStage 4: Routing H90 Cluster ({len(h90)} targets)...", flush=True)
exit_ladder1 = tour_ladder1[-1]
entry_h90 = max(h90, key=lambda i: inc_deg[i])
leg_h90_entry = opt.optimize_leg(exit_ladder1, entry_h90, t3, is_exception=False)
arr_h90e, dep_h90e, tof_h90e, dv_h90e = leg_h90_entry
h90_rem = [x for x in h90 if x != entry_h90]
tour_h90, deps4, tofs4, dvs4, t4 = route_cluster_wave(h90_rem, entry_h90, arr_h90e, is_high=True, max_cands=6)
deps4 = [dep_h90e] + deps4
tofs4 = [tof_h90e] + tofs4
dvs4  = [dv_h90e]  + dvs4
print(f"Stage 4 Complete: {len(tour_h90)} targets at t = {t4:.2f} days (segment took {t4-t3:.2f} d)")

# Crossing 2: H90 -> L90 (Exception 2)
exit_h90 = tour_h90[-1]
best_l90_entry = l90[0]
best_c2 = None
for cand in l90:
    res = opt.optimize_leg(exit_h90, cand, t4, is_exception=True)
    if res is not None and (best_c2 is None or res[0] < best_c2[0]):
        best_c2 = res
        best_l90_entry = cand
arr_c2, dep_c2, tof_c2, dv_c2 = best_c2
print(f"Crossing 2: {exit_h90} -> {best_l90_entry}: arr = {arr_c2:.2f} d, tof = {tof_c2*24:.1f} h, dv = {dv_c2:.1f} m/s (Exc 2)")

# Stage 5: L90 Cluster (20 targets)
print("\nStage 5: Routing L90 Cluster (20 targets)...", flush=True)
l90_rem = [x for x in l90 if x != best_l90_entry]
tour_l90, deps5, tofs5, dvs5, t5 = route_cluster_wave(l90_rem, best_l90_entry, arr_c2, is_high=False, max_cands=6)
print(f"Stage 5 Complete: 20 targets at t = {t5:.2f} days (segment took {t5-arr_c2:.2f} d)")

# Crossing 3: L90 -> Ladder 2 Entry (Exception 3)
exit_l90 = tour_l90[-1]
entry_ladder2 = max(ladder2, key=lambda i: inc_deg[i])
res_c3 = opt.optimize_leg(exit_l90, entry_ladder2, t5, is_exception=True)
arr_c3, dep_c3, tof_c3, dv_c3 = res_c3
print(f"Crossing 3: {exit_l90} -> {entry_ladder2}: arr = {arr_c3:.2f} d, tof = {tof_c3*24:.1f} h, dv = {dv_c3:.1f} m/s (Exc 3)")

# Stage 6: Ladder 2 (29 targets: 87° down to 3.6°)
print(f"\nStage 6: Routing Ladder 2 ({len(ladder2)} targets)...", flush=True)
ladder2_rem = [x for x in ladder2 if x != entry_ladder2]
tour_ladder2, deps6, tofs6, dvs6, t6 = route_ladder_bands(ladder2_rem, entry_ladder2, arr_c3, band_width=3.5, max_cands=6)
print(f"Stage 6 Complete: {len(tour_ladder2)} targets at t = {t6:.2f} days (segment took {t6-arr_c3:.2f} d)")

# Stage 7: H0 Cluster (21 targets)
print(f"\nStage 7: Routing H0 Cluster ({len(h0)} targets)...", flush=True)
exit_ladder2 = tour_ladder2[-1]
entry_h0 = max(h0, key=lambda i: inc_deg[i])
leg_h0_entry = opt.optimize_leg(exit_ladder2, entry_h0, t6, is_exception=False)
arr_h0e, dep_h0e, tof_h0e, dv_h0e = leg_h0_entry
h0_rem = [x for x in h0 if x != entry_h0]
tour_h0, deps7, tofs7, dvs7, t7 = route_cluster_wave(h0_rem, entry_h0, arr_h0e, is_high=True, max_cands=6)
deps7 = [dep_h0e] + deps7
tofs7 = [tof_h0e] + tofs7
dvs7  = [dv_h0e]  + dvs7
print(f"Stage 7 Complete: {len(tour_h0)} targets at t = {t7:.2f} days (segment took {t7-t6:.2f} d)")

# Crossing 4: H0 -> L0 (Exception 4)
exit_h0 = tour_h0[-1]
best_l0_entry = l0[0]
best_c4 = None
for cand in l0:
    res = opt.optimize_leg(exit_h0, cand, t7, is_exception=True)
    if res is not None and (best_c4 is None or res[0] < best_c4[0]):
        best_c4 = res
        best_l0_entry = cand
arr_c4, dep_c4, tof_c4, dv_c4 = best_c4
print(f"Crossing 4: {exit_h0} -> {best_l0_entry}: arr = {arr_c4:.2f} d, tof = {tof_c4*24:.1f} h, dv = {dv_c4:.1f} m/s (Exc 4)")

# Stage 8: L0 Cluster (20 targets)
print("\nStage 8: Routing L0 Cluster (20 targets)...", flush=True)
l0_rem = [x for x in l0 if x != best_l0_entry]
tour_l0, deps8, tofs8, dvs8, t8 = route_cluster_wave(l0_rem, best_l0_entry, arr_c4, is_high=False, max_cands=6)
print(f"Stage 8 Complete: 20 targets at t = {t8:.2f} days (segment took {t8-arr_c4:.2f} d)")

# Full Tour Assemble
full_seq = tour_l180 + tour_h180 + tour_ladder1 + tour_h90 + tour_l90 + tour_ladder2 + tour_h0 + tour_l0
full_deps = deps1 + [dep_c1] + deps2 + deps3 + deps4 + [dep_c2] + deps5 + [dep_c3] + deps6 + deps7 + [dep_c4] + deps8
full_tofs = tofs1 + [tof_c1] + tofs2 + tofs3 + tofs4 + [tof_c2] + tofs5 + [tof_c3] + tofs6 + tofs7 + [tof_c4] + tofs8
full_dvs  = dvs1 + [dv_c1] + dvs2 + dvs3 + dvs4 + [dv_c2] + dvs5 + [dv_c3] + dvs6 + dvs7 + [dv_c4] + dvs8

finish = full_deps[-1] + full_tofs[-1]
exc_count = sum(1 for d in full_dvs if d > 100.0)

print("\n" + "=" * 70)
print(f"STRATIFIED WAVE MEDIUM RESULT:")
print(f"  Total Mission Time: {finish:.4f} days (Current Champion: 225.34 d, WR: 146.40 d)")
print(f"  Exceptions Used:    {exc_count}/5")
print(f"  Total Targets:      {len(full_seq)} (unique: {len(set(full_seq))})")
print(f"  Elapsed Wall Time:  {time.time()-t_start_total:.1f} s")
print("=" * 70)

if finish < 225.3391 and exc_count <= 5 and len(set(full_seq)) == 181:
    res_dict = {
        "instance": "medium",
        "targets": len(full_seq),
        "finish_day": finish,
        "exceptions_used": exc_count,
        "decision_vector": [float(x) for x in full_deps] + [float(x) for x in full_tofs] + [int(x) for x in full_seq],
        "sequence": [int(x) for x in full_seq],
        "departures": [float(x) for x in full_deps],
        "tofs": [float(x) for x in full_tofs],
        "dvs": [float(x) for x in full_dvs]
    }
    (project_root / "results" / "medium_best.json").write_text(json.dumps(res_dict, indent=2))
    print(f"--> NEW MEDIUM CHAMPION SAVED: {finish:.4f} days!")
else:
    print(f"Current champion (225.34 d) preserved (candidate: {finish:.4f} d)")

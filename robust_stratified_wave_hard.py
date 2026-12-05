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
                f.write("p kttsp 0.0 0.0006944444444444445 3000.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

hard_path = project_root / "problems" / "hard.kttsp"
prob = load_problem_adapted(hard_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

orbits = np.array([list(map(float, l.split())) for l in open(hard_path) if l.strip() and not l.startswith(('c', 'p'))])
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

# Topological sets
low = np.where(a_km < 6000)[0]
high = np.where(a_km >= 6000)[0]

l0 = [i for i in low if abs(inc_deg[i]) < 10]
l90 = [i for i in low if abs(inc_deg[i] - 90) < 10]
l180 = [i for i in low if abs(inc_deg[i] - 180) < 10]

h180 = [i for i in high if abs(inc_deg[i] - 180) < 3.0]
ladder1 = [i for i in high if 93.0 <= inc_deg[i] <= 177.0]
h90  = [i for i in high if abs(inc_deg[i] - 90) < 3.0]
ladder2 = [i for i in high if 3.0 <= inc_deg[i] <= 87.0]
h0   = [i for i in high if abs(inc_deg[i]) < 3.0]

print("=" * 70)
print(f"ROBUST STRATIFIED FORWARD-WAVE ROUTER: HARD (1,051 TARGETS)")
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
        
        # Rank unvisited candidates by forward phase distance du:
        ranked = []
        for v in unvisited:
            di = abs(inc_deg[v] - inc_deg[curr])
            if di > 4.5:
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
            fallback_cands = sorted(unvisited, key=lambda v: abs(inc_deg[v] - inc_deg[curr]))[:10]
            for v in fallback_cands:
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
        
        if len(tour) % 50 == 0:
            print(f"    Progress ({len(tour)}/{len(cluster_nodes)} targets): cur_t = {cur_t:.2f} d (mean {cur_t/len(tour):.2f} d/leg)", flush=True)
            
    return tour, deps, tofs, dvs, cur_t

def route_ladder_bands(ladder_nodes, entry_node, t_ready, band_width=3.5):
    """Descend ladder in inclination bands with argument-of-latitude phase surfing."""
    unvisited = set(ladder_nodes)
    tour = [entry_node]
    deps, tofs, dvs = [], [], []
    curr = entry_node
    cur_t = float(t_ready)
    
    while unvisited:
        # Strictly define the active top band from the highest remaining inclinations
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
        
        test_cands = [x[1] for x in ranked[:6]]
        best_leg = None
        best_cand = None
        for v in test_cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                best_leg = leg_res
                best_cand = v
                
        if best_leg is None:
            # Fallback to all candidates in the top band
            for v in cands:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_cand = v
                    
        if best_leg is None:
            # Fallback to closest inclination in unvisited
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
        
        if len(tour) % 25 == 0:
            print(f"    Ladder ({len(tour)-1}/{len(ladder_nodes)} targets): inc = {inc_deg[curr]:.1f}°, cur_t = {cur_t:.2f} d", flush=True)
            
    return tour, deps, tofs, dvs, cur_t

t_start_total = time.time()

# Stage 1: L180 (150 targets)
print("\nStage 1: Routing L180 Cluster (150 targets)...", flush=True)
tour_l180, deps1, tofs1, dvs1, t1 = route_cluster_wave(l180, l180[0], 0.0, is_high=False, max_cands=8)
print(f"Stage 1 Complete: 150 targets in {t1:.2f} days ({t1/150*24:.1f} h/target)")

# Crossing 1: L180 -> H180 (Exception 1)
exit_l180 = tour_l180[-1]
best_h180_entry = max(h180, key=lambda i: inc_deg[i])
res_c1 = opt.optimize_leg(exit_l180, best_h180_entry, t1, is_exception=True)
arr_c1, dep_c1, tof_c1, dv_c1 = res_c1
print(f"Crossing 1: {exit_l180} -> {best_h180_entry}: arr = {arr_c1:.2f} d, tof = {tof_c1*24:.1f} h, dv = {dv_c1:.1f} m/s (Exc 1)")

# Stage 2: H180 Cluster (153 targets)
print(f"\nStage 2: Routing H180 Cluster ({len(h180)} targets)...", flush=True)
tour_h180, deps2, tofs2, dvs2, t2 = route_cluster_wave(h180, best_h180_entry, arr_c1, is_high=True, max_cands=6)
print(f"Stage 2 Complete: 153 high targets at t = {t2:.2f} days (segment took {t2-arr_c1:.2f} d, avg {(t2-arr_c1)/153*24:.1f} h/target)")

# Stage 3: Ladder 1 (70 targets: 177° -> 93°)
print(f"\nStage 3: Descending Ladder 1 ({len(ladder1)} targets: 177° -> 93°)...", flush=True)
exit_h180 = tour_h180[-1]
tour_ladder1, deps3, tofs3, dvs3, t3 = route_ladder_bands(ladder1, exit_h180, t2, band_width=3.5)
print(f"Stage 3 Complete: 70 ladder targets at t = {t3:.2f} days (segment took {t3-t2:.2f} d)")

# Stage 4: H90 Cluster (155 targets: ~90°)
print(f"\nStage 4: Routing H90 Cluster ({len(h90)} targets)...", flush=True)
exit_ladder1 = tour_ladder1[-1]
best_h90_entry = max(h90, key=lambda i: inc_deg[i])
res_step1 = opt.optimize_leg(exit_ladder1, best_h90_entry, t3, is_exception=False)
arr_s1, dep_s1, tof_s1, dv_s1 = res_step1
tour_h90, deps4, tofs4, dvs4, t4 = route_cluster_wave(h90, best_h90_entry, arr_s1, is_high=True, max_cands=6)
print(f"Stage 4 Complete: 155 high polar targets at t = {t4:.2f} days (segment took {t4-t3:.2f} d)")

# Crossing 2: H90 -> L90 (Exception 2)
exit_h90 = tour_h90[-1]
best_l90_entry = l90[0]
best_c2 = None
for cand in l90[:15]:
    res = opt.optimize_leg(exit_h90, cand, t4, is_exception=True)
    if res is not None and (best_c2 is None or res[0] < best_c2[0]):
        best_c2 = res
        best_l90_entry = cand
arr_c2, dep_c2, tof_c2, dv_c2 = best_c2
print(f"Crossing 2: {exit_h90} -> {best_l90_entry}: arr = {arr_c2:.2f} d, tof = {tof_c2*24:.1f} h, dv = {dv_c2:.1f} m/s (Exc 2)")

# Stage 5: L90 Cluster (150 targets)
print("\nStage 5: Routing L90 Cluster (150 targets)...", flush=True)
tour_l90, deps5, tofs5, dvs5, t5 = route_cluster_wave(l90, best_l90_entry, arr_c2, is_high=False, max_cands=8)
print(f"Stage 5 Complete: 150 low targets at t = {t5:.2f} days (segment took {t5-arr_c2:.2f} d)")

# Crossing 3: L90 -> Ladder 2 entry (Exception 3)
exit_l90 = tour_l90[-1]
best_ladder2_entry = max(ladder2, key=lambda i: inc_deg[i])
res_c3 = opt.optimize_leg(exit_l90, best_ladder2_entry, t5, is_exception=True)
arr_c3, dep_c3, tof_c3, dv_c3 = res_c3
print(f"Crossing 3: {exit_l90} -> {best_ladder2_entry}: arr = {arr_c3:.2f} d, tof = {tof_c3*24:.1f} h, dv = {dv_c3:.1f} m/s (Exc 3)")

# Stage 6: Ladder 2 (70 targets: 87° -> 3°)
print(f"\nStage 6: Descending Ladder 2 ({len(ladder2)} targets: 87° -> 3°)...", flush=True)
ladder2_remaining = [x for x in ladder2 if x != best_ladder2_entry]
tour_ladder2, deps6, tofs6, dvs6, t6 = route_ladder_bands(ladder2_remaining, best_ladder2_entry, arr_c3, band_width=3.5)
print(f"Stage 6 Complete: 70 ladder targets at t = {t6:.2f} days (segment took {t6-arr_c3:.2f} d)")

# Stage 7: H0 Cluster (153 targets: ~0°)
print(f"\nStage 7: Routing H0 Cluster ({len(h0)} targets)...", flush=True)
exit_ladder2 = tour_ladder2[-1]
best_h0_entry = max(h0, key=lambda i: inc_deg[i])
res_step2 = opt.optimize_leg(exit_ladder2, best_h0_entry, t6, is_exception=False)
arr_s2, dep_s2, tof_s2, dv_s2 = res_step2
tour_h0, deps7, tofs7, dvs7, t7 = route_cluster_wave(h0, best_h0_entry, arr_s2, is_high=True, max_cands=6)
print(f"Stage 7 Complete: 153 high equatorial targets at t = {t7:.2f} days (segment took {t7-t6:.2f} d)")

# Crossing 4: H0 -> L0 (Exception 4)
exit_h0 = tour_h0[-1]
best_l0_entry = l0[0]
best_c4 = None
for cand in l0[:15]:
    res = opt.optimize_leg(exit_h0, cand, t7, is_exception=True)
    if res is not None and (best_c4 is None or res[0] < best_c4[0]):
        best_c4 = res
        best_l0_entry = cand
arr_c4, dep_c4, tof_c4, dv_c4 = best_c4
print(f"Crossing 4: {exit_h0} -> {best_l0_entry}: arr = {arr_c4:.2f} d, tof = {tof_c4*24:.1f} h, dv = {dv_c4:.1f} m/s (Exc 4)")

# Stage 8: L0 Cluster (150 targets)
print("\nStage 8: Routing L0 Cluster (150 targets)...", flush=True)
tour_l0, deps8, tofs8, dvs8, t8 = route_cluster_wave(l0, best_l0_entry, arr_c4, is_high=False, max_cands=8)
print(f"Stage 8 Complete: 150 low targets at t = {t8:.2f} days (segment took {t8-arr_c4:.2f} d)")

# Assemble full tour
full_seq = tour_l180 + tour_h180 + tour_ladder1[1:] + [best_h90_entry] + tour_h90[1:] + tour_l90 + tour_ladder2 + [best_h0_entry] + tour_h0[1:] + tour_l0
full_deps = deps1 + [dep_c1] + deps2 + deps3 + [dep_s1] + deps4 + [dep_c2] + deps5 + [dep_c3] + deps6 + [dep_s2] + deps7 + [dep_c4] + deps8
full_tofs = tofs1 + [tof_c1] + tofs2 + tofs3 + [tof_s1] + tofs4 + [tof_c2] + tofs5 + [tof_c3] + tofs6 + [tof_s2] + tofs7 + [tof_c4] + tofs8
full_dvs  = dvs1 + [dv_c1] + dvs2 + dvs3 + [dv_s1] + dvs4 + [dv_c2] + dvs5 + [dv_c3] + dvs6 + [dv_s2] + dvs7 + [dv_c4] + dvs8

final_finish = full_deps[-1] + full_tofs[-1]
exc_count = sum(1 for d in full_dvs if d > 100.0)

print("\n" + "=" * 70)
print(f"ROBUST STRATIFIED WAVE SURFING WINNER (HARD):")
print(f"  Final Mission Finish: {final_finish:.4f} days (vs Current Best: 932.55 d, WR: 337.65 d)")
print(f"  Exceptions Used:      {exc_count}/5")
print(f"  Total Targets:        {len(full_seq)} (unique: {len(set(full_seq))})")
print(f"  Total Legs:           {len(full_deps)}")
print(f"  Elapsed Search Time:  {time.time()-t_start_total:.1f} s")
print("=" * 70)

summary = {
    "instance": "hard",
    "targets": int(len(full_seq)),
    "finish_day": float(final_finish),
    "exceptions_used": int(exc_count),
    "decision_vector": [float(x) for x in full_deps] + [float(x) for x in full_tofs] + [int(x) for x in full_seq],
    "sequence": [int(x) for x in full_seq],
    "departures": [float(x) for x in full_deps],
    "tofs": [float(x) for x in full_tofs],
    "dvs": [float(x) for x in full_dvs]
}
out_f = project_root / "results" / "hard_stratified_wave.json"
out_f.write_text(json.dumps(summary, indent=2))
print(f"Saved solution to {out_f}!")

if final_finish < 932.5503 and exc_count <= 5 and len(set(full_seq)) == 1051:
    (project_root / "results" / "hard_best.json").write_text(json.dumps(summary, indent=2))
    print(f"UPDATED CHAMPION: {project_root / 'results' / 'hard_best.json'}!")

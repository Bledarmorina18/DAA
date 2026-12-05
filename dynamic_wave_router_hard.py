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

l0 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]) < 15]
l90 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-90) < 15]
l180 = [i for i in range(1051) if a_km[i] < 6000 and abs(inc_deg[i]-180) < 15]

h_180_90 = [i for i in range(1051) if a_km[i] >= 6000 and inc_deg[i] >= 89.0]
h_90_0 = [i for i in range(1051) if a_km[i] >= 6000 and inc_deg[i] < 89.0]

print("======================================================================")
print(f"DYNAMIC FORWARD WAVE SURFING ENGINE: HARD ({len(orbits)} TARGETS)")
print(f"  L180={len(l180)}, H1={len(h_180_90)}, L90={len(l90)}, H2={len(h_90_0)}, L0={len(l0)}")
print("======================================================================")

def dynamic_route_low_cluster(cluster_nodes, start_node, t_ready):
    unvisited = set(cluster_nodes)
    curr = start_node
    unvisited.remove(curr)
    tour = [curr]
    deps, tofs, dvs = [], [], []
    cur_t = float(t_ready)
    
    while unvisited:
        # For low shell with 150 targets: test the closest 15 candidates in RAAN / true anomaly
        # to avoid evaluating all 150 every step
        cands = list(unvisited)
        if len(cands) > 15:
            # Sort by approximate angle from curr
            cands = cands[:15]
            
        best_cand = None
        best_leg = None
        for v in cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None:
                if best_leg is None or leg_res[0] < best_leg[0]:
                    best_leg = leg_res
                    best_cand = v
                    
        if best_leg is None:
            # Fallback to remaining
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
        
        if len(tour) % 50 == 0:
            print(f"    Low Cluster ({len(tour)}/{len(cluster_nodes)} nodes): cur_t = {cur_t:.2f} d", flush=True)
            
    return tour, deps, tofs, dvs, cur_t

def dynamic_route_high_bridge(bridge_nodes, entry_node, t_ready, descending=True):
    unvisited = set(bridge_nodes)
    curr = entry_node
    tour = [curr]
    deps, tofs, dvs = [], [], []
    cur_t = float(t_ready)
    
    while unvisited:
        curr_inc = inc_deg[curr]
        if descending:
            cands = [v for v in unvisited if curr_inc - 3.0 <= inc_deg[v] <= curr_inc + 0.8]
            if not cands:
                cands = [v for v in unvisited if inc_deg[v] <= curr_inc + 1.5]
                if not cands: cands = list(unvisited)
                cands = sorted(cands, key=lambda v: abs(inc_deg[v] - curr_inc))[:8]
        else:
            cands = [v for v in unvisited if curr_inc - 0.8 <= inc_deg[v] <= curr_inc + 3.0]
            if not cands:
                cands = [v for v in unvisited if inc_deg[v] >= curr_inc - 1.5]
                if not cands: cands = list(unvisited)
                cands = sorted(cands, key=lambda v: abs(inc_deg[v] - curr_inc))[:8]
                
        if len(cands) > 10:
            cands = sorted(cands, key=lambda v: abs(inc_deg[v] - curr_inc))[:10]
            
        best_cand = None
        best_leg = None
        for v in cands:
            leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
            if leg_res is not None:
                if best_leg is None or leg_res[0] < best_leg[0]:
                    best_leg = leg_res
                    best_cand = v
                    
        if best_leg is None:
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
        
        if len(tour) % 50 == 0:
            print(f"    High Bridge ({len(tour)}/{len(bridge_nodes)+1} nodes): cur_t = {cur_t:.2f} d, mean per leg = {cur_t/len(tour):.2f} d", flush=True)
            
    return tour, deps, tofs, dvs, cur_t

print("Ready to execute dynamic wave routing on Hard.", flush=True)

# Full Pipeline for Hard (1,051 targets):
# Stage 1: L180 cluster (150 targets)
print("Stage 1: Routing L180 Cluster (150 targets)...", flush=True)
start_l180 = l180[0]
tour_l180, deps1, tofs1, dvs1, t1 = dynamic_route_low_cluster(l180, start_l180, 0.0)
print(f"Stage 1 Complete: 150 targets visited in {t1:.2f} days!", flush=True)

# Crossing 1: Hohmann transfer from L180 exit to best High entry
exit_l180 = tour_l180[-1]
best_entry_h1 = max(h_180_90, key=lambda i: inc_deg[i])
res_cross1 = opt.optimize_leg(exit_l180, best_entry_h1, t1, is_exception=True)
arr_c1, dep_c1, tof_c1, dv_c1 = res_cross1
print(f"Crossing 1: {exit_l180} -> {best_entry_h1}: arr = {arr_c1:.2f} d, tof = {tof_c1*24:.1f} h, dv = {dv_c1:.1f} m/s", flush=True)

# Stage 2: H_180_90 Bridge (342 targets)
print(f"Stage 2: Routing High Bridge H[180->90] ({len(h_180_90)} targets)...", flush=True)
h1_nodes_to_visit = [x for x in h_180_90 if x != best_entry_h1]
tour_h1, deps2, tofs2, dvs2, t2 = dynamic_route_high_bridge(h1_nodes_to_visit, best_entry_h1, arr_c1, descending=True)
print(f"Stage 2 Complete: 342 high targets visited at t = {t2:.2f} days!", flush=True)

# Crossing 2: Hohmann from H1 exit to best L90 entry
exit_h1 = tour_h1[-1]
best_entry_l90 = l90[0]
best_cross2 = None
for cand_l90 in l90[:15]:
    res = opt.optimize_leg(exit_h1, cand_l90, t2, is_exception=True)
    if res is not None:
        if best_cross2 is None or res[0] < best_cross2[0]:
            best_cross2 = res
            best_entry_l90 = cand_l90
arr_c2, dep_c2, tof_c2, dv_c2 = best_cross2
print(f"Crossing 2: {exit_h1} -> {best_entry_l90}: arr = {arr_c2:.2f} d, tof = {tof_c2*24:.1f} h, dv = {dv_c2:.1f} m/s", flush=True)

# Stage 3: L90 Cluster (150 targets)
print("Stage 3: Routing L90 Cluster (150 targets)...", flush=True)
tour_l90, deps3, tofs3, dvs3, t3 = dynamic_route_low_cluster(l90, best_entry_l90, arr_c2)
print(f"Stage 3 Complete: 150 targets visited at t = {t3:.2f} days!", flush=True)

# Crossing 3: Hohmann from L90 exit to H2 entry
exit_l90 = tour_l90[-1]
best_entry_h2 = max(h_90_0, key=lambda i: inc_deg[i])
res_cross3 = opt.optimize_leg(exit_l90, best_entry_h2, t3, is_exception=True)
arr_c3, dep_c3, tof_c3, dv_c3 = res_cross3
print(f"Crossing 3: {exit_l90} -> {best_entry_h2}: arr = {arr_c3:.2f} d, tof = {tof_c3*24:.1f} h, dv = {dv_c3:.1f} m/s", flush=True)

# Stage 4: H_90_0 Bridge (259 targets)
print(f"Stage 4: Routing High Bridge H[90->0] ({len(h_90_0)} targets)...", flush=True)
h2_nodes_to_visit = [x for x in h_90_0 if x != best_entry_h2]
tour_h2, deps4, tofs4, dvs4, t4 = dynamic_route_high_bridge(h2_nodes_to_visit, best_entry_h2, arr_c3, descending=True)
print(f"Stage 4 Complete: 259 high targets visited at t = {t4:.2f} days!", flush=True)

# Crossing 4: Hohmann from H2 exit to L0 entry
exit_h2 = tour_h2[-1]
best_entry_l0 = l0[0]
best_cross4 = None
for cand_l0 in l0[:15]:
    res = opt.optimize_leg(exit_h2, cand_l0, t4, is_exception=True)
    if res is not None:
        if best_cross4 is None or res[0] < best_cross4[0]:
            best_cross4 = res
            best_entry_l0 = cand_l0
arr_c4, dep_c4, tof_c4, dv_c4 = best_cross4
print(f"Crossing 4: {exit_h2} -> {best_entry_l0}: arr = {arr_c4:.2f} d, tof = {tof_c4*24:.1f} h, dv = {dv_c4:.1f} m/s", flush=True)

# Stage 5: L0 Cluster (150 targets)
print("Stage 5: Routing L0 Cluster (150 targets)...", flush=True)
tour_l0, deps5, tofs5, dvs5, t5 = dynamic_route_low_cluster(l0, best_entry_l0, arr_c4)
print(f"Stage 5 Complete: 150 targets visited at t = {t5:.2f} days!", flush=True)

# Assemble complete mission tour
full_sequence = tour_l180 + tour_h1 + tour_l90 + tour_h2 + tour_l0
full_deps = deps1 + [dep_c1] + deps2 + [dep_c2] + deps3 + [dep_c3] + deps4 + [dep_c4] + deps5
full_tofs = tofs1 + [tof_c1] + tofs2 + [tof_c2] + tofs3 + [tof_c3] + tofs4 + [tof_c4] + tofs5
full_dvs = dvs1 + [dv_c1] + dvs2 + [dv_c2] + dvs3 + [dv_c3] + dvs4 + [dv_c4] + dvs5

final_finish = full_deps[-1] + full_tofs[-1]
exc_count = sum(1 for d in full_dvs if d > 100.0)

print("\n" + "=" * 70)
print("DYNAMIC FORWARD WAVE SURFING WINNER (HARD):")
print(f"  Final Mission Finish: {final_finish:.4f} days")
print(f"  Exceptions Used:      {exc_count}/5")
print(f"  Total Targets:        {len(full_sequence)} (unique: {len(set(full_sequence))})")
print(f"  Total Legs:           {len(full_deps)}")
print("=" * 70)

summary = {
    "instance": "hard",
    "targets": len(full_sequence),
    "finish_day": final_finish,
    "exceptions_used": exc_count,
    "decision_vector": full_deps + full_tofs + full_sequence,
    "sequence": full_sequence,
    "departures": full_deps,
    "tofs": full_tofs,
    "dvs": full_dvs
}
out_f = project_root / "results" / "hard_dynamic_wave.json"
out_f.write_text(json.dumps(summary, indent=2))
print(f"Saved solution to {out_f}!")

if final_finish < 1667.5087:
    (project_root / "results" / "hard_best.json").write_text(json.dumps(summary, indent=2))
    print(f"Updated {project_root / 'results' / 'hard_best.json'} as new champion!")

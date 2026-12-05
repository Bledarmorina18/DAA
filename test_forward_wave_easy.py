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
                f.write("p kttsp 0.0 0.001 200.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

easy_path = project_root / "problems" / "easy.kttsp"
prob = load_problem_adapted(easy_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

orbits = np.array([list(map(float, l.split())) for l in open(easy_path) if l.strip() and not l.startswith(('c', 'p'))])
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

low = [i for i in range(49) if a_km[i] < 6000]
high = [i for i in range(49) if a_km[i] >= 6000]

l180 = [i for i in low if abs(inc_deg[i] - 180) < 10]
l90  = [i for i in low if abs(inc_deg[i] - 90) < 10]
l0   = [i for i in low if abs(inc_deg[i]) < 10]

h180_to_90 = [i for i in high if inc_deg[i] >= 89.0]
h90_to_0   = [i for i in high if inc_deg[i] < 89.0]

print("=" * 70)
print(f"FORWARD-WAVE SURFING ON EASY (49 TARGETS)")
print(f"  L180={len(l180)}, H1={len(h180_to_90)}, L90={len(l90)}, H2={len(h90_to_0)}, L0={len(l0)}")
print("=" * 70)

# In Easy, test multiple starting nodes in L180 or L0
def solve_easy_wave(reverse=False):
    if not reverse:
        start_low = l180
        h1 = list(h180_to_90)
        mid_low = l90
        h2 = list(h90_to_0)
        end_low = l0
    else:
        start_low = l0
        h1 = list(h90_to_0)
        mid_low = l90
        h2 = list(h180_to_90)
        end_low = l180
        
    best_overall = None
    
    # Try all start nodes in start_low
    for s_node in start_low:
        unvisited_start = set(start_low)
        unvisited_start.remove(s_node)
        tour1 = [s_node]
        deps1, tofs1, dvs1 = [], [], []
        cur_t = 0.0
        curr = s_node
        
        while unvisited_start:
            best_leg = None
            best_v = None
            for v in unvisited_start:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_v = v
            arr, dep, tof, dv = best_leg
            deps1.append(dep); tofs1.append(tof); dvs1.append(dv)
            tour1.append(best_v); unvisited_start.remove(best_v)
            curr = best_v; cur_t = arr
            
        t1 = cur_t
        exit1 = curr
        
        # Crossing 1: to H1
        best_c1 = None
        best_entry_h1 = None
        for cand in h1:
            if abs(inc_deg[cand] - inc_deg[exit1]) <= 6.5 or abs(inc_deg[cand] - inc_deg[exit1]) >= 170.0:
                res = opt.optimize_leg(exit1, cand, t1, is_exception=True)
                if res is not None and (best_c1 is None or res[0] < best_c1[0]):
                    best_c1 = res
                    best_entry_h1 = cand
        if best_c1 is None: continue
        arr_c1, dep_c1, tof_c1, dv_c1 = best_c1
        
        # Route H1
        unvisited_h1 = set(h1)
        unvisited_h1.remove(best_entry_h1)
        tour2 = [best_entry_h1]
        deps2, tofs2, dvs2 = [], [], []
        curr = best_entry_h1
        cur_t = arr_c1
        
        while unvisited_h1:
            # Rank candidates by (du + di * weight)
            u_curr = get_exact_u(prob.tomatoes[curr], cur_t)
            cands = []
            for v in unvisited_h1:
                di = abs(inc_deg[v] - inc_deg[curr])
                if di > 7.5: continue
                u_v = get_exact_u(prob.tomatoes[v], cur_t)
                du = (u_v - u_curr) % 360.0
                cands.append((du + di * 10.0, v))
            cands.sort(key=lambda x: x[0])
            test_v = [x[1] for x in cands[:6]]
            if not test_v: test_v = sorted(unvisited_h1, key=lambda v: abs(inc_deg[v]-inc_deg[curr]))[:4]
            best_leg = None
            best_v = None
            for v in test_v:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_v = v
            if best_leg is None:
                for v in unvisited_h1:
                    leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                    if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                        best_leg = leg_res
                        best_v = v
            if best_leg is None: break
            arr, dep, tof, dv = best_leg
            deps2.append(dep); tofs2.append(tof); dvs2.append(dv)
            tour2.append(best_v); unvisited_h1.remove(best_v)
            curr = best_v; cur_t = arr
            
        if len(tour2) != len(h1): continue
        t2 = cur_t
        exit2 = curr
        
        # Crossing 2: to mid_low
        best_c2 = None
        best_entry_mid = None
        for cand in mid_low:
            res = opt.optimize_leg(exit2, cand, t2, is_exception=True)
            if res is not None and (best_c2 is None or res[0] < best_c2[0]):
                best_c2 = res
                best_entry_mid = cand
        if best_c2 is None: continue
        arr_c2, dep_c2, tof_c2, dv_c2 = best_c2
        
        # Route mid_low
        unvisited_mid = set(mid_low)
        unvisited_mid.remove(best_entry_mid)
        tour3 = [best_entry_mid]
        deps3, tofs3, dvs3 = [], [], []
        curr = best_entry_mid
        cur_t = arr_c2
        while unvisited_mid:
            best_leg = None
            best_v = None
            for v in unvisited_mid:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_v = v
            arr, dep, tof, dv = best_leg
            deps3.append(dep); tofs3.append(tof); dvs3.append(dv)
            tour3.append(best_v); unvisited_mid.remove(best_v)
            curr = best_v; cur_t = arr
        t3 = cur_t
        exit3 = curr
        
        # Crossing 3: to H2
        best_c3 = None
        best_entry_h2 = None
        for cand in h2:
            res = opt.optimize_leg(exit3, cand, t3, is_exception=True)
            if res is not None and (best_c3 is None or res[0] < best_c3[0]):
                best_c3 = res
                best_entry_h2 = cand
        if best_c3 is None: continue
        arr_c3, dep_c3, tof_c3, dv_c3 = best_c3
        
        # Route H2
        unvisited_h2 = set(h2)
        unvisited_h2.remove(best_entry_h2)
        tour4 = [best_entry_h2]
        deps4, tofs4, dvs4 = [], [], []
        curr = best_entry_h2
        cur_t = arr_c3
        while unvisited_h2:
            u_curr = get_exact_u(prob.tomatoes[curr], cur_t)
            cands = []
            for v in unvisited_h2:
                di = abs(inc_deg[v] - inc_deg[curr])
                if di > 7.5: continue
                u_v = get_exact_u(prob.tomatoes[v], cur_t)
                du = (u_v - u_curr) % 360.0
                cands.append((du + di * 10.0, v))
            cands.sort(key=lambda x: x[0])
            test_v = [x[1] for x in cands[:6]]
            if not test_v: test_v = sorted(unvisited_h2, key=lambda v: abs(inc_deg[v]-inc_deg[curr]))[:4]
            best_leg = None
            best_v = None
            for v in test_v:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_v = v
            if best_leg is None:
                for v in unvisited_h2:
                    leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                    if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                        best_leg = leg_res
                        best_v = v
            if best_leg is None: break
            arr, dep, tof, dv = best_leg
            deps4.append(dep); tofs4.append(tof); dvs4.append(dv)
            tour4.append(best_v); unvisited_h2.remove(best_v)
            curr = best_v; cur_t = arr
        if len(tour4) != len(h2): continue
        t4 = cur_t
        exit4 = curr
        
        # Crossing 4: to end_low
        best_c4 = None
        best_entry_end = None
        for cand in end_low:
            res = opt.optimize_leg(exit4, cand, t4, is_exception=True)
            if res is not None and (best_c4 is None or res[0] < best_c4[0]):
                best_c4 = res
                best_entry_end = cand
        if best_c4 is None: continue
        arr_c4, dep_c4, tof_c4, dv_c4 = best_c4
        
        # Route end_low
        unvisited_end = set(end_low)
        unvisited_end.remove(best_entry_end)
        tour5 = [best_entry_end]
        deps5, tofs5, dvs5 = [], [], []
        curr = best_entry_end
        cur_t = arr_c4
        while unvisited_end:
            best_leg = None
            best_v = None
            for v in unvisited_end:
                leg_res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
                if leg_res is not None and (best_leg is None or leg_res[0] < best_leg[0]):
                    best_leg = leg_res
                    best_v = v
            arr, dep, tof, dv = best_leg
            deps5.append(dep); tofs5.append(tof); dvs5.append(dv)
            tour5.append(best_v); unvisited_end.remove(best_v)
            curr = best_v; cur_t = arr
            
        full_seq = tour1 + tour2 + tour3 + tour4 + tour5
        full_deps = deps1 + [dep_c1] + deps2 + [dep_c2] + deps3 + [dep_c3] + deps4 + [dep_c4] + deps5
        full_tofs = tofs1 + [tof_c1] + tofs2 + [tof_c2] + tofs3 + [tof_c3] + tofs4 + [tof_c4] + tofs5
        full_dvs = dvs1 + [dv_c1] + dvs2 + [dv_c2] + dvs3 + [dv_c3] + dvs4 + [dv_c4] + dvs5
        finish = cur_t
        exc = sum(1 for d in full_dvs if d > 100.0)
        
        print(f"  Start node {s_node:2d} ({'reverse' if reverse else 'forward'}): finish = {finish:.4f} days, exc={exc}/5, targets={len(full_seq)}")
        if best_overall is None or finish < best_overall['finish_day']:
            best_overall = {
                "instance": "easy",
                "targets": len(full_seq),
                "finish_day": finish,
                "exceptions_used": exc,
                "decision_vector": full_deps + full_tofs + full_seq,
                "sequence": full_seq,
                "departures": full_deps,
                "tofs": full_tofs,
                "dvs": full_dvs
            }
            
    return best_overall

print("Testing Forward direction on Easy:")
res_fwd = solve_easy_wave(reverse=False)
print("\nTesting Reverse direction on Easy:")
res_rev = solve_easy_wave(reverse=True)

best = res_fwd if (res_rev is None or (res_fwd and res_fwd['finish_day'] < res_rev['finish_day'])) else res_rev

if best and best['finish_day'] < 125.0352:
    (project_root / "results" / "easy_best.json").write_text(json.dumps(best, indent=2))
    print(f"\nUPDATED CHAMPION EASY: {best['finish_day']:.4f} days!")

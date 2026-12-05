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
orbits = np.array([list(map(float, l.split())) for l in open(easy_path) if l.strip() and not l.startswith(('c', 'p'))])

a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# Start with the best known sequence from easy_reverse_4exc_optimized
vec = json.load(open(project_root / "results" / "easy_reverse_4exc_optimized.json"))
n = 49
base_seq = [int(x) for x in vec[2*(n-1):]]

# Identify inter-shell crossings
def get_inter_shell_crossings(sequence):
    crossings = set()
    for k in range(len(sequence)-1):
        if abs(a_km[sequence[k]] - a_km[sequence[k+1]]) > 5000:
            crossings.add(k)
    return crossings

crossings = get_inter_shell_crossings(base_seq)
print(f"Base sequence has {len(crossings)} inter-shell crossings: {sorted(crossings)}")

# Fast transfer evaluator using official TomatoProblem
def evaluate_full_timing(sequence, exception_legs):
    t_curr = 0.0
    deps = []
    tofs = []
    dvs = []
    exc_used = 0
    
    for k in range(len(sequence)-1):
        u, v = sequence[k], sequence[k+1]
        is_exc = (k in exception_legs)
        dv_cap = 600.0 if is_exc else 100.0
        
        is_low_u = a_km[u] < 8000
        is_low_v = a_km[v] < 8000
        
        if is_exc:
            dep_grid = np.linspace(t_curr, t_curr + 2.5, 51)
            tof_grid = np.linspace(0.2, 1.8, 65)
        elif is_low_u and is_low_v:
            dep_grid = np.linspace(t_curr, t_curr + 1.2, 61)
            tof_grid = np.linspace(0.01, 1.2, 60)
        else:
            dep_grid = np.linspace(t_curr, t_curr + 3.0, 61)
            tof_grid = np.concatenate([
                np.linspace(0.1, 1.2, 45),
                np.linspace(1.2, 3.2, 51),
                np.linspace(3.2, 6.5, 67)
            ])
            tof_grid = np.unique(tof_grid)
            
        best = None
        for dep in dep_grid:
            if best is not None and dep + tof_grid[0] >= best[0]:
                break
            for tof in tof_grid:
                arr = dep + tof
                if best is not None and arr >= best[0]:
                    break
                try:
                    dv = float(prob.compute_transfer(u, v, dep, tof))
                except Exception:
                    continue
                if dv <= dv_cap:
                    if best is None or arr < best[0]:
                        best = (arr, dep, tof, dv)
                        
        if best is None:
            # Fallback wider search
            dep_grid_w = np.linspace(t_curr, t_curr + 6.0, 61)
            tof_grid_w = np.linspace(0.1, 8.0, 80)
            for dep in dep_grid_w:
                for tof in tof_grid_w:
                    try:
                        dv = float(prob.compute_transfer(u, v, dep, tof))
                        if dv <= dv_cap:
                            arr = dep + tof
                            if best is None or arr < best[0]:
                                best = (arr, dep, tof, dv)
                    except: pass
                    
        if best is None:
            return None
            
        arr, dep, tof, dv = best
        if dv > 100.0:
            exc_used += 1
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        t_curr = arr
        
    return {
        "finish_day": t_curr,
        "exceptions_used": exc_used,
        "departures": deps,
        "tofs": tofs,
        "dvs": dvs,
        "sequence": sequence,
        "chromosome": deps + tofs + sequence
    }

print("\n--- Evaluating base_seq with 4 inter-shell exceptions ---")
t0_ev = time.time()
res_4exc = evaluate_full_timing(base_seq, crossings)
print(f"4-exc finish: {res_4exc['finish_day']:.4f} days in {time.time()-t0_ev:.2f}s (Exceptions: {res_4exc['exceptions_used']}/5)")

# Now test assigning the 5th exception to each of the top bottleneck legs!
# The top bottleneck legs in base_seq were leg 29 (30->19), leg 36 (24->6), leg 5 (10->41), leg 9 (22->13), leg 12 (40->44)
bottlenecks = [29, 36, 5, 9, 12, 17, 34, 35]
best_5exc = None

for b_leg in bottlenecks:
    test_exc = set(crossings) | {b_leg}
    print(f"\nTesting 5th exception on Leg {b_leg} ({base_seq[b_leg]} -> {base_seq[b_leg+1]})...")
    res_5exc = evaluate_full_timing(base_seq, test_exc)
    if res_5exc is not None and res_5exc["exceptions_used"] <= 5:
        finish = res_5exc["finish_day"]
        savings = res_4exc["finish_day"] - finish
        print(f"  -> Finish: {finish:.4f} days (Saved: {savings:.4f} days, Exceptions: {res_5exc['exceptions_used']}/5)")
        if best_5exc is None or finish < best_5exc["finish_day"]:
            best_5exc = res_5exc
            best_b_leg = b_leg

if best_5exc is not None:
    print(f"\nBest 5-exception result: Leg {best_b_leg} with finish = {best_5exc['finish_day']:.4f} days!")
    out_file = project_root / "results" / "easy_5exc_bottleneck_relieved.json"
    out_file.write_text(json.dumps(best_5exc["chromosome"]))
    print(f"Saved to {out_file}!")

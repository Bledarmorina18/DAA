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
                f.write("p kttsp 0.0 0.010 500.0 100.0\n")
            else:
                f.write(l)
    problem = TomatoProblem(str(temp_path), max_revs=max_revs)
    temp_path.unlink()
    return problem

medium_path = project_root / "problems" / "medium.kttsp"
prob = load_problem_adapted(medium_path, max_revs=20)
opt = TimingOptimizer(prob, max_revs=20)

data = json.load(open(project_root / "results" / "medium_best.json"))
seq = data['sequence']
orig_finish = data['finish_day']
print(f"Current Medium Best: {orig_finish:.4f} days (using {data['exceptions_used']}/5 exceptions)")

crossings = opt.identify_inter_shell_legs(seq)
print(f"Inter-shell crossings: {sorted(crossings)}")

# Top bottleneck legs from scratch_inspect_medium_285
candidate_bottlenecks = [55, 123, 66, 124, 133, 45, 67, 113, 63, 154, 78, 92, 105, 140]

best_5exc = orig_finish
best_res = None
best_leg = None

print("\nTesting 5th exception on top bottleneck legs:")
for b_leg in candidate_bottlenecks:
    t0 = time.time()
    # Run continuous timing where crossings + b_leg are exceptions (total 5 exceptions)
    deps, tofs, dvs = [], [], []
    cur_t = 0.0
    exc_count = 0
    feasible = True
    
    for k in range(len(seq)-1):
        u, v = seq[k], seq[k+1]
        is_exc = (k in crossings) or (k == b_leg)
        leg_res = opt.optimize_leg(u, v, cur_t, is_exception=is_exc)
        if leg_res is None:
            feasible = False
            break
        arr, dep, tof, dv = leg_res
        if dv > 100.0:
            exc_count += 1
        deps.append(dep)
        tofs.append(tof)
        dvs.append(dv)
        cur_t = arr
        
    if feasible and exc_count <= 5:
        savings = orig_finish - cur_t
        print(f"  Leg {b_leg:3d} ({seq[b_leg]} -> {seq[b_leg+1]}): finish = {cur_t:.4f} days (saved {savings:.4f}d, exc={exc_count}/5) in {time.time()-t0:.2f}s")
        if cur_t < best_5exc:
            best_5exc = cur_t
            best_leg = b_leg
            best_res = {
                "instance": "medium",
                "targets": len(seq),
                "finish_day": cur_t,
                "exceptions_used": exc_count,
                "decision_vector": deps + tofs + seq,
                "sequence": seq,
                "departures": deps,
                "tofs": tofs,
                "dvs": dvs
            }
    else:
        print(f"  Leg {b_leg:3d}: Infeasible or exceeded exceptions ({exc_count})")

if best_res is not None:
    print(f"\n==========================================")
    print(f"NEW BEST MEDIUM (5 EXCEPTIONS):")
    print(f"  Champion Leg:    {best_leg} ({seq[best_leg]} -> {seq[best_leg+1]})")
    print(f"  Finish day:      {best_5exc:.4f} days")
    print(f"  Saved:           {orig_finish - best_5exc:.4f} days")
    print(f"  Exceptions used: {best_res['exceptions_used']}/5")
    print(f"==========================================")
    out_f = project_root / "results" / "medium_best.json"
    out_f.write_text(json.dumps(best_res, indent=2))
    print(f"Updated {out_f}!")

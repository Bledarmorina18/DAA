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

data = json.load(open(project_root / "results" / "medium_best.json"))
seq = data['sequence']
orig_finish = data['finish_day']
base_deps = list(data['departures'])
base_tofs = list(data['tofs'])
base_dvs  = list(data['dvs'])
crossings = opt.identify_inter_shell_legs(seq)

print(f"Current Medium Best: {orig_finish:.4f} days (using {data['exceptions_used']}/5 exceptions)")

# Top bottleneck candidate legs
cand_legs = [53, 137, 130, 67, 124, 63, 45, 64, 113, 120, 117, 56, 69, 132]

best_finish = orig_finish
best_leg = None
best_res = None

for b_leg in cand_legs:
    t0 = time.time()
    deps = list(base_deps[:b_leg])
    tofs = list(base_tofs[:b_leg])
    dvs  = list(base_dvs[:b_leg])
    cur_t = float(deps[-1] + tofs[-1]) if b_leg > 0 else 0.0
    exc_count = sum(1 for d in dvs if d > 100.0)
    feasible = True
    
    for k in range(b_leg, len(seq)-1):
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
        print(f"  Leg {b_leg:3d} ({seq[b_leg]:3d} -> {seq[b_leg+1]:3d}): finish = {cur_t:.4f} days (saved {savings:+.4f}d, exc={exc_count}/5) in {time.time()-t0:.1f}s")
        if cur_t < best_finish:
            best_finish = cur_t
            best_leg = b_leg
            best_res = {
                "instance": "medium",
                "targets": len(seq),
                "finish_day": cur_t,
                "exceptions_used": exc_count,
                "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
                "sequence": [int(x) for x in seq],
                "departures": [float(x) for x in deps],
                "tofs": [float(x) for x in tofs],
                "dvs": [float(x) for x in dvs]
            }
            (project_root / "results" / "medium_best.json").write_text(json.dumps(best_res, indent=2))
            print(f"  --> UPDATED CHAMPION: {best_finish:.4f} days!")
            orig_finish = best_finish

print(f"\nFinal Best Medium after Exception Relief: {best_finish:.4f} days!")

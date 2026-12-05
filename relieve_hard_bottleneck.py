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

data = json.load(open(project_root / "results" / "hard_best.json"))
seq = data['sequence']
orig_finish = data['finish_day']
crossings = opt.identify_inter_shell_legs(seq)

print(f"Current Hard Champion: {orig_finish:.4f} days (using {data['exceptions_used']}/5 exceptions)")

best_finish = orig_finish
best_res = None
best_leg = None

cand_legs = [746, 711, 365, 899, 731, 721, 688, 211, 526, 793]

for b_leg in cand_legs:
    t0 = time.time()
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
        print(f"  Leg {b_leg:4d} ({seq[b_leg]} -> {seq[b_leg+1]}): finish = {cur_t:.4f} days (saved {savings:.4f}d, exc={exc_count}/5) in {time.time()-t0:.1f}s", flush=True)
        if cur_t < best_finish:
            best_finish = cur_t
            best_leg = b_leg
            best_res = {
                "instance": "hard",
                "targets": int(len(seq)),
                "finish_day": float(cur_t),
                "exceptions_used": int(exc_count),
                "decision_vector": [float(x) for x in deps] + [float(x) for x in tofs] + [int(x) for x in seq],
                "sequence": [int(x) for x in seq],
                "departures": [float(x) for x in deps],
                "tofs": [float(x) for x in tofs],
                "dvs": [float(x) for x in dvs]
            }
            (project_root / "results" / "hard_best.json").write_text(json.dumps(best_res, indent=2))
            print(f"  --> UPDATED CHAMPION: {best_finish:.4f} days!", flush=True)
            orig_finish = best_finish

print(f"\nFinal Best Hard after 5th Exception: {best_finish:.4f} days!", flush=True)

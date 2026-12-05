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

data = json.load(open(project_root / "results" / "easy_best.json"))
seq = data['sequence']
orig_finish = data['finish_day']
crossings = opt.identify_inter_shell_legs(seq)

print(f"Current Easy Best: {orig_finish:.4f} days (using {data['exceptions_used']}/5 exceptions)")

# Calculate leg durations
deps = data['departures']
tofs = data['tofs']
leg_durs = []
for i in range(len(deps)):
    wait = deps[i] - (deps[i-1] + tofs[i-1]) if i > 0 else deps[i]
    tot = wait + tofs[i]
    leg_durs.append((tot, i))
leg_durs.sort(reverse=True)

cand_legs = [i for tot, i in leg_durs if i not in crossings]
print(f"Testing top candidate legs for 5th exception relief...")

best_finish = orig_finish
best_leg = None
best_res = None

for b_leg in cand_legs[:15]:
    t0 = time.time()
    deps_new, tofs_new, dvs_new = [], [], []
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
        deps_new.append(dep)
        tofs_new.append(tof)
        dvs_new.append(dv)
        cur_t = arr
        
    if feasible and exc_count <= 5:
        savings = orig_finish - cur_t
        print(f"  Leg {b_leg:2d} ({seq[b_leg]:2d} -> {seq[b_leg+1]:2d}): finish = {cur_t:.4f} days (saved {savings:+.4f}d, exc={exc_count}/5) in {time.time()-t0:.1f}s")
        if cur_t < best_finish:
            best_finish = cur_t
            best_leg = b_leg
            best_res = {
                "instance": "easy",
                "targets": len(seq),
                "finish_day": cur_t,
                "exceptions_used": exc_count,
                "decision_vector": deps_new + tofs_new + seq,
                "sequence": seq,
                "departures": deps_new,
                "tofs": tofs_new,
                "dvs": dvs_new
            }
            (project_root / "results" / "easy_best.json").write_text(json.dumps(best_res, indent=2))
            print(f"  --> UPDATED CHAMPION: {best_finish:.4f} days!")
            orig_finish = best_finish

print(f"\nFinal Best Easy after 5th Exception: {best_finish:.4f} days!")

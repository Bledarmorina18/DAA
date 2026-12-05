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

orbits = np.array([list(map(float, l.split())) for l in open(medium_path) if l.strip() and not l.startswith(('c', 'p'))])
a_km = orbits[:, 0] / 1e3
inc_deg = np.degrees(orbits[:, 2])

# High shell targets in medium descending from 180 to 90
h_180_90 = [i for i in range(181) if a_km[i] >= 6000 and inc_deg[i] >= 89.0]
print(f"H_180_90 count: {len(h_180_90)}")

# Let's test dynamic forward wave surfing starting from highest inclination target at t=2.0 days
unvisited = set(h_180_90)
curr = max(unvisited, key=lambda i: inc_deg[i])
unvisited.remove(curr)
cur_t = 2.0
tour = [curr]
times = [cur_t]

print(f"Start at target {curr} (i={inc_deg[curr]:.1f}) at t={cur_t:.2f} days")

for step in range(15):
    # Find candidates with descending or nearby inclination (delta_i <= 3.5 deg)
    curr_inc = inc_deg[curr]
    cands = [v for v in unvisited if curr_inc - 4.0 <= inc_deg[v] <= curr_inc + 1.0]
    if not cands:
        cands = [v for v in unvisited if inc_deg[v] <= curr_inc + 2.0]
        if not cands: cands = list(unvisited)
        cands = sorted(cands, key=lambda v: abs(inc_deg[v] - curr_inc))[:5]
        
    # Evaluate transfer to each candidate and pick earliest arrival!
    best_cand = None
    best_leg = None
    for v in cands:
        res = opt.optimize_leg(curr, v, cur_t, is_exception=False)
        if res is not None:
            if best_leg is None or res[0] < best_leg[0]:
                best_leg = res
                best_cand = v
                
    if best_leg is None:
        print(f"Step {step+1}: No feasible transfer found!")
        break
        
    arr, dep, tof, dv = best_leg
    wait = dep - cur_t
    di = inc_deg[best_cand] - curr_inc
    print(f"Step {step+1:2d}: {curr:3d} -> {best_cand:3d} (di={di:5.1f} deg) | arr={arr:6.2f}d, wait={wait:4.2f}d ({wait*24:4.1f}h), tof={tof:4.2f}d ({tof*24:4.1f}h), dv={dv:5.1f} m/s")
    tour.append(best_cand)
    unvisited.remove(best_cand)
    curr = best_cand
    cur_t = arr
    times.append(cur_t)

total_el = cur_t - 2.0
print(f"\n15 steps completed in {total_el:.2f} days! Average per leg = {total_el/15:.2f} days ({total_el/15*24:.1f} hours)!")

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

# Base sequence
chrom = json.load(open(project_root / "results" / "easy_5exc_bottleneck_relieved.json"))
n = 49
base_seq = [int(x) for x in chrom[2*(n-1):]]

# Best known finish
best_finish = 124.7525
best_seq = list(base_seq)

print("=" * 70)
print(f"FAST OR-OPT & 2-OPT LOCAL SEARCH ON EASY (CURRENT BEST = {best_finish:.4f}d)")
print("=" * 70)

# Identify segments:
# L180: [0, 1, 2]
# H1:   [3 .. 24] (22 targets)
# L90:  [25, 26, 27]
# H2:   [28 .. 45] (18 targets)
# L0:   [46, 47, 48]

crossings = opt.identify_inter_shell_legs(base_seq)

import random
rng = random.Random(42)

for iteration in range(1, 151):
    cand = list(best_seq)
    
    # Pick a segment to perturb: H1 or H2
    target_seg = 1 if rng.random() < 0.6 else 2
    if target_seg == 1:
        s_start, s_end = 3, 24
    else:
        s_start, s_end = 28, 45
        
    move_type = rng.choice(["swap_adjacent", "relocate_1", "relocate_2", "reverse_2"])
    
    if move_type == "swap_adjacent":
        idx = rng.randint(s_start, s_end - 1)
        if abs(inc_deg[cand[idx]] - inc_deg[cand[idx+1]]) <= 6.8:
            cand[idx], cand[idx+1] = cand[idx+1], cand[idx]
    elif move_type == "relocate_1":
        i = rng.randint(s_start, s_end)
        j = rng.randint(max(s_start, i-2), min(s_end, i+2))
        val = cand.pop(i)
        cand.insert(j, val)
    elif move_type == "relocate_2":
        i = rng.randint(s_start, s_end - 1)
        j = rng.randint(max(s_start, i-2), min(s_end-1, i+2))
        vals = [cand.pop(i), cand.pop(i)]
        for v in reversed(vals): cand.insert(j, v)
    elif move_type == "reverse_2":
        i = rng.randint(s_start, s_end - 1)
        cand[i:i+2] = reversed(cand[i:i+2])
        
    # Check max delta_inc along the candidate
    max_di = max(abs(inc_deg[cand[k+1]] - inc_deg[cand[k]]) for k in range(len(cand)-1) if k not in crossings)
    if max_di > 7.0:
        continue
        
    # Evaluate candidate with 5 exceptions
    try:
        res = opt.optimize_sequence(cand, max_exceptions=5)
        f = res['finish_day']
        if f < best_finish - 0.05:
            delta = best_finish - f
            best_finish = f
            best_seq = list(cand)
            print(f"Iter {iteration:3d}: NEW BEST = {best_finish:.4f} days (saved {delta:.4f}d, exc={res['exceptions_used']}/5, {move_type})", flush=True)
            summary = {
                "instance": "easy",
                "targets": len(cand),
                "finish_day": f,
                "exceptions_used": res['exceptions_used'],
                "decision_vector": res['chromosome'],
                "sequence": res['sequence'],
                "departures": res['departures'],
                "tofs": res['tofs'],
                "dvs": res['dvs']
            }
            (project_root / "results" / "easy_best.json").write_text(json.dumps(summary, indent=2))
    except: pass

print(f"\nFinal Best Finish on Easy: {best_finish:.4f} days!", flush=True)

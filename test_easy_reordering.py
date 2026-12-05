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
u0_deg = np.degrees(orbits[:, 4] + orbits[:, 5]) % 360.0

# Base sequence from easy_5exc_bottleneck_relieved
vec = json.load(open(project_root / "results" / "easy_5exc_bottleneck_relieved.json"))
n = 49
base_seq = [int(x) for x in vec[2*(n-1):]]

print("Base sequence finish in easy_5exc_bottleneck_relieved: 125.0354 days")

# Try systematically reordering the 90 deg cluster in H1: [1, 28, 45, 15]
# and the 0 deg cluster in H2: [7, 3, 42, 14, 33]
# and the 180 deg cluster in H1: [46, 12, 10, 41, 2]
import itertools

best_finish = 125.0354
best_seq = list(base_seq)

# Test permutations of [1, 28, 45, 15]
h1_90_idx = [base_seq.index(x) for x in [1, 28, 45, 15]]
h1_90_nodes = [1, 28, 45, 15]

print("\nTesting permutations of H1 90-deg cluster [1, 28, 45, 15]...")
for perm in itertools.permutations(h1_90_nodes):
    cand = list(base_seq)
    for idx, node in zip(h1_90_idx, perm):
        cand[idx] = node
    # Check max delta_inc
    max_di = max(abs(inc_deg[cand[k+1]] - inc_deg[cand[k]]) for k in range(len(cand)-1) if abs(a_km[cand[k]] - a_km[cand[k+1]]) <= 5000)
    if max_di > 7.0: continue
    
    # Evaluate with 5 exceptions (leg 29 is the 5th exception in base_seq)
    try:
        res = opt.optimize_sequence(cand, max_exceptions=5)
        f = res['finish_day']
        if f < best_finish - 0.05:
            print(f"  Perm {perm}: NEW BEST finish = {f:.4f} days (saved {best_finish - f:.4f}d)!")
            best_finish = f
            best_seq = list(cand)
    except: pass

print(f"After H1 90-deg cluster: best finish = {best_finish:.4f} days")

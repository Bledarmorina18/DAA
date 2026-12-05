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

# Test L180 permutations:
# L180 has targets [18, 23, 34]
import itertools
print("Testing all permutations of L180:")
for perm in itertools.permutations([18, 23, 34]):
    t = 0.0
    feasible = True
    for u, v in zip(perm[:-1], perm[1:]):
        res = opt.optimize_leg(u, v, t, is_exception=False)
        if res is None:
            feasible = False
            break
        t = res[0]
    if feasible:
        print(f"  Permutation {list(perm)}: finish = {t:.4f} days ({t*24:.1f} hours)")
    else:
        print(f"  Permutation {list(perm)}: INFEASIBLE")

# Test all permutations of L90: [4, 11, 17]
print("\nTesting all permutations of L90:")
for perm in itertools.permutations([4, 11, 17]):
    t = 0.0
    feasible = True
    for u, v in zip(perm[:-1], perm[1:]):
        res = opt.optimize_leg(u, v, t, is_exception=False)
        if res is None:
            feasible = False
            break
        t = res[0]
    if feasible:
        print(f"  Permutation {list(perm)}: finish = {t:.4f} days ({t*24:.1f} hours)")
    else:
        print(f"  Permutation {list(perm)}: INFEASIBLE")

# Test all permutations of L0: [16, 27, 32]
print("\nTesting all permutations of L0:")
for perm in itertools.permutations([16, 27, 32]):
    t = 0.0
    feasible = True
    for u, v in zip(perm[:-1], perm[1:]):
        res = opt.optimize_leg(u, v, t, is_exception=False)
        if res is None:
            feasible = False
            break
        t = res[0]
    if feasible:
        print(f"  Permutation {list(perm)}: finish = {t:.4f} days ({t*24:.1f} hours)")
    else:
        print(f"  Permutation {list(perm)}: INFEASIBLE")

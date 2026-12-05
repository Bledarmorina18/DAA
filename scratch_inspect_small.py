import json
import math
import sys
from pathlib import Path
import numpy as np

# Ensure proper library path
project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
sys.path.insert(0, str(project_root))

from src.official_utils import TomatoProblem

# Load instance
header_lines = open(project_root / "problems" / "easy.kttsp").readlines()
# adapt header
t0, min_tof_raw, max_total, dv_limit, exc_limit, exc_allowed = [0.0, 0.001, 200.0, 100.0, 600.0, 5]

# Load official problem with temporary adapted file
import tempfile
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write(f"p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)

problem = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

# Load trial_small_tuned.json
chrom = json.load(open(project_root / "results" / "trial_small_tuned.json"))
n = 49
deps = np.array(chrom[:n-1], dtype=float)
tofs = np.array(chrom[n-1:2*(n-1)], dtype=float)
seq = [int(x) for x in chrom[2*(n-1):]]

print(f"Initial small solution: finish = {deps[-1] + tofs[-1]:.4f} days")

# Validate initial solution
dvs = []
exc_count = 0
for k in range(n-1):
    dv = float(problem.compute_transfer(seq[k], seq[k+1], deps[k], tofs[k]))
    dvs.append(dv)
    if dv > dv_limit:
        exc_count += 1
print(f"Initial verified: max_dv={max(dvs):.2f}, exceptions={exc_count}/{int(exc_allowed)}")

# Let's inspect the legs: what are the tofs and dvs?
print("\nFirst 10 legs:")
for k in range(10):
    wait = 0.0 if k == 0 else deps[k] - (deps[k-1] + tofs[k-1])
    print(f"Leg {k:2d}: {seq[k]:2d} -> {seq[k+1]:2d} | dep={deps[k]:8.3f}, wait={wait:6.3f}d, tof={tofs[k]:6.3f}d, dv={dvs[k]:6.2f} m/s")

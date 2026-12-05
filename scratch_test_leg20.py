import json
import numpy as np
import tempfile
from pathlib import Path
from src.official_utils import TomatoProblem

project_root = Path(r"C:\Users\Bledar\Projects\keplerian-tomato-tsp")
header_lines = open(project_root / "problems" / "easy.kttsp").readlines()
with tempfile.NamedTemporaryFile("w", suffix=".kttsp", delete=False) as f:
    temp_path = Path(f.name)
    for l in header_lines:
        if l.strip().startswith("p "):
            f.write("p kttsp 0.0 0.001 200.0 100.0\n")
        else:
            f.write(l)
problem = TomatoProblem(str(temp_path), max_revs=20)
temp_path.unlink()

# Leg 20 in baseline: 29 -> 11
# Baseline had dep = 63.918, tof = 5.487, dv = 599.54!
# Let's test departure from 63.652 (arrival of leg 19) to 66.0, tof from 0.1 to 1.5 days!
ready_t = 63.652
print(f"Scanning Leg 20 (29 -> 11) starting at ready_t={ready_t}:")
found = []
for wait in np.linspace(0.0, 3.0, 61):
    dep = ready_t + wait
    for tof in np.linspace(0.1, 1.5, 71):
        dv = problem.compute_transfer(29, 11, dep, tof)
        if dv <= 600.0:
            found.append((dep + tof, dep, wait, tof, dv))

if found:
    found.sort()
    print(f"Found {len(found)} valid transfers with TOF <= 1.5d and dv <= 600!")
    for item in found[:5]:
        print(f"  arr={item[0]:.4f}, dep={item[1]:.4f}, wait={item[2]:.4f}, tof={item[3]:.4f}, dv={item[4]:.2f}")
else:
    print("No transfers <= 600 m/s found with TOF <= 1.5d in wait [0, 3]!")

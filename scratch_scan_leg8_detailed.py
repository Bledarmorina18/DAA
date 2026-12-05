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

ready_t = 14.6073
print(f"Scanning 21->26 from ready_t={ready_t:.4f}:")
best = None
for wait in np.linspace(0.0, 1.0, 51):
    dep = ready_t + wait
    for tof in np.linspace(4.0, 7.0, 151):
        dv = problem.compute_transfer(21, 26, dep, tof)
        if dv <= 100.0:
            arr = dep + tof
            if best is None or arr < best[0]:
                best = (arr, dep, wait, tof, dv)

if best:
    arr, dep, wait, tof, dv = best
    print(f"Best: arr={arr:.4f}, dep={dep:.4f}, wait={wait:.4f}, tof={tof:.4f}, dv={dv:.2f}")
else:
    print("No transfer <= 100 m/s found in wait [0, 1], tof [4, 7]!")
